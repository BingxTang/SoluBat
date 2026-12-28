"""SoluBat-Next: Bidirectional Mamba core + SE-Gating fusion with ESM-2 650M & 30-dim PP.

Strictly 5-fold cross-validation on NetSolP train_fold0..4 (zero leakage),
evaluated once on held-out NESG (1,322) and deduplicated PaRSnIP (1,995).
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import native as n
from native_model import SISO
from esm_ensemble import pp_features, full_metrics
from esm_features import external_dedup


class BiMambaBlock(nn.Module):
    """Bidirectional Mamba-3 SISO block with pre-norm and gated FFN."""
    def __init__(self, width=128, heads=4, state=24, drop=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ssm = SISO(width, heads=heads, state=state)
        self.proj = nn.Linear(2 * width, width)
        self.drop = nn.Dropout(drop)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GLU(),
            nn.Dropout(drop),
            nn.Linear(2 * width, width),
        )

    def forward(self, x, reverse):
        z = self.norm(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            both = torch.cat([z, z.gather(1, reverse)], dim=0).float()
            left, right = self.ssm(both).chunk(2, dim=0)
        mixed = torch.cat([left, right.gather(1, reverse)], dim=-1)
        x = x + self.drop(self.proj(mixed))
        return x + self.drop(self.ff(x))


class SoluBatMambaESM(nn.Module):
    """SoluBat core Bi-Mamba encoder fused with ESM-2 650M via SE-Gating + 30-dim PP."""
    def __init__(self, esm_dim=1280, pp_dim=30, width=128, alpha=0.9, gate_temp=1.0):
        super().__init__()
        self.alpha = alpha
        self.gate_temp = gate_temp
        # 1. Sequence Bi-Mamba branch (core)
        self.embedding = nn.Embedding(22, 48, padding_idx=0)
        self.stems = nn.ModuleList(nn.Conv1d(48, 48, k, padding=k // 2) for k in (3, 7, 15))
        self.reduce = nn.Sequential(nn.LayerNorm(48 * 3 * 2), nn.Linear(48 * 3 * 2, width), nn.Dropout(0.2))
        self.blocks = nn.ModuleList([BiMambaBlock(width, heads=4, state=24, drop=0.25) for _ in range(2)])
        self.seq_norm = nn.LayerNorm(width)
        self.attn_pool = nn.Linear(width, 1)
        self.seq_proj = nn.Sequential(nn.LayerNorm(width * 2), nn.Linear(width * 2, 256), nn.GELU(), nn.Dropout(0.3))

        # 2. Evolutionary/Semantic ESM-2 branch
        self.esm_proj = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Dropout(0.35),
            nn.Linear(esm_dim, 256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.LayerNorm(256),
        )

        # 3. SE-Gating fusion (SoluBat paper Eq. 1-2)
        self.gate = nn.Linear(512, 256)

        # 4. Auxiliary sequence-only head & main fusion head (+ 30-dim PP)
        self.aux_seq_head = nn.Linear(256, 1)
        self.aux_esm_head = nn.Linear(256, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(256 + pp_dim),
            nn.Dropout(0.35),
            nn.Linear(256 + pp_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def encode_sequence(self, tokens):
        tokens = F.pad(tokens, (0, -tokens.size(1) % 4))
        present = tokens.ne(0)
        length = present.sum(1, keepdim=True).clamp_min(1)
        emb = self.embedding(tokens).transpose(1, 2)
        local = F.gelu(torch.cat([stem(emb) for stem in self.stems], dim=1))
        grouped = local.transpose(1, 2).unflatten(1, (-1, 4))
        mask = present.unflatten(1, (-1, 4)).unsqueeze(-1)
        count = mask.sum(2)
        valid = count.squeeze(-1).gt(0)
        mean = (grouped * mask).sum(2) / count.clamp_min(1)
        peak = grouped.masked_fill(~mask, -torch.inf).amax(2).masked_fill(count.eq(0), 0.0)
        x = self.reduce(torch.cat([mean, peak], dim=-1))
        pos = torch.arange(x.size(1), device=x.device)
        reverse = torch.where(valid, valid.sum(1, keepdim=True) - 1 - pos, pos).unsqueeze(-1).expand_as(x)
        for blk in self.blocks:
            x = blk(x, reverse)
        x = self.seq_norm(x)
        w = self.attn_pool(x).masked_fill(~valid[..., None], -torch.inf).softmax(1)
        attended = (w * x).sum(1)
        average = (x * count).sum(1) / length
        return self.seq_proj(torch.cat([attended, average], dim=-1))

    def forward(self, tokens, esm_vec, pp_vec, return_aux=False):
        s = self.encode_sequence(tokens)
        e = self.esm_proj(esm_vec)
        if self.training:
            # Mild noise on ESM branch encourages Bi-Mamba to learn complementary sequence cues
            e = e + 0.05 * torch.randn_like(e)
        g = torch.sigmoid(self.gate(torch.cat([s, e], dim=-1)) / self.gate_temp)
        fused = (self.alpha * g) * s + (1.0 - self.alpha * g) * e
        logits = self.head(torch.cat([fused, pp_vec], dim=-1)).squeeze(-1)
        if return_aux:
            return logits, self.aux_seq_head(s).squeeze(-1), self.aux_esm_head(e).squeeze(-1)
        return logits


def make_batches(indices, seqs_enc, esm_arr, pp_arr, y_arr, batch_size, shuffle=False):
    order = np.array(indices, copy=True)
    if shuffle:
        np.random.shuffle(order)
        # Length-bucketed sorting to minimize padding overhead
        order = sorted(order, key=lambda i: len(seqs_enc[i]) // 32)
        groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        np.random.shuffle(groups)
    else:
        order = sorted(order, key=lambda i: len(seqs_enc[i]))
        groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    for ids in groups:
        toks = pad_sequence([seqs_enc[i] for i in ids], batch_first=True).to(n.DEVICE)
        esm_t = torch.as_tensor(esm_arr[ids], dtype=torch.float32, device=n.DEVICE)
        pp_t = torch.as_tensor(pp_arr[ids], dtype=torch.float32, device=n.DEVICE)
        y_t = torch.as_tensor(y_arr[ids], dtype=torch.float32, device=n.DEVICE) if y_arr is not None else None
        yield ids, toks, esm_t, pp_t, y_t


@torch.inference_mode()
def predict_split(model, seqs_enc, esm_arr, pp_arr, batch_size=64):
    model.eval()
    scores = np.empty(len(seqs_enc), dtype=np.float32)
    for ids, toks, esm_t, pp_t, _ in make_batches(range(len(seqs_enc)), seqs_enc, esm_arr, pp_arr, None, batch_size, shuffle=False):
        scores[ids] = model(toks, esm_t, pp_t).sigmoid().cpu().numpy()
    return scores


def train_fold(fold, tr_enc, tr_esm, tr_pp, tr_y, va_enc, va_esm, va_pp, va_y, epochs=18, batch=64, lr=6e-4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SoluBatMambaESM(esm_dim=tr_esm.shape[1], pp_dim=tr_pp.shape[1]).to(n.DEVICE)
    pos_weight = torch.tensor([(len(tr_y) - tr_y.sum()) / max(tr_y.sum(), 1.0)], dtype=torch.float32, device=n.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.05)

    best_auc = -1.0
    best_state = None
    best_va = None
    next_check = perf_counter() + 5.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, toks, esm_t, pp_t, y_t in make_batches(range(len(tr_enc)), tr_enc, tr_esm, tr_pp, tr_y, batch, shuffle=True):
            opt.zero_grad(set_to_none=True)
            smooth_y = y_t * 0.96 + 0.02
            logits, aux_s, aux_e = model(toks, esm_t, pp_t, return_aux=True)
            loss_main = F.binary_cross_entropy_with_logits(logits, smooth_y, pos_weight=pos_weight)
            loss_s = F.binary_cross_entropy_with_logits(aux_s, smooth_y, pos_weight=pos_weight)
            loss_e = F.binary_cross_entropy_with_logits(aux_e, smooth_y, pos_weight=pos_weight)
            loss = loss_main + 0.20 * loss_s + 0.15 * loss_e
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(ids)
            if n.DEVICE == "cuda" and perf_counter() >= next_check:
                sample = n.gpu_sample()
                if sample and (sample["throttle"] or sample["temp"] >= 87):
                    torch.cuda.synchronize()
                    sleep(2.0 if sample["mhz"] < 600 else 0.5)
                next_check = perf_counter() + 4.0
        sched.step()
        va_pred = predict_split(model, va_enc, va_esm, va_pp, batch_size=batch)
        va_auc = n.metrics(va_y, va_pred, 0.5)["auc"]
        if va_auc > best_auc:
            best_auc = va_auc
            best_va = va_pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"Fold {fold} best val AUC = {best_auc:.5f} (params={sum(p.numel() for p in model.parameters()):,})", flush=True)
    return model, best_va, best_auc


def load_custom_rows(path, seed=618):
    """Load standardized CSV (id,sequence,label,split) into raw (seqs, labels) splits."""
    import csv
    buckets = {"train": [], "val": [], "test": []}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            seq = (row.get("sequence") or "").strip().upper()
            lbl = int(row["label"])
            sp = (row.get("split") or "").strip().lower()
            if sp in ("valid", "validation", "val"):
                buckets["val"].append((seq, lbl))
            elif sp == "test":
                buckets["test"].append((seq, lbl))
            else:
                buckets["train"].append((seq, lbl))

    def stratified_split(items, frac, rng):
        pos = [x for x in items if x[1] == 1]
        neg = [x for x in items if x[1] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        n_pos = max(1, int(round(len(pos) * frac))) if len(pos) > 1 else 0
        n_neg = max(1, int(round(len(neg) * frac))) if len(neg) > 1 else 0
        return pos[n_pos:] + neg[n_neg:], pos[:n_pos] + neg[:n_neg]

    rng = np.random.default_rng(seed)
    if not buckets["val"] and not buckets["test"]:
        rest, buckets["test"] = stratified_split(buckets["train"], 0.1, rng)
        buckets["train"], buckets["val"] = stratified_split(rest, 1.0 / 9.0, rng)
    elif not buckets["val"]:
        buckets["train"], buckets["val"] = stratified_split(buckets["train"], 0.15, rng)

    if len(buckets["train"]) < 4 or len(buckets["val"]) < 2:
        raise ValueError("Custom dataset needs at least 4 training and 2 validation sequences")
    for name in ("train", "val"):
        if len({y for _, y in buckets[name]}) < 2:
            raise ValueError(f"Custom dataset {name} split must contain both 0 and 1 labels")
    return buckets


def _last_mean(raw_esm):
    d_layer = raw_esm.shape[1] // 3
    d_half = d_layer // 2
    return raw_esm[:, 2 * d_layer : 2 * d_layer + d_half].astype(np.float32)


def fit_managed(run_dir, epochs, batch, lr, seed, cache_name="esm2_t33_650M_UR50D", dataset=None, dataset_name=None):
    """Managed single-split training entry for studio.py (supports NetSolP cache & custom CSV)."""
    import esm_features
    torch.manual_seed(seed)
    np.random.seed(seed)
    status_path = run_dir / "status.json"
    info = dict(
        status="starting",
        architecture="solubat_hybrid",
        encoder=cache_name,
        folds=1,
        epochs=epochs,
        pretrain=0,
        batch=batch,
        lr=lr,
        seed=seed,
        dataset=dataset_name or (Path(dataset).name if dataset else "NetSolP"),
        history=[],
        device=torch.cuda.get_device_name() if n.DEVICE == "cuda" else "CPU",
        progress=0.0,
    )
    n.save_json(status_path, info)

    if dataset is not None:
        buckets = load_custom_rows(dataset, seed=seed)
        tr_seqs, tr_y = [s for s, _ in buckets["train"]], np.asarray([y for _, y in buckets["train"]], dtype=np.float32)
        va_seqs, va_y = [s for s, _ in buckets["val"]], np.asarray([y for _, y in buckets["val"]], dtype=np.float32)
        te_seqs = [s for s, _ in buckets["test"]]
        te_y = np.asarray([y for _, y in buckets["test"]], dtype=np.float32)
        encoder = esm_features.load(cache_name)
        all_seqs = tr_seqs + va_seqs + te_seqs
        all_raw = esm_features.features(encoder, all_seqs)
        all_esm = _last_mean(all_raw)
        del encoder
        if n.DEVICE == "cuda":
            torch.cuda.empty_cache()
        n_tr, n_va = len(tr_seqs), len(va_seqs)
        tr_esm, va_esm = all_esm[:n_tr], all_esm[n_tr:n_tr + n_va]
        te_esm = all_esm[n_tr + n_va:] if te_seqs else None
        tr_enc, va_enc = [n.encode(s) for s in tr_seqs], [n.encode(s) for s in va_seqs]
        tr_pp, va_pp = pp_features(tr_seqs), pp_features(va_seqs)
        tests = {}
        if te_seqs and len(set(te_y.tolist())) == 2:
            tests["custom"] = ([n.encode(s) for s in te_seqs], te_esm, pp_features(te_seqs), te_y)
    else:
        cache = n.ROOT / "runs" / cache_name
        tr_enc, tr_esm_l, tr_pp_l, tr_y_l = [], [], [], []
        for i in range(4):
            k = f"train_fold{i}"
            seqs = n.sequences(n.NET / k)
            tr_enc.extend(n.encode(s) for s in seqs)
            tr_esm_l.append(_last_mean(np.load(cache / f"{k}.npy")))
            tr_pp_l.append(pp_features(seqs))
            tr_y_l.append(np.load(n.NET / k / "data_labels.npy").reshape(-1).astype(np.float32))
        tr_esm = np.concatenate(tr_esm_l)
        tr_pp = np.concatenate(tr_pp_l)
        tr_y = np.concatenate(tr_y_l)

        va_seqs = n.sequences(n.NET / "train_fold4")
        va_enc = [n.encode(s) for s in va_seqs]
        va_esm = _last_mean(np.load(cache / "train_fold4.npy"))
        va_pp = pp_features(va_seqs)
        va_y = np.load(n.NET / "train_fold4" / "data_labels.npy").reshape(-1).astype(np.float32)

        te_seqs = n.sequences(n.NET / "test")
        te_y = np.load(n.NET / "test" / "data_labels.npy").reshape(-1).astype(np.float32)
        tests = {"netsolp": ([n.encode(s) for s in te_seqs], _last_mean(np.load(cache / "test.npy")), pp_features(te_seqs), te_y)}

    esm_mu, esm_sd = tr_esm.mean(0), tr_esm.std(0).clip(min=1e-6)
    pp_mu, pp_sd = tr_pp.mean(0), tr_pp.std(0).clip(min=1e-6)
    z_tr_esm, z_va_esm = (tr_esm - esm_mu) / esm_sd, (va_esm - esm_mu) / esm_sd
    z_tr_pp, z_va_pp = (tr_pp - pp_mu) / pp_sd, (va_pp - pp_mu) / pp_sd

    model = SoluBatMambaESM(esm_dim=tr_esm.shape[1], pp_dim=tr_pp.shape[1]).to(n.DEVICE)
    info.update(
        status="training",
        training_count=len(tr_y),
        validation_count=len(va_y),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    n.save_json(status_path, info)

    pos_weight = torch.tensor([(len(tr_y) - tr_y.sum()) / max(tr_y.sum(), 1.0)], dtype=torch.float32, device=n.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.05)

    best_auc = -1.0
    next_check = perf_counter() + 5.0
    ckpt_path = run_dir / "fold0.pt"
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        processed = 0
        t0 = perf_counter()
        for step, (ids, toks, esm_t, pp_t, y_t) in enumerate(make_batches(range(len(tr_enc)), tr_enc, z_tr_esm, z_tr_pp, tr_y, batch, shuffle=True)):
            if (run_dir / "stop").exists():
                info.update(status="stopped")
                n.save_json(status_path, info)
                return
            opt.zero_grad(set_to_none=True)
            smooth_y = y_t * 0.96 + 0.02
            logits, aux_s, aux_e = model(toks, esm_t, pp_t, return_aux=True)
            loss = (
                F.binary_cross_entropy_with_logits(logits, smooth_y, pos_weight=pos_weight)
                + 0.20 * F.binary_cross_entropy_with_logits(aux_s, smooth_y, pos_weight=pos_weight)
                + 0.15 * F.binary_cross_entropy_with_logits(aux_e, smooth_y, pos_weight=pos_weight)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(ids)
            processed += len(ids)
            if n.DEVICE == "cuda" and perf_counter() >= next_check:
                sample = n.gpu_sample()
                if sample and (sample["throttle"] or sample["temp"] >= 87):
                    torch.cuda.synchronize()
                    sleep(2.0 if sample["mhz"] < 600 else 0.5)
                next_check = perf_counter() + 4.0
            if step % 10 == 0:
                info.update(progress=(ep - 1 + processed / len(tr_y)) / epochs)
                n.save_json(status_path, info)
        sched.step()

        va_pred = predict_split(model, va_enc, z_va_esm, z_va_pp, batch_size=batch)
        best_thr = max((full_metrics(va_y, va_pred, t) for t in np.arange(0.25, 0.76, 0.01)), key=lambda d: d["mcc"])
        stats = dict(**best_thr, epoch=ep, loss=total_loss / len(tr_y), seconds=perf_counter() - t0, pretrain=False)
        info["history"].append(stats)
        print(stats, flush=True)
        if stats["auc"] > best_auc:
            best_auc = stats["auc"]
            info.update(best=stats, test_epoch=ep, results={})
            torch.save(
                dict(
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    esm_mu=esm_mu, esm_sd=esm_sd, pp_mu=pp_mu, pp_sd=pp_sd,
                    esm_dim=tr_esm.shape[1], pp_dim=tr_pp.shape[1], val_auc=float(best_auc),
                ),
                ckpt_path,
            )
            info["bytes"] = ckpt_path.stat().st_size
            for tname, (t_enc, t_esm, t_pp, t_y) in tests.items():
                tpred = predict_split(model, t_enc, (t_esm - esm_mu) / esm_sd, (t_pp - pp_mu) / pp_sd, batch_size=batch)
                np.save(run_dir / f"{tname}.npy", tpred)
                info["results"][tname] = full_metrics(t_y, tpred, stats["threshold"])
        info.update(progress=ep / epochs)
        n.save_json(status_path, info)
        if ep - info["best"]["epoch"] >= 5:
            break

    info.update(status="completed", progress=1.0)
    n.save_json(status_path, info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", type=Path, default=None)
    parser.add_argument("--cache", default="esm2_t33_650M_UR50D")
    parser.add_argument("--run", default="solubat_mamba_esm650")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=618)
    parser.add_argument("--pretrain", type=int, default=0)
    parser.add_argument("--architecture", default="solubat_hybrid")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()

    if args.managed:
        if args.run_dir is None:
            parser.error("run_dir is required with --managed")
        args.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            fit_managed(
                args.run_dir, epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed,
                cache_name=args.cache, dataset=args.dataset, dataset_name=args.dataset_name,
            )
        except Exception as error:
            n.save_json(args.run_dir / "failure.json", {"status": "failed", "error": str(error)})
            raise
        return

    cache = n.ROOT / "runs" / args.cache
    run_dir = n.ROOT / "runs/native" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    keys = [f"train_fold{i}" for i in range(5)]
    folds_enc, folds_esm, folds_pp, folds_y = [], [], [], []
    seen = set()
    for k in keys:
        seqs = n.sequences(n.NET / k)
        if seen.intersection(seqs):
            raise ValueError(f"Overlap in {k}")
        seen.update(seqs)
        raw_esm = np.load(cache / f"{k}.npy").astype(np.float32)
        D = raw_esm.shape[1]
        d_layer = D // 3
        d_half = d_layer // 2
        folds_enc.append([n.encode(s) for s in seqs])
        folds_esm.append(raw_esm[:, 2 * d_layer : 2 * d_layer + d_half])
        folds_pp.append(pp_features(seqs))
        folds_y.append(np.load(n.NET / k / "data_labels.npy").reshape(-1).astype(np.float32))

    # Held-out NESG test
    te_seqs = n.sequences(n.NET / "test")
    if seen.intersection(te_seqs):
        raise ValueError("Overlap with NESG test!")
    te_raw = np.load(cache / "test.npy").astype(np.float32)
    D = te_raw.shape[1]
    d_layer = D // 3
    d_half = d_layer // 2
    te_enc = [n.encode(s) for s in te_seqs]
    te_esm = te_raw[:, 2 * d_layer : 2 * d_layer + d_half]
    te_pp = pp_features(te_seqs)
    te_y = np.load(n.NET / "test" / "data_labels.npy").reshape(-1).astype(np.float32)

    # Deduplicated PaRSnIP external test
    ext_seqs, ext_y = external_dedup()
    ext_raw = np.load(cache / "external.npy").astype(np.float32)
    ext_enc = [n.encode(s) for s in ext_seqs]
    ext_esm = ext_raw[:, 2 * d_layer : 2 * d_layer + d_half]
    ext_pp = pp_features(ext_seqs)

    all_y = np.concatenate(folds_y)
    oof = np.zeros(len(all_y), dtype=np.float32)
    te_pred = np.zeros(len(te_y), dtype=np.float32)
    ext_pred = np.zeros(len(ext_y), dtype=np.float32)

    fold_aucs = []
    offset = 0
    for f in range(5):
        tr_enc = [e for i in range(5) if i != f for e in folds_enc[i]]
        tr_esm = np.concatenate([folds_esm[i] for i in range(5) if i != f])
        tr_pp = np.concatenate([folds_pp[i] for i in range(5) if i != f])
        tr_y = np.concatenate([folds_y[i] for i in range(5) if i != f])

        va_enc, va_esm, va_pp, va_y = folds_enc[f], folds_esm[f], folds_pp[f], folds_y[f]

        esm_mu, esm_sd = tr_esm.mean(0), tr_esm.std(0).clip(min=1e-6)
        pp_mu, pp_sd = tr_pp.mean(0), tr_pp.std(0).clip(min=1e-6)

        model, va_p, va_auc = train_fold(
            f,
            tr_enc, (tr_esm - esm_mu) / esm_sd, (tr_pp - pp_mu) / pp_sd, tr_y,
            va_enc, (va_esm - esm_mu) / esm_sd, (va_pp - pp_mu) / pp_sd, va_y,
            epochs=args.epochs, batch=args.batch, lr=args.lr, seed=618 + f,
        )
        fold_aucs.append(float(va_auc))
        oof[offset:offset + len(va_y)] = va_p
        offset += len(va_y)

        te_pred += predict_split(model, te_enc, (te_esm - esm_mu) / esm_sd, (te_pp - pp_mu) / pp_sd, args.batch) / 5.0
        ext_pred += predict_split(model, ext_enc, (ext_esm - esm_mu) / esm_sd, (ext_pp - pp_mu) / pp_sd, args.batch) / 5.0

        torch.save(
            dict(
                state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                esm_mu=esm_mu, esm_sd=esm_sd, pp_mu=pp_mu, pp_sd=pp_sd,
                esm_dim=tr_esm.shape[1], pp_dim=tr_pp.shape[1], val_auc=float(va_auc),
            ),
            run_dir / f"fold{f}.pt",
        )

    best_oof = max((full_metrics(all_y, oof, t) for t in np.arange(0.25, 0.76, 0.01)), key=lambda d: d["mcc"])
    nesg_res = full_metrics(te_y, te_pred, best_oof["threshold"])
    ext_res = full_metrics(ext_y, ext_pred, best_oof["threshold"])

    print("\n=== SoluBat (Bi-Mamba + ESM-2 650M + PP) 5-Fold Results ===", flush=True)
    print("Fold AUCs:", [round(x, 4) for x in fold_aucs], f"mean={np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}", flush=True)
    print("OOF  (11,226):", best_oof, flush=True)
    print("NESG (1,322) :", nesg_res, flush=True)
    print("PaRSnIP(1995):", ext_res, flush=True)

    np.save(run_dir / "oof.npy", oof)
    np.save(run_dir / "netsolp.npy", te_pred)
    np.save(run_dir / "external.npy", ext_pred)

    total_bytes = sum((run_dir / f"fold{f}.pt").stat().st_size for f in range(5))
    status = dict(
        status="completed",
        architecture="solubat_mamba_esm650",
        encoder=args.cache,
        folds=5,
        fold_aucs=fold_aucs,
        best=best_oof,
        training_count=len(all_y),
        validation_count=len(all_y),
        bytes=total_bytes,
        history=[],
        results={"netsolp": nesg_res, "external": ext_res},
    )
    n.save_json(run_dir / "status.json", status)


if __name__ == "__main__":
    main()
