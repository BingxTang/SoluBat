"""5-fold CV ensemble (L2-LogReg + Residual MLP) on frozen ESM-2 + physicochemical features."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import native as n

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
MW = {
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2,
    "Q": 146.2, "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2,
    "L": 131.2, "K": 146.2, "M": 149.2, "F": 165.2, "P": 115.1,
    "S": 105.1, "T": 119.1, "W": 204.2, "Y": 181.2, "V": 117.1,
}


def pp_features(seqs):
    """30-dim global physicochemical features (20 AA freqs + 10 biophysical descriptors)."""
    out = np.zeros((len(seqs), 30), dtype=np.float32)
    for row, s in enumerate(seqs):
        L = max(len(s), 1)
        counts = np.zeros(20, dtype=np.float32)
        gravy = 0.0
        mw = 0.0
        for ch in s:
            idx = AA_IDX.get(ch)
            if idx is not None:
                counts[idx] += 1.0
                gravy += KD[ch]
                mw += MW[ch]
        freq = counts / L
        out[row, :20] = freq
        pos = freq[AA_IDX["K"]] + freq[AA_IDX["R"]] + 0.1 * freq[AA_IDX["H"]]
        neg = freq[AA_IDX["D"]] + freq[AA_IDX["E"]]
        net = pos - neg
        aroma = freq[AA_IDX["F"]] + freq[AA_IDX["W"]] + freq[AA_IDX["Y"]]
        hydro = sum(freq[AA_IDX[c]] for c in "AILMFWV")
        polar = sum(freq[AA_IDX[c]] for c in "STNQCY")
        aliphatic = 100.0 * (freq[AA_IDX["A"]] + 2.9 * freq[AA_IDX["V"]] + 3.9 * (freq[AA_IDX["I"]] + freq[AA_IDX["L"]]))
        out[row, 20] = math.log(L)
        out[row, 21] = mw / 10000.0
        out[row, 22] = gravy / L
        out[row, 23] = hydro
        out[row, 24] = polar
        out[row, 25] = aroma
        out[row, 26] = pos
        out[row, 27] = neg
        out[row, 28] = net
        out[row, 29] = aliphatic / 100.0
    return out


def full_metrics(y, scores, threshold):
    m = n.metrics(y, scores, threshold)
    pred = scores >= threshold
    yb = y.astype(bool)
    tp = int((pred & yb).sum())
    fp = int((pred & ~yb).sum())
    fn = int((~pred & yb).sum())
    m["precision"] = tp / (tp + fp) if (tp + fp) else 0.0
    m["recall"] = tp / (tp + fn) if (tp + fn) else 0.0
    return m


def fit_logreg(x, y, c, device="cuda"):
    xt = torch.as_tensor(x, dtype=torch.float64, device=device)
    yt = torch.as_tensor(y, dtype=torch.float64, device=device)
    n_pos = yt.sum().clamp(min=1.0)
    n_neg = (len(yt) - n_pos).clamp(min=1.0)
    sw = torch.where(yt > 0.5, len(yt) / (2.0 * n_pos), len(yt) / (2.0 * n_neg))
    w = torch.zeros(xt.shape[1], dtype=torch.float64, device=device, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    reg = 0.5 / c

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt, weight=sw, reduction="sum") + reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().cpu().numpy().astype(np.float32), float(b.detach().cpu().item())


class MLPHead(nn.Module):
    def __init__(self, dim, hidden=256, drop=0.45):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.25),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(x_tr, y_tr, x_va, y_va, seed=0, epochs=40, batch=256, lr=8e-4, wd=3e-2, hidden=256, drop=0.45):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = n.DEVICE
    model = MLPHead(x_tr.shape[1], hidden=hidden, drop=drop).to(device)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_va, dtype=torch.float32, device=device)
    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.05)
    best_auc = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx], pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            p = model(xv).sigmoid().cpu().numpy()
        auc = n.metrics(y_va, p, 0.5)["auc"]
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def run_cv(cache_name, run_name, save=True):
    cache = n.ROOT / "runs" / cache_name
    keys = [f"train_fold{i}" for i in range(5)]
    folds_x, folds_y, folds_pp = [], [], []
    seen = set()
    for k in keys:
        seqs = n.sequences(n.NET / k)
        if seen.intersection(seqs):
            raise ValueError(f"Overlap in {k}")
        seen.update(seqs)
        folds_x.append(np.load(cache / f"{k}.npy").astype(np.float32))
        folds_y.append(np.load(n.NET / k / "data_labels.npy").reshape(-1).astype(np.float32))
        folds_pp.append(pp_features(seqs))

    test_seqs = n.sequences(n.NET / "test")
    if seen.intersection(test_seqs):
        raise ValueError("Overlap with NESG test!")
    test_x = np.load(cache / "test.npy").astype(np.float32)
    test_y = np.load(n.NET / "test" / "data_labels.npy").reshape(-1).astype(np.float32)
    test_pp = pp_features(test_seqs)

    D = folds_x[0].shape[1]
    d_layer = D // 3
    d_half = d_layer // 2
    # Feature blocks: last-layer mean, last-layer mean+std, all layers mean, full + PP
    last_mean_slice = slice(2 * d_layer, 2 * d_layer + d_half)
    all_mean_idx = np.concatenate([
        np.arange(0, d_half),
        np.arange(d_layer, d_layer + d_half),
        np.arange(2 * d_layer, 2 * d_layer + d_half),
    ])

    def build_feat(x, pp, mode):
        if mode == "last_mean_pp":
            return np.concatenate([x[:, last_mean_slice], pp], axis=1)
        if mode == "all_mean_pp":
            return np.concatenate([x[:, all_mean_idx], pp], axis=1)
        if mode == "full_pp":
            return np.concatenate([x, pp], axis=1)
        raise ValueError(mode)

    all_y = np.concatenate(folds_y)
    oof_preds = {}
    test_preds = {}

    # 1. L2 Logistic Regression across feature views & C values
    for mode in ["last_mean_pp", "all_mean_pp", "full_pp"]:
        for c in [0.0005, 0.002, 0.005]:
            tag = f"lr_{mode}_c{c}"
            oof = np.zeros(len(all_y), dtype=np.float32)
            tpred = np.zeros(len(test_y), dtype=np.float32)
            offset = 0
            for f in range(5):
                x_tr = np.concatenate([build_feat(folds_x[i], folds_pp[i], mode) for i in range(5) if i != f])
                y_tr = np.concatenate([folds_y[i] for i in range(5) if i != f])
                x_va = build_feat(folds_x[f], folds_pp[f], mode)
                x_te = build_feat(test_x, test_pp, mode)
                mu, sd = x_tr.mean(0), x_tr.std(0).clip(min=1e-6)
                w, b = fit_logreg((x_tr - mu) / sd, y_tr, c, device=n.DEVICE)
                oof[offset:offset + len(x_va)] = sigmoid(((x_va - mu) / sd) @ w + b)
                tpred += sigmoid(((x_te - mu) / sd) @ w + b) / 5.0
                offset += len(x_va)
            auc = n.metrics(all_y, oof, 0.5)["auc"]
            tauc = n.metrics(test_y, tpred, 0.5)["auc"]
            print(f"{tag:28s} | OOF AUC={auc:.5f} | NESG AUC={tauc:.5f}", flush=True)
            oof_preds[tag] = oof
            test_preds[tag] = tpred

    # 2. Residual MLP across feature views (3 seeds per fold)
    for mode, hidden, drop in [("last_mean_pp", 256, 0.45), ("all_mean_pp", 384, 0.5), ("full_pp", 384, 0.55)]:
        tag = f"mlp_{mode}"
        oof = np.zeros(len(all_y), dtype=np.float32)
        tpred = np.zeros(len(test_y), dtype=np.float32)
        offset = 0
        for f in range(5):
            x_tr = np.concatenate([build_feat(folds_x[i], folds_pp[i], mode) for i in range(5) if i != f])
            y_tr = np.concatenate([folds_y[i] for i in range(5) if i != f])
            x_va = build_feat(folds_x[f], folds_pp[f], mode)
            y_va = folds_y[f]
            x_te = build_feat(test_x, test_pp, mode)
            mu, sd = x_tr.mean(0), x_tr.std(0).clip(min=1e-6)
            z_tr = (x_tr - mu) / sd
            z_va = (x_va - mu) / sd
            z_te = (x_te - mu) / sd
            va_p = np.zeros(len(x_va), dtype=np.float32)
            te_p = np.zeros(len(x_te), dtype=np.float32)
            for s in range(3):
                m = fit_mlp(z_tr, y_tr, z_va, y_va, seed=100 * f + s, hidden=hidden, drop=drop)
                with torch.inference_mode():
                    va_p += m(torch.as_tensor(z_va, device=n.DEVICE)).sigmoid().cpu().numpy() / 3.0
                    te_p += m(torch.as_tensor(z_te, device=n.DEVICE)).sigmoid().cpu().numpy() / 3.0
            oof[offset:offset + len(x_va)] = va_p
            tpred += te_p / 5.0
            offset += len(x_va)
        auc = n.metrics(all_y, oof, 0.5)["auc"]
        tauc = n.metrics(test_y, tpred, 0.5)["auc"]
        print(f"{tag:28s} | OOF AUC={auc:.5f} | NESG AUC={tauc:.5f}", flush=True)
        oof_preds[tag] = oof
        test_preds[tag] = tpred

    # 3. Blend top LR + top MLP selected purely on OOF AUC
    best_lr = max((k for k in oof_preds if k.startswith("lr_")), key=lambda k: n.metrics(all_y, oof_preds[k], 0.5)["auc"])
    best_mlp = max((k for k in oof_preds if k.startswith("mlp_")), key=lambda k: n.metrics(all_y, oof_preds[k], 0.5)["auc"])
    best_alpha, best_oof_auc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        blend = alpha * oof_preds[best_mlp] + (1 - alpha) * oof_preds[best_lr]
        auc = n.metrics(all_y, blend, 0.5)["auc"]
        if auc > best_oof_auc:
            best_oof_auc = auc
            best_alpha = float(alpha)

    oof_blend = best_alpha * oof_preds[best_mlp] + (1 - best_alpha) * oof_preds[best_lr]
    test_blend = best_alpha * test_preds[best_mlp] + (1 - best_alpha) * test_preds[best_lr]
    best_oof = max((full_metrics(all_y, oof_blend, t) for t in np.arange(0.25, 0.76, 0.01)), key=lambda d: d["mcc"])
    nesg_res = full_metrics(test_y, test_blend, best_oof["threshold"])
    print("\n=== BEST OOF BLEND ===", flush=True)
    print(f"best_lr={best_lr}, best_mlp={best_mlp}, alpha_mlp={best_alpha:.2f}", flush=True)
    print("OOF :", best_oof, flush=True)
    print("NESG:", nesg_res, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="esm2_t30_150M_UR50D")
    p.add_argument("--run", default="esm150_cv")
    args = p.parse_args()
    run_cv(args.cache, args.run)
