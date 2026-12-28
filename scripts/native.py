"""Windows/Linux training worker for the local SoluBat console."""
import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from native_model import MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SOLUBAT_DATA", ROOT.parent / "V7/src/data/Data"))
NET = DATA / "Datasets/NetSolP"
VOCAB = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gpu_sample():
    """Read the driver throttle flag on the single-GPU laptop, if available."""
    if DEVICE != "cuda" or torch.cuda.device_count() != 1:
        return None
    device = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    fields = "temperature.gpu,clocks.current.sm,clocks_event_reasons.sw_thermal_slowdown,utilization.gpu"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-i", device, "--query-gpu="+fields, "--format=csv,noheader,nounits"],
            text=True, timeout=2, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        temp, mhz, throttle, util = map(str.strip, output.split(","))
        return dict(temp=int(temp), mhz=int(mhz), throttle=throttle=="Active", utilization=int(util))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def sequences(path):
    raw = np.load(path / "data_seqs.npy", allow_pickle=True)
    return [s.decode().upper() if isinstance(s, bytes) else s.upper() for s in raw]


def encode(s):
    if not s:
        raise ValueError("Empty input")
    return torch.tensor([VOCAB.get(c, 21) for c in s])


def read(path, exclude):
    seqs = sequences(path)
    labels = np.load(path / "data_labels.npy").reshape(-1)
    if len(labels) != len(seqs) or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Invalid labels in {path}")
    return [(encode(s), y) for s, y in zip(seqs, labels) if s not in exclude]


def batches(rows, size, shuffle=False, token_limit=None):
    indices = np.arange(len(rows))
    if shuffle:
        np.random.shuffle(indices)
    # Shuffle similar lengths together instead of repeatedly training on identical groups.
    bucket = 64 if token_limit and shuffle else 1
    indices = sorted(indices, key=lambda i: len(rows[i][0]) // bucket)
    groups = []
    group = []
    longest = 0
    for i in indices:
        length = len(rows[i][0])
        if group and (len(group) == size or (token_limit and max(length, longest)*(len(group)+1) > token_limit)):
            groups.append(group)
            group, longest = [], 0
        group.append(i)
        longest = max(longest, length)
    if group:
        groups.append(group)
    if shuffle:
        np.random.shuffle(groups)
    for ids in groups:
        tokens, labels = zip(*(rows[i] for i in ids))
        yield ids, pad_sequence(tokens, batch_first=True).to(DEVICE), np.asarray(labels)


def metrics(y, scores, threshold):
    pred = scores >= threshold
    y = y.astype(bool)
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    den = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    negatives = np.sort(scores[~y])
    positive = scores[y]
    ranks = (np.searchsorted(negatives, positive) + np.searchsorted(negatives, positive, side="right")) / 2
    return dict(n=len(y), mcc=(tp*tn-fp*fn)/den if den else 0., accuracy=(tp+tn)/len(y),
                precision=tp/(tp+fp) if (tp+fp) else 0., recall=tp/(tp+fn) if (tp+fn) else 0.,
                auc=float(ranks.mean()/len(negatives)), threshold=float(threshold))


@torch.inference_mode()
def evaluate(model, rows, batch, threshold=None, token_limit=None):
    model.eval()
    scores = np.empty(len(rows))
    labels = np.empty(len(rows))
    start = perf_counter()
    for ids, x, y in batches(rows, batch, token_limit=token_limit):
        scores[ids] = model(x).sigmoid().cpu().numpy()
        labels[ids] = y
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model output")
    if threshold is None:
        threshold = max(np.arange(.25, .81, .01), key=lambda t: (metrics(labels, scores, t)["mcc"], -abs(t-.5)))
    return dict(**metrics(labels, scores, threshold), seconds=perf_counter()-start), scores


def load_custom_dataset(path, seed=618):
    """Load a standardized CSV (id,sequence,label,split) into train/valid/test splits."""
    buckets = {"train": [], "val": [], "test": []}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
        part = pos[:n_pos] + neg[:n_neg]
        rest = pos[n_pos:] + neg[n_neg:]
        return rest, part

    rng = np.random.default_rng(seed)
    if not buckets["val"] and not buckets["test"]:
        rest, buckets["test"] = stratified_split(buckets["train"], 0.1, rng)
        buckets["train"], buckets["val"] = stratified_split(rest, 1.0 / 9.0, rng)
    elif not buckets["val"]:
        buckets["train"], buckets["val"] = stratified_split(buckets["train"], 0.15, rng)

    if len(buckets["train"]) < 4 or len(buckets["val"]) < 2:
        raise ValueError("Custom dataset needs at least 4 training and 2 validation sequences")
    for name in ("train", "val"):
        ys = {y for _, y in buckets[name]}
        if len(ys) < 2:
            raise ValueError(f"Custom dataset {name} split must contain both 0 and 1 labels")

    tr = [(encode(s), y) for s, y in buckets["train"]]
    va = [(encode(s), y) for s, y in buckets["val"]]
    te = [(encode(s), y) for s, y in buckets["test"]] if len({y for _, y in buckets["test"]}) == 2 else []
    return tr, va, te


def fit(run, epochs, batch, lr, seed, pretrain, architecture="tiny", dataset=None, dataset_name=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = architecture == "tiny"
    model = MODELS[architecture]().to(DEVICE)
    hybrid = architecture == "hybrid3070"
    amp = hybrid and DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    token_limit = None
    if hybrid:
        # Measured ~27 KiB per padded position with BF16. Reserve extra for workspaces.
        free = torch.cuda.mem_get_info()[0] if DEVICE == "cuda" else 1024**3
        token_limit = min(131072, max(2048, int(free*.63/(32768 if amp else 49152))))
    if dataset is not None:
        pretrain = 0
    info = dict(status="training", architecture=architecture, precision="BF16" if amp else "FP32",
                token_limit=token_limit, epochs=epochs, pretrain=pretrain, batch=batch, lr=lr, seed=seed, history=[],
                dataset=dataset_name or (Path(dataset).name if dataset else "NetSolP"),
                parameters=sum(p.numel() for p in model.parameters()),
                device=torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU")
    status = run / "status.json"
    save_json(status, info)
    extra = []
    if dataset is not None:
        train, valid, custom_test = load_custom_dataset(dataset, seed=seed)
        tests = {"custom": custom_test} if custom_test else {}
    else:
        valid_dir = NET / "train_fold4"
        reserved = set(sequences(NET / "test"))
        if reserved.intersection(sequences(valid_dir)):
            raise ValueError("Validation/test overlap")
        valid = read(valid_dir, set())
        reserved.update(sequences(valid_dir))
        train = []
        for i in range(4):
            directory = NET / f"train_fold{i}"
            if reserved.intersection(sequences(directory)):
                raise ValueError("Training split overlaps held-out samples")
            train.extend(read(directory, set()))
        if pretrain:
            reserved.update(sequences(DATA / "test"))
            reserved.update(set().union(*(sequences(NET / f"train_fold{i}") for i in range(7))))
            extra = read(DATA / "train", reserved)
        seen = set().union(*(sequences(NET / f"train_fold{i}") for i in range(7)))
        tests = {"netsolp": read(NET / "test", set()), "external": read(DATA / "test", seen)}
    info.update(training_count=len(train), validation_count=len(valid), extra_count=len(extra))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*.1)
    best = -1
    next_sample = 0
    cooldown = 0.
    weights = run / "model.pt"
    for epoch in range(1, epochs + pretrain + 1):
        warming = epoch <= pretrain
        rows = extra if warming else train
        if pretrain and epoch == pretrain+1:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr/3, weight_decay=.02)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*.03)
        model.train()
        total = torch.zeros((), device=DEVICE)
        processed = residues = 0
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for step, (ids, x, y) in enumerate(batches(rows, batch, True, token_limit)):
            if (run / "stop").exists():
                info.update(status="stopped")
                save_json(status, info)
                return
            optimizer.zero_grad(set_to_none=True)
            target = torch.as_tensor(y, device=DEVICE, dtype=torch.float32)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(x), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
            processed += len(ids)
            residues += sum(len(rows[i][0]) for i in ids)
            if hybrid and DEVICE == "cuda" and perf_counter() >= next_sample:
                sample = gpu_sample()
                if sample:
                    info["gpu"] = sample
                    if sample["throttle"]:
                        # Stop feeding work briefly when the driver is thermally throttling.
                        torch.cuda.synchronize()
                        pause = 2.0 if sample["mhz"] < 600 else .5
                        sleep(pause)
                        cooldown += pause
                        info["cooldown_seconds"] = cooldown
                next_sample = perf_counter() + (4 if sample else 60)
            if step % 10 == 0:
                info.update(progress=(epoch-1+processed/len(rows))/(epochs+pretrain))
                save_json(status, info)
        if not warming:
            schedule.step()
        average_loss = total.item()/len(rows)
        throughput = round(residues/(perf_counter()-start))
        peak = round(torch.cuda.max_memory_allocated()/2**20) if DEVICE=="cuda" else None
        stats, _ = evaluate(model, valid, batch, token_limit=token_limit)
        stats.update(epoch=epoch, loss=average_loss, seconds=perf_counter()-start, pretrain=warming,
                     residues_per_second=throughput, peak_mib=peak)
        info["history"].append(stats)
        print(stats, flush=True)
        if stats["auc"] > best:
            best = stats["auc"]
            info.update(best=stats)
            torch.save(model.state_dict(), run / "tmp.pt")
            (run / "tmp.pt").replace(weights)
            info.update(bytes=weights.stat().st_size, results={}, test_epoch=epoch)
            save_json(status, info)
            # Only validation selects a checkpoint. Publish its test metrics as each split finishes.
            for name, test_rows in tests.items():
                result, scores = evaluate(model, test_rows, batch, stats["threshold"], token_limit)
                np.save(run / f"{name}.npy", scores)
                info["results"][name] = result
                save_json(status, info)
        info.update(progress=epoch/(epochs+pretrain))
        save_json(status, info)
        if epoch - max(pretrain, info["best"]["epoch"]) >= 5:
            break
    if (run / "stop").exists():
        info.update(status="stopped")
        save_json(status, info)
        return
    info.update(status="completed", progress=1)
    save_json(status, info)
    print(info["results"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--seed", type=int, default=618)
    parser.add_argument("--pretrain", type=int, default=0)
    parser.add_argument("--architecture", choices=MODELS, default="tiny")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=args.managed)
    del args.managed
    if (args.run / "status.json").exists() or (args.run / "model.pt").exists():
        parser.error("Run directory already used")
    try:
        fit(**vars(args))
    except Exception as error:
        save_json(args.run / "failure.json", {"status": "failed", "error": str(error)})
        raise
