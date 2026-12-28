"""Select a regularized classifier on fold 4 and evaluate NESG once."""
import numpy as np
import native as n
from esm_features import CACHE, NAME

RUN = n.ROOT / "runs/native/esm150"


def read(key):
    data = np.load(CACHE / (key + ".npy"))
    labels = np.load(n.NET / key / "data_labels.npy").reshape(-1)
    if len(data) != len(labels) or not np.isfinite(data).all():
        raise ValueError(key)
    return data, labels


def scores(features, head):
    x = (features - head["mean"]) / head["scale"]
    z = x @ head["weight"] + head["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit_logreg_torch(z, y, c):
    import torch
    x = torch.as_tensor(z, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.float64)
    n_pos = t.sum().clamp(min=1.0)
    n_neg = (len(t) - n_pos).clamp(min=1.0)
    sample_w = torch.where(t > 0.5, len(t) / (2.0 * n_pos), len(t) / (2.0 * n_neg))
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    reg = 0.5 / c

    def closure():
        opt.zero_grad()
        logits = x @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, t, weight=sample_w, reduction="sum")
        loss = bce + reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().astype(np.float32), float(b.detach().item())


def fit():
    keys = [f"train_fold{i}" for i in range(5)]
    seen = set()
    for key in keys + ["test"]:
        s = n.sequences(n.NET / key)
        if seen.intersection(s):
            raise ValueError("Overlap: " + key)
        seen.update(s)
    x, y = [np.concatenate(a) for a in zip(*(read(k) for k in keys[:4]))]
    v, vy = read(keys[4])
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    z = (x - mean) / scale
    candidates = []
    for start, end in [(2560, 3200), (0, 3840), (1280, 2560)]:
        for c in [.0001, .001, .01]:
            coef, bias = fit_logreg_torch(z[:, start:end], y, c)
            w = np.zeros(len(mean), dtype=np.float32)
            w[start:end] = coef
            head = dict(mean=mean, scale=scale, weight=w, bias=bias)
            pred = scores(v, head)
            auc = n.metrics(vy, pred, .5)["auc"]
            print(start, end, c, f"{auc:.5f}", flush=True)
            candidates.append((auc, head, [start, end, c]))
    _, head, config = max(candidates, key=lambda a: a[0])
    pred = scores(v, head)
    best = max([n.metrics(vy, pred, t) for t in np.arange(.2,.81,.01)], key=lambda a:a["mcc"])
    RUN.mkdir(exist_ok=True, parents=True)
    np.savez(RUN / "head.npz", **head)
    n.save_json(RUN / "validation.json", dict(best=best, config=config, encoder=NAME,
                training_count=len(y), validation_count=len(vy)))


def evaluate():
    import json
    from esm_features import external_dedup
    info = json.loads((RUN/"validation.json").read_text())
    x, y = read("test")
    with np.load(RUN / "head.npz") as head:
        pred = scores(x, head)
        result = n.metrics(y, pred, info["best"]["threshold"])
        print("netsolp:", result)
        np.save(RUN / "netsolp.npy", pred)
        results = {"netsolp": result}
        ext_path = CACHE / "external.npy"
        if ext_path.exists():
            ex = np.load(ext_path)
            _, ey = external_dedup()
            epred = scores(ex, head)
            eresult = n.metrics(ey, epred, info["best"]["threshold"])
            print("external:", eresult)
            np.save(RUN / "external.npy", epred)
            results["external"] = eresult
    info.update(status="completed", architecture="esm150", history=[], results=results,
                bytes=(RUN / "head.npz").stat().st_size)
    n.save_json(RUN / "status.json", info)


if __name__ == "__main__":
    import sys
    {"fit":fit, "evaluate":evaluate}[sys.argv[1]]()
