"""Frozen ESM-2 features. Training uses only NetSolP folds 0 through 4."""
from pathlib import Path
import numpy as np
import torch
import native as n

NAME = "esm2_t30_150M_UR50D"
CACHE = n.ROOT / "runs" / NAME
MAX_LEN = 1022
LAYERS = {
    "esm2_t30_150M_UR50D": [15, 25, 30],
    "esm2_t33_650M_UR50D": [17, 27, 33],
}


def load(name=NAME):
    import esm
    path = Path(torch.hub.get_dir()) / "checkpoints" / (name + ".pt")
    if path.exists():
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(path)
    else:
        model, alphabet = esm.pretrained.load_model_and_alphabet(name)
    model.eval().to(n.DEVICE)
    if n.DEVICE == "cuda":
        model.half()
    return model, alphabet.get_batch_converter(), LAYERS[name]


@torch.inference_mode()
def _encode_short(encoder, seqs):
    from time import perf_counter, sleep
    model, convert, layers = encoder
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    chunks = []
    token_budget = 2048 if layers[-1] >= 33 else 6000
    next_check = perf_counter() + 4.0
    while order:
        length = len(seqs[order[0]])
        batch = order[:max(1, token_budget // length)]
        del order[:len(batch)]
        tokens = convert([("", seqs[i]) for i in batch])[2].to(n.DEVICE)
        reps = model(tokens, repr_layers=layers)["representations"]
        mask = torch.arange(length, device=n.DEVICE)[None, :] < torch.tensor(
            [len(seqs[i]) for i in batch], device=n.DEVICE)[:, None]
        cols = []
        for layer in layers:
            x = reps[layer][:, 1:-1].float()
            mean = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            cols.extend([mean, (((x-mean[:, None])**2 * mask[..., None]).sum(1)
                               / mask.sum(1, keepdim=True)).sqrt()])
        chunks.extend(zip(batch, torch.cat(cols, 1).cpu().numpy()))
        if len(chunks) // 1000 != (len(chunks)-len(batch)) // 1000:
            print(len(chunks), "encoded", flush=True)
        if n.DEVICE == "cuda" and perf_counter() >= next_check:
            sample = n.gpu_sample()
            if sample and (sample["throttle"] or sample["temp"] >= 86):
                torch.cuda.synchronize()
                sleep(3.0 if sample["mhz"] < 600 else 1.0)
            next_check = perf_counter() + 3.0
    return [x for _, x in sorted(chunks)]


@torch.inference_mode()
def _encode_long(encoder, seq):
    model, convert, layers = encoder
    pieces = [seq[i:i+MAX_LEN] for i in range(0, len(seq), MAX_LEN)]
    layer_reps = {layer: [] for layer in layers}
    for piece in pieces:
        tokens = convert([("", piece)])[2].to(n.DEVICE)
        reps = model(tokens, repr_layers=layers)["representations"]
        for layer in layers:
            layer_reps[layer].append(reps[layer][0, 1:len(piece)+1].float())
    cols = []
    for layer in layers:
        x = torch.cat(layer_reps[layer], dim=0)
        mean = x.mean(0)
        std = ((x - mean) ** 2).mean(0).sqrt()
        cols.extend([mean, std])
    return torch.cat(cols, 0).cpu().numpy()


@torch.inference_mode()
def features(encoder, seqs):
    if not seqs:
        dim = encoder[0].embed_dim * len(encoder[2]) * 2
        return np.empty((0, dim), dtype=np.float32)
    short_idx = [i for i, s in enumerate(seqs) if 1 <= len(s) <= MAX_LEN]
    long_idx = [i for i, s in enumerate(seqs) if len(s) > MAX_LEN]
    if any(len(s) < 1 for s in seqs):
        raise ValueError("Empty sequence")
    out = [None] * len(seqs)
    if short_idx:
        short_vecs = _encode_short(encoder, [seqs[i] for i in short_idx])
        for i, vec in zip(short_idx, short_vecs):
            out[i] = vec
    for i in long_idx:
        out[i] = _encode_long(encoder, seqs[i])
    return np.stack(out)


def external_dedup():
    seen = set().union(*(n.sequences(n.NET / f"train_fold{i}") for i in range(7)))
    seqs = n.sequences(n.DATA / "test")
    labels = np.load(n.DATA / "test" / "data_labels.npy").reshape(-1)
    keep = [(s, y) for s, y in zip(seqs, labels) if s not in seen]
    return [s for s, _ in keep], np.asarray([y for _, y in keep])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=NAME, choices=sorted(LAYERS))
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    cache = n.ROOT / "runs" / args.model
    cache.mkdir(exist_ok=True, parents=True)
    encoder = load(args.model)
    targets = args.targets or [f"train_fold{i}" for i in range(5)] + ["test", "external"]
    for key in targets:
        out_path = cache / f"{key}.npy"
        if out_path.exists():
            print(key, "cached, skipping", flush=True)
            continue
        if key == "external":
            seqs, _ = external_dedup()
        else:
            seqs = n.sequences(n.NET / key)
        print(key, len(seqs), max(map(len, seqs)), flush=True)
        np.save(out_path, features(encoder, seqs))
