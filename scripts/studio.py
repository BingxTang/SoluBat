"""Loopback-only management for local SoluBat runs."""
import argparse
import csv
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import esm_features
import esm_head
from esm_ensemble import pp_features
from native import DEVICE, ROOT, encode
from native_model import MODELS
from solubat_mamba_esm import SoluBatMambaESM

RUNS = ROOT / "runs/native"
HOST = "127.0.0.1"
WSL = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()
DEFAULT_PORT = 8766 if WSL else 8765
lock = threading.Lock()
workers = {}
esm_encoders = {}


def esm_checkpoint(name=esm_features.NAME):
    return os.path.join(torch.hub.get_dir(), "checkpoints", name + ".pt")


def get_esm_encoder(name=esm_features.NAME):
    if name not in esm_encoders:
        # Keep only one ESM backbone in VRAM at a time
        esm_encoders.clear()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        esm_encoders[name] = esm_features.load(name)
    return esm_encoders[name]


def release_esm_encoder():
    if esm_encoders:
        esm_encoders.clear()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory():
    items = []
    for path in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_dir() or path.is_symlink() or not re.fullmatch(r"[A-Za-z0-9_-]+", path.name):
            continue
        status = path / "status.json"
        item = load(status) if status.exists() else {"status": "starting"}
        if (path / "failure.json").exists():
            item.update(load(path / "failure.json"))
        worker = workers.get(path.name)
        if item["status"] in ("training", "starting", "evaluating"):
            if worker is not None and worker.poll() is not None:
                item.update(status="failed", error="训练进程已退出，请查看 train.log")
            elif worker is None:
                item.update(status="interrupted")
        arch = item.get("architecture")
        if arch == "esm150":
            item["available"] = (path / "head.npz").exists() and os.path.exists(esm_checkpoint(esm_features.NAME))
        elif arch in ("solubat_mamba_esm650", "solubat_hybrid"):
            folds_ok = all((path / f"fold{f}.pt").exists() for f in range(item.get("folds", 5)))
            item["available"] = folds_ok
        else:
            item["available"] = (path / "model.pt").exists()
        items.append(dict(item, id=path.name))
    return items


def parse_custom_dataset(text):
    """Validate and normalize user-uploaded CSV/TSV text into (id, sequence, label, split) rows."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Uploaded dataset is empty")
    text = text.lstrip("\ufeff")
    first_line = text.splitlines()[0]
    delimiter = "\t" if ("\t" in first_line and "," not in first_line) else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("Missing header row (expected columns: sequence, label)")
    cols = {c.strip().lower(): c for c in reader.fieldnames if c}
    seq_col = next((cols[k] for k in ("sequence", "seq", "protein", "aa_seq") if k in cols), None)
    lbl_col = next((cols[k] for k in ("label", "solubility", "target", "y", "class") if k in cols), None)
    id_col = next((cols[k] for k in ("id", "name", "protein_id") if k in cols), None)
    split_col = next((cols[k] for k in ("split", "set", "partition") if k in cols), None)
    if not seq_col or not lbl_col:
        raise ValueError("CSV/TSV must include 'sequence' and 'label' (0 or 1) columns")
    rows = []
    seen = set()
    for idx, raw in enumerate(reader, start=1):
        seq = "".join((raw.get(seq_col) or "").split()).upper()
        lbl_str = (raw.get(lbl_col) or "").strip()
        if not seq and not lbl_str:
            continue
        if not re.fullmatch(r"[A-Z]{1,2000}", seq):
            raise ValueError(f"Row {idx}: invalid amino acid sequence (must be 1–2,000 letters A–Z)")
        if lbl_str not in ("0", "1", "0.0", "1.0"):
            raise ValueError(f"Row {idx}: label must be 0 or 1 (got '{lbl_str}')")
        if seq in seen:
            continue
        seen.add(seq)
        sp = (raw.get(split_col) or "").strip().lower() if split_col else ""
        if sp not in ("", "train", "val", "valid", "validation", "test"):
            raise ValueError(f"Row {idx}: split must be train, val, or test (got '{sp}')")
        name = (raw.get(id_col) or f"seq_{idx}").strip() if id_col else f"seq_{idx}"
        rows.append((name, seq, int(float(lbl_str)), sp))
    if len(rows) < 10:
        raise ValueError("Dataset must contain at least 10 unique valid sequences")
    labels = {r[2] for r in rows}
    if len(labels) < 2:
        raise ValueError("Dataset must include both label 0 (insoluble) and label 1 (soluble)")
    return rows


def start(body):
    if any(p.poll() is None for p in workers.values()):
        raise ValueError("已有训练任务在运行")
    release_esm_encoder()
    architecture = body.get("architecture", "solubat_hybrid")
    allowed_archs = set(MODELS) | {"solubat_hybrid"}
    if not isinstance(architecture, str) or architecture not in allowed_archs:
        raise ValueError("未知模型架构")
    params = {"architecture": architecture}
    max_batch = 384 if architecture == "hybrid3070" else 128
    for key, low, high in [("epochs", 1, 100), ("batch", 1, max_batch), ("lr", .00001, .01),
                           ("seed", 0, 2147483647), ("pretrain", 0, 10)]:
        value = body.get(key)
        if type(value) not in (int, float) or not low <= value <= high or (key != "lr" and type(value) != int):
            raise ValueError(f"{key} 参数无效")
        params[key] = value
    custom_rows = None
    dataset_name = None
    if body.get("dataset_csv"):
        custom_rows = parse_custom_dataset(body["dataset_csv"])
        raw_name = str(body.get("dataset_name") or "custom.csv").strip()
        dataset_name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff ]+", "_", raw_name)[:64] or "custom.csv"
        params["pretrain"] = 0
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = RUNS / name
    folder.mkdir()
    worker_script = "scripts/solubat_mamba_esm.py" if architecture == "solubat_hybrid" else "scripts/native.py"
    command = [sys.executable, "-u", str(ROOT / worker_script), str(folder), "--managed"]
    for key, value in params.items():
        command.extend(["--" + key, str(value)])
    if custom_rows is not None:
        csv_path = folder / "custom_dataset.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "sequence", "label", "split"])
            writer.writerows(custom_rows)
        command.extend(["--dataset", str(csv_path), "--dataset-name", dataset_name])
    with (folder / "train.log").open("wb") as log:
        workers[name] = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return {"id": name}


def parse_input(text):
    if not isinstance(text, str) or not text.isascii():
        raise ValueError("请输入英文氨基酸序列")
    records = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            records.append([line[1:81].strip() or str(len(records)+1), ""])
        else:
            if not records:
                records.append(["Sequence 1", ""])
            records[-1][1] += "".join(line.split()).upper()
    if not 1 <= len(records) <= 256:
        raise ValueError("每批支持 1–256 条序列")
    if any(not re.fullmatch("[A-Z]{1,2000}", seq) for _, seq in records):
        raise ValueError("请检查空序列、非法字符或超过 2,000 的长度")
    return records


@torch.inference_mode()
def predict(item, text):
    if item["status"] != "completed":
        raise ValueError("请选择已完成的模型")
    records = parse_input(text)
    threshold = item["best"]["threshold"]
    results = []
    if item.get("architecture") == "esm150":
        encoder = get_esm_encoder(esm_features.NAME)
        feats = esm_features.features(encoder, [seq for _, seq in records])
        with np.load(RUNS / item["id"] / "head.npz") as head:
            scores = esm_head.scores(feats, head).tolist()
        for (name, seq), score in zip(records, scores):
            results.append(dict(name=name, length=len(seq), score=float(score), label=int(score >= threshold)))
        return dict(results=results, threshold=threshold, model=item["id"])
    if item.get("architecture") in ("solubat_mamba_esm650", "solubat_hybrid"):
        enc_name = item.get("encoder", "esm2_t33_650M_UR50D")
        encoder = get_esm_encoder(enc_name)
        seqs = [seq for _, seq in records]
        raw_esm = esm_features.features(encoder, seqs).astype(np.float32)
        d_layer = raw_esm.shape[1] // 3
        d_half = d_layer // 2
        esm_last = raw_esm[:, 2 * d_layer : 2 * d_layer + d_half]
        pp_raw = pp_features(seqs)
        toks = pad_sequence([encode(s) for s in seqs], batch_first=True).to(DEVICE)
        n_folds = item.get("folds", 5)
        avg_scores = np.zeros(len(records), dtype=np.float32)
        for f in range(n_folds):
            ckpt = torch.load(RUNS / item["id"] / f"fold{f}.pt", map_location="cpu", weights_only=False)
            model = SoluBatMambaESM(esm_dim=ckpt["esm_dim"], pp_dim=ckpt["pp_dim"]).to(DEVICE)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            esm_in = torch.as_tensor((esm_last - ckpt["esm_mu"]) / ckpt["esm_sd"], dtype=torch.float32, device=DEVICE)
            pp_in = torch.as_tensor((pp_raw - ckpt["pp_mu"]) / ckpt["pp_sd"], dtype=torch.float32, device=DEVICE)
            avg_scores += model(toks, esm_in, pp_in).sigmoid().cpu().numpy() / n_folds
        for (name, seq), score in zip(records, avg_scores.tolist()):
            results.append(dict(name=name, length=len(seq), score=float(score), label=int(score >= threshold)))
        return dict(results=results, threshold=threshold, model=item["id"])
    model = MODELS[item.get("architecture", "tiny")]()
    model.load_state_dict(torch.load(RUNS / item["id"] / "model.pt", map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()
    for i in range(0, len(records), 8):
        group = records[i:i+8]
        x = pad_sequence([encode(s) for _, s in group], batch_first=True)
        scores = model(x.to(DEVICE)).sigmoid().tolist()
        for (name, seq), score in zip(group, scores):
            results.append(dict(name=name, length=len(seq), score=score, label=int(score >= threshold)))
    return dict(results=results, threshold=threshold, model=item["id"])


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if self.path != "/api/runs" or code != 200:
            super().log_request(code, size)

    def send_content(self, value, code=200, mime="application/json"):
        blob = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def allowed(self):
        return (self.headers.get("Host") == f"{HOST}:{PORT}" and
                self.headers.get("Origin", URL) == URL)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        pages = {"/": "studio.html"}
        if self.path in pages:
            return self.send_content((ROOT / pages[self.path]).read_bytes(), mime="text/html")
        if self.path == "/api/runs":
            with lock:
                return self.send_content(dict(runs=inventory(), shutdown=True, device=torch.cuda.get_device_name() if DEVICE=="cuda" else "CPU"))
        self.send_error(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            max_size = 20_000_000 if self.path == "/api/train" else 1_000_000 if self.path == "/api/predict" else 180_000
            if not 0 < size <= max_size:
                raise ValueError("请求长度无效")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("无效请求")
            with lock:
                if self.path == "/api/shutdown":
                    if any(worker.poll() is None for worker in workers.values()):
                        raise ValueError("请先结束训练")
                    self.send_content({"ok": True})
                    self.server.shutdown()
                    return
                elif self.path == "/api/train":
                    result = start(body)
                else:
                    item = next((r for r in inventory() if r["id"] == body.get("id")), None)
                    if not item:
                        raise ValueError("找不到任务")
                    if self.path == "/api/stop" and item["status"] in ("starting", "training"):
                        (RUNS / item["id"] / "stop").touch()
                        result = {"ok": True}
                    elif self.path == "/api/predict":
                        result = predict(item, body.get("text"))
                    else:
                        raise ValueError("任务状态已改变")
            self.send_content(result)
        except (OSError, ValueError, RuntimeError) as error:
            self.send_content({"error": str(error)}, 400)


def open_console(url):
    if WSL and shutil.which("explorer.exe"):
        subprocess.Popen(["explorer.exe", url])
    elif sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        print("No desktop detected. Open the URL above in your browser.", flush=True)
    else:
        webbrowser.open(url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=False,
                        help="Open the console in a browser")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Local port (default {DEFAULT_PORT})")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    PORT = args.port
    URL = f"http://{HOST}:{PORT}"
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        if not args.open:
            raise
        with urlopen(URL + "/api/runs", timeout=4) as response:
            if "runs" not in json.load(response):
                raise
        print(URL, flush=True)
        open_console(URL)
        sys.exit(0)
    print(URL, flush=True)
    with server:
        if args.open:
            threading.Thread(target=open_console, args=(URL,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
