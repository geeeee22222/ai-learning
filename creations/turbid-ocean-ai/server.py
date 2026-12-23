import base64
import io
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
IMG_H, IMG_W = 384, 512
NUM_CLASSES = 8

CLASS_INFO = [
    {"id": 0, "code": "BW", "ko": "배경 물", "color": [18, 28, 42]},
    {"id": 1, "code": "HD", "ko": "다이버", "color": [56, 189, 248]},
    {"id": 2, "code": "PF", "ko": "수생식물", "color": [52, 211, 153]},
    {"id": 3, "code": "WR", "ko": "난파선", "color": [167, 139, 250]},
    {"id": 4, "code": "RO", "ko": "수중 로봇", "color": [251, 113, 133]},
    {"id": 5, "code": "RI", "ko": "산호초", "color": [244, 114, 182]},
    {"id": 6, "code": "FV", "ko": "물고기", "color": [250, 204, 21]},
    {"id": 7, "code": "SR", "ko": "해저·암석", "color": [148, 163, 184]},
]
PALETTE = np.array([c["color"] for c in CLASS_INFO], dtype=np.uint8)

CONDITIONS = {
    "clear": {"depth_m": 1.0, "c_rgb": [0.0, 0.0, 0.0], "backscatter": [0.0, 0.0, 0.0], "blur": 0.0, "gain": 1.0, "noise": 0.0},
    "algal_green": {"depth_m": 4.5, "c_rgb": [0.42, 0.14, 0.28], "backscatter": [0.16, 0.44, 0.28], "blur": 1.2, "gain": 0.96, "noise": 0.012},
    "red_tide": {"depth_m": 5.5, "c_rgb": [0.22, 0.40, 0.50], "backscatter": [0.44, 0.20, 0.14], "blur": 1.6, "gain": 0.92, "noise": 0.016},
    "muddy_sediment": {"depth_m": 7.0, "c_rgb": [0.34, 0.38, 0.56], "backscatter": [0.46, 0.40, 0.24], "blur": 2.4, "gain": 0.90, "noise": 0.022},
    "deep_dark": {"depth_m": 12.0, "c_rgb": [0.58, 0.24, 0.20], "backscatter": [0.03, 0.10, 0.14], "blur": 1.8, "gain": 0.52, "noise": 0.035},
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def load_seg_model(ckpt_path: Path):
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=True)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


print(f"Loading models onto {DEVICE_NAME}...", flush=True)
BASE_MODEL = load_seg_model(MODELS_DIR / "model_baseline.pt")
ROBUST_MODEL = load_seg_model(MODELS_DIR / "model_turbid_robust.pt")
print("Models ready!", flush=True)


def apply_water_optics_pil(img_pil, cfg):
    if cfg["depth_m"] <= 1.0 and cfg["blur"] == 0.0 and cfg["noise"] == 0.0:
        return img_pil
    out = img_pil.filter(ImageFilter.GaussianBlur(radius=cfg["blur"])) if cfg["blur"] > 0 else img_pil
    arr = np.asarray(out, dtype=np.float32) / 255.0
    h = arr.shape[0]
    y_grad = np.linspace(1.18, 0.85, h, dtype=np.float32)[:, None, None]
    z = cfg["depth_m"] * y_grad
    c = np.array(cfg["c_rgb"], dtype=np.float32)[None, None, :]
    b_col = np.array(cfg["backscatter"], dtype=np.float32)[None, None, :]
    t = np.exp(-c * z * 0.45)
    sim = (arr * t + b_col * (1.0 - t)) * cfg["gain"]
    if cfg["noise"] > 0:
        rng = np.random.default_rng(42)
        sim = sim + rng.normal(0.0, cfg["noise"], size=sim.shape).astype(np.float32)
    return Image.fromarray(np.clip(sim * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def blend_mask(img_pil, cls_mask, alpha=0.52):
    img_np = np.asarray(img_pil, dtype=np.float32)
    col = PALETTE[cls_mask].astype(np.float32)
    fg = (cls_mask != 0)[:, :, None].astype(np.float32)
    blended = img_np * (1.0 - alpha * fg) + col * (alpha * fg)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def pil_to_b64(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def class_ratios(cls_mask):
    total = float(cls_mask.size)
    return {CLASS_INFO[i]["code"]: round(float((cls_mask == i).sum()) / total * 100.0, 1) for i in range(1, NUM_CLASSES)}


@torch.no_grad()
def run_analysis(img_bytes: bytes, condition: str):
    cfg = CONDITIONS.get(condition, CONDITIONS["clear"])
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    deg = apply_water_optics_pil(orig, cfg)

    arr = np.asarray(deg, dtype=np.float32).transpose(2, 0, 1) / 255.0
    inp = torch.from_numpy((arr - MEAN) / STD).unsqueeze(0).to(DEVICE)

    use_amp = DEVICE.type == "cuda"
    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        p_base = BASE_MODEL(inp)["out"].argmax(dim=1)[0].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    ms_base = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        p_rob = ROBUST_MODEL(inp)["out"].argmax(dim=1)[0].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    ms_rob = (time.perf_counter() - t1) * 1000.0

    return {
        "device": DEVICE_NAME,
        "condition": condition,
        "ms_base": round(ms_base, 1),
        "ms_robust": round(ms_rob, 1),
        "base_ratios": class_ratios(p_base),
        "robust_ratios": class_ratios(p_rob),
        "input_b64": pil_to_b64(deg),
        "base_b64": pil_to_b64(blend_mask(deg, p_base)),
        "robust_b64": pil_to_b64(blend_mask(deg, p_rob)),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if path_only == "/api/health":
            return self._send_json(200, {"ok": True, "device": DEVICE_NAME})
        rel = "index.html" if path_only == "/" else path_only.lstrip("/")
        file_path = (BASE_DIR / rel).resolve()
        if not str(file_path).startswith(str(BASE_DIR)) or not file_path.is_file():
            self.send_error(404)
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/api/analyze":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
            b64_img = body["image"].split(",", 1)[-1]
            condition = body.get("condition", "clear")
            res = run_analysis(base64.b64decode(b64_img), condition)
            return self._send_json(200, res)
        except Exception as e:
            return self._send_json(400, {"error": str(e)})


if __name__ == "__main__":
    port = 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Serving at http://127.0.0.1:{port} ({DEVICE_NAME})", flush=True)
    srv.serve_forever()
