"""
TI IWR6843ISK Real-Time 4D Radar UART TLV Parser + GhostNet-4D-Pro Live Inference
- Supports TI mmWave SDK Out-of-Box Demo UART TLV stream (no DCA1000EVM required).
- Parses Magic Word (02 01 04 03 06 05 08 07), TLV Type 1 (x, y, z, v) & TLV Type 7 (SNR, Noise).
- Runs real-time GhostNet-4D-Pro GPU inference to separate real workers/vehicles from metallic multipath ghosts.
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
N_PTS = 128
N_FEATS = 8


class EdgeConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=12):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch * 2, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x, xyz):
        B, C, N = x.shape
        dist = torch.cdist(xyz, xyz)
        _, idx = dist.topk(self.k, dim=-1, largest=False)
        idx_exp = idx.unsqueeze(1).expand(B, C, N, self.k)
        x_exp = x.unsqueeze(3).expand(B, C, N, N)
        nbrs = torch.gather(x_exp, 2, idx_exp)
        x_i = x.unsqueeze(3).expand(-1, -1, -1, self.k)
        edge = torch.cat([x_i, nbrs - x_i], dim=1)
        return self.mlp(edge).max(dim=-1)[0]


class GhostNet4DPro(nn.Module):
    def __init__(self, in_feats=8, dim=192):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_feats, 64, 1, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.ec1 = EdgeConvBlock(64, 128, k=10)
        self.ec2 = EdgeConvBlock(128, dim, k=16)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=6, dim_feedforward=dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.head = nn.Sequential(nn.Linear(dim * 2, 160), nn.GELU(), nn.Dropout(0.1), nn.Linear(160, 2))

    def forward(self, pts, mask):
        xyz = pts[:, :, :3]
        x = self.stem(pts.transpose(1, 2))
        x = self.ec1(x, xyz)
        x_local = self.ec2(x, xyz).transpose(1, 2)
        x_global = self.transformer(x_local, src_key_padding_mask=(mask < 0.5))
        return self.head(torch.cat([x_local, x_global], dim=-1))


def parse_tlv_frame(packet: bytes):
    """Parse one complete TI mmWave SDK OOB Demo UART TLV packet into (N, 5) [x, y, z, v, snr_db]."""
    if len(packet) < 40 or not packet.startswith(MAGIC_WORD):
        return None
    version, total_len, platform, frame_num, time_cpu, num_obj, num_tlvs, sub_frame = struct.unpack("<8I", packet[8:40])
    if len(packet) < total_len or num_obj == 0:
        return {"frame_num": frame_num, "points": np.zeros((0, 5), dtype=np.float32)}

    offset = 40
    xyzv = None
    snr = None
    for _ in range(num_tlvs):
        if offset + 8 > len(packet):
            break
        tlv_type, tlv_len = struct.unpack("<2I", packet[offset:offset + 8])
        offset += 8
        payload = packet[offset:offset + tlv_len]
        offset += tlv_len
        if tlv_type == 1 and len(payload) >= num_obj * 16:
            xyzv = np.frombuffer(payload[:num_obj * 16], dtype="<f4").reshape(num_obj, 4)
        elif tlv_type == 7 and len(payload) >= num_obj * 4:
            side = np.frombuffer(payload[:num_obj * 4], dtype="<i2").reshape(num_obj, 2)
            snr = side[:, 0].astype(np.float32) * 0.1  # TI SDK reports SNR in 0.1 dB units

    if xyzv is None:
        return {"frame_num": frame_num, "points": np.zeros((0, 5), dtype=np.float32)}
    if snr is None:
        snr = np.full((len(xyzv),), 15.0, dtype=np.float32)
    pts5 = np.hstack([xyzv, snr[:, None]]).astype(np.float32)
    return {"frame_num": frame_num, "points": pts5}


class LiveGhostDetector:
    def __init__(self, ckpt_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.mean = ckpt["mean"].astype(np.float32)
        self.std = ckpt["std"].astype(np.float32)
        self.model = GhostNet4DPro(in_feats=N_FEATS, dim=192).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, pts5: np.ndarray):
        """pts5: (M, 5) [x, y, z, v, snr_db] -> returns binary labels (M,) 1=Real, 0=Ghost/Clutter & latency_ms."""
        m = len(pts5)
        if m == 0:
            return np.zeros(0, dtype=np.int64), 0.0
        px, py, pz, vr, snr = pts5[:, 0], pts5[:, 1], pts5[:, 2], pts5[:, 3], pts5[:, 4]
        r = np.sqrt(px**2 + py**2 + (pz - 1.45)**2)
        az = np.arctan2(px, np.maximum(py, 0.5))
        el = np.arcsin(np.clip((pz - 1.45) / np.maximum(r, 0.5), -0.99, 0.99))
        feat8 = np.stack([px, py, pz, vr, snr, r, az, el], axis=1).astype(np.float32)

        buf = np.zeros((N_PTS, N_FEATS), dtype=np.float32)
        mask = np.zeros((N_PTS,), dtype=np.float32)
        use_n = min(m, N_PTS)
        buf[:use_n] = (feat8[:use_n] - self.mean) / self.std
        mask[:use_n] = 1.0

        t0 = time.perf_counter()
        bx = torch.from_numpy(buf).unsqueeze(0).to(self.device)
        bm = torch.from_numpy(mask).unsqueeze(0).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            preds = self.model(bx, bm).argmax(dim=-1)[0, :use_n].cpu().numpy()
        if use_amp:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        out = np.zeros(m, dtype=np.int64)
        out[:use_n] = preds
        return out, ms


def run_live(cli_port: str, data_port: str, cfg_path: str, ckpt_path: Path, out_jsonl: str):
    import serial  # pip install pyserial

    detector = LiveGhostDetector(ckpt_path)
    cli = serial.Serial(cli_port, 115200, timeout=0.5)
    data = serial.Serial(data_port, 921600, timeout=0.05)

    if cfg_path:
        for line in Path(cfg_path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            cli.write((line + "\n").encode("ascii"))
            time.sleep(0.03)
        print(f"Sent config {cfg_path} to {cli_port}", flush=True)

    buf = bytearray()
    log_f = open(out_jsonl, "a", encoding="utf-8") if out_jsonl else None
    print(f"Listening on {data_port} with GhostNet-4D-Pro ({detector.device})...", flush=True)
    try:
        while True:
            chunk = data.read(4096)
            if chunk:
                buf.extend(chunk)
            idx = buf.find(MAGIC_WORD)
            if idx < 0:
                if len(buf) > 65536:
                    buf.clear()
                continue
            if idx > 0:
                del buf[:idx]
            if len(buf) < 40:
                continue
            total_len = struct.unpack("<I", buf[12:16])[0]
            if len(buf) < total_len:
                continue
            pkt = bytes(buf[:total_len])
            del buf[:total_len]
            parsed = parse_tlv_frame(pkt)
            if not parsed:
                continue
            pts5 = parsed["points"]
            preds, ms = detector.predict(pts5)
            n_real = int((preds == 1).sum())
            n_ghost = int((preds == 0).sum())
            print(f"Frame #{parsed['frame_num']:05d} | total={len(pts5):3d} | real={n_real:3d} | suppressed_ghost/clutter={n_ghost:3d} | {ms:.2f} ms", flush=True)
            if log_f:
                log_f.write(json.dumps({
                    "ts": time.time(),
                    "frame": parsed["frame_num"],
                    "points": np.round(pts5, 3).tolist(),
                    "pred_real": preds.tolist(),
                }) + "\n")
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        cli.write(b"sensorStop\n")
        cli.close()
        data.close()
        if log_f:
            log_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="COM3")
    ap.add_argument("--data", default="COM4")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--ckpt", default="models/ghostnet4d_pro.pt")
    ap.add_argument("--log", default="iwr6843_capture.jsonl")
    args = ap.parse_args()
    run_live(args.cli, args.data, args.cfg, Path(args.ckpt), args.log)


if __name__ == "__main__":
    main()
