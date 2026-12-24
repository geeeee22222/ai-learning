"""
TI IWR6843ISK 60GHz FMCW Radar Live Runner & WebSocket Bridge
- Reads standard OOB Demo UART TLV Type-1 (3D x, y, z, Doppler) & Type-7 (SNR)
- No DCA1000EVM required (USB UART only)
- Runs trained BoatSafetyNet4D on 20-frame sliding window
- Streams real-time state & 4D point cloud over WebSocket (ws://127.0.0.1:8788)
  directly to the 3D Coastal Fishing Boat Control Web App (index.html)
"""

import argparse
import asyncio
import json
import struct
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
SEQ_LEN = 20
N_PTS = 48
N_FEATS = 6
CLASS_NAMES = ["정상 작업", "정적 휴식", "갑판 낙상·실신", "해상 추락"]


class BoatSafetyNet4D(nn.Module):
    def __init__(self, in_feats=6, dim=128, n_classes=4):
        super().__init__()
        self.pt_mlp = nn.Sequential(
            nn.Linear(in_feats, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim, n_classes),
        )

    def forward(self, x):
        B, T, N, F = x.shape
        h = self.pt_mlp(x.reshape(B * T, N, F))
        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)
        f = self.frame_proj(torch.cat([h_max, h_mean], dim=-1)).reshape(B, T, -1)
        f = self.temporal(f + self.pos_emb)
        out = torch.cat([f[:, -1], f.mean(dim=1)], dim=-1)
        return self.head(out)


def parse_tlv_frame(buf: bytes):
    """Parse one TI OOB Demo UART frame -> (N, 6) array [x, y, z, doppler, snr, range]."""
    idx = buf.find(MAGIC_WORD)
    if idx < 0 or len(buf) - idx < 40:
        return None, buf
    header = buf[idx : idx + 40]
    total_len = struct.unpack("<I", header[12:16])[0]
    if len(buf) - idx < total_len:
        return None, buf[idx:]
    packet = buf[idx : idx + total_len]
    rem = buf[idx + total_len :]
    num_tlvs = struct.unpack("<I", header[32:36])[0]

    offset = 40
    xyzv = None
    snrs = None
    for _ in range(num_tlvs):
        if offset + 8 > len(packet):
            break
        t_type, t_len = struct.unpack("<II", packet[offset : offset + 8])
        offset += 8
        payload = packet[offset : offset + t_len]
        offset += t_len
        if t_type == 1:  # Detected Points: float32 x, y, z, v
            cnt = t_len // 16
            if cnt > 0:
                xyzv = np.frombuffer(payload[: cnt * 16], dtype=np.float32).reshape(cnt, 4)
        elif t_type == 7:  # Side Info: int16 snr, noise
            cnt = t_len // 4
            if cnt > 0:
                side = np.frombuffer(payload[: cnt * 4], dtype=np.int16).reshape(cnt, 2)
                snrs = side[:, 0].astype(np.float32) * 0.1

    if xyzv is None or len(xyzv) == 0:
        return np.zeros((N_PTS, N_FEATS), dtype=np.float32), rem

    n = min(len(xyzv), N_PTS)
    out = np.zeros((N_PTS, N_FEATS), dtype=np.float32)
    out[:n, :4] = xyzv[:n]
    out[:n, 4] = snrs[:n] if (snrs is not None and len(snrs) >= n) else 15.0
    out[:n, 5] = np.sqrt(out[:n, 0] ** 2 + out[:n, 1] ** 2 + out[:n, 2] ** 2)
    return out, rem


async def run_bridge(args):
    import serial
    import websockets

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    model = BoatSafetyNet4D().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = ckpt["mean"][0]
    std = ckpt["std"][0]

    ser = serial.Serial(args.data_port, baudrate=921600, timeout=0.05)
    clients = set()
    ring = deque(maxlen=SEQ_LEN)

    async def ws_handler(ws):
        clients.add(ws)
        try:
            await ws.wait_closed()
        finally:
            clients.discard(ws)

    async with websockets.serve(ws_handler, "127.0.0.1", args.ws_port):
        print(f"[LIVE] IWR6843ISK ({args.data_port}) -> ws://127.0.0.1:{args.ws_port} | device={device}")
        buf = b""
        while True:
            chunk = ser.read(4096)
            if chunk:
                buf += chunk
                pts, buf = parse_tlv_frame(buf)
                if pts is not None:
                    ring.append(pts)
                    if len(ring) == SEQ_LEN:
                        seq = np.stack(list(ring), axis=0)
                        xn = (seq - mean) / std
                        with torch.no_grad():
                            logits = model(torch.from_numpy(xn).unsqueeze(0).to(device))
                            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
                        pred = int(probs.argmax())
                        em_prob = float(probs[2] + probs[3])
                        nz = pts[pts[:, 5] > 0.05]
                        msg = json.dumps({
                            "t": round(time.time(), 2),
                            "pred_model": pred,
                            "state_name": CLASS_NAMES[pred],
                            "em_prob": round(em_prob, 3),
                            "pts": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2),
                                     round(float(p[3]), 2), 1] for p in nz],
                        }, ensure_ascii=False)
                        if clients:
                            await asyncio.gather(*(c.send(msg) for c in list(clients)), return_exceptions=True)
            await asyncio.sleep(0.01)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IWR6843ISK Live Fishing Boat Safety Server")
    parser.add_argument("--data-port", default="COM4", help="TI IWR6843ISK Data UART COM port")
    parser.add_argument("--model", default="models/boat_safety_4d.pt", help="Trained checkpoint path")
    parser.add_argument("--ws-port", type=int, default=8788, help="WebSocket port for web UI")
    asyncio.run(run_bridge(parser.parse_args()))
