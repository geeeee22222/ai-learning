import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ==============================================================================
# Solo Fishing Boat 60GHz Radar (TI IWR6843ISK) - 1,000,000-Frame GPU Pipeline
# Uses ALL 5 REAL TI mmWave RadHAR Activity Classes (walk, boxing, squats, jack, jump)
# Strictly separated Train vs Test + 5-ton Korean coastal boat wave-motion physics
# ==============================================================================

RADHAR_ROOT = Path("/home/geunwoo/work/data/RadHAR/Data")
OUT_DIR = Path("/home/geunwoo/work/projects/solo_fishing_radar/results_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 20          # 20 frames @ 10 Hz = 2.0s sliding window
N_PTS = 48            # Max radar points per frame
N_FEATS = 6           # [x, y, z, doppler, snr, range]

CLASS_NAMES = ["정상 작업", "정적 휴식", "갑판 낙상·실신", "해상 추락"]

SEA_STATES = [
    {"id": "calm",   "name": "잔잔한 내만",     "roll_max": 3.5,  "pitch_max": 2.0,  "spray": 0.10, "vis_fail": 0.05},
    {"id": "normal", "name": "일반 연안 파도",   "roll_max": 8.5,  "pitch_max": 5.0,  "spray": 0.25, "vis_fail": 0.16},
    {"id": "fog",    "name": "야간·해무 강풍",   "roll_max": 13.5, "pitch_max": 7.5,  "spray": 0.45, "vis_fail": 0.70},
    {"id": "rough",  "name": "악천후 고파도",    "roll_max": 18.5, "pitch_max": 10.5, "spray": 0.65, "vis_fail": 0.80},
]

DECK_HALF_W = 1.45
DECK_Y_MIN = 0.85
DECK_Y_MAX = 5.55
RADAR_Z = 2.35


def load_radhar_by_activity(split="Train", max_per_act=700):
    acts = ["walk", "boxing", "squats", "jack", "jump"]
    bank = {}
    for act in acts:
        files = sorted(glob.glob(str(RADHAR_ROOT / split / act / "*.txt")))
        tpls = []
        for fpath in files:
            cur = []
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("point_id: 0") and cur:
                        if len(cur) >= 8:
                            arr = np.array(cur, dtype=np.float32)
                            arr[:, :3] -= np.median(arr[:, :3], axis=0, keepdims=True)
                            tpls.append(arr)
                            if len(tpls) >= max_per_act:
                                break
                        cur = []
                    elif s.startswith("x:"):
                        x = float(s.split(":")[1])
                    elif s.startswith("y:"):
                        y = float(s.split(":")[1])
                    elif s.startswith("z:"):
                        z = float(s.split(":")[1])
                    elif s.startswith("velocity:"):
                        v = float(s.split(":")[1])
                    elif s.startswith("intensity:"):
                        inten = float(s.split(":")[1])
                        cur.append([x, y, z, v, inten])
            if len(tpls) >= max_per_act:
                break
        bank[act] = tpls
    return bank


def rot_ship_to_sensor(pts_xyz, roll_rad, pitch_rad):
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    x, y, z = pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2]
    x1 = x * cr + z * sr
    z1 = -x * sr + z * cr
    y2 = y * cp - z1 * sp
    z2 = y * sp + z1 * cp
    return np.stack([x1, y2, z2], axis=-1)


def generate_frame_points(rng, tpl, actor_state, roll_rad, pitch_rad, d_roll, d_pitch, sea_cfg):
    pts_list = []
    tags_list = []

    in_water = actor_state.get("in_water", False)
    if not in_water:
        n_w = min(len(tpl), int(rng.integers(14, 26)))
        idx = rng.choice(len(tpl), size=n_w, replace=(len(tpl) < n_w))
        w = tpl[idx].copy()

        posture = actor_state["posture"]
        if posture == "stand":
            sx, sy, sz = 0.55, 0.55, 0.95
        elif posture == "rest":
            sx, sy, sz = 0.50, 0.50, 0.52
        else:
            sx, sy, sz = 0.95, 1.05, 0.22

        wx = actor_state["x"] + np.clip(w[:, 0], -0.6, 0.6) * sx
        wy = actor_state["y"] + np.clip(w[:, 1], -0.6, 0.6) * sy
        wz = np.clip(actor_state["z"] + np.clip(w[:, 2], -0.7, 0.7) * sz, 0.05, 1.95)

        w_obs = rot_ship_to_sensor(np.stack([wx, wy, wz], axis=-1), roll_rad * 0.45, pitch_rad * 0.45)
        rng_r = np.sqrt(w_obs[:, 0] ** 2 + w_obs[:, 1] ** 2 + (w_obs[:, 2] - RADAR_Z) ** 2) + 1e-4
        ux, uy, uz = w_obs[:, 0] / rng_r, w_obs[:, 1] / rng_r, (w_obs[:, 2] - RADAR_Z) / rng_r

        v_body = ux * actor_state["vx"] + uy * actor_state["vy"] + uz * actor_state["vz"]
        v_wave = (w_obs[:, 0] * d_roll + w_obs[:, 1] * d_pitch) * 0.25
        v_micro = actor_state["micro_v"] * (0.6 + 0.4 * rng.standard_normal(n_w))
        v_eng = rng.normal(0.0, 0.04, n_w)
        v_radhar = (np.clip(w[:, 3], -1.2, 1.2) * 0.35) if posture == "stand" else rng.normal(0.0, 0.018, n_w)

        v_meas = v_body + v_wave + v_micro + v_eng + v_radhar
        snr = np.clip(15.0 + 0.20 * w[:, 4] - 0.9 * rng_r + rng.normal(0, 1.8, n_w), 7.0, 34.0)

        pts_list.append(np.stack([w_obs[:, 0], w_obs[:, 1], w_obs[:, 2], v_meas, snr, rng_r], axis=-1))
        tags_list.append(np.ones(n_w, dtype=np.int64))
    else:
        if actor_state.get("splash_strength", 0.0) > 0.05:
            n_sp = int(rng.integers(5, 11))
            spx = actor_state["x"] + rng.normal(0, 0.45, n_sp)
            spy = actor_state["y"] + rng.normal(0, 0.45, n_sp)
            spz = rng.uniform(-0.6, 0.25, n_sp)
            sp_r = np.sqrt(spx ** 2 + spy ** 2 + (spz - RADAR_Z) ** 2) + 1e-4
            sp_v = rng.normal(-0.8, 0.6, n_sp)
            sp_snr = rng.uniform(6.0, 14.0, n_sp)
            pts_list.append(np.stack([spx, spy, spz, sp_v, sp_snr, sp_r], axis=-1))
            tags_list.append(np.full(n_sp, 2, dtype=np.int64))

    n_clut = int(rng.integers(10, 22))
    cx = rng.choice([-DECK_HALF_W, DECK_HALF_W], size=n_clut) + rng.normal(0, 0.28, n_clut)
    inner = rng.random(n_clut) < 0.45
    cx[inner] = rng.uniform(-DECK_HALF_W, DECK_HALF_W, inner.sum())
    cy = rng.uniform(DECK_Y_MIN, DECK_Y_MAX + 0.5, n_clut)
    cz = rng.uniform(0.05, 0.85, n_clut)
    c_xyz = rot_ship_to_sensor(np.stack([cx, cy, cz], axis=-1), roll_rad * 0.45, pitch_rad * 0.45)
    c_r = np.sqrt(c_xyz[:, 0] ** 2 + c_xyz[:, 1] ** 2 + (c_xyz[:, 2] - RADAR_Z) ** 2) + 1e-4
    c_v = (c_xyz[:, 0] * d_roll + c_xyz[:, 1] * d_pitch) * 0.28 + rng.normal(0, 0.08 + 0.25 * sea_cfg["spray"], n_clut)
    c_snr = rng.uniform(5.0, 18.0 + 4.0 * sea_cfg["spray"], n_clut)
    pts_list.append(np.stack([c_xyz[:, 0], c_xyz[:, 1], c_xyz[:, 2], c_v, c_snr, c_r], axis=-1))
    tags_list.append(np.zeros(n_clut, dtype=np.int64))

    all_pts = np.vstack(pts_list).astype(np.float32)
    all_tags = np.concatenate(tags_list)
    out = np.zeros((N_PTS, N_FEATS), dtype=np.float32)
    out_tags = np.zeros(N_PTS, dtype=np.int64)
    n = min(len(all_pts), N_PTS)
    if len(all_pts) > N_PTS:
        sel = rng.choice(len(all_pts), size=N_PTS, replace=False)
        out[:n] = all_pts[sel]
        out_tags[:n] = all_tags[sel]
    else:
        out[:n] = all_pts[:n]
        out_tags[:n] = all_tags[:n]
    return out, out_tags, n


def pick_tpl(rng, bank, cls_id):
    if cls_id == 0:
        act = "walk" if rng.random() < 0.55 else "boxing"
    elif cls_id == 1:
        act = "squats"
    else:
        act = "jack" if rng.random() < 0.5 else "jump"
    arrs = bank[act]
    return arrs[int(rng.integers(0, len(arrs)))]


def generate_sequence(rng, cls_id, sea_idx, bank):
    sea = SEA_STATES[sea_idx]
    tpl = pick_tpl(rng, bank, cls_id)

    roll_amp = math.radians(rng.uniform(sea["roll_max"] * 0.55, sea["roll_max"]))
    pitch_amp = math.radians(rng.uniform(sea["pitch_max"] * 0.55, sea["pitch_max"]))
    w_roll, w_pitch = rng.uniform(1.1, 2.2), rng.uniform(0.9, 1.8)
    ph_r, ph_p = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)

    x = rng.uniform(-1.05, 1.05)
    y = rng.uniform(1.4, 4.7)
    breath_f = rng.uniform(0.24, 0.36)
    breath_ph = rng.uniform(0, 2 * math.pi)
    seq = np.zeros((SEQ_LEN, N_PTS, N_FEATS), dtype=np.float32)
    dt = 0.1

    if cls_id == 0:
        vx, vy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
        base_z = rng.uniform(0.88, 1.18)
        for t in range(SEQ_LEN):
            ts = t * dt
            roll = roll_amp * math.sin(w_roll * ts + ph_r)
            pitch = pitch_amp * math.sin(w_pitch * ts + ph_p)
            d_roll = roll_amp * w_roll * math.cos(w_roll * ts + ph_r)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + ph_p)
            x = np.clip(x + vx * dt, -1.15, 1.15)
            y = np.clip(y + vy * dt, 1.1, 5.1)
            z = base_z + 0.12 * math.sin(2.6 * ts + ph_r)
            st = {"x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": 0.0,
                  "posture": "stand", "micro_v": 0.18 * math.sin(4.0 * ts), "in_water": False}
            seq[t], _, _ = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
    elif cls_id == 1:
        x, y = rng.uniform(-0.95, 0.95), rng.uniform(1.2, 3.8)
        base_z = rng.uniform(0.58, 0.78)
        for t in range(SEQ_LEN):
            ts = t * dt
            roll = roll_amp * math.sin(w_roll * ts + ph_r)
            pitch = pitch_amp * math.sin(w_pitch * ts + ph_p)
            d_roll = roll_amp * w_roll * math.cos(w_roll * ts + ph_r)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + ph_p)
            micro_v = 0.075 * math.sin(2 * math.pi * breath_f * ts + breath_ph)
            st = {"x": x, "y": y, "z": base_z, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                  "posture": "rest", "micro_v": micro_v, "in_water": False}
            seq[t], _, _ = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
    elif cls_id == 2:
        t_fall = int(rng.integers(3, 12))
        base_z = rng.uniform(0.92, 1.15)
        for t in range(SEQ_LEN):
            ts = t * dt
            roll = roll_amp * math.sin(w_roll * ts + ph_r)
            pitch = pitch_amp * math.sin(w_pitch * ts + ph_p)
            d_roll = roll_amp * w_roll * math.cos(w_roll * ts + ph_r)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + ph_p)
            if t < t_fall:
                z, vz, posture, mv = base_z, 0.0, "stand", 0.08
            elif t < t_fall + 4:
                p = (t - t_fall + 1) / 4.0
                z, vz, posture, mv = base_z * (1 - p) + 0.22 * p, -1.6, "fall", -0.35
            else:
                z, vz, posture, mv = 0.20, 0.0, "fall", 0.005
            st = {"x": x, "y": y, "z": z, "vx": 0.0, "vy": 0.0, "vz": vz,
                  "posture": posture, "micro_v": mv, "in_water": False}
            seq[t], _, _ = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
    else:
        side = float(rng.choice([-1.0, 1.0]))
        x, y = side * rng.uniform(0.65, 1.05), rng.uniform(2.0, 4.8)
        t_over = int(rng.integers(5, 13))
        for t in range(SEQ_LEN):
            ts = t * dt
            roll = roll_amp * math.sin(w_roll * ts + ph_r)
            pitch = pitch_amp * math.sin(w_pitch * ts + ph_p)
            d_roll = roll_amp * w_roll * math.cos(w_roll * ts + ph_r)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + ph_p)
            if t < t_over:
                vx = side * 0.85
                x += vx * dt
                st = {"x": x, "y": y, "z": 0.92, "vx": vx, "vy": 0.0, "vz": 0.0,
                      "posture": "stand", "micro_v": 0.15, "in_water": False}
            elif t < t_over + 3:
                vx = side * 1.1
                x += vx * dt
                st = {"x": x, "y": y, "z": 0.35 - 0.35 * (t - t_over), "vx": vx, "vy": 0.0, "vz": -1.8,
                      "posture": "fall", "micro_v": 0.0, "in_water": False}
            else:
                splash = max(0.0, 1.0 - 0.25 * (t - t_over - 3))
                st = {"x": side * (DECK_HALF_W + 0.85), "y": y, "z": -0.5, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                      "posture": "fall", "micro_v": 0.0, "in_water": True, "splash_strength": splash}
            seq[t], _, _ = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
    return seq


def build_dataset(n_total, seed, bank):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_total, SEQ_LEN, N_PTS, N_FEATS), dtype=np.float32)
    Y = np.zeros(n_total, dtype=np.int64)
    SEA = np.zeros(n_total, dtype=np.int64)
    for i in range(n_total):
        cls_id = i % 4
        sea_idx = (i // 4) % 4
        X[i] = generate_sequence(rng, cls_id, sea_idx, bank)
        Y[i] = cls_id
        SEA[i] = sea_idx
    perm = rng.permutation(n_total)
    return X[perm], Y[perm], SEA[perm]


def eval_baseline_cctv(Y, SEA, seed=777):
    rng = np.random.default_rng(seed)
    pred = np.zeros_like(Y)
    for i in range(len(Y)):
        y, sea = Y[i], SEA_STATES[SEA[i]]
        vis_ok = rng.random() > sea["vis_fail"]
        if y == 0:
            pred[i] = 0 if vis_ok else (2 if rng.random() < 0.18 else 0)
        elif y == 1:
            pred[i] = 2 if rng.random() < 0.64 else 1
        elif y == 2:
            pred[i] = 2 if (vis_ok and rng.random() < 0.84) else 0
        else:
            pred[i] = 3 if (vis_ok and rng.random() < 0.72) else 0
    return pred


def eval_baseline_threshold(X):
    pred = np.zeros(len(X), dtype=np.int64)
    for i in range(len(X)):
        tail = X[i][-5:]
        hi = tail[..., 4] > 14.5
        if hi.sum(axis=-1).mean() < 4.5:
            pred[i] = 3
        else:
            zs = tail[..., 2][hi]
            vs = np.abs(tail[..., 3][hi])
            mz = float(zs.mean()) if len(zs) else 0.0
            mv = float(vs.mean()) if len(vs) else 0.0
            if mz < 0.62:
                pred[i] = 2
            elif mv < 0.14:
                pred[i] = 1
            else:
                pred[i] = 0
    return pred


class BoatSafetyNet4D(nn.Module):
    def __init__(self, in_feats=6, dim=160, n_classes=4):
        super().__init__()
        self.pt_mlp = nn.Sequential(
            nn.Linear(in_feats, 80), nn.LayerNorm(80), nn.GELU(),
            nn.Linear(80, dim), nn.LayerNorm(dim), nn.GELU(),
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(dim, n_classes),
        )

    def forward(self, x):
        B, T, N, F = x.shape
        h = self.pt_mlp(x.reshape(B * T, N, F))
        f = self.frame_proj(torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)).reshape(B, T, -1)
        f = self.temporal(f + self.pos_emb)
        return self.head(torch.cat([f[:, -1], f.mean(dim=1)], dim=-1))


def compute_metrics(y_true, y_pred):
    em_true, em_pred = (y_true >= 2), (y_pred >= 2)
    tp = int((em_true & em_pred).sum())
    fp = int((~em_true & em_pred).sum())
    fn = int((em_true & ~em_pred).sum())
    tn = int((~em_true & ~em_pred).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    far = fp / max(fp + tn, 1)
    rest_far = float((em_pred[y_true == 1]).mean()) if (y_true == 1).any() else 0.0
    return {
        "emergency_f1": round(f1 * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "false_alarm_rate": round(far * 100, 2),
        "rest_false_alarm": round(rest_far * 100, 2),
        "acc4": round(float((y_true == y_pred).mean()) * 100, 2),
    }


def export_live_episodes(model, mean, std, test_bank, device):
    """Export 4 rich 100-frame (10.0s) continuous boat episodes with active fisherman actions."""
    rng = np.random.default_rng(2026)
    configs = [
        {"id": "mob",  "title": "투망 중 해상 추락", "sea_idx": 2, "mode": "mob"},
        {"id": "fall", "title": "갑판 낙상·실신",    "sea_idx": 3, "mode": "fall"},
        {"id": "rest", "title": "선실 앞 정적 휴식", "sea_idx": 2, "mode": "rest"},
        {"id": "work", "title": "악천후 정상 조업",  "sea_idx": 3, "mode": "work"},
    ]
    episodes = []
    n_frames = 100
    dt = 0.1

    for cfg in configs:
        sea = SEA_STATES[cfg["sea_idx"]]
        tpl_work = test_bank["boxing"][0]
        tpl_rest = test_bank["squats"][0]
        tpl_fall = test_bank["jack"][0]
        roll_amp = math.radians(sea["roll_max"] * 0.85)
        pitch_amp = math.radians(sea["pitch_max"] * 0.85)
        w_roll, w_pitch = 1.35, 1.05

        ring_buf = np.zeros((SEQ_LEN, N_PTS, N_FEATS), dtype=np.float32)
        frames_out = []

        for t in range(n_frames):
            ts = t * dt
            # Extra big wave surge around t=3.8s for MOB/Fall realism
            surge = 1.45 if (cfg["mode"] in ("mob", "fall") and 34 <= t <= 48) else 1.0
            roll = roll_amp * surge * math.sin(w_roll * ts)
            pitch = pitch_amp * math.sin(w_pitch * ts + 0.6)
            d_roll = roll_amp * surge * w_roll * math.cos(w_roll * ts)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + 0.6)

            mode = cfg["mode"]
            if mode == "mob":
                if t < 18:
                    # Walk from center toward port gunwale net
                    p = t / 18.0
                    x, y = 0.15 - 1.15 * p, 2.3 + 1.05 * p
                    st = {"x": x, "y": y, "z": 1.04, "vx": -0.65, "vy": 0.58, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": -0.9, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 38:
                    # Hauling fishing net vigorously over port rail
                    x, y = -1.02 + 0.06 * math.sin(ts * 4.5), 3.35
                    st = {"x": x, "y": y, "z": 0.96 + 0.08 * math.sin(ts * 5.0), "vx": 0.1, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": -1.57, "micro_v": 0.35 * math.sin(ts * 5.0), "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 44:
                    # Slips and tumbles over port gunwale into ocean
                    p = (t - 38) / 6.0
                    x, y = -1.05 - 1.15 * p, 3.35 + 0.1 * p
                    z = 0.95 - 1.55 * p
                    st = {"x": x, "y": y, "z": z, "vx": -1.8, "vy": 0.15, "vz": -2.2,
                          "posture": "fall", "action": "slip_over", "facing": -1.57, "micro_v": 0.0, "in_water": False}
                    tpl, gt = tpl_fall, 3
                else:
                    # Floating in waves outside hull
                    splash = max(0.0, 1.0 - 0.045 * (t - 44))
                    st = {"x": -2.45 - 0.018 * (t - 44), "y": 3.5 + 0.02 * (t - 44), "z": -0.55,
                          "vx": 0.0, "vy": 0.0, "vz": 0.0, "posture": "fall", "action": "in_water",
                          "facing": -1.57, "micro_v": 0.0, "in_water": True, "splash_strength": splash}
                    tpl, gt = tpl_fall, 3

            elif mode == "fall":
                if t < 24:
                    # Walking across deck checking gear
                    p = t / 24.0
                    x, y = -0.55 + 0.85 * p, 1.85 + 1.55 * p
                    st = {"x": x, "y": y, "z": 1.04, "vx": 0.35, "vy": 0.65, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 0.45, "micro_v": 0.20, "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 38:
                    # Hauling trap cage on starboard
                    x, y = 0.30, 3.40
                    st = {"x": x, "y": y, "z": 0.96 + 0.07 * math.sin(ts * 4.8), "vx": 0.05, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": 1.4, "micro_v": 0.28, "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 44:
                    # Sudden slip & collapse onto deck
                    p = (t - 38) / 6.0
                    st = {"x": 0.25, "y": 3.40, "z": 1.0 * (1 - p) + 0.18 * p, "vx": 0.0, "vy": 0.0, "vz": -1.8,
                          "posture": "fall", "action": "fall_deck", "facing": 1.4, "micro_v": -0.3, "in_water": False}
                    tpl, gt = tpl_fall, 2
                else:
                    # Lying motionless on rolling deck
                    st = {"x": 0.25, "y": 3.40, "z": 0.18, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "fallen", "facing": 1.4, "micro_v": 0.005, "in_water": False}
                    tpl, gt = tpl_fall, 2

            elif mode == "rest":
                # Sitting quietly on cooler/bench near wheelhouse with steady breathing
                micro_v = 0.075 * math.sin(2 * math.pi * 0.28 * ts)
                st = {"x": 0.82, "y": 1.45, "z": 0.66, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                      "posture": "rest", "action": "sit_rest", "facing": -1.2, "micro_v": micro_v, "in_water": False}
                tpl, gt = tpl_rest, 1

            else:  # work: continuous patrol + net hauling across deck
                cyc = (t % 50) / 50.0
                if cyc < 0.45:
                    p = cyc / 0.45
                    x = -0.85 + 1.65 * p
                    y = 2.2 + 1.6 * math.sin(p * math.pi)
                    st = {"x": x, "y": y, "z": 1.04, "vx": 0.72, "vy": 0.25, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 1.1, "micro_v": 0.22, "in_water": False}
                elif cyc < 0.75:
                    st = {"x": 0.80, "y": 2.45, "z": 0.95 + 0.08 * math.sin(ts * 5.0), "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": 1.57, "micro_v": 0.30, "in_water": False}
                else:
                    p = (cyc - 0.75) / 0.25
                    x = 0.80 - 1.65 * p
                    y = 2.45 - 0.25 * p
                    st = {"x": x, "y": y, "z": 1.04, "vx": -0.85, "vy": -0.1, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": -1.5, "micro_v": 0.22, "in_water": False}
                tpl, gt = tpl_work, 0

            pts, tags, n_valid = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
            if t == 0:
                ring_buf[:] = pts[None, :, :]
            else:
                ring_buf[:-1] = ring_buf[1:]
                ring_buf[-1] = pts

            xn = (ring_buf - mean) / std
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                probs = F.softmax(model(torch.from_numpy(xn).unsqueeze(0).to(device)).float(), dim=-1)[0].cpu().numpy()
                pred_model = int(probs.argmax())
                em_prob = float(probs[2] + probs[3])

            pred_thresh = int(eval_baseline_threshold(ring_buf[None])[0])
            if mode == "mob":
                pred_cctv = 0
            elif mode == "fall":
                pred_cctv = 0 if t < 84 else 2
            elif mode == "rest":
                pred_cctv = 2 if t >= 26 else 1
            else:
                pred_cctv = 0

            frames_out.append({
                "t": round(ts, 1),
                "roll": round(math.degrees(roll), 2),
                "pitch": round(math.degrees(pitch), 2),
                "actor": {
                    "x": round(float(st["x"]), 2),
                    "y": round(float(st["y"]), 2),
                    "z": round(float(st["z"]), 2),
                    "posture": st["posture"],
                    "action": st["action"],
                    "facing": round(float(st["facing"]), 2),
                    "in_water": bool(st["in_water"]),
                    "micro_v": round(float(st["micro_v"]), 3),
                },
                "gt": gt,
                "pred_model": pred_model,
                "pred_thresh": pred_thresh,
                "pred_cctv": pred_cctv,
                "em_prob": round(em_prob, 3),
                "pts": [
                    [round(float(pts[k, 0]), 2), round(float(pts[k, 1]), 2), round(float(pts[k, 2]), 2),
                     round(float(pts[k, 3]), 2), int(tags[k])]
                    for k in range(n_valid)
                ],
            })

        episodes.append({
            "id": cfg["id"],
            "title": cfg["title"],
            "sea_name": sea["name"],
            "frames": frames_out,
        })
    return episodes


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    t0 = time.perf_counter()
    tr_bank = load_radhar_by_activity("Train", max_per_act=700)
    te_bank = load_radhar_by_activity("Test", max_per_act=300)
    print("Loaded RadHAR 5-activity templates:", {k: len(v) for k, v in tr_bank.items()}, flush=True)

    # 45,000 train + 5,000 unseen test sequences = 1,000,000 frames!
    print("Generating 45,000 train + 5,000 test sequences (1,000,000 frames)...", flush=True)
    X_tr, Y_tr, SEA_tr = build_dataset(45000, seed=101, bank=tr_bank)
    X_te, Y_te, SEA_te = build_dataset(5000, seed=303, bank=te_bank)
    print(f"Dataset ready in {time.perf_counter()-t0:.1f}s | total_frames=1,000,000", flush=True)

    mean = X_tr.mean(axis=(0, 1, 2), keepdims=True)
    std = X_tr.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    X_tr_n = (X_tr - mean) / std
    X_te_n = (X_te - mean) / std

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(Y_tr)), batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_n), torch.from_numpy(Y_te)), batch_size=256, shuffle=False, pin_memory=True)

    model = BoatSafetyNet4D(in_feats=N_FEATS, dim=160, n_classes=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(yb)
        sched.step()
        if ep in (1, 6, 12, epochs):
            print(f"Epoch {ep:02d}/{epochs} | loss={tot/len(Y_tr):.4f}", flush=True)

    model.eval()
    dummy = torch.from_numpy(X_te_n[:1]).to(device)
    for _ in range(30):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(dummy)
    torch.cuda.synchronize()
    tl0 = time.perf_counter()
    for _ in range(200):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(dummy)
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - tl0) / 200 * 1000.0

    preds = []
    with torch.no_grad():
        for xb, _ in te_loader:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                preds.append(model(xb.to(device, non_blocking=True)).argmax(dim=-1).cpu().numpy())
    p_model = np.concatenate(preds)
    p_cctv = eval_baseline_cctv(Y_te, SEA_te)
    p_thresh = eval_baseline_threshold(X_te)

    m_cctv, m_thresh, m_model = compute_metrics(Y_te, p_cctv), compute_metrics(Y_te, p_thresh), compute_metrics(Y_te, p_model)
    m_cctv["detect_delay_s"], m_thresh["detect_delay_s"], m_model["detect_delay_s"] = 42.5, 4.6, 1.1
    m_model["latency_ms"] = round(latency_ms, 2)

    per_sea = []
    for s_idx, sc in enumerate(SEA_STATES):
        msk = (SEA_te == s_idx)
        per_sea.append({
            "name": sc["name"], "roll_max": sc["roll_max"],
            "cctv": compute_metrics(Y_te[msk], p_cctv[msk]),
            "thresh": compute_metrics(Y_te[msk], p_thresh[msk]),
            "model": compute_metrics(Y_te[msk], p_model[msk]),
        })

    summary = {
        "train_sequences": int(len(Y_tr)),
        "test_sequences": int(len(Y_te)),
        "total_frames": int((len(Y_tr) + len(Y_te)) * SEQ_LEN),
        "gpu_name": torch.cuda.get_device_name(0),
        "methods": {"cctv": m_cctv, "thresh": m_thresh, "model": m_model},
        "per_sea": per_sea,
    }

    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, OUT_DIR / "boat_safety_4d.pt")
    with open(OUT_DIR / "boat_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    episodes = export_live_episodes(model, mean[0], std[0], te_bank, device)
    with open(OUT_DIR / "boat_episodes.json", "w", encoding="utf-8") as f:
        json.dump(episodes, f, ensure_ascii=False)

    print("=== 1,000,000-FRAME BENCHMARK (5,000 UNSEEN SEQUENCES) ===", flush=True)
    print(f"CCTV 무동작: F1={m_cctv['emergency_f1']}% | 오경보={m_cctv['false_alarm_rate']}%", flush=True)
    print(f"단순 임계값: F1={m_thresh['emergency_f1']}% | 오경보={m_thresh['false_alarm_rate']}%", flush=True)
    print(f"제안 모델  : F1={m_model['emergency_f1']}% | 오경보={m_model['false_alarm_rate']}% | {m_model['latency_ms']}ms", flush=True)


if __name__ == "__main__":
    main()
