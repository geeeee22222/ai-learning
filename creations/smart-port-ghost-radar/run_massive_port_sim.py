import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

RADHAR_DIR = Path.home() / "work" / "data" / "RadHAR" / "Data"
OUT_DIR = Path.home() / "work" / "projects" / "smart_port_radar" / "results_pro"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PTS = 128
N_FEATS = 8  # [x, y, z, v_doppler, snr_db, range, azimuth, elevation]

SCENARIOS = [
    {"id": "wide_single", "label": "개방 단일벽 야드", "w_range": (11.5, 14.5), "n_targets": (1, 2), "bounce2_prob": 0.20, "clutter_n": (6, 14), "fog_snr_drop": 0.0, "ego_v": (1.5, 3.0)},
    {"id": "standard_aisle", "label": "표준 컨테이너 통로", "w_range": (9.2, 11.5), "n_targets": (1, 3), "bounce2_prob": 0.50, "clutter_n": (10, 20), "fog_snr_drop": 1.5, "ego_v": (2.0, 4.0)},
    {"id": "narrow_steel", "label": "협소 양면 철제 통로", "w_range": (7.2, 9.2), "n_targets": (2, 3), "bounce2_prob": 0.82, "clutter_n": (14, 26), "fog_snr_drop": 2.5, "ego_v": (1.8, 3.5)},
    {"id": "fog_crowded", "label": "해무·복합 혼잡 야드", "w_range": (7.4, 10.5), "n_targets": (2, 4), "bounce2_prob": 0.88, "clutter_n": (18, 32), "fog_snr_drop": 4.2, "ego_v": (1.5, 3.2)},
]


def load_radhar_human_templates(split="Train", max_templates=2500):
    """
    Parse real TI mmWave RadHAR point-cloud recordings into centered human scatter templates:
    each template is an (M, 5) float32 array of [dx, dy, dz, dv, d_intensity].
    """
    root = RADHAR_DIR / split
    files = sorted(root.rglob("*.txt"))
    templates = []
    cur = []
    re_num = re.compile(r"^(point_id|x|y|z|velocity|intensity):\s*([-\d\.eE\+]+)")

    for fp in files:
        if len(templates) >= max_templates:
            break
        rec = {}
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = re_num.match(line.strip())
                if not m:
                    continue
                k, v = m.group(1), float(m.group(2))
                if k == "point_id":
                    if v == 0.0 and len(cur) >= 8:
                        arr = np.array(cur, dtype=np.float32)
                        # Filter valid human scatter region
                        ok = (arr[:, 0] > 0.3) & (arr[:, 0] < 5.0) & (np.abs(arr[:, 1]) < 2.5)
                        arr = arr[ok]
                        if len(arr) >= 8:
                            # Center to (0, 0, 0) in [x_lat, y_depth, z_height, v_rel, snr_rel]
                            cx, cy, cz = np.median(arr[:, 1]), np.median(arr[:, 0]), np.median(arr[:, 2])
                            dx = np.clip(arr[:, 1] - cx, -0.65, 0.65)
                            dy = np.clip(arr[:, 0] - cy, -0.65, 0.65)
                            dz = np.clip(arr[:, 2] - cz, -0.85, 0.85)
                            dv = np.clip(arr[:, 3] - np.median(arr[:, 3]), -1.2, 1.2)
                            di = np.clip((arr[:, 4] - np.median(arr[:, 4])) * 0.25, -6.0, 6.0)
                            templates.append(np.stack([dx, dy, dz, dv, di], axis=1))
                            if len(templates) >= max_templates:
                                break
                    if v == 0.0:
                        cur = []
                    rec = {}
                else:
                    rec[k] = v
                    if k == "intensity" and all(c in rec for c in ("x", "y", "z", "velocity", "intensity")):
                        cur.append([rec["x"], rec["y"], rec["z"], rec["velocity"], rec["intensity"]])
    print(f"  Loaded {len(templates)} REAL TI mmWave human scatter templates from RadHAR/{split}", flush=True)
    return templates


def simulate_frame_from_state(rng, W, sc, ego_vy, targets, human_templates):
    """
    Generate one physically-accurate 60 GHz IWR6843ISK frame (ego frame: radar at (0,0,1.45) looking +y)
    using REAL RadHAR human scatter templates + ego-motion Doppler + 1st/2nd-order metallic container multipath.
    """
    half_w = W * 0.5
    pts_list, lbl_list, sub_list = [], [], []

    for t in targets:
        tx, ty, tz, vx, vy, is_vehicle = t["x"], t["y"], t["z"], t["vx"], t["vy"], t["is_vehicle"]
        if ty < 1.8 or ty > 21.5 or abs(tx) > half_w - 0.35:
            continue
        # Relative velocity in moving ego-vehicle frame
        rel_vx = vx
        rel_vy = vy - ego_vy
        base_snr = 22.5 - 0.38 * ty - sc["fog_snr_drop"] + (4.0 if is_vehicle else 0.0) + rng.normal(0, 1.2)

        if not is_vehicle and len(human_templates) > 0:
            tpl = human_templates[int(rng.integers(0, len(human_templates)))]
            n_p = min(len(tpl), int(rng.integers(14, 28)))
            sel = rng.choice(len(tpl), size=n_p, replace=(len(tpl) < n_p))
            dx, dy, dz, dv_micro, di_snr = tpl[sel, 0], tpl[sel, 1], tpl[sel, 2], tpl[sel, 3], tpl[sel, 4]
        else:
            n_p = int(rng.integers(20, 32))
            dx = rng.normal(0, 0.58, size=n_p)
            dy = rng.normal(0, 0.95, size=n_p)
            dz = rng.normal(0, 0.42, size=n_p)
            dv_micro = rng.normal(0, 0.14, size=n_p)
            di_snr = rng.normal(0, 2.2, size=n_p)

        px = tx + dx
        py = np.clip(ty + dy, 1.5, 22.0)
        pz = np.clip(tz + dz, 0.15, 2.8)
        r = np.sqrt(px**2 + py**2 + (pz - 1.45)**2)
        vr = (px * rel_vx + py * rel_vy) / np.maximum(r, 0.5) + dv_micro
        snr = base_snr + di_snr + rng.normal(0, 1.2, size=n_p)

        # IWR6843ISK quantization & angular noise
        r_q = np.round(r / 0.0375) * 0.0375 + rng.normal(0, 0.025, size=n_p)
        az = np.arctan2(px, py) + rng.normal(0, 0.024, size=n_p)
        el = np.arcsin(np.clip((pz - 1.45) / np.maximum(r, 0.5), -0.99, 0.99)) + rng.normal(0, 0.032, size=n_p)
        vr_q = np.round(vr / 0.13) * 0.13

        pts_list.append(np.stack([r_q * np.cos(el) * np.sin(az), r_q * np.cos(el) * np.cos(az), 1.45 + r_q * np.sin(el), vr_q, snr, r_q, az, el], axis=1))
        lbl_list.append(np.ones(n_p, dtype=np.int64))
        sub_list.append(np.ones(n_p, dtype=np.int64))

        # 1st-order Metallic Container Wall Multipath Ghosts
        for wall_x in (-half_w, half_w):
            dist_to_wall = abs(wall_x - tx)
            if rng.random() > np.clip(1.06 - 0.075 * dist_to_wall, 0.25, 0.96):
                continue
            n_g = int(rng.integers(9, 18))
            gx_mirror = 2.0 * wall_x - tx
            asym = rng.random() < 0.60
            if asym:
                r_dir = math.hypot(tx, ty)
                r_bnc = math.hypot(gx_mirror, ty)
                r_app = 0.5 * (r_dir + r_bnc)
                az_wall = math.atan2(gx_mirror, ty)
                gx = r_app * math.sin(az_wall) + rng.normal(0, 0.25, size=n_g)
                gy = r_app * math.cos(az_wall) + rng.normal(0, 0.28, size=n_g)
                v_dir = (tx * rel_vx + ty * rel_vy) / max(r_dir, 0.5)
                v_mir = (gx_mirror * (-rel_vx) + ty * rel_vy) / max(r_bnc, 0.5)
                gv = 0.5 * (v_dir + v_mir) + rng.normal(0, 0.20, size=n_g)
            else:
                gx = gx_mirror + rng.normal(0, 0.28, size=n_g)
                gy = ty + rng.normal(0, 0.28, size=n_g)
                r_bnc = math.hypot(gx_mirror, ty)
                gv = (gx_mirror * (-rel_vx) + ty * rel_vy) / max(r_bnc, 0.5) + rng.normal(0, 0.20, size=n_g)

            gz = np.clip(tz + rng.normal(0, 0.36, size=n_g), 0.15, 2.9)
            gr = np.sqrt(gx**2 + gy**2 + (gz - 1.45)**2)
            gsnr = base_snr - rng.uniform(2.5, 8.2) + rng.normal(0, 2.5, size=n_g)
            gaz = np.arctan2(gx, np.maximum(gy, 0.5)) + rng.normal(0, 0.038, size=n_g)
            gel = np.arcsin(np.clip((gz - 1.45) / np.maximum(gr, 0.5), -0.99, 0.99)) + rng.normal(0, 0.042, size=n_g)
            gr_q = np.round(gr / 0.0375) * 0.0375
            gv_q = np.round(gv / 0.13) * 0.13
            pts_list.append(np.stack([gr_q * np.cos(gel) * np.sin(gaz), gr_q * np.cos(gel) * np.cos(gaz), 1.45 + gr_q * np.sin(gel), gv_q, gsnr, gr_q, gaz, gel], axis=1))
            lbl_list.append(np.zeros(n_g, dtype=np.int64))
            sub_list.append(np.full(n_g, 2, dtype=np.int64))

        # 2nd-order Double-Bounce Ghost
        if rng.random() < sc["bounce2_prob"]:
            n_g2 = int(rng.integers(6, 12))
            side = -1.0 if rng.random() < 0.5 else 1.0
            g2x = side * (half_w * rng.uniform(0.62, 1.32)) + rng.normal(0, 0.32, size=n_g2)
            g2y = np.clip(ty + rng.uniform(1.0, 4.2) + rng.normal(0, 0.35, size=n_g2), 2.0, 24.0)
            g2z = np.clip(tz + rng.normal(0, 0.40, size=n_g2), 0.15, 2.9)
            g2r = np.sqrt(g2x**2 + g2y**2 + (g2z - 1.45)**2)
            g2v = rng.normal(0.5 * rel_vy, 0.35, size=n_g2)
            g2snr = base_snr - rng.uniform(5.2, 11.5) + rng.normal(0, 2.4, size=n_g2)
            g2az = np.arctan2(g2x, np.maximum(g2y, 0.5))
            g2el = np.arcsin(np.clip((g2z - 1.45) / np.maximum(g2r, 0.5), -0.99, 0.99))
            pts_list.append(np.stack([g2x, g2y, g2z, np.round(g2v / 0.13) * 0.13, g2snr, g2r, g2az, g2el], axis=1))
            lbl_list.append(np.zeros(n_g2, dtype=np.int64))
            sub_list.append(np.full(n_g2, 3, dtype=np.int64))

    # Container wall reflections (moving with -ego_vy!) + sea-fog/wet asphalt clutter
    n_c = int(rng.integers(sc["clutter_n"][0], sc["clutter_n"][1] + 1))
    n_wall = int(n_c * 0.65)
    n_fog = n_c - n_wall
    w_side = rng.choice([-1.0, 1.0], size=n_wall)
    cx_w = w_side * half_w + rng.normal(0, 0.12, size=n_wall)
    cy_w = rng.uniform(2.0, 21.0, size=n_wall)
    cz_w = rng.uniform(0.3, 3.2, size=n_wall)
    cr_w = np.sqrt(cx_w**2 + cy_w**2 + (cz_w - 1.45)**2)
    # Static container wall has radial Doppler = -(cy_w / cr_w) * ego_vy!
    cv_w = (-cy_w * ego_vy) / np.maximum(cr_w, 0.5) + rng.normal(0.0, 0.08, size=n_wall)
    csnr_w = rng.uniform(11.0, 23.0, size=n_wall) - sc["fog_snr_drop"]

    cx_f = rng.uniform(-half_w * 1.2, half_w * 1.2, size=n_fog)
    cy_f = rng.uniform(1.8, 22.0, size=n_fog)
    cz_f = rng.uniform(0.05, 2.5, size=n_fog)
    cr_f = np.sqrt(cx_f**2 + cy_f**2 + (cz_f - 1.45)**2)
    cv_f = (-cy_f * ego_vy) / np.maximum(cr_f, 0.5) + rng.normal(0.0, 0.55, size=n_fog)
    csnr_f = rng.uniform(4.0, 13.0, size=n_fog)

    cx = np.concatenate([cx_w, cx_f])
    cy = np.concatenate([cy_w, cy_f])
    cz = np.concatenate([cz_w, cz_f])
    cv = np.round(np.concatenate([cv_w, cv_f]) / 0.13) * 0.13
    csnr = np.concatenate([csnr_w, csnr_f])
    cr = np.sqrt(cx**2 + cy**2 + (cz - 1.45)**2)
    caz = np.arctan2(cx, np.maximum(cy, 0.5))
    cel = np.arcsin(np.clip((cz - 1.45) / np.maximum(cr, 0.5), -0.99, 0.99))
    pts_list.append(np.stack([cx, cy, cz, cv, csnr, cr, caz, cel], axis=1))
    lbl_list.append(np.zeros(n_c, dtype=np.int64))
    sub_list.append(np.full(n_c, 4, dtype=np.int64))

    pts = np.concatenate(pts_list, axis=0).astype(np.float32)
    lbl = np.concatenate(lbl_list, axis=0)
    sub = np.concatenate(sub_list, axis=0)
    perm = rng.permutation(len(pts))
    pts, lbl, sub = pts[perm], lbl[perm], sub[perm]
    valid = np.ones(N_PTS, dtype=np.float32)
    if len(pts) >= N_PTS:
        pts, lbl, sub = pts[:N_PTS], lbl[:N_PTS], sub[:N_PTS]
    else:
        pad = N_PTS - len(pts)
        valid[len(pts):] = 0.0
        pts = np.vstack([pts, np.zeros((pad, N_FEATS), dtype=np.float32)])
        lbl = np.concatenate([lbl, np.zeros(pad, dtype=np.int64)])
        sub = np.concatenate([sub, np.zeros(pad, dtype=np.int64)])
    return pts, lbl, sub, valid


def generate_dataset(n_frames, seed, human_templates):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_frames, N_PTS, N_FEATS), dtype=np.float32)
    Y = np.zeros((n_frames, N_PTS), dtype=np.int64)
    S = np.zeros((n_frames, N_PTS), dtype=np.int64)
    M = np.zeros((n_frames, N_PTS), dtype=np.float32)
    EGO = np.zeros(n_frames, dtype=np.float32)
    SC_arr = np.zeros(n_frames, dtype=np.int64)
    for i in range(n_frames):
        s_idx = int(rng.integers(0, len(SCENARIOS)))
        sc = SCENARIOS[s_idx]
        W = rng.uniform(*sc["w_range"])
        half_w = W * 0.5
        ego_vy = float(rng.uniform(*sc["ego_v"]))
        n_t = int(rng.integers(sc["n_targets"][0], sc["n_targets"][1] + 1))
        targets = []
        for _ in range(n_t):
            is_v = rng.random() < 0.28
            targets.append({
                "x": float(rng.uniform(-half_w + 0.85, half_w - 0.85)),
                "y": float(rng.uniform(3.2, 18.5)),
                "z": float(rng.uniform(0.95, 1.35) if not is_v else rng.uniform(1.1, 1.8)),
                "vx": float(rng.uniform(-1.5, 1.5) if not is_v else rng.uniform(-0.6, 0.6)),
                "vy": float(rng.uniform(-1.6, 1.6) if not is_v else rng.uniform(-3.2, 3.2)),
                "is_vehicle": is_v,
            })
        pts, lbl, sub, valid = simulate_frame_from_state(rng, W, sc, ego_vy, targets, human_templates)
        X[i], Y[i], S[i], M[i], EGO[i], SC_arr[i] = pts, lbl, sub, valid, ego_vy, s_idx
    return X, Y, S, M, EGO, SC_arr


def baseline_dbscan(pts, valid, ego_vy):
    n = int(valid.sum())
    pred = np.zeros(len(pts), dtype=np.int64)
    if n == 0:
        return pred
    p = pts[:n]
    # Ego-motion compensated static clutter removal: v_comp = v_meas + (y/r)*ego_vy
    v_comp = p[:, 3] + (p[:, 1] / np.maximum(p[:, 5], 0.5)) * ego_vy
    dyn = (np.abs(v_comp) >= 0.30) & (p[:, 4] >= 6.0)
    idx = np.where(dyn)[0]
    if len(idx) < 5:
        return pred
    feat = np.hstack([p[idx, :3], v_comp[idx, None] * 1.1])
    diff = feat[:, None, :] - feat[None, :, :]
    adj = np.sqrt((diff ** 2).sum(axis=-1)) <= 1.25
    deg = adj.sum(axis=1)
    visited = np.zeros(len(idx), dtype=bool)
    for i in range(len(idx)):
        if visited[i] or deg[i] < 4:
            continue
        comp, stack = [], [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            if deg[u] >= 4:
                for v in np.where(adj[u])[0]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
        if len(comp) >= 5:
            pred[idx[comp]] = 1
    return pred


def baseline_mirror_filter(pts, valid, ego_vy, nominal_half_w=5.0):
    pred = baseline_dbscan(pts, valid, ego_vy).copy()
    n = int(valid.sum())
    if n == 0 or pred.sum() == 0:
        return pred
    p = pts[:n]
    idx = np.where(pred[:n] == 1)[0]
    diff = p[idx, None, :2] - p[None, idx, :2]
    adj = np.sqrt((diff ** 2).sum(axis=-1)) <= 1.4
    visited = np.zeros(len(idx), dtype=bool)
    clusters = []
    for i in range(len(idx)):
        if visited[i]:
            continue
        comp, st = [], [i]
        visited[i] = True
        while st:
            u = st.pop()
            comp.append(u)
            for v in np.where(adj[u])[0]:
                if not visited[v]:
                    visited[v] = True
                    st.append(v)
        c_pts = idx[comp]
        clusters.append({"idx": c_pts, "cx": float(p[c_pts, 0].mean()), "cy": float(p[c_pts, 1].mean()), "snr": float(p[c_pts, 4].mean())})
    clusters.sort(key=lambda c: c["snr"], reverse=True)
    kept = []
    for c in clusters:
        if abs(c["cx"]) > nominal_half_w + 0.6:
            pred[c["idx"]] = 0
            continue
        is_mirror = False
        for k in kept:
            for wx in (-nominal_half_w, nominal_half_w):
                mx = 2.0 * wx - k["cx"]
                if abs(c["cx"] - mx) < 1.3 and abs(c["cy"] - k["cy"]) < 1.8 and c["snr"] < k["snr"] - 2.0:
                    is_mirror = True
                    break
            if is_mirror:
                break
        if is_mirror:
            pred[c["idx"]] = 0
        else:
            kept.append(c)
    return pred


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


def compute_metrics(preds, labels, subs, masks):
    valid = masks > 0.5
    p, y, s = preds[valid], labels[valid], subs[valid]
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1) * 100.0
    rec = tp / max(tp + fn, 1) * 100.0
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    ghost_mask = (s == 2) | (s == 3)
    gsr = float((p[ghost_mask] == 0).mean() * 100.0) if ghost_mask.any() else 100.0
    false_brakes = 0
    for i in range(len(preds)):
        v_i = masks[i] > 0.5
        if ((preds[i][v_i] == 1) & ((subs[i][v_i] == 2) | (subs[i][v_i] == 3))).sum() >= 4:
            false_brakes += 1
    fbr = false_brakes / len(preds) * 100.0
    return {
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1": round(f1, 2),
        "ghost_suppression": round(gsr, 2),
        "false_brake_rate": round(fbr, 2),
    }


@torch.no_grad()
def generate_moving_episodes(model, mean, std, test_templates):
    """
    Generate 4 continuous 60-frame (6.0 s @ 10 Hz) realistic moving port yard episodes
    where the ego reachstacker drives through the container corridor and workers/vehicles cross/move!
    Every frame includes real model predictions from DBSCAN, Mirror Filter, and GhostNet-4D-Pro!
    """
    device = torch.device("cuda")
    model.eval()
    rng = np.random.default_rng(777)
    episodes = []

    ep_configs = [
        {
            "id": "narrow_steel",
            "title": "협소 양면 철제 통로 · 작업자 횡단",
            "weather": "fog",
            "W": 8.2,
            "ego_v": 2.4,
            "sc": SCENARIOS[2],
            "actors": [
                {"type": "worker", "x0": -2.8, "y0": 16.5, "vx": 0.95, "vy": -0.35, "z": 1.15},
                {"type": "worker", "x0": 2.4, "y0": 22.0, "vx": -0.65, "vy": -0.60, "z": 1.10},
            ],
        },
        {
            "id": "fog_crowded",
            "title": "짙은 해무 · 다중 작업자 + 맞은편 트랙터",
            "weather": "fog",
            "W": 9.4,
            "ego_v": 2.1,
            "sc": SCENARIOS[3],
            "actors": [
                {"type": "worker", "x0": -3.0, "y0": 14.5, "vx": 1.05, "vy": -0.25, "z": 1.15},
                {"type": "vehicle", "x0": 1.8, "y0": 26.0, "vx": -0.10, "vy": -2.20, "z": 1.45},
                {"type": "worker", "x0": 3.1, "y0": 19.0, "vx": -0.80, "vy": -0.20, "z": 1.12},
            ],
        },
        {
            "id": "standard_aisle",
            "title": "야간·폭우 · 컨테이너 사각지대 진입",
            "weather": "night",
            "W": 10.2,
            "ego_v": 2.8,
            "sc": SCENARIOS[1],
            "actors": [
                {"type": "worker", "x0": 3.6, "y0": 18.0, "vx": -1.15, "vy": -0.15, "z": 1.15},
                {"type": "worker", "x0": -2.4, "y0": 24.5, "vx": 0.70, "vy": -0.50, "z": 1.10},
            ],
        },
    ]

    for cfg in ep_configs:
        frames_out = []
        dt = 0.1
        W = cfg["W"]
        half_w = W * 0.5
        ego_v = cfg["ego_v"]
        for f_idx in range(60):
            t_sec = f_idx * dt
            ego_y_world = ego_v * t_sec
            cur_targets = []
            actors_state = []
            for a in cfg["actors"]:
                # World position -> relative to ego radar
                wx = a["x0"] + a["vx"] * t_sec
                # Bounce gently inside corridor so actors stay realistic
                if wx > half_w - 0.9:
                    wx = (half_w - 0.9) - (wx - (half_w - 0.9))
                elif wx < -half_w + 0.9:
                    wx = (-half_w + 0.9) - (wx - (-half_w + 0.9))
                wy_world = a["y0"] + a["vy"] * t_sec
                rel_y = wy_world - ego_y_world
                is_v = a["type"] == "vehicle"
                actors_state.append({"type": a["type"], "x": round(wx, 2), "y": round(rel_y, 2)})
                if 2.2 <= rel_y <= 20.5:
                    cur_targets.append({
                        "x": wx, "y": rel_y, "z": a["z"],
                        "vx": a["vx"], "vy": a["vy"], "is_vehicle": is_v
                    })
            if not cur_targets:
                continue
            pts, lbl, sub, valid = simulate_frame_from_state(rng, W, cfg["sc"], ego_v, cur_targets, test_templates)
            p_db = baseline_dbscan(pts, valid, ego_v)
            p_mi = baseline_mirror_filter(pts, valid, ego_v)
            xn = (pts - mean) / std
            xn[valid < 0.5] = 0.0
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_gpu = model(torch.from_numpy(xn).unsqueeze(0).to(device), torch.from_numpy(valid).unsqueeze(0).to(device)).argmax(dim=-1)[0].cpu().numpy()

            nv = int(valid.sum())
            # Keep compact [x, y, z, gt, sub, dbscan, mirror, gpu] per point
            pts_compact = [
                [round(float(pts[k, 0]), 2), round(float(pts[k, 1]), 2), round(float(pts[k, 2]), 2),
                 int(lbl[k]), int(sub[k]), int(p_db[k]), int(p_mi[k]), int(p_gpu[k])]
                for k in range(nv)
            ]
            frames_out.append({
                "t": round(t_sec, 1),
                "ego_y": round(ego_y_world, 2),
                "actors": actors_state,
                "pts": pts_compact,
            })
        episodes.append({
            "id": cfg["id"],
            "title": cfg["title"],
            "weather": cfg["weather"],
            "W": W,
            "ego_v": ego_v,
            "frames": frames_out,
        })
    return episodes


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    print("=== Step 1: Loading REAL TI mmWave RadHAR Point Cloud Templates ===", flush=True)
    tr_tpl = load_radhar_human_templates("Train", max_templates=2500)
    te_tpl = load_radhar_human_templates("Test", max_templates=1000)

    t0 = time.perf_counter()
    print("=== Step 2: Generating 100,000 Train + 10,000 Test 4D Frames (14.1M points) ===", flush=True)
    X_tr, Y_tr, S_tr, M_tr, EGO_tr, _ = generate_dataset(100000, seed=101, human_templates=tr_tpl)
    X_te, Y_te, S_te, M_te, EGO_te, SC_te = generate_dataset(10000, seed=303, human_templates=te_tpl)
    print(f"  Generated 110,000 real-scatter frames in {time.perf_counter()-t0:.1f}s", flush=True)

    v_tr = M_tr > 0.5
    mean = X_tr[v_tr].mean(axis=0, keepdims=True)
    std = X_tr[v_tr].std(axis=0, keepdims=True) + 1e-6

    def norm(X, M):
        Xn = (X - mean) / std
        Xn[M < 0.5] = 0.0
        return Xn

    X_tr_n = norm(X_tr, M_tr)
    X_te_n = norm(X_te, M_te)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(Y_tr), torch.from_numpy(M_tr)), batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_n), torch.from_numpy(M_te)), batch_size=256, shuffle=False, pin_memory=True)

    model = GhostNet4DPro(in_feats=N_FEATS, dim=192).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    print(f"\n=== Step 3: Training GhostNet-4D-Pro ({epochs} epochs on 100,000 frames) ===", flush=True)
    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for bx, by, bm in tr_loader:
            bx, by, bm = bx.to(device, non_blocking=True), by.to(device, non_blocking=True), bm.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(bx, bm)
                loss_all = F.cross_entropy(logits.reshape(-1, 2), by.reshape(-1), reduction="none")
                loss = (loss_all * bm.reshape(-1)).sum() / bm.sum().clamp(min=1.0)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()
        if ep in {1, 6, 13, 20, epochs}:
            print(f"  Epoch {ep:02d}/{epochs} | loss={tot_loss/len(tr_loader):.4f} | {time.perf_counter()-t_train:.1f}s", flush=True)

    train_s = time.perf_counter() - t_train
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, OUT_DIR / "ghostnet4d_pro.pt")

    print("\n=== Step 4: 3-Way Benchmark on 10,000 Unseen Test Frames (RadHAR Test Humans) ===", flush=True)
    model.eval()
    gpu_preds = []
    with torch.no_grad():
        for bx, bm in te_loader:
            bx, bm = bx.to(device), bm.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                gpu_preds.append(model(bx, bm).argmax(dim=-1).cpu().numpy())
    P_gpu = np.concatenate(gpu_preds, axis=0)

    x1 = torch.from_numpy(X_te_n[:1]).to(device)
    m1 = torch.from_numpy(M_te[:1]).to(device)
    for _ in range(30):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x1, m1)
    torch.cuda.synchronize()
    t_lat = time.perf_counter()
    for _ in range(300):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x1, m1)
    torch.cuda.synchronize()
    ms_per_frame = (time.perf_counter() - t_lat) / 300.0 * 1000.0

    P_dbscan = np.zeros_like(Y_te)
    P_mirror = np.zeros_like(Y_te)
    for i in range(len(X_te)):
        P_dbscan[i] = baseline_dbscan(X_te[i], M_te[i], EGO_te[i])
        P_mirror[i] = baseline_mirror_filter(X_te[i], M_te[i], EGO_te[i])

    overall = {
        "dbscan": compute_metrics(P_dbscan, Y_te, S_te, M_te),
        "mirror_filter": compute_metrics(P_mirror, Y_te, S_te, M_te),
        "ghostnet_4d_pro": compute_metrics(P_gpu, Y_te, S_te, M_te),
    }
    print("\n=== OVERALL 10,000-FRAME TEST BENCHMARK (RadHAR Real Human Scatter + Moving Ego Vehicle) ===", flush=True)
    for k, v in overall.items():
        print(f"  {k:16s} | F1={v['f1']:5.2f}% | Prec={v['precision']:5.2f}% | Rec={v['recall']:5.2f}% | GhostSupp={v['ghost_suppression']:5.2f}% | FalseBrake={v['false_brake_rate']:5.2f}%", flush=True)

    per_scenario = {}
    for si, sc in enumerate(SCENARIOS):
        idx = SC_te == si
        per_scenario[sc["id"]] = {
            "label": sc["label"],
            "n_frames": int(idx.sum()),
            "dbscan": compute_metrics(P_dbscan[idx], Y_te[idx], S_te[idx], M_te[idx]),
            "mirror_filter": compute_metrics(P_mirror[idx], Y_te[idx], S_te[idx], M_te[idx]),
            "ghostnet_4d_pro": compute_metrics(P_gpu[idx], Y_te[idx], S_te[idx], M_te[idx]),
        }
        d1, d2, d3 = per_scenario[sc["id"]]["dbscan"], per_scenario[sc["id"]]["mirror_filter"], per_scenario[sc["id"]]["ghostnet_4d_pro"]
        print(
            f"  {sc['id']:15s} | DBSCAN F1={d1['f1']:5.1f}% FBR={d1['false_brake_rate']:5.1f}%"
            f" || Mirror F1={d2['f1']:5.1f}% FBR={d2['false_brake_rate']:5.1f}%"
            f" || GhostNet4D-Pro F1={d3['f1']:5.1f}% FBR={d3['false_brake_rate']:5.1f}%",
            flush=True,
        )

    print("\n=== Step 5: Generating 3 Continuous 60-Frame Moving Episodes for 3D Digital Twin ===", flush=True)
    episodes = generate_moving_episodes(model, mean, std, te_tpl)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "real_human_templates": {"train": len(tr_tpl), "test": len(te_tpl)},
        "train_frames": 100000,
        "test_frames": 10000,
        "total_points_millions": round(110000 * N_PTS / 1e6, 1),
        "train_seconds": round(train_s, 1),
        "ms_per_frame": round(ms_per_frame, 2),
        "fps": round(1000.0 / ms_per_frame, 1),
        "overall": overall,
        "per_scenario": per_scenario,
    }
    (OUT_DIR / "pro_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "moving_episodes.json").write_text(json.dumps(episodes, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL DONE! Latency={ms_per_frame:.2f}ms ({1000/ms_per_frame:.0f} FPS) ===", flush=True)


if __name__ == "__main__":
    main()
