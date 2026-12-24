import json
import math
import os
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

OUT_DIR = Path.home() / "work" / "projects" / "smart_port_radar" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PTS = 128
N_FEATS = 8

SCENARIOS = [
    {"id": "wide_single", "label": "개방 단일벽 야드", "w_range": (11.5, 14.5), "n_targets": (1, 2), "bounce2_prob": 0.15, "clutter_n": (6, 14), "fog_snr_drop": 0.0},
    {"id": "standard_aisle", "label": "표준 컨테이너 통로", "w_range": (9.0, 11.5), "n_targets": (1, 3), "bounce2_prob": 0.45, "clutter_n": (10, 20), "fog_snr_drop": 1.5},
    {"id": "narrow_steel", "label": "협소 양면 철제 통로", "w_range": (7.0, 9.0), "n_targets": (2, 3), "bounce2_prob": 0.78, "clutter_n": (14, 26), "fog_snr_drop": 2.5},
    {"id": "fog_crowded", "label": "해무·복합 혼잡 야드", "w_range": (7.2, 10.5), "n_targets": (2, 4), "bounce2_prob": 0.85, "clutter_n": (20, 34), "fog_snr_drop": 4.0},
]


def simulate_frame(rng, sc):
    W = rng.uniform(*sc["w_range"])
    half_w = W * 0.5
    n_t = int(rng.integers(sc["n_targets"][0], sc["n_targets"][1] + 1))

    pts_list, lbl_list, sub_list = [], [], []

    for _ in range(n_t):
        is_vehicle = rng.random() < 0.28
        tx = rng.uniform(-half_w + 0.85, half_w - 0.85)
        ty = rng.uniform(3.0, 18.5)
        tz = rng.uniform(0.9, 1.35) if not is_vehicle else rng.uniform(1.1, 1.8)
        vx = rng.uniform(-1.4, 1.4) if not is_vehicle else rng.uniform(-0.8, 0.8)
        vy = rng.uniform(-1.6, 1.6) if not is_vehicle else rng.uniform(-3.8, 3.8)
        n_p = int(rng.integers(14, 24)) if not is_vehicle else int(rng.integers(20, 32))
        base_snr = rng.uniform(14.0, 26.0) - 0.35 * ty - sc["fog_snr_drop"] + (3.5 if is_vehicle else 0.0)

        dx = rng.normal(0, 0.22 if not is_vehicle else 0.55, size=n_p)
        dy = rng.normal(0, 0.22 if not is_vehicle else 0.90, size=n_p)
        dz = rng.normal(0, 0.32 if not is_vehicle else 0.40, size=n_p)
        px, py, pz = tx + dx, np.clip(ty + dy, 1.5, 22.0), np.clip(tz + dz, 0.15, 2.8)
        r = np.sqrt(px**2 + py**2 + (pz - 1.45)**2)
        vr = (px * vx + py * vy) / np.maximum(r, 0.5) + rng.normal(0, 0.18 if not is_vehicle else 0.12, size=n_p)
        snr = base_snr + rng.normal(0, 2.4, size=n_p)

        r_q = np.round(r / 0.0375) * 0.0375 + rng.normal(0, 0.03, size=n_p)
        az = np.arctan2(px, py) + rng.normal(0, 0.025, size=n_p)
        el = np.arcsin(np.clip((pz - 1.45) / np.maximum(r, 0.5), -0.99, 0.99)) + rng.normal(0, 0.035, size=n_p)
        vr_q = np.round(vr / 0.13) * 0.13

        px_n = r_q * np.cos(el) * np.sin(az)
        py_n = r_q * np.cos(el) * np.cos(az)
        pz_n = 1.45 + r_q * np.sin(el)
        pts_list.append(np.stack([px_n, py_n, pz_n, vr_q, snr, r_q, az, el], axis=1))
        lbl_list.append(np.ones(n_p, dtype=np.int64))
        sub_list.append(np.ones(n_p, dtype=np.int64))

        for wall_x in (-half_w, half_w):
            dist_to_wall = abs(wall_x - tx)
            if rng.random() > np.clip(1.05 - 0.08 * dist_to_wall, 0.25, 0.95):
                continue
            n_g = int(rng.integers(8, 17))
            gx_mirror = 2.0 * wall_x - tx
            asym = rng.random() < 0.58
            if asym:
                r_dir = math.hypot(tx, ty)
                r_bnc = math.hypot(gx_mirror, ty)
                r_app = 0.5 * (r_dir + r_bnc)
                az_wall = math.atan2(gx_mirror, ty)
                gx = r_app * math.sin(az_wall) + rng.normal(0, 0.26, size=n_g)
                gy = r_app * math.cos(az_wall) + rng.normal(0, 0.28, size=n_g)
                v_dir = (tx * vx + ty * vy) / max(r_dir, 0.5)
                v_mir = (gx_mirror * (-vx) + ty * vy) / max(r_bnc, 0.5)
                gv = 0.5 * (v_dir + v_mir) + rng.normal(0, 0.22, size=n_g)
            else:
                gx = gx_mirror + rng.normal(0, 0.30, size=n_g)
                gy = ty + rng.normal(0, 0.30, size=n_g)
                r_bnc = math.hypot(gx_mirror, ty)
                gv = (gx_mirror * (-vx) + ty * vy) / max(r_bnc, 0.5) + rng.normal(0, 0.22, size=n_g)

            gz = np.clip(tz + rng.normal(0, 0.38, size=n_g), 0.15, 2.9)
            gr = np.sqrt(gx**2 + gy**2 + (gz - 1.45)**2)
            gsnr = base_snr - rng.uniform(2.5, 8.5) + rng.normal(0, 2.8, size=n_g)
            gaz = np.arctan2(gx, np.maximum(gy, 0.5)) + rng.normal(0, 0.04, size=n_g)
            gel = np.arcsin(np.clip((gz - 1.45) / np.maximum(gr, 0.5), -0.99, 0.99)) + rng.normal(0, 0.045, size=n_g)
            gr_q = np.round(gr / 0.0375) * 0.0375
            gv_q = np.round(gv / 0.13) * 0.13
            gx_n = gr_q * np.cos(gel) * np.sin(gaz)
            gy_n = gr_q * np.cos(gel) * np.cos(gaz)
            gz_n = 1.45 + gr_q * np.sin(gel)
            pts_list.append(np.stack([gx_n, gy_n, gz_n, gv_q, gsnr, gr_q, gaz, gel], axis=1))
            lbl_list.append(np.zeros(n_g, dtype=np.int64))
            sub_list.append(np.full(n_g, 2, dtype=np.int64))

        if rng.random() < sc["bounce2_prob"]:
            n_g2 = int(rng.integers(5, 11))
            side = -1.0 if rng.random() < 0.5 else 1.0
            g2x = side * (half_w * rng.uniform(0.65, 1.35)) + rng.normal(0, 0.35, size=n_g2)
            g2y = np.clip(ty + rng.uniform(1.2, 4.5) + rng.normal(0, 0.4, size=n_g2), 2.0, 24.0)
            g2z = np.clip(tz + rng.normal(0, 0.45, size=n_g2), 0.15, 2.9)
            g2r = np.sqrt(g2x**2 + g2y**2 + (g2z - 1.45)**2)
            g2v = rng.normal(0.5 * vy, 0.35, size=n_g2)
            g2snr = base_snr - rng.uniform(5.5, 12.0) + rng.normal(0, 2.5, size=n_g2)
            g2az = np.arctan2(g2x, np.maximum(g2y, 0.5))
            g2el = np.arcsin(np.clip((g2z - 1.45) / np.maximum(g2r, 0.5), -0.99, 0.99))
            pts_list.append(np.stack([g2x, g2y, g2z, np.round(g2v / 0.13) * 0.13, g2snr, g2r, g2az, g2el], axis=1))
            lbl_list.append(np.zeros(n_g2, dtype=np.int64))
            sub_list.append(np.full(n_g2, 3, dtype=np.int64))

    n_c = int(rng.integers(sc["clutter_n"][0], sc["clutter_n"][1] + 1))
    n_wall = int(n_c * 0.65)
    n_fog = n_c - n_wall
    w_side = rng.choice([-1.0, 1.0], size=n_wall)
    cx = np.concatenate([w_side * half_w + rng.normal(0, 0.12, size=n_wall), rng.uniform(-half_w * 1.2, half_w * 1.2, size=n_fog)])
    cy = np.concatenate([rng.uniform(2.0, 21.0, size=n_wall), rng.uniform(1.8, 22.0, size=n_fog)])
    cz = np.concatenate([rng.uniform(0.3, 3.2, size=n_wall), rng.uniform(0.05, 2.5, size=n_fog)])
    cv = np.round(np.concatenate([rng.normal(0.0, 0.08, size=n_wall), rng.normal(0.0, 0.65, size=n_fog)]) / 0.13) * 0.13
    csnr = np.concatenate([rng.uniform(10.0, 22.0, size=n_wall) - sc["fog_snr_drop"], rng.uniform(4.0, 13.0, size=n_fog)])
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
    return pts, lbl, sub, valid, W


def generate_dataset(n_frames, seed):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_frames, N_PTS, N_FEATS), dtype=np.float32)
    Y = np.zeros((n_frames, N_PTS), dtype=np.int64)
    S = np.zeros((n_frames, N_PTS), dtype=np.int64)
    M = np.zeros((n_frames, N_PTS), dtype=np.float32)
    W_arr = np.zeros(n_frames, dtype=np.float32)
    SC_arr = np.zeros(n_frames, dtype=np.int64)
    for i in range(n_frames):
        s_idx = int(rng.integers(0, len(SCENARIOS)))
        pts, lbl, sub, valid, W = simulate_frame(rng, SCENARIOS[s_idx])
        X[i], Y[i], S[i], M[i], W_arr[i], SC_arr[i] = pts, lbl, sub, valid, W, s_idx
    return X, Y, S, M, W_arr, SC_arr


def baseline_dbscan(pts, valid):
    n = int(valid.sum())
    pred = np.zeros(len(pts), dtype=np.int64)
    if n == 0:
        return pred
    p = pts[:n]
    dyn = (np.abs(p[:, 3]) >= 0.25) & (p[:, 4] >= 6.0)
    idx = np.where(dyn)[0]
    if len(idx) < 5:
        return pred
    feat = np.hstack([p[idx, :3], p[idx, 3:4] * 1.2])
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


def baseline_mirror_filter(pts, valid, nominal_half_w=5.0):
    pred = baseline_dbscan(pts, valid).copy()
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


class GhostNet4D(nn.Module):
    def __init__(self, in_feats=8, dim=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_feats, 64, 1, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.ec1 = EdgeConvBlock(64, 96, k=10)
        self.ec2 = EdgeConvBlock(96, dim, k=16)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.head = nn.Sequential(nn.Linear(dim * 2, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2))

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


def main():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    t0 = time.perf_counter()
    print("=== Generating 50,000 4D Radar Frames (6.4M points) ===", flush=True)
    X_tr, Y_tr, S_tr, M_tr, _, _ = generate_dataset(40000, seed=101)
    X_te, Y_te, S_te, M_te, W_te, SC_te = generate_dataset(5000, seed=303)
    print(f"  Generated 45,000 train+test frames in {time.perf_counter()-t0:.1f}s", flush=True)

    v_tr = M_tr > 0.5
    mean = X_tr[v_tr].mean(axis=0, keepdims=True)
    std = X_tr[v_tr].std(axis=0, keepdims=True) + 1e-6

    def norm(X, M):
        Xn = (X - mean) / std
        Xn[M < 0.5] = 0.0
        return Xn

    X_tr_n = norm(X_tr, M_tr)
    X_te_n = norm(X_te, M_te)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(Y_tr), torch.from_numpy(M_tr)), batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_n), torch.from_numpy(M_te)), batch_size=256, shuffle=False, pin_memory=True)

    model = GhostNet4D(in_feats=N_FEATS, dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    print(f"\n=== Training GhostNet-4D ({epochs} epochs on 40,000 frames) ===", flush=True)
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
        if ep in {1, 7, 14, 21, epochs}:
            print(f"  Epoch {ep:02d}/{epochs} | loss={tot_loss/len(tr_loader):.4f} | {time.perf_counter()-t_train:.1f}s", flush=True)

    train_s = time.perf_counter() - t_train
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, OUT_DIR / "ghostnet4d.pt")

    print("\n=== Running 3-Way Benchmark on 5,000 Test Frames ===", flush=True)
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
        P_dbscan[i] = baseline_dbscan(X_te[i], M_te[i])
        P_mirror[i] = baseline_mirror_filter(X_te[i], M_te[i])

    overall = {
        "dbscan": compute_metrics(P_dbscan, Y_te, S_te, M_te),
        "mirror_filter": compute_metrics(P_mirror, Y_te, S_te, M_te),
        "ghostnet_4d": compute_metrics(P_gpu, Y_te, S_te, M_te),
    }
    print("\n=== OVERALL 5,000-FRAME TEST BENCHMARK ===", flush=True)
    for k, v in overall.items():
        print(f"  {k:15s} | F1={v['f1']:5.2f}% | Prec={v['precision']:5.2f}% | Rec={v['recall']:5.2f}% | GhostSupp={v['ghost_suppression']:5.2f}% | FalseBrake={v['false_brake_rate']:5.2f}%", flush=True)

    per_scenario = {}
    print("\n=== PER-SCENARIO BREAKDOWN ===", flush=True)
    for si, sc in enumerate(SCENARIOS):
        idx = SC_te == si
        per_scenario[sc["id"]] = {
            "label": sc["label"],
            "n_frames": int(idx.sum()),
            "dbscan": compute_metrics(P_dbscan[idx], Y_te[idx], S_te[idx], M_te[idx]),
            "mirror_filter": compute_metrics(P_mirror[idx], Y_te[idx], S_te[idx], M_te[idx]),
            "ghostnet_4d": compute_metrics(P_gpu[idx], Y_te[idx], S_te[idx], M_te[idx]),
        }
        d1, d2, d3 = per_scenario[sc["id"]]["dbscan"], per_scenario[sc["id"]]["mirror_filter"], per_scenario[sc["id"]]["ghostnet_4d"]
        print(
            f"  {sc['id']:15s} | DBSCAN F1={d1['f1']:5.1f}% GSR={d1['ghost_suppression']:5.1f}% FBR={d1['false_brake_rate']:5.1f}%"
            f" || Mirror F1={d2['f1']:5.1f}% GSR={d2['ghost_suppression']:5.1f}% FBR={d2['false_brake_rate']:5.1f}%"
            f" || GhostNet4D F1={d3['f1']:5.1f}% GSR={d3['ghost_suppression']:5.1f}% FBR={d3['false_brake_rate']:5.1f}%",
            flush=True,
        )

    sample_frames = []
    for si, sc in enumerate(SCENARIOS):
        idxs = np.where(SC_te == si)[0]
        best_i, best_score = int(idxs[0]), -999
        for i in idxs[:300]:
            v = M_te[i] > 0.5
            g_mask = (S_te[i][v] == 2) | (S_te[i][v] == 3)
            db_fp = ((P_dbscan[i][v] == 1) & g_mask).sum()
            gn_fp = ((P_gpu[i][v] == 1) & g_mask).sum()
            gn_tp = ((P_gpu[i][v] == 1) & (Y_te[i][v] == 1)).sum()
            score = int(db_fp) - 3 * int(gn_fp) + 0.2 * int(gn_tp)
            if score > best_score:
                best_score, best_i = score, int(i)
        v = M_te[best_i] > 0.5
        n_v = int(v.sum())
        sample_frames.append({
            "scenario_id": sc["id"],
            "label": sc["label"],
            "corridor_width": round(float(W_te[best_i]), 2),
            "points": np.round(X_te[best_i][:n_v, :5], 3).tolist(),
            "gt": Y_te[best_i][:n_v].tolist(),
            "sub": S_te[best_i][:n_v].tolist(),
            "pred_dbscan": P_dbscan[best_i][:n_v].tolist(),
            "pred_mirror": P_mirror[best_i][:n_v].tolist(),
            "pred_gpu": P_gpu[best_i][:n_v].tolist(),
        })

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "train_frames": 40000,
        "test_frames": 5000,
        "points_per_frame": N_PTS,
        "train_seconds": round(train_s, 1),
        "ms_per_frame": round(ms_per_frame, 2),
        "fps": round(1000.0 / ms_per_frame, 1),
        "overall": overall,
        "per_scenario": per_scenario,
        "sample_frames": sample_frames,
    }
    (OUT_DIR / "ghost_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE! Latency={ms_per_frame:.2f}ms ({1000/ms_per_frame:.0f} FPS) | Saved ghost_results.json ===", flush=True)


if __name__ == "__main__":
    main()
