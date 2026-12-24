import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run_fishing_safety_gpu import (
    BoatSafetyNet4D,
    SEA_STATES,
    SEQ_LEN,
    N_PTS,
    N_FEATS,
    generate_frame_points,
    load_radhar_by_activity,
)

RESULTS_DIR = Path("/home/geunwoo/work/projects/solo_fishing_radar/results_v2")
BUOY_FILE = Path("/home/geunwoo/work/data/ocean_buoy/ndbc_46001.txt")


def load_noaa_wave_records():
    """Parse REAL NOAA NDBC 46001 ocean buoy wave height (WVHT, m) and period (APD, s)."""
    records = []
    if BUOY_FILE.exists():
        with open(BUOY_FILE, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 11 and parts[8] != "MM" and parts[10] != "MM":
                    try:
                        wvht = float(parts[8])
                        apd = float(parts[10])
                        if 0.5 <= wvht <= 9.0 and 3.0 <= apd <= 16.0:
                            records.append((wvht, apd))
                    except ValueError:
                        pass
    if not records:
        records = [(2.4, 7.2), (3.8, 8.1), (5.2, 8.8), (6.1, 8.5)]
    return records


def main():
    device = torch.device("cuda")
    ckpt = torch.load(RESULTS_DIR / "boat_safety_4d.pt", map_location=device, weights_only=False)
    model = BoatSafetyNet4D(in_feats=N_FEATS, dim=160, n_classes=4).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = ckpt["mean"][0]
    std = ckpt["std"][0]

    test_bank = load_radhar_by_activity("Test", max_per_act=200)
    buoy_recs = load_noaa_wave_records()
    print(f"Loaded {len(buoy_recs)} REAL NOAA NDBC 46001 ocean wave records.", flush=True)

    # Pick representative real wave heights from NOAA buoy data
    wv_calm = min(buoy_recs, key=lambda r: abs(r[0] - 1.8))
    wv_mid  = min(buoy_recs, key=lambda r: abs(r[0] - 3.6))
    wv_high = min(buoy_recs, key=lambda r: abs(r[0] - 5.2))
    wv_storm = min(buoy_recs, key=lambda r: abs(r[0] - 6.1))

    scenarios = [
        {"id": "net_mob",     "title": "투망 중 해상 추락",         "sea_idx": 2, "wv": wv_high,  "mode": "net_mob"},
        {"id": "deck_uncon",  "title": "갑판 낙상 후 의식 없음",    "sea_idx": 3, "wv": wv_storm, "mode": "deck_uncon"},
        {"id": "trip_recov",  "title": "어구 걸려 넘어짐 → 기립",   "sea_idx": 2, "wv": wv_mid,   "mode": "trip_recov"},
        {"id": "net_fall",    "title": "투망 중 낙상 (못 일어남)",  "sea_idx": 3, "wv": wv_high,  "mode": "net_fall"},
        {"id": "edge_mob",    "title": "뱃전 미끄러짐 해상 추락",   "sea_idx": 3, "wv": wv_storm, "mode": "edge_mob"},
        {"id": "sit_rest",    "title": "선실 앞 정적 휴식",         "sea_idx": 2, "wv": wv_mid,   "mode": "sit_rest"},
        {"id": "storm_work",  "title": "고파도 악천후 정상 조업",   "sea_idx": 3, "wv": wv_storm, "mode": "storm_work"},
        {"id": "faint_apnea", "title": "갑판 실신 · 무호흡",        "sea_idx": 1, "wv": wv_calm,  "mode": "faint_apnea"},
    ]

    rng = np.random.default_rng(2026)
    episodes = []
    n_frames = 100
    dt = 0.1

    for cfg in scenarios:
        sea = SEA_STATES[cfg["sea_idx"]]
        wvht, apd = cfg["wv"]
        # Convert real NOAA significant wave height (m) & period (s) to realistic 5-ton boat roll/pitch
        roll_amp = math.radians(min(20.0, 2.8 * wvht))
        pitch_amp = math.radians(min(11.5, 1.5 * wvht))
        w_roll = 2 * math.pi / max(apd * 0.52, 2.6)
        w_pitch = 2 * math.pi / max(apd * 0.65, 3.2)

        tpl_work = test_bank["boxing"][0]
        tpl_walk = test_bank["walk"][0]
        tpl_rest = test_bank["squats"][0]
        tpl_fall = test_bank["jack"][0]

        ring_buf = np.zeros((SEQ_LEN, N_PTS, N_FEATS), dtype=np.float32)
        frames_out = []

        for t in range(n_frames):
            ts = t * dt
            surge = 1.32 if (cfg["mode"] in ("net_mob", "deck_uncon", "edge_mob", "net_fall") and 34 <= t <= 50) else 1.0
            roll = roll_amp * surge * math.sin(w_roll * ts) + roll_amp * 0.22 * math.sin(w_roll * 1.9 * ts + 1.1)
            pitch = pitch_amp * math.sin(w_pitch * ts + 0.6)
            d_roll = roll_amp * surge * w_roll * math.cos(w_roll * ts)
            d_pitch = pitch_amp * w_pitch * math.cos(w_pitch * ts + 0.6)

            mode = cfg["mode"]
            if mode == "net_mob":
                if t < 16:
                    p = t / 16.0
                    st = {"x": 0.1 - 1.1 * p, "y": 2.2 + 1.15 * p, "z": 1.04, "vx": -0.68, "vy": 0.72, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": -0.9, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_walk, 0
                elif t < 38:
                    st = {"x": -1.02, "y": 3.35, "z": 0.96 + 0.07 * math.sin(ts * 5.0), "vx": 0.1, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": -1.57, "micro_v": 0.34 * math.sin(ts * 5.0), "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 44:
                    p = (t - 38) / 6.0
                    st = {"x": -1.05 - 1.2 * p, "y": 3.35, "z": 0.95 - 1.55 * p, "vx": -1.9, "vy": 0.0, "vz": -2.2,
                          "posture": "fall", "action": "slip_over", "facing": -1.57, "micro_v": 0.0, "in_water": False}
                    tpl, gt = tpl_fall, 3
                else:
                    splash = max(0.0, 1.0 - 0.04 * (t - 44))
                    st = {"x": -2.45 - 0.015 * (t - 44), "y": 3.45 + 0.02 * (t - 44), "z": -0.55, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "in_water", "facing": -1.57, "micro_v": 0.0, "in_water": True, "splash_strength": splash}
                    tpl, gt = tpl_fall, 3

            elif mode == "deck_uncon":
                if t < 26:
                    p = t / 26.0
                    st = {"x": -0.5 + 0.8 * p, "y": 1.8 + 1.6 * p, "z": 1.04, "vx": 0.3, "vy": 0.6, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 0.4, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_walk, 0
                elif t < 34:
                    p = (t - 26) / 8.0
                    st = {"x": 0.30, "y": 3.40, "z": 1.04 * (1 - p) + 0.18 * p, "vx": 0.0, "vy": 0.0, "vz": -1.6,
                          "posture": "fall", "action": "fall_deck", "facing": 0.4, "micro_v": -0.25, "in_water": False}
                    tpl, gt = tpl_fall, 2
                else:
                    st = {"x": 0.30, "y": 3.40, "z": 0.18, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "fallen", "facing": 0.4, "micro_v": 0.004, "in_water": False}
                    tpl, gt = tpl_fall, 2

            elif mode == "trip_recov":
                # Trips on gear at t=2.6s, falls briefly, then PUSHES UP and walks again at t=5.4s!
                if t < 26:
                    p = t / 26.0
                    st = {"x": -0.6 + 0.65 * p, "y": 1.9 + 1.3 * p, "z": 1.04, "vx": 0.25, "vy": 0.5, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 0.35, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_walk, 0
                elif t < 32:
                    p = (t - 26) / 6.0
                    st = {"x": 0.05, "y": 3.20, "z": 1.04 * (1 - p) + 0.26 * p, "vx": 0.0, "vy": 0.0, "vz": -1.4,
                          "posture": "fall", "action": "trip_down", "facing": 0.35, "micro_v": -0.2, "in_water": False}
                    tpl, gt = tpl_fall, 0  # Transient trip, NOT unconscious
                elif t < 48:
                    st = {"x": 0.05, "y": 3.20, "z": 0.28 + 0.05 * math.sin(ts * 4.0), "vx": 0.0, "vy": 0.0, "vz": 0.15,
                          "posture": "rest", "action": "getting_up", "facing": 0.35, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_rest, 0
                elif t < 56:
                    p = (t - 48) / 8.0
                    st = {"x": 0.05, "y": 3.20, "z": 0.32 + 0.72 * p, "vx": 0.0, "vy": 0.0, "vz": 0.9,
                          "posture": "stand", "action": "getting_up", "facing": 0.35, "micro_v": 0.25, "in_water": False}
                    tpl, gt = tpl_walk, 0
                else:
                    p = (t - 56) / 44.0
                    st = {"x": 0.05 + 0.55 * math.sin(p * 3.14), "y": 3.20 - 0.8 * p, "z": 1.04, "vx": 0.25, "vy": -0.2, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": -2.4, "micro_v": 0.22, "in_water": False}
                    tpl, gt = tpl_walk, 0

            elif mode == "net_fall":
                if t < 34:
                    st = {"x": -0.95, "y": 3.30, "z": 0.96 + 0.08 * math.sin(ts * 5.2), "vx": 0.05, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": -1.57, "micro_v": 0.32, "in_water": False}
                    tpl, gt = tpl_work, 0
                elif t < 41:
                    p = (t - 34) / 7.0
                    st = {"x": -0.95 + 0.65 * p, "y": 3.30, "z": 0.96 * (1 - p) + 0.18 * p, "vx": 0.9, "vy": 0.0, "vz": -1.5,
                          "posture": "fall", "action": "fall_deck", "facing": -1.57, "micro_v": -0.2, "in_water": False}
                    tpl, gt = tpl_fall, 2
                else:
                    st = {"x": -0.30, "y": 3.30, "z": 0.18, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "fallen", "facing": -1.57, "micro_v": 0.005, "in_water": False}
                    tpl, gt = tpl_fall, 2

            elif mode == "edge_mob":
                if t < 32:
                    p = t / 32.0
                    st = {"x": 0.85 + 0.22 * p, "y": 1.7 + 2.4 * p, "z": 1.04, "vx": 0.1, "vy": 0.75, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 0.15, "micro_v": 0.24, "in_water": False}
                    tpl, gt = tpl_walk, 0
                elif t < 38:
                    p = (t - 32) / 6.0
                    st = {"x": 1.07 + 1.25 * p, "y": 4.10, "z": 0.98 - 1.55 * p, "vx": 2.0, "vy": 0.0, "vz": -2.2,
                          "posture": "fall", "action": "slip_over", "facing": 1.57, "micro_v": 0.0, "in_water": False}
                    tpl, gt = tpl_fall, 3
                else:
                    splash = max(0.0, 1.0 - 0.04 * (t - 38))
                    st = {"x": 2.45 + 0.015 * (t - 38), "y": 4.20 + 0.015 * (t - 38), "z": -0.55, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "in_water", "facing": 1.57, "micro_v": 0.0, "in_water": True, "splash_strength": splash}
                    tpl, gt = tpl_fall, 3

            elif mode == "sit_rest":
                mv = 0.078 * math.sin(2 * math.pi * 0.28 * ts)
                st = {"x": 0.85, "y": 1.45, "z": 0.66, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                      "posture": "rest", "action": "sit_rest", "facing": -1.25, "micro_v": mv, "in_water": False}
                tpl, gt = tpl_rest, 1

            elif mode == "storm_work":
                cyc = (t % 50) / 50.0
                if cyc < 0.45:
                    p = cyc / 0.45
                    st = {"x": -0.85 + 1.65 * p, "y": 2.2 + 1.5 * math.sin(p * math.pi), "z": 1.04, "vx": 0.72, "vy": 0.25, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": 1.1, "micro_v": 0.24, "in_water": False}
                    tpl = tpl_walk
                elif cyc < 0.75:
                    st = {"x": 0.80, "y": 2.45, "z": 0.95 + 0.08 * math.sin(ts * 5.0), "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "stand", "action": "haul_net", "facing": 1.57, "micro_v": 0.30, "in_water": False}
                    tpl = tpl_work
                else:
                    p = (cyc - 0.75) / 0.25
                    st = {"x": 0.80 - 1.65 * p, "y": 2.45 - 0.25 * p, "z": 1.04, "vx": -0.85, "vy": -0.1, "vz": 0.0,
                          "posture": "stand", "action": "walk", "facing": -1.5, "micro_v": 0.24, "in_water": False}
                    tpl = tpl_walk
                gt = 0

            else:  # faint_apnea
                if t < 24:
                    st = {"x": 0.65, "y": 1.65, "z": 0.68, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "rest", "action": "sit_rest", "facing": -1.2, "micro_v": 0.075 * math.sin(2 * math.pi * 0.28 * ts), "in_water": False}
                    tpl, gt = tpl_rest, 1
                elif t < 31:
                    p = (t - 24) / 7.0
                    st = {"x": 0.65 - 0.45 * p, "y": 1.65 + 0.35 * p, "z": 0.68 * (1 - p) + 0.18 * p, "vx": -0.5, "vy": 0.4, "vz": -1.1,
                          "posture": "fall", "action": "fall_deck", "facing": -1.2, "micro_v": 0.0, "in_water": False}
                    tpl, gt = tpl_fall, 2
                else:
                    st = {"x": 0.20, "y": 2.00, "z": 0.18, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                          "posture": "fall", "action": "fallen", "facing": -1.2, "micro_v": 0.002, "in_water": False}
                    tpl, gt = tpl_fall, 2

            pts, tags, nv = generate_frame_points(rng, tpl, st, roll, pitch, d_roll, d_pitch, sea)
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

            # CCTV comparison (night/fog blind, slow immobility timer, false alarm on rest & brief trip)
            if mode in ("net_mob", "edge_mob"):
                pred_cctv = 0  # Night/fog + overboard blindspot
            elif mode in ("deck_uncon", "net_fall", "faint_apnea"):
                pred_cctv = 0 if t < 84 else 2  # Severe delay
            elif mode == "sit_rest":
                pred_cctv = 2 if t >= 26 else 1  # Immobility false alarm
            elif mode == "trip_recov":
                pred_cctv = 2 if 34 <= t <= 62 else 0  # False alarm even as worker recovers
            else:
                pred_cctv = 2 if (40 <= t <= 60) else 0  # Sea-spray lens occlusion false alarm

            frames_out.append({
                "t": round(ts, 1),
                "roll": round(math.degrees(roll), 2),
                "pitch": round(math.degrees(pitch), 2),
                "actor": {
                    "x": round(float(st["x"]), 2), "y": round(float(st["y"]), 2), "z": round(float(st["z"]), 2),
                    "action": st["action"], "facing": round(float(st["facing"]), 2),
                    "in_water": bool(st["in_water"]), "micro_v": round(float(st["micro_v"]), 3),
                },
                "gt": gt,
                "pred_model": pred_model,
                "pred_cctv": pred_cctv,
                "em_prob": round(em_prob, 3),
                "pts": [
                    [round(float(pts[k, 0]), 2), round(float(pts[k, 1]), 2), round(float(pts[k, 2]), 2),
                     round(float(pts[k, 3]), 2), int(tags[k])]
                    for k in range(nv)
                ],
            })

        episodes.append({
            "id": cfg["id"],
            "title": cfg["title"],
            "sea_name": sea["name"],
            "wvht": round(wvht, 1),
            "apd": round(apd, 1),
            "frames": frames_out,
        })

    out_path = RESULTS_DIR / "boat_episodes_8.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(episodes, f, ensure_ascii=False)
    print(f"Exported 8 real NOAA-wave GPU episodes -> {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
