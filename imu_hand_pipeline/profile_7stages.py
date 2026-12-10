#!/usr/bin/env python3
"""Profile the 7 visualization stages (grid→IMU→Fix/Move→flow→box→crop→SAM)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

from paths import DATA, IMU_DPVO_DIR, MOBILE_SAM_WEIGHTS, STRIPS_OUT
from pipeline import (
    K_from_meta,
    classify_move,
    cluster_move_bboxes,
    load_imu,
    lk_track,
    project_points_by_R,
    side_dense_grid,
)

IMU_DIR = IMU_DPVO_DIR
OUT = STRIPS_OUT
DEVICE = "cuda:0"
N_WARM = 1
N_REP = 5


def ms_now():
    return time.perf_counter() * 1000.0


def sam_one(model: SAM, crop: np.ndarray, device: str = DEVICE):
    """Same MobileSAM + color refine as make_experiment_strips.sam_cutouts, but reuse model."""
    img = crop.copy()
    if img.shape[0] > 40 and img[:28].mean() < 40:
        img = img[28:]
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(hsv, (115, 35, 35), (170, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 145), (180, 55, 255))
    yellow = cv2.inRange(hsv, (18, 70, 90), (40, 255, 255))
    gy, gx = np.where(purple > 0)
    if len(gx) < 30:
        gcx, gcy = W * 0.5, H * 0.45
    else:
        gcx, gcy = float(np.median(gx)), float(np.median(gy))
    x1 = int(max(0, gcx - 0.4 * W))
    x2 = int(min(W - 1, gcx + 0.4 * W))
    y1, y2 = 0, int(min(H - 1, gcy + 0.55 * H))
    pts = [
        [int(gcx), int(gcy)],
        [int(gcx), int(max(5, gcy - 70))],
        [int(gcx - 8), int(min(H - 5, gcy + 40))],
        [int(0.12 * W), int(0.55 * H)],
        [int(0.88 * W), int(0.55 * H)],
        [int(0.5 * W), int(0.95 * H)],
    ]
    labs = [1, 1, 1, 0, 0, 0]
    t0 = ms_now()
    res = model.predict(
        img, bboxes=[[x1, y1, x2, y2]], points=[pts], labels=[labs], device=device, verbose=False
    )
    t_infer = ms_now() - t0
    m = res[0].masks.data[0].cpu().numpy()
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.float32), (W, H)) > 0.5
    else:
        m = m > 0.5
    hand_tool = (m.astype(np.uint8) * 255)
    hand_tool = cv2.morphologyEx(hand_tool, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), 2)
    # instrument color refine (cheap vs SAM)
    t1 = ms_now()
    inst = np.zeros_like(hand_tool)
    mat = ((white > 0) | (yellow > 0)) & (hand_tool > 0) & (purple == 0)
    inst[mat] = 255
    inst = cv2.bitwise_or(
        inst, cv2.bitwise_and(hand_tool, ((white > 0) & (purple == 0)).astype(np.uint8) * 255)
    )
    inst = cv2.morphologyEx(inst, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), 2)
    grow = cv2.dilate(inst, np.ones((5, 5), np.uint8), 1)
    inst[((grow > 0) & (hand_tool > 0) & (purple == 0))] = 255
    t_refine = ms_now() - t1
    return t_infer, t_refine


def densify_move(move_pts, gray0, gray1, R, K, w, h, move_thresh=5.0):
    dens = []
    for x, y in move_pts:
        for dx in (-18, -12, -6, 0, 6, 12, 18):
            for dy in (-18, -12, -6, 0, 6, 12, 18):
                dens.append((x + dx, y + dy))
    dens = np.asarray(dens, np.float32)
    dens[:, 0] = np.clip(dens[:, 0], 0, w - 1)
    dens[:, 1] = np.clip(dens[:, 1], 0, h - 1)
    dens_obs, dens_ok, _ = lk_track(gray0, gray1, dens)
    dens_pred = project_points_by_R(dens, R, K)
    keep = [
        dens_obs[i]
        for i in range(len(dens))
        if dens_ok[i] and np.linalg.norm(dens_obs[i] - dens_pred[i]) >= move_thresh
    ]
    if keep:
        return np.vstack([move_pts, np.asarray(keep)]), len(dens)
    return move_pts, len(dens)


def load_pair(tid: str, a: int, b: int):
    meta, imu = load_imu(IMU_DIR / f"{tid}.jsonl")
    K = K_from_meta(meta)
    R = np.array(imu[b]["R"], dtype=np.float64).reshape(3, 3)
    cap = cv2.VideoCapture(str(DATA / "videos" / f"{tid}.mp4"))
    buf, idx, need = {}, -1, {a, b}
    while need:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx in need:
            buf[idx] = fr
            need.discard(idx)
    cap.release()
    return buf[a], buf[b], R, K


def profile_pair(f0, f1, R, K, model: SAM, reps: int = N_REP):
    h, w = f1.shape[:2]
    # prep gray once outside stage timing? include in stage3 since LK needs it —
    # also report as stage0/prep. User asked 7 stages matching viz, gray is part of Fix/Move+flow.
    acc = {k: [] for k in [
        "1_grid", "2_imu_predict", "3_fix_vs_move", "4_optic_flow_densify",
        "5_move_regions", "6_region_crop", "7_sam_all_regions",
        "7a_sam_infer_only", "7b_color_refine", "total_7stages",
    ]}
    meta_last = {}

    for r in range(reps):
        t_total0 = ms_now()

        t0 = ms_now()
        pts = side_dense_grid(w, h)
        acc["1_grid"].append(ms_now() - t0)

        t0 = ms_now()
        pred = project_points_by_R(pts, R, K)
        acc["2_imu_predict"].append(ms_now() - t0)

        t0 = ms_now()
        gray0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        obs, tracked, _ = lk_track(gray0, gray1, pts)
        labels, move_mask = classify_move(pts, pred, obs, tracked, move_thresh_px=5.5)
        move_pts = obs[move_mask]
        acc["3_fix_vs_move"].append(ms_now() - t0)

        t0 = ms_now()
        n_dens = 0
        if len(move_pts) >= 3:
            move_pts, n_dens = densify_move(move_pts, gray0, gray1, R, K, w, h)
        acc["4_optic_flow_densify"].append(ms_now() - t0)

        t0 = ms_now()
        boxes = cluster_move_bboxes(move_pts, w, h) if len(move_pts) else []
        acc["5_move_regions"].append(ms_now() - t0)

        t0 = ms_now()
        crops = []
        for box in boxes:
            x0, y0, x1, y1 = box
            crops.append(f1[y0:y1, x0:x1].copy())
        acc["6_region_crop"].append(ms_now() - t0)

        t0 = ms_now()
        infer_sum = refine_sum = 0.0
        for crop in crops:
            if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            ti, tr = sam_one(model, crop)
            infer_sum += ti
            refine_sum += tr
        # wall for stage7 includes prompt/color prep inside sam_one before infer —
        # report infer+refine split separately; stage7 wall ≈ infer+refine + hsv prep
        acc["7_sam_all_regions"].append(ms_now() - t0)
        acc["7a_sam_infer_only"].append(infer_sum)
        acc["7b_color_refine"].append(refine_sum)
        acc["total_7stages"].append(ms_now() - t_total0)

        if r == reps - 1:
            meta_last = {
                "n_grid": int(len(pts)),
                "n_move_seed": int(move_mask.sum()),
                "n_move_after_densify": int(len(move_pts)),
                "n_densify_candidates": int(n_dens),
                "n_boxes": len(boxes),
                "crop_shapes": [list(c.shape[:2]) for c in crops],
            }

    def stats(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": float(a.mean()),
            "p50_ms": float(np.median(a)),
            "min_ms": float(a.min()),
            "max_ms": float(a.max()),
        }

    return {k: stats(v) for k, v in acc.items()}, meta_last


def main():
    # same pairs as experiment strips
    pairs = []
    for exp in sorted(STRIP_OUT.glob("exp*/meta.json")) if False else []:
        pass
    summary_path = OUT / "SUMMARY.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        for s in summary:
            pairs.append((s["tid"], s["pair"][0], s["pair"][1], s["name"]))
    else:
        pairs = [("P08_04_01", 129, 131, "exp01")]

    print(f"loading MobileSAM once on {DEVICE} from {MOBILE_SAM_WEIGHTS} ...", flush=True)
    t0 = ms_now()
    model = SAM(str(MOBILE_SAM_WEIGHTS))
    # warm
    dummy = np.zeros((160, 120, 3), np.uint8)
    dummy[:] = (40, 40, 40)
    model.predict(dummy, bboxes=[[20, 20, 100, 140]], points=[[[60, 80]]], labels=[[1]], device=DEVICE, verbose=False)
    load_ms = ms_now() - t0
    print(f"  SAM load+warm = {load_ms:.1f} ms", flush=True)

    results = []
    for tid, a, b, name in pairs:
        print(f"== {name} {tid} {a}->{b} ==", flush=True)
        f0, f1, R, K = load_pair(tid, a, b)
        # one extra warm pass on real crop sizes
        for _ in range(N_WARM):
            profile_pair(f0, f1, R, K, model, reps=1)
        stats, meta = profile_pair(f0, f1, R, K, model, reps=N_REP)
        row = {"name": name, "tid": tid, "pair": [a, b], "meta": meta, "timings_ms": stats}
        results.append(row)
        print(
            f"  grid={stats['1_grid']['mean_ms']:.2f} "
            f"imu={stats['2_imu_predict']['mean_ms']:.2f} "
            f"fixmove={stats['3_fix_vs_move']['mean_ms']:.2f} "
            f"flow={stats['4_optic_flow_densify']['mean_ms']:.2f} "
            f"box={stats['5_move_regions']['mean_ms']:.2f} "
            f"crop={stats['6_region_crop']['mean_ms']:.2f} "
            f"sam={stats['7_sam_all_regions']['mean_ms']:.2f} "
            f"(infer={stats['7a_sam_infer_only']['mean_ms']:.2f}) "
            f"total={stats['total_7stages']['mean_ms']:.2f} ms "
            f"boxes={meta['n_boxes']} grid={meta['n_grid']}",
            flush=True,
        )

    # aggregate across pairs
    keys = [
        "1_grid", "2_imu_predict", "3_fix_vs_move", "4_optic_flow_densify",
        "5_move_regions", "6_region_crop", "7_sam_all_regions",
        "7a_sam_infer_only", "7b_color_refine", "total_7stages",
    ]
    agg = {}
    for k in keys:
        vals = [r["timings_ms"][k]["mean_ms"] for r in results]
        agg[k] = {
            "mean_of_pair_means_ms": float(np.mean(vals)),
            "median_of_pair_means_ms": float(np.median(vals)),
            "min_ms": float(np.min(vals)),
            "max_ms": float(np.max(vals)),
        }

    out = {
        "device": DEVICE,
        "sam_load_warm_ms": load_ms,
        "reps_per_pair": N_REP,
        "note": "Stage timings exclude video decode/IMU file IO. SAM model loaded once; per-region predict counted in stage7.",
        "aggregate": agg,
        "per_pair": results,
        "stage_compute": {
            "1_grid": "side_dense_grid: build left/center/right keypoint lattice (CPU numpy)",
            "2_imu_predict": "project_points_by_R: warp grid pts by DPVO ego-R through camera K (CPU)",
            "3_fix_vs_move": "BGR→gray + PyrLK on grid + residual |obs-pred| classify Fix/Move (OpenCV CPU)",
            "4_optic_flow_densify": "7x7 neighborhood around Move seeds → second PyrLK + IMU residual filter (OpenCV CPU)",
            "5_move_regions": "cluster_move_bboxes: left/right x-split + percentile bbox+pad (CPU)",
            "6_region_crop": "numpy ROI copy per box (CPU memory)",
            "7_sam_all_regions": "MobileSAM GPU predict per region + HSV color refine for instrument mask",
        },
    }
    out_path = OUT / "PROFILE_7STAGES.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)

    # human table
    print("\n=== Aggregate mean over experiment pairs (ms) ===", flush=True)
    for k in keys:
        print(f"  {k:24s}  {agg[k]['mean_of_pair_means_ms']:8.2f}  "
              f"(min {agg[k]['min_ms']:.2f}, max {agg[k]['max_ms']:.2f})", flush=True)


if __name__ == "__main__":
    main()
