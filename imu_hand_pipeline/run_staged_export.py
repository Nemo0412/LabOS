#!/usr/bin/env python3
"""Export per-stage PNGs + measure latency for IMU-hand-instrument pipeline.

Stages saved for each pair:
  00_frame_t0.png / 00_frame_t1.png
  01_grid.png                 # side-dense feature grid
  02_imu_predict.png          # IMU-warped predictions (yellow) vs Fix(red)/Move(blue)
  03_move_flow.png            # Move points + optical-flow tracks
  04_hand_crop_c{i}.png       # hand/arm region crop
  05_instrument_mask_c{i}.png # binary mask overlay
  05_instrument_cutout_c{i}.png  # RGBA cutout (transparent bg) if mask found
  06_lut_match_c{i}.png       # crop with LUT label
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from paths import DATA, IMU_DPVO_DIR, LUT_DIR, PIPELINE_DIR, ROOT
from pipeline import (
    K_from_meta,
    classify_move,
    cluster_move_bboxes,
    color_mask_instrument,
    load_imu,
    load_lut,
    lk_track,
    match_instrument,
    project_points_by_R,
    side_dense_grid,
    _pt,
)

OUT = PIPELINE_DIR / "staged_export"
IMU_DIR = IMU_DPVO_DIR


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000.0


def draw_points(frame, pts, color=(0, 255, 255), r=2):
    vis = frame.copy()
    h, w = vis.shape[:2]
    for x, y in pts:
        p = _pt((x, y), w, h)
        if p:
            cv2.circle(vis, p, r, color, -1)
    return vis


def export_pair(frame0, frame1, R, K, lut, pair_dir: Path, move_thresh=5.5):
    pair_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    h, w = frame1.shape[:2]

    cv2.imwrite(str(pair_dir / "00_frame_t0.png"), frame0)
    cv2.imwrite(str(pair_dir / "00_frame_t1.png"), frame1)

    # 1) gray + grid
    gray0, t_gray0 = timed(cv2.cvtColor, frame0, cv2.COLOR_BGR2GRAY)
    gray1, t_gray1 = timed(cv2.cvtColor, frame1, cv2.COLOR_BGR2GRAY)
    timings["01_gray_ms"] = t_gray0 + t_gray1

    pts, t_grid = timed(side_dense_grid, w, h)
    timings["01_grid_ms"] = t_grid
    grid_vis = draw_points(frame1, pts, (0, 255, 255), 2)
    # mark side bands
    x_side = int(0.32 * w)
    cv2.line(grid_vis, (x_side, 0), (x_side, h - 1), (0, 255, 0), 1)
    cv2.line(grid_vis, (w - x_side, 0), (w - x_side, h - 1), (0, 255, 0), 1)
    cv2.putText(grid_vis, f"grid n={len(pts)} (sides denser)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(pair_dir / "01_grid.png"), grid_vis)

    # 2) IMU predict + classify
    pred, t_pred = timed(project_points_by_R, pts, R, K)
    timings["02_imu_predict_ms"] = t_pred
    obs, t_lk = timed(lk_track, gray0, gray1, pts)
    obs, tracked, _err = obs
    timings["02_lk_track_ms"] = t_lk
    (labels, move_mask), t_cls = timed(classify_move, pts, pred, obs, tracked, move_thresh)
    timings["02_classify_ms"] = t_cls

    imu_vis = frame1.copy()
    for i, (x, y) in enumerate(pts):
        p0 = _pt((x, y), w, h)
        if not p0:
            continue
        lab = labels[i]
        col = (255, 0, 0) if lab == "move" else ((0, 0, 255) if lab == "fix" else (128, 128, 128))
        cv2.circle(imu_vis, p0, 2, col, -1)
        p1 = _pt(pred[i], w, h)
        if p1 and lab != "lost":
            cv2.arrowedLine(imu_vis, p0, p1, (0, 255, 255), 1, tipLength=0.25)
    cv2.putText(
        imu_vis,
        f"Fix={int((labels=='fix').sum())} Move={int(move_mask.sum())} Lost={int((labels=='lost').sum())}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )
    cv2.imwrite(str(pair_dir / "02_imu_predict.png"), imu_vis)

    # 3) densify + flow on move
    move_pts = obs[move_mask]
    t_dense0 = time.perf_counter()
    if len(move_pts) >= 3:
        dens = []
        for x, y in move_pts:
            for dx in (-6, 0, 6):
                for dy in (-6, 0, 6):
                    dens.append((x + dx, y + dy))
        dens = np.array(dens, dtype=np.float32)
        dens[:, 0] = np.clip(dens[:, 0], 0, w - 1)
        dens[:, 1] = np.clip(dens[:, 1], 0, h - 1)
        dens_obs, dens_ok, _ = lk_track(gray0, gray1, dens)
        dens_pred = project_points_by_R(dens, R, K)
        keep = []
        for i in range(len(dens)):
            if dens_ok[i] and np.linalg.norm(dens_obs[i] - dens_pred[i]) >= move_thresh:
                keep.append(dens_obs[i])
        if keep:
            move_pts = np.vstack([move_pts, np.array(keep)])
    timings["03_densify_flow_ms"] = (time.perf_counter() - t_dense0) * 1000.0

    flow_vis = frame1.copy()
    for p in move_pts:
        pp = _pt(p, w, h)
        if pp:
            cv2.circle(flow_vis, pp, 2, (255, 128, 0), -1)
    if len(move_pts):
        boxes, t_box = timed(cluster_move_bboxes, move_pts, w, h)
    else:
        boxes, t_box = [], 0.0
    timings["03_cluster_bbox_ms"] = t_box
    for b in boxes:
        x0, y0, x1, y1 = b
        cv2.rectangle(flow_vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.putText(flow_vis, f"move_pts={len(move_pts)} boxes={len(boxes)}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(pair_dir / "03_move_flow.png"), flow_vis)

    # 4-6 crops / mask / cutout / lut
    crops_info = []
    t_crop_sum = t_mask_sum = t_lut_sum = 0.0
    for ci, b in enumerate(boxes):
        x0, y0, x1, y1 = b
        t0 = time.perf_counter()
        crop = frame1[y0:y1, x0:x1].copy()
        t_crop_sum += (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(str(pair_dir / f"04_hand_crop_c{ci}.png"), crop)

        t0 = time.perf_counter()
        mask = color_mask_instrument(crop)
        t_mask_sum += (time.perf_counter() - t0) * 1000.0
        if mask is not None:
            overlay = crop.copy()
            overlay[mask > 0] = (0.35 * overlay[mask > 0] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
            cv2.imwrite(str(pair_dir / f"05_instrument_mask_c{ci}.png"), overlay)
            # RGBA cutout
            rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask
            cv2.imwrite(str(pair_dir / f"05_instrument_cutout_c{ci}.png"), rgba)
            cutout_ok = True
        else:
            cutout_ok = False

        t0 = time.perf_counter()
        m = match_instrument(crop, lut)
        t_lut_sum += (time.perf_counter() - t0) * 1000.0
        lut_vis = crop.copy()
        if m:
            cv2.putText(
                lut_vis,
                f"{m['name']} {m['score']:.2f}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        cv2.imwrite(str(pair_dir / f"06_lut_match_c{ci}.png"), lut_vis)
        crops_info.append(
            {
                "box": [int(x) for x in b],
                "lut": m,
                "cutout_ok": cutout_ok,
                "crop_wh": [int(crop.shape[1]), int(crop.shape[0])],
            }
        )

    timings["04_crop_ms"] = t_crop_sum
    timings["05_mask_cutout_ms"] = t_mask_sum
    timings["06_lut_match_ms"] = t_lut_sum
    timings["total_pair_ms"] = sum(v for k, v in timings.items() if k.endswith("_ms"))

    meta = {
        "n_grid": int(len(pts)),
        "n_move": int(move_mask.sum()),
        "n_fix": int((labels == "fix").sum()),
        "n_boxes": len(boxes),
        "crops": crops_info,
        "timings_ms": timings,
    }
    (pair_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=str, default="P03_04_02,P08_04_01")
    ap.add_argument("--imu-dir", type=str, default=str(IMU_DPVO_DIR))
    ap.add_argument("--out", type=str, default=str(OUT))
    ap.add_argument("--max-pairs", type=int, default=8)
    ap.add_argument("--stride-pairs", type=int, default=4)
    ap.add_argument("--start-pair", type=int, default=5, help="skip early idle pairs")
    args = ap.parse_args()

    lut = load_lut(LUT_DIR)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    all_timing = {}

    for tid in [x.strip() for x in args.ids.split(",") if x.strip()]:
        video = DATA / "videos" / f"{tid}.mp4"
        imu_path = Path(args.imu_dir) / f"{tid}.jsonl"
        if not video.exists() or not imu_path.exists():
            print(f"skip missing {tid}", flush=True)
            continue
        meta, imu = load_imu(imu_path)
        K = K_from_meta(meta)
        frames_idx = sorted(imu.keys())
        pairs = []
        for i in range(len(frames_idx) - 1):
            if (i % args.stride_pairs) == 0:
                pairs.append((frames_idx[i], frames_idx[i + 1]))
        pairs = pairs[args.start_pair : args.start_pair + args.max_pairs]

        need = set()
        for a, b in pairs:
            need.add(a)
            need.add(b)
        buf = {}
        cap = cv2.VideoCapture(str(video))
        idx = -1
        while need:
            ok, fr = cap.read()
            if not ok:
                break
            idx += 1
            if idx in need:
                buf[idx] = fr
                need.discard(idx)
        cap.release()

        vid_out = out_root / tid
        vid_out.mkdir(parents=True, exist_ok=True)
        pair_metas = []
        print(f"== {tid}: exporting {len(pairs)} pairs ==", flush=True)
        for a, b in pairs:
            if a not in buf or b not in buf:
                continue
            R = np.array(imu[b]["R"], dtype=np.float64).reshape(3, 3)
            pair_dir = vid_out / f"{a:06d}_{b:06d}"
            m = export_pair(buf[a], buf[b], R, K, lut, pair_dir)
            pair_metas.append({"pair": [a, b], **m})
            print(
                f"  {a}->{b}: boxes={m['n_boxes']} move={m['n_move']} "
                f"total={m['timings_ms']['total_pair_ms']:.1f}ms "
                f"cutouts={[c['cutout_ok'] for c in m['crops']]} "
                f"lut={[((c['lut'] or {}).get('name'), round((c['lut'] or {}).get('score', 0), 2)) for c in m['crops']]}",
                flush=True,
            )

        # aggregate timings
        keys = [
            "01_gray_ms",
            "01_grid_ms",
            "02_imu_predict_ms",
            "02_lk_track_ms",
            "02_classify_ms",
            "03_densify_flow_ms",
            "03_cluster_bbox_ms",
            "04_crop_ms",
            "05_mask_cutout_ms",
            "06_lut_match_ms",
            "total_pair_ms",
        ]
        agg = {}
        for k in keys:
            vals = [p["timings_ms"][k] for p in pair_metas if k in p["timings_ms"]]
            if vals:
                agg[k] = {
                    "mean_ms": float(np.mean(vals)),
                    "p50_ms": float(np.median(vals)),
                    "p90_ms": float(np.percentile(vals, 90)),
                    "sum_ms": float(np.sum(vals)),
                }
        n_cut = sum(1 for p in pair_metas for c in p["crops"] if c.get("cutout_ok"))
        n_crop = sum(len(p["crops"]) for p in pair_metas)
        n_lut = sum(1 for p in pair_metas for c in p["crops"] if c.get("lut") and c["lut"].get("score", 0) >= 0.35)
        summary = {
            "video": tid,
            "n_pairs": len(pair_metas),
            "n_hand_crops": n_crop,
            "n_instrument_cutouts": n_cut,
            "cutout_rate": n_cut / max(1, n_crop),
            "n_lut_hits_ge_0.35": n_lut,
            "timing_ms": agg,
            "pairs": pair_metas,
        }
        (vid_out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str))
        all_timing[tid] = {k: summary[k] for k in summary if k != "pairs"}
        print(json.dumps(all_timing[tid], indent=2), flush=True)

    (out_root / "ALL_TIMING.json").write_text(json.dumps(all_timing, indent=2))
    print("wrote", out_root / "ALL_TIMING.json", flush=True)
    print("PNG root:", out_root, flush=True)


if __name__ == "__main__":
    main()
