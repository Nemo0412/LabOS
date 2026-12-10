#!/usr/bin/env python3
"""IMU-guided moving-point → optical-flow hand crop → instrument LUT match.

Method (user sketch):
1) Side-dense feature grid (hands usually on left/right).
2) IMU rotation predicts where each point should be at t+1: q̂ = π(K R K^{-1} p̃).
3) Compare predicted vs RGB/LK observation → Fix vs Move.
4) Track Move points with optical flow → hand/arm region → crop PNG.
5) Match crop against instrument LUT (template + color hist); optional tiny seg net hook.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from paths import DATA, IMU_ORB_DIR, LUT_DIR, OUT_DIR, ROOT

# Default IMU for pipeline CLI is ORB jsonl; DPVO strips use imu_dpvo via --imu-dir.
IMU_DIR = IMU_ORB_DIR


# -------------------- geometry / IMU --------------------

def K_from_meta(meta: dict) -> np.ndarray:
    if "K" in meta:
        return np.array(meta["K"], dtype=np.float64).reshape(3, 3)
    w, h = int(meta["width"]), int(meta["height"])
    f = 0.9 * max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def load_imu(path: Path) -> tuple[dict, dict[int, dict]]:
    lines = path.read_text().splitlines()
    meta = json.loads(lines[0])["_meta"]
    by_frame = {}
    for l in lines[1:]:
        r = json.loads(l)
        by_frame[int(r["frame_idx"])] = r
    return meta, by_frame


def project_points_by_R(pts_xy: np.ndarray, R: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Apply pure-rotation warp: q = π(K R K^{-1} p̃)."""
    n = len(pts_xy)
    ones = np.ones((n, 1), dtype=np.float64)
    p = np.concatenate([pts_xy.astype(np.float64), ones], axis=1)  # (N,3)
    Kinv = np.linalg.inv(K)
    q = (K @ (R @ (Kinv @ p.T))).T
    q = q[:, :2] / np.maximum(q[:, 2:3], 1e-8)
    return q


# -------------------- side-dense grid --------------------

def side_dense_grid(w: int, h: int, base_cols=18, base_rows=14, side_frac=0.34, side_mult=2.0, margin=0.02):
    """Full-frame grid covering instruments; left/right bands denser (hands prior)."""
    x0, x1 = int(margin * w), int((1 - margin) * w)
    y0, y1 = int(margin * h), int((1 - margin) * h)
    pts = []

    def add_band(xa, xb, cols, rows):
        xs = np.linspace(xa, xb, max(2, cols))
        ys = np.linspace(y0, y1, max(2, rows))
        for y in ys:
            for x in xs:
                pts.append((float(x), float(y)))

    side_w = int(side_frac * (x1 - x0))
    # left dense (hands)
    add_band(
        x0,
        x0 + side_w,
        max(8, int(base_cols * side_mult * 0.55)),
        max(10, int(base_rows * side_mult * 0.85)),
    )
    # center denser than before so pipettes/racks on bench are covered
    add_band(x0 + side_w, x1 - side_w, base_cols, base_rows)
    # right dense (hands)
    add_band(
        x1 - side_w,
        x1,
        max(8, int(base_cols * side_mult * 0.55)),
        max(10, int(base_rows * side_mult * 0.85)),
    )

    # unique / clip
    arr = np.array(pts, dtype=np.float32)
    arr[:, 0] = np.clip(arr[:, 0], 0, w - 1)
    arr[:, 1] = np.clip(arr[:, 1], 0, h - 1)
    keys = np.round(arr).astype(np.int32)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return arr[np.sort(idx)]


# -------------------- move detect + flow --------------------

def lk_track(gray0, gray1, pts):
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        gray0,
        gray1,
        p0,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    st = st.reshape(-1).astype(bool) if st is not None else np.zeros(len(pts), bool)
    err = err.reshape(-1) if err is not None else np.full(len(pts), 1e6)
    out = np.zeros_like(pts)
    out[st] = p1.reshape(-1, 2)[st]
    return out, st, err


def classify_move(pts, pred, obs, tracked, move_thresh_px=5.5, fix_agree_px=3.0):
    """Move if observed displacement disagrees with IMU prediction."""
    labels = np.array(["lost"] * len(pts), dtype=object)
    move_mask = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not tracked[i]:
            continue
        disagree = np.linalg.norm(obs[i] - pred[i])
        obs_disp = np.linalg.norm(obs[i] - pts[i])
        # residual vs IMU prediction: independent object motion
        if disagree >= move_thresh_px and obs_disp >= 2.0:
            labels[i] = "move"
            move_mask[i] = True
        else:
            labels[i] = "fix"
    return labels, move_mask


def bbox_from_points(pts, w, h, pad=48, min_size=96, max_frac=0.72):
    if len(pts) == 0:
        return None
    # wider percentiles + large pad so nearby instruments are inside the box
    x0, y0 = np.percentile(pts, 5, axis=0)
    x1, y1 = np.percentile(pts, 95, axis=0)
    # expand upward more (held instruments often above the hand)
    pad_x, pad_y_up, pad_y_dn = pad, int(pad * 1.35), pad
    x0 = int(max(0, x0 - pad_x))
    y0 = int(max(0, y0 - pad_y_up))
    x1 = int(min(w - 1, x1 + pad_x))
    y1 = int(min(h - 1, y1 + pad_y_dn))
    if (x1 - x0) < min_size or (y1 - y0) < min_size:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        x0 = max(0, cx - min_size // 2)
        y0 = max(0, cy - min_size // 2)
        x1 = min(w - 1, x0 + min_size)
        y1 = min(h - 1, y0 + min_size)
    if (x1 - x0) > max_frac * w or (y1 - y0) > max_frac * h:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        bw, bh = int(max_frac * w // 2), int(max_frac * h // 2)
        x0, x1 = max(0, cx - bw), min(w - 1, cx + bw)
        y0, y1 = max(0, cy - bh), min(h - 1, cy + bh)
    return (x0, y0, x1, y1)


def cluster_move_bboxes(move_pts, w, h, max_clusters=2):
    """Simple spatial clustering on x (left/right hands)."""
    if len(move_pts) < 3:
        b = bbox_from_points(move_pts, w, h)
        return [b] if b else []
    xs = move_pts[:, 0]
    # split by median gap / sides
    left = move_pts[xs < w * 0.5]
    right = move_pts[xs >= w * 0.5]
    boxes = []
    for group in (left, right):
        if len(group) >= 3:
            b = bbox_from_points(group, w, h)
            if b:
                boxes.append(b)
    if not boxes:
        b = bbox_from_points(move_pts, w, h)
        if b:
            boxes.append(b)
    # keep largest
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:max_clusters]


# -------------------- instrument LUT --------------------

def _hist_feat(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist


def build_default_lut(lut_dir: Path):
    """Create simple procedural instrument templates if LUT empty."""
    lut_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "pipette": ((80, 220), (40, 40, 40)),  # long dark
        "tube": ((70, 70), (220, 220, 230)),
        "tip_box": ((100, 100), (30, 120, 200)),
        "plate": ((120, 90), (200, 200, 210)),
    }
    meta = []
    for name, ((hh, ww), color) in specs.items():
        img = np.full((hh, ww, 3), 255, np.uint8)
        if name == "pipette":
            cv2.rectangle(img, (ww // 2 - 6, 5), (ww // 2 + 6, hh - 5), color, -1)
            cv2.circle(img, (ww // 2, 12), 10, (60, 60, 60), -1)
        elif name == "tube":
            cv2.rectangle(img, (ww // 2 - 12, 8), (ww // 2 + 12, hh - 8), color, -1)
            cv2.rectangle(img, (ww // 2 - 14, 8), (ww // 2 + 14, 18), (180, 180, 180), -1)
        elif name == "tip_box":
            cv2.rectangle(img, (5, 5), (ww - 5, hh - 5), color, -1)
            for r in range(3):
                for c in range(3):
                    cv2.circle(img, (20 + c * 28, 20 + r * 28), 6, (20, 20, 20), -1)
        else:
            cv2.rectangle(img, (5, 5), (ww - 5, hh - 5), color, -1)
            cv2.rectangle(img, (15, 15), (ww - 15, hh - 15), (160, 160, 160), 2)
        p = lut_dir / f"{name}.png"
        # transparent-ish: make white bg alpha via mask later; save BGR
        cv2.imwrite(str(p), img)
        meta.append({"name": name, "path": str(p)})
    (lut_dir / "lut_index.json").write_text(json.dumps(meta, indent=2))
    return load_lut(lut_dir)


def load_lut(lut_dir: Path):
    idx = lut_dir / "lut_index.json"
    if not idx.exists():
        return build_default_lut(lut_dir)
    meta = json.loads(idx.read_text())
    out = []
    for m in meta:
        img = cv2.imread(m["path"])
        if img is None:
            continue
        m = dict(m)
        m["img"] = img
        m["hist"] = _hist_feat(img)
        m["gray"] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out.append(m)
    if not out:
        # regenerate procedural defaults
        idx.unlink(missing_ok=True)
        return build_default_lut(lut_dir)
    return out


def match_instrument(crop_bgr: np.ndarray, lut: list[dict], min_score=0.35):
    if crop_bgr is None or crop_bgr.size == 0 or not lut:
        return None
    ch, cw = crop_bgr.shape[:2]
    crop_hist = _hist_feat(crop_bgr)
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    best = None
    for m in lut:
        # hist correlation
        hscore = float(cv2.compareHist(crop_hist.astype(np.float32), m["hist"].astype(np.float32), cv2.HISTCMP_CORREL))
        # multi-scale template
        tg = m["gray"]
        th, tw = tg.shape[:2]
        tscore = -1.0
        for scale in (0.4, 0.6, 0.8, 1.0, 1.2):
            nw, nh = int(tw * scale), int(th * scale)
            if nw < 8 or nh < 8 or nw >= cw or nh >= ch:
                continue
            templ = cv2.resize(tg, (nw, nh))
            res = cv2.matchTemplate(crop_gray, templ, cv2.TM_CCOEFF_NORMED)
            tscore = max(tscore, float(res.max()))
        score = 0.45 * max(hscore, 0.0) + 0.55 * max(tscore, 0.0)
        if best is None or score > best["score"]:
            best = {"name": m["name"], "score": score, "hist": hscore, "template": tscore}
    if best and best["score"] >= min_score:
        return best
    return best  # still return best even if low, caller can threshold


def color_mask_instrument(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Lightweight 'small network' substitute: HSV + morphology instrument mask."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # plastic / metal / tip-ish: low-sat dark OR blue-ish boxes OR bright plastic
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 80, 90))
    blue = cv2.inRange(hsv, (90, 40, 40), (130, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 180), (180, 40, 255))
    mask = cv2.bitwise_or(dark, blue)
    mask = cv2.bitwise_or(mask, white)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    # keep largest blob
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    if stats[i, cv2.CC_STAT_AREA] < 80:
        return None
    out = np.zeros_like(mask)
    out[labels == i] = 255
    return out


# -------------------- viz / run --------------------

def _pt(xy, w, h):
    x = int(np.clip(float(xy[0]), 0, w - 1))
    y = int(np.clip(float(xy[1]), 0, h - 1))
    if not np.isfinite(xy[0]) or not np.isfinite(xy[1]):
        return None
    return (x, y)


def draw_debug(frame, pts, labels, pred, boxes, match_info):
    vis = frame.copy()
    h, w = vis.shape[:2]
    for i, (x, y) in enumerate(pts):
        lab = labels[i]
        if lab == "move":
            color = (255, 0, 0)
        elif lab == "fix":
            color = (0, 0, 255)
        else:
            color = (120, 120, 120)
        p0 = _pt((x, y), w, h)
        if p0 is None:
            continue
        cv2.circle(vis, p0, 2, color, -1)
        if lab == "move":
            p1 = _pt(pred[i], w, h)
            if p1 is not None:
                cv2.arrowedLine(vis, p0, p1, (0, 255, 255), 1, tipLength=0.3)
    for b in boxes:
        x0, y0, x1, y1 = b
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if match_info:
        txt = f"{match_info.get('name','?')} {match_info.get('score',0):.2f}"
        cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return vis


def process_pair(frame0, frame1, R, K, lut, move_thresh=3.5):
    h, w = frame0.shape[:2]
    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    pts = side_dense_grid(w, h)
    pred = project_points_by_R(pts, R, K)
    obs, tracked, _ = lk_track(gray0, gray1, pts)
    labels, move_mask = classify_move(pts, pred, obs, tracked, move_thresh_px=move_thresh)
    move_pts = obs[move_mask]
    # also refine: continue LK only on move seeds for a denser cloud
    if len(move_pts) >= 3:
        # densify around move points
        dens = []
        for x, y in move_pts:
            for dx in (-6, 0, 6):
                for dy in (-6, 0, 6):
                    dens.append((x + dx, y + dy))
        dens = np.array(dens, dtype=np.float32)
        dens[:, 0] = np.clip(dens[:, 0], 0, w - 1)
        dens[:, 1] = np.clip(dens[:, 1], 0, h - 1)
        dens_obs, dens_ok, _ = lk_track(gray0, gray1, dens)
        # keep points that moved more than IMU would suggest locally
        dens_pred = project_points_by_R(dens, R, K)
        keep = []
        for i in range(len(dens)):
            if not dens_ok[i]:
                continue
            if np.linalg.norm(dens_obs[i] - dens_pred[i]) >= move_thresh:
                keep.append(dens_obs[i])
        if keep:
            move_pts = np.vstack([move_pts, np.array(keep)])

    boxes = cluster_move_bboxes(move_pts, w, h) if len(move_pts) else []
    crops = []
    matches = []
    masks = []
    for b in boxes:
        x0, y0, x1, y1 = b
        crop = frame1[y0:y1, x0:x1].copy()
        m = match_instrument(crop, lut)
        mask = color_mask_instrument(crop)
        crops.append(crop)
        matches.append(m)
        masks.append(mask)
    return {
        "pts": pts,
        "pred": pred,
        "obs": obs,
        "labels": labels,
        "move_pts": move_pts,
        "boxes": boxes,
        "crops": crops,
        "matches": matches,
        "masks": masks,
        "n_move": int(move_mask.sum()),
        "n_fix": int((labels == "fix").sum()),
    }


def run_video(video_path: Path, imu_path: Path, out_dir: Path, lut, max_pairs=40, stride_pairs=3, save_every=1):
    meta, imu = load_imu(imu_path)
    K = K_from_meta(meta)
    cap = cv2.VideoCapture(str(video_path))
    frames_idx = sorted(imu.keys())
    # use consecutive IMU entries as pairs
    pairs = []
    for i in range(len(frames_idx) - 1):
        a, b = frames_idx[i], frames_idx[i + 1]
        if (i % stride_pairs) == 0:
            pairs.append((a, b))
    pairs = pairs[:max_pairs]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "crops").mkdir(exist_ok=True)
    (out_dir / "viz").mkdir(exist_ok=True)
    (out_dir / "masks").mkdir(exist_ok=True)

    results = []
    # index frames we need
    need = set()
    for a, b in pairs:
        need.add(a)
        need.add(b)
    buf = {}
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

    for pi, (a, b) in enumerate(pairs):
        if a not in buf or b not in buf:
            continue
        R = np.array(imu[b]["R"], dtype=np.float64).reshape(3, 3)
        # R is rotation from a→b already estimated between consecutive sampled frames
        out = process_pair(buf[a], buf[b], R, K, lut)
        rec = {
            "pair": [a, b],
            "t_sec": imu[b]["t_sec"],
            "n_move": out["n_move"],
            "n_fix": out["n_fix"],
            "boxes": out["boxes"],
            "matches": out["matches"],
            "imu_method": imu[b].get("method"),
        }
        results.append(rec)
        if (pi % save_every) == 0:
            vis = draw_debug(buf[b], out["pts"], out["labels"], out["pred"], out["boxes"], out["matches"][0] if out["matches"] else None)
            cv2.imwrite(str(out_dir / "viz" / f"{a:06d}_{b:06d}.jpg"), vis)
            for ci, crop in enumerate(out["crops"]):
                name = (out["matches"][ci] or {}).get("name", "unk")
                score = (out["matches"][ci] or {}).get("score", 0.0)
                cv2.imwrite(str(out_dir / "crops" / f"{a:06d}_{b:06d}_c{ci}_{name}_{score:.2f}.png"), crop)
                if out["masks"][ci] is not None:
                    # save masked RGBA-like: crop with green overlay
                    overlay = crop.copy()
                    m = out["masks"][ci]
                    overlay[m > 0] = (0.4 * overlay[m > 0] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
                    cv2.imwrite(str(out_dir / "masks" / f"{a:06d}_{b:06d}_c{ci}.png"), overlay)

    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
    # summary
    n_box = sum(1 for r in results if r["boxes"])
    hit = 0
    names = defaultdict(int)
    for r in results:
        for m in r["matches"]:
            if m and m.get("score", 0) >= 0.35:
                hit += 1
                names[m["name"]] += 1
    summary = {
        "video": str(video_path),
        "n_pairs": len(results),
        "pairs_with_box": n_box,
        "box_rate": n_box / max(1, len(results)),
        "instrument_hits_ge_0.35": hit,
        "name_counts": dict(names),
        "mean_move_pts": float(np.mean([r["n_move"] for r in results])) if results else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=str, default="P01_01_01,P03_04_02,P08_04_01,P22_04_01")
    ap.add_argument("--max-pairs", type=int, default=40)
    ap.add_argument("--stride-pairs", type=int, default=2)
    ap.add_argument("--imu-dir", type=str, default=str(IMU_DIR))
    ap.add_argument("--out", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    imu_dir = Path(args.imu_dir)
    lut = load_lut(LUT_DIR)
    print(f"IMU dir: {imu_dir}", flush=True)
    print(f"LUT instruments: {[m['name'] for m in lut]}", flush=True)
    ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    all_sum = {}
    for tid in ids:
        vp = DATA / "videos" / f"{tid}.mp4"
        ip = imu_dir / f"{tid}.jsonl"
        if not vp.exists():
            print(f"missing video {tid}", flush=True)
            continue
        if not ip.exists():
            print(f"missing IMU {tid} — run generate_finebio_imu.py first", flush=True)
            continue
        od = Path(args.out) / tid
        print(f"== {tid} ==", flush=True)
        s = run_video(vp, ip, od, lut, max_pairs=args.max_pairs, stride_pairs=args.stride_pairs)
        all_sum[tid] = s
        print(json.dumps(s, indent=2), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "ALL_summary.json").write_text(json.dumps(all_sum, indent=2))
    print("wrote", Path(args.out) / "ALL_summary.json", flush=True)


if __name__ == "__main__":
    main()
