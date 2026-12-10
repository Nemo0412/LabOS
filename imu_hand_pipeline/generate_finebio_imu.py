#!/usr/bin/env python3
"""Synthesize ego-IMU (rotation) for FineBio egocentric videos from RGB.

FineBio has no onboard IMU. We estimate inter-frame rotation with ORB + essential
matrix (fallback: affine from sparse LK flow), then write gyro-like signals.

Output per video: <out>/<trial_id>.jsonl with fields:
  frame_idx, t_sec, R (3x3 row-major), rvec_deg, gyro_deg_s, n_inliers, method
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from paths import DATA, IMU_ORB_DIR, ROOT

DEFAULT_OUT = IMU_ORB_DIR


def estimate_K(w: int, h: int, focal_ratio: float = 0.9) -> np.ndarray:
    f = focal_ratio * max(w, h)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], dtype=np.float64)


def rotmat_to_rvec_deg(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    return (rvec.reshape(3) * 180.0 / math.pi).astype(np.float64)


def estimate_R_essential(gray0, gray1, K, max_feat=1500):
    orb = cv2.ORB_create(nfeatures=max_feat, fastThreshold=12)
    k0, d0 = orb.detectAndCompute(gray0, None)
    k1, d1 = orb.detectAndCompute(gray1, None)
    if d0 is None or d1 is None or len(k0) < 12 or len(k1) < 12:
        return None, 0, "orb_fail"
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(d0, d1, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 12:
        return None, len(good), "few_matches"
    pts0 = np.float64([k0[m.queryIdx].pt for m in good])
    pts1 = np.float64([k1[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
    if E is None or mask is None:
        return None, 0, "E_fail"
    inl = int(mask.ravel().sum())
    if inl < 10:
        return None, inl, "few_inliers"
    _, R, t, mask_pose = cv2.recoverPose(E, pts0, pts1, K, mask=mask)
    return R.astype(np.float64), int(mask_pose.ravel().sum()), "essential"


def estimate_R_affine(gray0, gray1, K):
    """Fallback: LK flow on a center-biased grid → affine → approximate R via homography."""
    h, w = gray0.shape
    xs = np.linspace(int(0.2 * w), int(0.8 * w), 12)
    ys = np.linspace(int(0.2 * h), int(0.8 * h), 10)
    pts = np.array([(x, y) for y in ys for x in xs], dtype=np.float32).reshape(-1, 1, 2)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
        gray0, gray1, pts, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    st = st.reshape(-1).astype(bool)
    if st.sum() < 8:
        return np.eye(3), 0, "affine_fail"
    p0 = pts.reshape(-1, 2)[st]
    p1 = nxt.reshape(-1, 2)[st]
    A, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None:
        return np.eye(3), 0, "affine_fail"
    H = np.eye(3)
    H[:2, :] = A
    # H ≈ K R K^{-1} for pure rotation; solve R ≈ K^{-1} H K
    try:
        R = np.linalg.inv(K) @ H @ K
        # polar/orthonormalize
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        return R, int(inliers.sum()) if inliers is not None else int(st.sum()), "affine"
    except Exception:
        return np.eye(3), 0, "affine_fail"


def process_video(video_path: Path, out_path: Path, stride: int = 1, max_frames: int = 0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K = estimate_K(w, h)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prev_gray = None
    prev_idx = -1
    rows = []
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if stride > 1 and (idx % stride) != 0:
            continue
        if max_frames > 0 and len(rows) >= max_frames:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t_sec = idx / fps
        if prev_gray is None:
            rows.append(
                {
                    "frame_idx": idx,
                    "t_sec": t_sec,
                    "R": np.eye(3).ravel().tolist(),
                    "rvec_deg": [0.0, 0.0, 0.0],
                    "gyro_deg_s": [0.0, 0.0, 0.0],
                    "n_inliers": 0,
                    "method": "init",
                    "dt": 0.0,
                }
            )
            prev_gray, prev_idx = gray, idx
            continue

        dt = max(1e-3, (idx - prev_idx) / fps)
        R, nin, method = estimate_R_essential(prev_gray, gray, K)
        if R is None:
            R, nin, method = estimate_R_affine(prev_gray, gray, K)
        rvec = rotmat_to_rvec_deg(R)
        gyro = (rvec / dt).tolist()
        rows.append(
            {
                "frame_idx": idx,
                "t_sec": t_sec,
                "R": R.ravel().tolist(),
                "rvec_deg": rvec.tolist(),
                "gyro_deg_s": gyro,
                "n_inliers": int(nin),
                "method": method,
                "dt": dt,
            }
        )
        prev_gray, prev_idx = gray, idx

    cap.release()
    meta = {"video": str(video_path), "fps": fps, "width": w, "height": h, "K": K.ravel().tolist(), "n": len(rows)}
    with out_path.open("w") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=str, default=str(DATA / "videos"))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=8, help="0 = all videos")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=400, help="per-video frame cap after stride; 0=all")
    ap.add_argument("--ids", type=str, default="", help="comma trial ids, optional")
    args = ap.parse_args()

    vdir = Path(args.videos)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted(vdir.glob("*.mp4"))
    if args.ids.strip():
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        vids = [v for v in vids if v.stem in want]
    if args.limit > 0:
        vids = vids[: args.limit]

    print(f"generating IMU for {len(vids)} videos -> {out_dir}", flush=True)
    for i, vp in enumerate(vids, 1):
        outp = out_dir / f"{vp.stem}.jsonl"
        if outp.exists() and outp.stat().st_size > 100:
            print(f"[{i}/{len(vids)}] skip existing {vp.stem}", flush=True)
            continue
        meta = process_video(vp, outp, stride=args.stride, max_frames=args.max_frames)
        print(f"[{i}/{len(vids)}] {vp.stem}: frames={meta['n']} {meta['width']}x{meta['height']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
