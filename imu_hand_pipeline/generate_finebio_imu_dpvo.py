#!/usr/bin/env python3
"""Generate FineBio pseudo-IMU with DPVO (NeurIPS'23 SOTA monocular VO).

DPVO estimates per-frame SE3 camera poses; we convert consecutive poses into
gyro (from relative rotation) + accel (from translation 2nd difference, up-to-scale).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from paths import CALIB_FILE, DATA, DPVO_ROOT, DPVO_WEIGHTS, IMU_DPVO_DIR, ROOT

OUT = IMU_DPVO_DIR

sys.path.insert(0, str(DPVO_ROOT))
os.environ.setdefault(
    "LD_LIBRARY_PATH",
    "/mnt/hdd/conda_envs/ea_env311/lib/python3.11/site-packages/torch/lib:"
    + os.environ.get("LD_LIBRARY_PATH", ""),
)

from dpvo.config import cfg  # noqa: E402
from dpvo.dpvo import DPVO  # noqa: E402
from dpvo.stream import video_stream  # noqa: E402
from multiprocessing import Process, Queue  # noqa: E402


def quat_c2w_to_R(qx, qy, qz, qw) -> np.ndarray:
    # lietorch / DPVO terminate poses: [x,y,z,qx,qy,qz,qw], camera-to-world
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) + 1e-12
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    R = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    return R


def R_to_rvec_deg(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    return (rvec.reshape(3) * 180.0 / math.pi).astype(np.float64)


@torch.no_grad()
def run_dpvo(video: Path, calib: Path, network: Path, config: Path, stride: int, skip: int, max_frames: int):
    cfg.merge_from_file(str(config))
    queue = Queue(maxsize=8)
    reader = Process(target=video_stream, args=(queue, str(video), str(calib), stride, skip))
    reader.start()
    slam = None
    n = 0
    H = W = None
    intr = None
    while True:
        (t, image, intrinsics) = queue.get()
        if t < 0:
            break
        if max_frames > 0 and n >= max_frames:
            break
        image_t = torch.from_numpy(image).permute(2, 0, 1).cuda()
        intrinsics_t = torch.from_numpy(intrinsics).cuda()
        if slam is None:
            _, H, W = image_t.shape
            slam = DPVO(cfg, str(network), ht=H, wd=W, viz=False)
            intr = intrinsics.copy()
        slam(t, image_t, intrinsics_t)
        n += 1
    reader.terminate()
    reader.join(timeout=2)
    (poses, tstamps) = slam.terminate()
    return poses, tstamps, intr, H, W


def poses_to_imu(poses: np.ndarray, tstamps: np.ndarray, meta: dict, stride: int, skip: int) -> list[dict]:
    """poses: [N,7] = x,y,z,qx,qy,qz,qw (c2w).

    DPVO video_stream timestamps are stream indices 0..N-1 (not seconds).
    Each stream step consumes `stride` raw frames; kept frame ≈ skip + (t+1)*stride - 1.
    """
    rows = []
    Rs = []
    ts = []
    fps = float(meta.get("fps", 30.0))
    dt_nom = float(stride) / max(fps, 1e-6)
    for i in range(len(poses)):
        x, y, z, qx, qy, qz, qw = poses[i]
        Rs.append(quat_c2w_to_R(qx, qy, qz, qw))
        ts.append(np.array([x, y, z], dtype=np.float64))
    for i in range(len(poses)):
        stream_t = int(tstamps[i]) if i < len(tstamps) else i
        frame_idx = int(skip + (stream_t + 1) * stride - 1)
        t_sec = frame_idx / max(fps, 1e-6)
        if i == 0:
            R_rel = np.eye(3)
            rvec = np.zeros(3)
            gyro = np.zeros(3)
            accel = np.zeros(3)
            dt = 0.0
            method = "dpvo_init"
        else:
            dt = dt_nom
            # image warp for static scene: R_rel = R_{t+1}^T R_t  (c2w convention)
            R_rel = Rs[i].T @ Rs[i - 1]
            rvec = R_to_rvec_deg(R_rel)
            gyro = rvec / dt
            if i >= 2:
                v1 = (ts[i - 1] - ts[i - 2]) / dt_nom
                v2 = (ts[i] - ts[i - 1]) / dt_nom
                accel = (v2 - v1) / dt_nom
            else:
                accel = np.zeros(3)
            method = "dpvo"
        rows.append(
            {
                "frame_idx": frame_idx,
                "t_sec": t_sec,
                "stream_t": stream_t,
                "R": R_rel.ravel().tolist(),
                "R_c2w": Rs[i].ravel().tolist(),
                "t_c2w": ts[i].tolist(),
                "quat_c2w_xyzw": poses[i, 3:7].tolist(),
                "rvec_deg": rvec.tolist(),
                "gyro_deg_s": gyro.tolist(),
                "accel_ups": accel.tolist(),
                "n_inliers": -1,
                "method": method,
                "dt": dt,
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=str, default="P01_01_01,P03_04_02,P08_04_01,P22_04_01")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=300, help="DPVO frames after stride")
    ap.add_argument("--calib", type=str, default=str(CALIB_FILE))
    ap.add_argument("--network", type=str, default=str(DPVO_WEIGHTS))
    ap.add_argument("--config", type=str, default=str(DPVO_ROOT / "config/default.yaml"))
    ap.add_argument("--out", type=str, default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in args.ids.split(",") if x.strip()]

    for i, tid in enumerate(ids, 1):
        video = DATA / "videos" / f"{tid}.mp4"
        outp = out_dir / f"{tid}.jsonl"
        if not video.exists():
            print(f"missing {video}", flush=True)
            continue
        if outp.exists() and outp.stat().st_size > 100:
            print(f"[{i}/{len(ids)}] skip existing {tid}", flush=True)
            continue
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        print(f"[{i}/{len(ids)}] DPVO {tid} ...", flush=True)
        poses, tstamps, intr, H, W = run_dpvo(
            video, Path(args.calib), Path(args.network), Path(args.config),
            args.stride, args.skip, args.max_frames,
        )
        poses = np.asarray(poses)
        tstamps = np.asarray(tstamps).reshape(-1)
        # Use FULL-RES K for downstream RGB pipeline (DPVO internally ran at 0.5x).
        fx, fy, cx, cy = 576.0, 576.0, w / 2.0, h / 2.0
        meta = {
            "video": str(video),
            "fps": fps,
            "width": w,
            "height": h,
            "K": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
            "method": "DPVO",
            "stride": args.stride,
            "skip": args.skip,
            "n": int(len(poses)),
            "dpvo_hw": [int(H), int(W)],
            "dpvo_intrinsics_half": [float(intr[0]), float(intr[1]), float(intr[2]), float(intr[3])],
        }
        rows = poses_to_imu(poses, tstamps, meta, stride=args.stride, skip=args.skip)
        with outp.open("w") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"  wrote {outp} n={len(rows)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
