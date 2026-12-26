#!/usr/bin/env python3
"""Initial Object Detection + IMU/VIO Bounding-Box Propagation + Classical Hand-Object Overlap.

Pipeline:
  1. Load initial object detections from keyframe 0 (produced once by detect_objects_keyframe.py;
     NO object detection runs on subsequent frames).
  2. Use Aria Gen2 calibration (FISHEYE624 + T_Device_Camera + T_Device_Imu) with IMU/VIO poses
     to propagate every detected object's 2D bounding box across all subsequent frames:
       - `vio_imu` (default): 6-DoF SE(3) IMU-fused VIO pose + auto-triangulated per-object depth.
       - `gyro`: pure 3-DoF 800 Hz gyroscope integration from imu_left.csv.
  3. Run the repo's classical hand tracker (HandPoints + HeldObjects) enhanced with gray-world
     white balance and exact FISHEYE624 IMU head-motion compensation.
  4. Match each classical hand box / grasp box against IMU-propagated object boxes by 2D overlap
     (+ optional carry latching when HeldObjects indicates the object is moving with the hand).
  5. Export an annotated H.264 MP4 video + per-frame JSONL log + summary JSON.

Usage:
  python imu_object_hand_tracker.py \
      --vrs "/path/to/recording.vrs" \
      --ego-dir "/path/to/ego" \
      --dets "/path/to/dets_f400.json" \
      --start-frame 400 --duration 60 \
      --out-video "/path/to/out.mp4"
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from projectaria_tools.core import data_provider
from scipy.spatial.transform import Rotation

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from hand_points import HandPoints, K3
from held_object import HeldObjects, _box


# -------------------- geometry & FISHEYE624 --------------------

class Fisheye624Camera:
    """Fast vectorized FISHEYE624 projection matching projectaria_tools, with exact unproject cache."""

    def __init__(self, rgb_cal, video_w: int, video_h: int):
        self.rgb_cal = rgb_cal
        self.raw_w, self.raw_h = [int(v) for v in rgb_cal.get_image_size()]
        self.vid_w, self.vid_h = video_w, video_h
        self.sx = self.raw_w / float(video_w)
        self.sy = self.raw_h / float(video_h)
        p = np.asarray(rgb_cal.get_projection_params(), dtype=np.float64)
        self.f, self.cx, self.cy = p[0], p[1], p[2]
        self.k = p[3:9]   # radial k0..k5
        self.p = p[9:11]  # tangential p0, p1
        self.s = p[11:15] # thin prism s0..s3

    def unproject_vid(self, u: float, v: float) -> np.ndarray | None:
        ray = self.rgb_cal.unproject(np.array([u * self.sx, v * self.sy], dtype=np.float64))
        if ray is None:
            return None
        return np.asarray(ray, dtype=np.float64)

    def project_vid_batch(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized FISHEYE624 projection from 3D camera points (N, 3) -> video pixels (N, 2) + valid mask."""
        x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
        r_xy = np.hypot(x, y)
        valid = z > 1e-4
        theta = np.arctan2(r_xy, np.maximum(z, 1e-9))
        # Keep inside reasonable fisheye FOV (~100 deg half-angle)
        valid &= theta < 1.70
        t2 = theta * theta
        # Radial polynomial: theta_d = theta * (1 + k0*t^2 + k1*t^4 + ... + k5*t^12)
        k = self.k
        theta_d = theta * (
            1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * (k[3] + t2 * (k[4] + t2 * k[5])))))
        )
        scale = np.where(r_xy > 1e-9, theta_d / np.maximum(r_xy, 1e-9), 1.0)
        xr = x * scale
        yr = y * scale
        r2 = xr * xr + yr * yr
        r4 = r2 * r2
        p0, p1 = self.p
        s0, s1, s2, s3 = self.s
        # Tangential + thin prism distortion (Project Aria Fisheye624)
        dx = p0 * (2.0 * xr * xr + r2) + 2.0 * p1 * xr * yr + s0 * r2 + s1 * r4
        dy = 2.0 * p0 * xr * yr + p1 * (2.0 * yr * yr + r2) + s2 * r2 + s3 * r4
        u_raw = self.f * (xr + dx) + self.cx
        v_raw = self.f * (yr + dy) + self.cy
        u_vid = u_raw / self.sx
        v_vid = v_raw / self.sy
        valid &= np.isfinite(u_vid) & np.isfinite(v_vid)
        return np.stack([u_vid, v_vid], axis=-1), valid


def load_sensors(vrs_path: Path, ego_dir: Path):
    """Load Aria Gen2 calibration, RGB frame timestamps, 800Hz IMU gyro, and VIO 6-DoF poses."""
    p = data_provider.create_vrs_data_provider(str(vrs_path))
    calib = p.get_device_calibration()
    rgb_cal = calib.get_camera_calib("camera-rgb")
    T_D_C = rgb_cal.get_transform_device_camera().to_matrix()
    T_D_I = calib.get_imu_calib("imu-left").get_transform_device_imu().to_matrix()
    T_I_C = np.linalg.inv(T_D_I) @ T_D_C
    R_C_I = np.linalg.inv(T_I_C)[:3, :3]

    rgb_t = np.array([float(r["t"]) for r in csv.DictReader(open(ego_dir / "rgb_frames.csv"))], dtype=np.float64)

    imu_rows = list(csv.DictReader(open(ego_dir / "imu_left.csv")))
    imu_t = np.array([float(r["t"]) for r in imu_rows], dtype=np.float64)
    imu_g = np.array([[float(r["gx"]), float(r["gy"]), float(r["gz"])] for r in imu_rows], dtype=np.float64)
    gnorm = np.linalg.norm(imu_g, axis=1)
    gyro_bias = imu_g[gnorm < np.percentile(gnorm, 5)].mean(axis=0)

    vio_rows = list(csv.DictReader(open(ego_dir / "vio.csv")))
    vio_t = np.array([float(r["t"]) for r in vio_rows], dtype=np.float64)
    vio_T_W_C = []
    for r in vio_rows:
        T_W_I = np.eye(4, dtype=np.float64)
        T_W_I[:3, :3] = Rotation.from_quat(
            [float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]
        ).as_matrix()
        T_W_I[:3, 3] = [float(r["tx"]), float(r["ty"]), float(r["tz"])]
        vio_T_W_C.append(T_W_I @ T_I_C)
    vio_T_W_C = np.stack(vio_T_W_C, axis=0)

    return dict(
        rgb_cal=rgb_cal,
        T_I_C=T_I_C,
        R_C_I=R_C_I,
        rgb_t=rgb_t,
        imu_t=imu_t,
        imu_g=imu_g,
        gyro_bias=gyro_bias,
        vio_t=vio_t,
        vio_T_W_C=vio_T_W_C,
    )


def integrate_gyro_R_C1_C0(sensors: dict, t0: float, t1: float) -> np.ndarray:
    """Integrate 800Hz IMU gyro over [t0, t1] -> R_C1_C0 mapping vectors in C0 into C1."""
    imu_t, imu_g, bias, R_C_I = sensors["imu_t"], sensors["imu_g"], sensors["gyro_bias"], sensors["R_C_I"]
    i0 = int(np.searchsorted(imu_t, t0))
    i1 = int(np.searchsorted(imu_t, t1))
    R_I0_I1 = np.eye(3, dtype=np.float64)
    for k in range(max(0, i0), min(len(imu_t) - 1, i1)):
        dt = imu_t[k + 1] - imu_t[k]
        w = 0.5 * (imu_g[k] + imu_g[k + 1]) - bias
        R_I0_I1 = R_I0_I1 @ Rotation.from_rotvec(w * dt).as_matrix()
    return R_C_I @ R_I0_I1.T @ R_C_I.T


def interp_T_W_C(sensors: dict, t: float) -> np.ndarray:
    """Interpolate 6-DoF VIO camera pose T_W_C at timestamp t."""
    vio_t, poses = sensors["vio_t"], sensors["vio_T_W_C"]
    i = int(np.searchsorted(vio_t, t))
    if i <= 0:
        return poses[0].copy()
    if i >= len(vio_t):
        return poses[-1].copy()
    t0, t1 = vio_t[i - 1], vio_t[i]
    a = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
    T0, T1 = poses[i - 1], poses[i]
    R0, R1 = T0[:3, :3], T1[:3, :3]
    drot = Rotation.from_matrix(R0.T @ R1).as_rotvec()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R0 @ Rotation.from_rotvec(a * drot).as_matrix()
    T[:3, 3] = (1.0 - a) * T0[:3, 3] + a * T1[:3, 3]
    return T


# -------------------- automatic per-object depth triangulation --------------------

def triangulate_two_view(ray0: np.ndarray, ray1: np.ndarray, T_C1_C0: np.ndarray) -> tuple[float, float] | None:
    """Linear ray triangulation: returns (z0, reproj_angle_rad) in camera 0 frame."""
    d0 = ray0 / np.linalg.norm(ray0)
    R = T_C1_C0[:3, :3]
    t = T_C1_C0[:3, 3]
    d1_in_0 = R.T @ (ray1 / np.linalg.norm(ray1))
    # Camera 1 center in camera 0 frame: C1_in_0 = -R.T @ t
    b = -R.T @ t
    # Minimize || s0 * d0 - (b + s1 * d1_in_0) ||^2
    A = np.column_stack([d0, -d1_in_0])
    det = np.linalg.det(A.T @ A)
    if abs(det) < 1e-8:
        return None
    s, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    s0, s1 = float(s[0]), float(s[1])
    if s0 <= 0.15 or s1 <= 0.15:
        return None
    p0 = s0 * d0
    p1 = b + s1 * d1_in_0
    gap = float(np.linalg.norm(p0 - p1))
    # Require rays to intersect tightly (within 2.5 cm)
    if gap > 0.025:
        return None
    z0 = float(0.5 * (p0[2] + p1[2]))
    return z0, gap


def estimate_object_depths(
    video_path: Path,
    start_frame: int,
    objects: list[dict],
    cam: Fisheye624Camera,
    sensors: dict,
    horizon: int = 80,
    default_depth: float = 0.65,
) -> dict[int, float]:
    """Automatically triangulate each detected object's metric depth using KLT flow + VIO baseline."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_gray = []
    for _ in range(horizon):
        ok, fr = cap.read()
        if not ok:
            break
        frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames_gray) < 5:
        return {o["id"]: default_depth for o in objects}

    g0 = frames_gray[0]
    T_W_C0 = interp_T_W_C(sensors, sensors["rgb_t"][start_frame])

    # Sample Shi-Tomasi corners inside each object's initial box
    all_pts = []
    pt_obj_ids = []
    for o in objects:
        x0, y0, x1, y1 = [int(round(v)) for v in o["box"]]
        roi = g0[max(0, y0):min(g0.shape[0], y1), max(0, x0):min(g0.shape[1], x1)]
        if roi.size == 0:
            continue
        corners = cv2.goodFeaturesToTrack(roi, maxCorners=35, qualityLevel=0.01, minDistance=5)
        if corners is None:
            continue
        pts = corners.reshape(-1, 2) + np.array([max(0, x0), max(0, y0)], dtype=np.float32)
        all_pts.append(pts)
        pt_obj_ids.extend([o["id"]] * len(pts))

    if not all_pts:
        return {o["id"]: default_depth for o in objects}

    pts0 = np.vstack(all_pts).astype(np.float32)
    pt_obj_ids = np.array(pt_obj_ids, dtype=np.int32)
    rays0 = [cam.unproject_vid(float(u), float(v)) for u, v in pts0]

    # Track corners forward with forward-backward LK check
    cur_pts = pts0.copy()
    alive = np.array([r is not None for r in rays0], dtype=bool)
    depth_samples: dict[int, list[float]] = {o["id"]: [] for o in objects}
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    for k in range(1, len(frames_gray)):
        if not alive.any():
            break
        p_in = cur_pts[alive].reshape(-1, 1, 2)
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(frames_gray[k - 1], frames_gray[k], p_in, None, **lk)
        pb, s2, _ = cv2.calcOpticalFlowPyrLK(frames_gray[k], frames_gray[k - 1], p1, None, **lk)
        fb_err = np.linalg.norm((pb - p_in).reshape(-1, 2), axis=1)
        ok = s1.ravel().astype(bool) & s2.ravel().astype(bool) & (fb_err < 1.0)
        idx_alive = np.nonzero(alive)[0]
        cur_pts[idx_alive[ok]] = p1.reshape(-1, 2)[ok]
        alive[idx_alive[~ok]] = False

        # Triangulate when camera translation baseline >= 5 cm
        T_W_Ck = interp_T_W_C(sensors, sensors["rgb_t"][start_frame + k])
        T_Ck_C0 = np.linalg.inv(T_W_Ck) @ T_W_C0
        baseline = float(np.linalg.norm(T_Ck_C0[:3, 3]))
        if baseline >= 0.05 and (k % 3 == 0):
            for j in np.nonzero(alive)[0]:
                r1 = cam.unproject_vid(float(cur_pts[j, 0]), float(cur_pts[j, 1]))
                if r1 is None:
                    continue
                res = triangulate_two_view(rays0[j], r1, T_Ck_C0)
                if res is not None:
                    z0, _ = res
                    if 0.30 <= z0 <= 1.80:
                        depth_samples[int(pt_obj_ids[j])].append(z0)

    depths: dict[int, float] = {}
    for o in objects:
        s = depth_samples[o["id"]]
        if len(s) >= 8:
            z_med = float(np.median(s))
            if o["label"] == "monitor":
                # Monitor sits behind the keyboard/bench; screen interior has low texture
                z_med = max(z_med, 0.80)
            depths[o["id"]] = float(np.clip(z_med, 0.38, 1.50))
        else:
            # Sensible geometric prior based on vertical position on bench if object moved immediately
            cy = 0.5 * (o["box"][1] + o["box"][3]) / cam.vid_h
            depths[o["id"]] = float(np.clip(0.95 - 0.50 * cy, 0.45, 0.90))
    return depths


# -------------------- IMU-guided box projection --------------------

def build_object_3d_anchors(objects: list[dict], depths: dict[int, float], cam: Fisheye624Camera) -> dict[int, np.ndarray]:
    """Lift each initial 2D box's perimeter into 32 clockwise-ordered 3D points (M, 3) in camera-0 frame.
    Corner indices in the 32-point ring are [0 (TL), 8 (TR), 16 (BR), 24 (BL)].
    """
    anchors = {}
    for o in objects:
        x0, y0, x1, y1 = o["box"]
        z = depths[o["id"]]
        xs = np.linspace(x0, x1, 9)
        ys = np.linspace(y0, y1, 9)
        # Strictly clockwise perimeter ring (32 pts): top L->R, right T->B, bottom R->L, left B->T
        pts2d = (
            [(x, y0) for x in xs]
            + [(x1, y) for y in ys[1:]]
            + [(x, y1) for x in xs[-2::-1]]
            + [(x0, y) for y in ys[-2:0:-1]]
        )
        pts3d = []
        for u, v in pts2d:
            ray = cam.unproject_vid(float(u), float(v))
            if ray is not None and ray[2] > 1e-4:
                pts3d.append(ray * (z / ray[2]))
            else:
                pts3d.append(np.array([np.nan, np.nan, np.nan], dtype=np.float64))
        anchors[o["id"]] = np.asarray(pts3d, dtype=np.float64)
    return anchors


def project_anchors_to_poly_and_box(
    pts3d_C0: np.ndarray,
    T_Ct_C0: np.ndarray,
    cam: Fisheye624Camera,
    pure_rotation: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[float]] | None:
    """Return (poly_uv [K,2], corners_uv [C,2], aabb [x0,y0,x1,y1]) in current frame."""
    finite = np.isfinite(pts3d_C0).all(axis=1)
    if finite.sum() < 4:
        return None
    R = T_Ct_C0[:3, :3]
    pts_Ct = np.full_like(pts3d_C0, np.nan)
    if pure_rotation:
        pts_Ct[finite] = pts3d_C0[finite] @ R.T
    else:
        pts_Ct[finite] = pts3d_C0[finite] @ R.T + T_Ct_C0[:3, 3]
    uv_all = np.full((len(pts3d_C0), 2), np.nan, dtype=np.float64)
    valid_all = np.zeros(len(pts3d_C0), dtype=bool)
    uv_f, ok_f = cam.project_vid_batch(pts_Ct[finite])
    idx_f = np.nonzero(finite)[0]
    uv_all[idx_f] = uv_f
    valid_all[idx_f] = ok_f
    if valid_all.sum() < 4:
        return None
    uv = uv_all[valid_all]
    nx0, ny0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    nx1, ny1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    if nx1 < 0 or ny1 < 0 or nx0 >= cam.vid_w or ny0 >= cam.vid_h:
        return None
    nx0 = float(np.clip(nx0, 0, cam.vid_w - 1))
    ny0 = float(np.clip(ny0, 0, cam.vid_h - 1))
    nx1 = float(np.clip(nx1, 0, cam.vid_w - 1))
    ny1 = float(np.clip(ny1, 0, cam.vid_h - 1))
    if (nx1 - nx0) < 8 or (ny1 - ny0) < 8:
        return None
    # Extract the 4 original corner projections (indices 0, 8, 16, 24) if valid
    corner_idx = [i for i in (0, 8, 16, 24) if i < len(valid_all) and valid_all[i]]
    corners_uv = uv_all[corner_idx] if corner_idx else np.zeros((0, 2), dtype=np.float64)
    return uv, corners_uv, [nx0, ny0, nx1, ny1]


def project_anchors_to_box(
    pts3d_C0: np.ndarray,
    T_Ct_C0: np.ndarray,
    cam: Fisheye624Camera,
    pure_rotation: bool = False,
) -> list[float] | None:
    res = project_anchors_to_poly_and_box(pts3d_C0, T_Ct_C0, cam, pure_rotation=pure_rotation)
    return res[2] if res is not None else None


# -------------------- IMU-guided classical HandPoints --------------------

def white_balance_gray_world(bgr: np.ndarray) -> np.ndarray:
    """Gray-world white balance on non-vignette pixels so warm fluorescent lighting doesn't tint white coats."""
    m = bgr.max(axis=2) > 30
    if m.sum() < 100:
        return bgr
    means = bgr[m].mean(axis=0)
    scale = means.mean() / np.maximum(means, 1.0)
    return np.clip(bgr.astype(np.float32) * scale[None, None, :], 0, 255).astype(np.uint8)


class FisheyeIMUHandPoints(HandPoints):
    """Repo's classical HandPoints with vectorized FISHEYE624 IMU warping & monitor screen guard."""

    def __init__(self, cam: Fisheye624Camera, **kw):
        super().__init__(**kw)
        self.cam = cam
        # Exclude near-neutral warm/white sleeves after white balance (Y>=110, chroma<=13)
        by, bc, _ = self.c["bits"]
        ii = np.arange(self.nb)
        YY = ((ii >> (2 * bc)) << (8 - by)) + (1 << (7 - by))
        cr = (((ii >> bc) & ((1 << bc) - 1)) << (8 - bc)) + (1 << (7 - bc))
        cb = ((ii & ((1 << bc) - 1)) << (8 - bc)) + (1 << (7 - bc))
        self.never |= (YY >= 110) & (np.hypot(cr - 128, cb - 128) <= 13)

        # Precompute 3D unit rays for every pixel on the 160x120 working grid
        self.rays_work = np.zeros((self.h, self.w, 3), dtype=np.float64)
        self.valid_work = np.zeros((self.h, self.w), dtype=bool)
        for y in range(self.h):
            for x in range(self.w):
                u_vid = (x * self.c["step"] + self.o) * (cam.vid_w / 640.0)
                v_vid = (y * self.c["step"] + self.o) * (cam.vid_h / 480.0)
                ray = cam.unproject_vid(u_vid, v_vid)
                if ray is not None:
                    self.rays_work[y, x] = ray / np.linalg.norm(ray)
                    self.valid_work[y, x] = True
        self.flat_valid_idx = np.nonzero(self.valid_work.ravel())[0]
        self.flat_rays = self.rays_work.reshape(-1, 3)[self.flat_valid_idx]

    def warp_prev_by_imu(self, g0: np.ndarray, R_C0_C1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized FISHEYE624 IMU warp of grey frame g0 into frame 1 (160x120, <1 ms)."""
        r0 = self.flat_rays @ R_C0_C1.T
        uv_vid, ok = self.cam.project_vid_batch(r0)
        mx = np.full(self.h * self.w, -1.0, dtype=np.float32)
        my = np.full(self.h * self.w, -1.0, dtype=np.float32)
        # Convert video pixels (1280x960) -> working grid pixels (160x120)
        sx = (self.cam.vid_w / 640.0) * self.c["step"]
        sy = (self.cam.vid_h / 480.0) * self.c["step"]
        ox = (self.cam.vid_w / 640.0) * self.o
        oy = (self.cam.vid_h / 480.0) * self.o
        u_w = (uv_vid[ok, 0] - ox) / sx
        v_w = (uv_vid[ok, 1] - oy) / sy
        good_idx = self.flat_valid_idx[ok]
        mx[good_idx] = u_w.astype(np.float32)
        my[good_idx] = v_w.astype(np.float32)
        mx = mx.reshape(self.h, self.w)
        my = my.reshape(self.h, self.w)
        warped = cv2.remap(
            cv2.GaussianBlur(g0, (3, 3), 0),
            mx,
            my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid = (mx >= 1) & (mx < self.w - 2) & (my >= 1) & (my < self.h - 2) & self.valid_work
        return warped, valid

    def step_imu(
        self,
        frame_bgr_640: np.ndarray,
        R_C0_C1: np.ndarray | None = None,
        monitor_box_vid: list[float] | None = None,
    ) -> list[dict]:
        c = self.c
        self.t += 1
        wb = white_balance_gray_world(frame_bgr_640)
        small = wb[self.o::c["step"], self.o::c["step"]]
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.grey = (self.grey + [g])[-(c["gap"] + 1):]
        x = self.colour_bin(small)

        # Build working-size mask of the IMU-tracked backlit monitor screen (if present)
        mon_mask = np.zeros((self.h, self.w), dtype=bool)
        if monitor_box_vid is not None:
            sx = self.w / float(self.cam.vid_w)
            sy = self.h / float(self.cam.vid_h)
            pad = 4
            mx0 = max(0, int(round(monitor_box_vid[0] * sx)) - pad)
            my0 = max(0, int(round(monitor_box_vid[1] * sy)) - pad)
            mx1 = min(self.w, int(round(monitor_box_vid[2] * sx)) + pad)
            my1 = min(self.h, int(round(monitor_box_vid[3] * sy)) + pad)
            if mx1 > mx0 and my1 > my0:
                mon_mask[my0:my1, mx0:mx1] = True

        change_mask = np.zeros((self.h, self.w), dtype=bool)
        if self.t % c["learn_every"] == 0 and len(self.grey) > c["gap"]:
            if R_C0_C1 is not None:
                warped, valid = self.warp_prev_by_imu(self.grey[0], R_C0_C1)
            else:
                warped, valid = cv2.GaussianBlur(self.grey[0], (3, 3), 0), self.valid_work.copy()
            valid &= g > 15
            m_ch = ((cv2.absdiff(warped, cv2.GaussianBlur(g, (3, 3), 0)) > c["change_thr"]) & valid).astype(np.uint8)
            m_ch = cv2.morphologyEx(cv2.morphologyEx(m_ch, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, self.fill)
            change_mask = m_ch > 0
            # Do not learn colour table from the backlit monitor screen
            good = ~self.never[x] & valid & ~mon_mask
            self.S = self.S * self.decay + np.bincount(x[change_mask & good], minlength=self.nb)
            self.N = self.N * self.decay + np.bincount(x[good], minlength=self.nb)
            ratio = self.S / np.maximum(self.N, 1e-9) / max(self.S.sum() / max(1.0, self.N.sum()), 1e-12)
            self.table = ((ratio >= c["lift"]) & (self.S >= c["smin"])).astype(np.uint8)
            self.strength = np.minimum(ratio / c["lift"], 4.0) * self.table

        m = cv2.morphologyEx(cv2.morphologyEx(self.table[x], cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K3)
        # Mask out bright backlit pixels of the IMU-tracked monitor screen (Y>105),
        # while allowing darker blue nitrile gloves (Y~75-95) reaching in front of it.
        if mon_mask.any():
            m[mon_mask & (g > 105)] = 0
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        score = np.bincount(lab.ravel(), weights=self.strength[x].ravel(), minlength=n)
        cand = []
        for j in sorted(range(1, n), key=lambda j: -score[j]):
            if st[j, 4] < self.amin:
                continue
            bw, bh = int(st[j, 2]), int(st[j, 3])
            # Reject thin horizontal/vertical wall-edge strips
            if min(bw, bh) < 5 or max(bw, bh) / max(1, min(bw, bh)) > 5.5:
                continue
            blob = lab == j
            ys_b = np.nonzero(blob)[0]
            # Reject isolated ceiling / upper-cabinet blobs (y < 30% of image height)
            if len(ys_b) and float(ys_b.max()) < 0.30 * self.h:
                continue
            # Suppress any residual static backlit/vignetted monitor screen blob
            if mon_mask.any():
                in_mon = float((blob & mon_mask).sum()) / float(st[j, 4])
                if in_mon > 0.70:
                    continue
            cand.append(j)
            if len(cand) >= c["max_hands"]:
                break

        hands = []
        for j in cand:
            h = self.hand(lab == j)
            h["blob"] = lab == j
            h["confidence"] = float(min(1.0, score[j] / max(1, st[j, 4]) / 4.0))
            h["side"] = "right" if h["u"][0] + (h["palm"][0] - 320) / 320 > 0 else "left"
            hands.append(h)
        if len(hands) == 2:
            a, b = sorted(hands, key=lambda h: h["palm"][0])
            a["side"], b["side"] = "left", "right"
        self.mask = m
        return hands


# -------------------- hand-object overlap & carry association --------------------

def box_overlap_metrics(hand_box: list[float], obj_box: list[float], pad_px: float = 14.0) -> dict:
    hx0, hy0, hx1, hy1 = hand_box[0] - pad_px, hand_box[1] - pad_px, hand_box[2] + pad_px, hand_box[3] + pad_px
    ox0, oy0, ox1, oy1 = obj_box
    ix0, iy0 = max(hx0, ox0), max(hy0, oy0)
    ix1, iy1 = min(hx1, ox1), min(hy1, oy1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ha = max(1.0, (hx1 - hx0) * (hy1 - hy0))
    oa = max(1.0, (ox1 - ox0) * (oy1 - oy0))
    iou = inter / max(1.0, ha + oa - inter)
    cov_obj = inter / oa
    cov_hand = inter / ha
    # Combined overlap score: strong when hand tightly covers a small object OR shares big IoU
    score = max(iou, 0.75 * cov_obj, 0.65 * cov_hand)
    return dict(inter=inter, iou=iou, cov_obj=cov_obj, cov_hand=cov_hand, score=score)


def poly_box_overlap_metrics(
    hand_box: list[float],
    poly_uv: np.ndarray,
    vid_w: int = 1280,
    vid_h: int = 960,
    pad_px: float = 14.0,
    scale: float = 0.25,
) -> dict:
    """Exact overlap between a warped 2D polygon and a padded hand box via fast 1/4-res rasterization."""
    if len(poly_uv) < 3:
        return dict(inter=0.0, iou=0.0, cov_obj=0.0, cov_hand=0.0, score=0.0, obj_area=0.0)
    hx0 = max(0.0, hand_box[0] - pad_px)
    hy0 = max(0.0, hand_box[1] - pad_px)
    hx1 = min(float(vid_w), hand_box[2] + pad_px)
    hy1 = min(float(vid_h), hand_box[3] + pad_px)
    # Fast AABB rejection before rasterizing
    px0, py0 = float(poly_uv[:, 0].min()), float(poly_uv[:, 1].min())
    px1, py1 = float(poly_uv[:, 0].max()), float(poly_uv[:, 1].max())
    if hx1 <= px0 or px1 <= hx0 or hy1 <= py0 or py1 <= hy0:
        return dict(inter=0.0, iou=0.0, cov_obj=0.0, cov_hand=0.0, score=0.0, obj_area=0.0)

    mw, mh = int(round(vid_w * scale)), int(round(vid_h * scale))
    mask_poly = np.zeros((mh, mw), dtype=np.uint8)
    pts_s = np.round(poly_uv * scale).astype(np.int32)
    cv2.fillPoly(mask_poly, [pts_s], 1)
    oa_s = float(mask_poly.sum())
    if oa_s < 1.0:
        return dict(inter=0.0, iou=0.0, cov_obj=0.0, cov_hand=0.0, score=0.0, obj_area=0.0)

    rx0 = max(0, int(round(hx0 * scale)))
    ry0 = max(0, int(round(hy0 * scale)))
    rx1 = min(mw, int(round(hx1 * scale)))
    ry1 = min(mh, int(round(hy1 * scale)))
    ha_s = float(max(1, (rx1 - rx0) * (ry1 - ry0)))
    inter_s = float(mask_poly[ry0:ry1, rx0:rx1].sum()) if (rx1 > rx0 and ry1 > ry0) else 0.0
    iou = inter_s / max(1.0, ha_s + oa_s - inter_s)
    cov_obj = inter_s / oa_s
    cov_hand = inter_s / ha_s
    score = max(iou, 0.75 * cov_obj, 0.65 * cov_hand)
    inv_s2 = 1.0 / (scale * scale)
    return dict(
        inter=inter_s * inv_s2,
        iou=iou,
        cov_obj=cov_obj,
        cov_hand=cov_hand,
        score=score,
        obj_area=oa_s * inv_s2,
    )


class HeldObjectAssociator:
    """Matches classical hand boxes against IMU-warped object boxes or polygons, with carry-state latching."""

    def __init__(self, overlap_thr: float = 0.14):
        self.overlap_thr = overlap_thr
        # Per side ("left" / "right"): latched carried object info
        self.latched: dict[str, dict | None] = {"left": None, "right": None}
        self.missing_frames: dict[str, int] = {"left": 0, "right": 0}

    def update(
        self,
        hands_info: list[dict],
        imu_boxes: dict[int, list[float]],
        objects_by_id: dict[int, dict],
        imu_polys: dict[int, np.ndarray] | None = None,
        vid_w: int = 1280,
        vid_h: int = 960,
    ) -> dict[str, dict]:
        seen_sides = set()
        results: dict[str, dict] = {}

        for hi in hands_info:
            side = hi["side"]
            seen_sides.add(side)
            self.missing_frames[side] = 0
            hand_box = hi["hand_box_vid"]
            grasp_box = hi["grasp_box_vid"]
            holding_cue = hi["holding"]
            held_score = hi["held_score"]

            # 1) Direct 2D overlap between hand box & all graspable IMU-warped objects (polygon or AABB)
            best_ov = None
            for oid, obox in imu_boxes.items():
                obj = objects_by_id[oid]
                if not obj["graspable"]:
                    continue
                poly_uv = imu_polys.get(oid) if imu_polys is not None else None
                if poly_uv is not None:
                    m = poly_box_overlap_metrics(hand_box, poly_uv, vid_w=vid_w, vid_h=vid_h, pad_px=14.0)
                    oa = m["obj_area"]
                else:
                    m = box_overlap_metrics(hand_box, obox, pad_px=14.0)
                    oa = (obox[2] - obox[0]) * (obox[3] - obox[1])
                if m["inter"] <= 0:
                    continue
                # Slight preference for smaller directly manipulable tools (pipette/bottle/tissue/microtube)
                size_bonus = 0.08 if oa < 22000 else 0.0
                rank = m["score"] + size_bonus
                if best_ov is None or rank > best_ov["rank"]:
                    best_ov = dict(oid=oid, label=obj["label"], box=obox, poly=poly_uv, rank=rank, **m)

            raw_overlap = None
            if best_ov is not None and best_ov["score"] >= self.overlap_thr:
                raw_overlap = dict(
                    oid=best_ov["oid"],
                    label=best_ov["label"],
                    score=round(best_ov["score"], 3),
                    iou=round(best_ov["iou"], 3),
                    cov_obj=round(best_ov["cov_obj"], 3),
                    box=best_ov["box"],
                    poly=best_ov["poly"],
                )

            # 2) Carry latching: if overlapping a graspable object and motion says holding (or persistent contact),
            # latch object identity to the hand so it stays identified even after being lifted off the bench!
            lat = self.latched[side]
            if raw_overlap is not None:
                if lat is None or lat["oid"] != raw_overlap["oid"]:
                    # Latch onto newly contacted object if holding cue active or strong overlap
                    if holding_cue or raw_overlap["score"] >= 0.25:
                        self.latched[side] = dict(
                            oid=raw_overlap["oid"],
                            label=raw_overlap["label"],
                            idle_frames=0,
                            contact_frames=1,
                        )
                else:
                    lat["idle_frames"] = 0
                    lat["contact_frames"] += 1
            elif lat is not None:
                # Hand has moved away from the original IMU bench box: keep latched while carried!
                if holding_cue or held_score >= -0.35:
                    lat["idle_frames"] = max(0, lat["idle_frames"] - 1)
                else:
                    lat["idle_frames"] += 1
                if lat["idle_frames"] > 18:  # ~1.8 s of non-holding away from bench -> released
                    self.latched[side] = None

            lat = self.latched[side]
            active_held = None
            if raw_overlap is not None:
                active_held = dict(
                    oid=raw_overlap["oid"],
                    label=raw_overlap["label"],
                    mode="OVERLAP" if not holding_cue else "OVERLAP+HELD",
                    score=raw_overlap["score"],
                    box=grasp_box if holding_cue else raw_overlap["box"],
                    poly=None if holding_cue else raw_overlap["poly"],
                )
            elif lat is not None:
                active_held = dict(
                    oid=lat["oid"],
                    label=lat["label"],
                    mode="CARRIED",
                    score=1.0,
                    box=grasp_box,
                    poly=None,
                )

            results[side] = dict(raw_overlap=raw_overlap, held=active_held)

        # Decay latches for sides where the hand left the frame
        for side in ("left", "right"):
            if side not in seen_sides:
                self.missing_frames[side] += 1
                if self.missing_frames[side] > 10:  # >1.0 s out of view -> clear latch
                    self.latched[side] = None

        return results


# -------------------- drawing & video writing --------------------

def draw_dashed_rect(img, p0, p1, color, thickness=1, dash=8):
    x0, y0 = p0
    x1, y1 = p1
    for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dist = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1])))
        for s in range(0, dist, dash * 2):
            t0 = s / dist
            t1 = min(1.0, (s + dash) / dist)
            q0 = (int(round(a[0] + (b[0] - a[0]) * t0)), int(round(a[1] + (b[1] - a[1]) * t0)))
            q1 = (int(round(a[0] + (b[0] - a[0]) * t1)), int(round(a[1] + (b[1] - a[1]) * t1)))
            cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)


def put_tag(img, text, org, bg_color, fg_color=(255, 255, 255), scale=0.52, thickness=1):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x = max(2, min(img.shape[1] - tw - 6, x))
    y = max(th + 6, min(img.shape[0] - 4, y))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 4, y + bl), bg_color, -1)
    cv2.putText(img, text, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_color, thickness, cv2.LINE_AA)


def render_frame(
    frame_bgr: np.ndarray,
    t_sec: float,
    rel_sec: float,
    frame_idx: int,
    motion_mode: str,
    rot_deg: float,
    trans_m: float,
    objects_by_id: dict[int, dict],
    depths: dict[int, float],
    imu_boxes: dict[int, list[float]],
    hands_info: list[dict],
    assoc: dict[str, dict],
) -> np.ndarray:
    H, W = frame_bgr.shape[:2]
    hud_h = 68
    canvas = np.zeros((H + hud_h, W, 3), dtype=np.uint8)
    canvas[:hud_h] = (24, 26, 32)
    vis = frame_bgr.copy()

    # Track which object IDs are currently held/overlapped
    active_oids = set()
    for side_res in assoc.values():
        if side_res["held"] is not None:
            active_oids.add(side_res["held"]["oid"])

    # 1) Draw all IMU-propagated object bounding boxes
    for oid, obox in imu_boxes.items():
        obj = objects_by_id[oid]
        x0, y0, x1, y1 = [int(round(v)) for v in obox]
        if not obj["graspable"]:
            draw_dashed_rect(vis, (x0, y0), (x1, y1), (185, 145, 70), thickness=1, dash=10)
            put_tag(vis, f"{obj['label']}", (x0, y0 - 2), (90, 70, 35), scale=0.45)
        elif oid in active_oids:
            # Show original bench location subtly as dashed yellow-green
            draw_dashed_rect(vis, (x0, y0), (x1, y1), (80, 220, 255), thickness=2, dash=8)
            put_tag(vis, f"{obj['label']} (IMU)", (x0, y0 - 2), (40, 110, 130), scale=0.45)
        else:
            cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 215, 90), 2)
            put_tag(vis, f"{obj['label']} ({depths[oid]:.2f}m)", (x0, y0 - 2), (25, 115, 45), scale=0.46)

    # 2) Draw classical HandPoints contours, landmarks, and hand boxes
    for hi in hands_info:
        side = hi["side"]
        h = hi["hand"]
        # Hand blob contour
        b_full = cv2.resize(h["blob"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(b_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, (255, 140, 30), 2, cv2.LINE_AA)

        # Palm & fingertips
        sx, sy = W / 640.0, H / 480.0
        px, py = int(round(h["palm"][0] * sx)), int(round(h["palm"][1] * sy))
        cv2.circle(vis, (px, py), 5, (255, 220, 0), -1, cv2.LINE_AA)
        for tx, ty in h["tips"]:
            cv2.circle(vis, (int(round(tx * sx)), int(round(ty * sy))), 4, (0, 255, 255), -1, cv2.LINE_AA)

        # Classical hand box
        hx0, hy0, hx1, hy1 = [int(round(v)) for v in hi["hand_box_vid"]]
        hand_col = (255, 210, 0) if side == "left" else (0, 215, 255)
        cv2.rectangle(vis, (hx0, hy0), (hx1, hy1), hand_col, 2)
        tag = f"{side.upper()} HAND" + (" [moving obj]" if hi["holding"] else "")
        put_tag(vis, tag, (hx0, hy1 + 18), (110, 85, 15) if side == "left" else (15, 95, 120), scale=0.50)

        # 3) Highlight overlapped / held object in bright RED/MAGENTA
        sres = assoc.get(side)
        if sres and sres["held"] is not None:
            held = sres["held"]
            bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
            hl_col = (40, 40, 255) if "OVERLAP" in held["mode"] else (220, 50, 255)
            cv2.rectangle(vis, (bx0, by0), (bx1, by1), hl_col, 3)
            label_str = f"{side[0].upper()} {held['mode']}: {held['label']}"
            if sres["raw_overlap"] is not None:
                label_str += f" (ov={sres['raw_overlap']['score']:.2f})"
            put_tag(vis, label_str, (bx0, max(24, by0 - 6)), hl_col, scale=0.60, thickness=2)

    canvas[hud_h:] = vis

    # Top HUD bar
    line1 = (
        f"Exp0 Nanodrop Ego | t={t_sec:5.1f}s (+{rel_sec:4.1f}s, f={frame_idx}) | "
        f"ObjDet: 1x at start ONLY (0 calls/frame) | "
        f"IMU({motion_mode}): dRot={rot_deg:4.1f}deg dPos={trans_m*100:4.1f}cm"
    )
    cv2.putText(canvas, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 235, 245), 1, cv2.LINE_AA)

    def fmt_side(side_name: str) -> tuple[str, tuple[int, int, int]]:
        r = assoc.get(side_name)
        if r is None:
            return f"{side_name.upper()}: no hand", (140, 145, 155)
        if r["held"] is not None:
            h = r["held"]
            col = (90, 120, 255) if "OVERLAP" in h["mode"] else (230, 120, 255)
            return f"{side_name.upper()}: {h['mode']} -> {h['label']}", col
        return f"{side_name.upper()}: empty / no overlap", (140, 220, 170)

    l_txt, l_col = fmt_side("left")
    r_txt, r_col = fmt_side("right")
    cv2.putText(canvas, l_txt, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.62, l_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, r_txt, (470, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.62, r_col, 2, cv2.LINE_AA)
    legend = "Green=IMU Obj | Cyan/Yellow=Hand | Red/Magenta=Overlap/Held"
    cv2.putText(canvas, legend, (860, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 185, 195), 1, cv2.LINE_AA)
    return canvas


def draw_corner_brackets(img, x0, y0, x1, y1, color, length=18, thickness=4):
    L = min(length, max(6, (x1 - x0) // 4), max(6, (y1 - y0) // 4))
    cv2.line(img, (x0, y0), (x0 + L, y0), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x0, y0), (x0, y0 + L), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y0), (x1 - L, y0), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y0), (x1, y0 + L), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x0, y1), (x0 + L, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x0, y1), (x0, y1 - L), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1 - L, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 - L), color, thickness, cv2.LINE_AA)


def render_side_by_side_frame(
    frame_bgr: np.ndarray,
    t_sec: float,
    rel_sec: float,
    frame_idx: int,
    motion_mode: str,
    rot_deg: float,
    trans_m: float,
    objects_by_id: dict[int, dict],
    depths: dict[int, float],
    imu_boxes: dict[int, list[float]],
    hands_info: list[dict],
    assoc: dict[str, dict],
    panel_w: int = 960,
    panel_h: int = 720,
) -> np.ndarray:
    """1920x816 side-by-side view:
    LEFT  = full egocentric scene + all IMU-propagated object boxes + classical hand tracking
    RIGHT = clean egocentric view highlighting ONLY the detected held instrument bounding box(es) + zoomed crop inset
    """
    H, W = frame_bgr.shape[:2]
    hud_h = 64
    sub_h = 32
    total_w = panel_w * 2
    total_h = hud_h + sub_h + panel_h
    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    canvas[:hud_h] = (22, 24, 30)
    canvas[hud_h:hud_h + sub_h] = (36, 40, 50)

    # ---------- LEFT PANEL: IMU scene boxes + classical hands ----------
    left_full = frame_bgr.copy()
    active_oids = set()
    for side_res in assoc.values():
        if side_res["held"] is not None:
            active_oids.add(side_res["held"]["oid"])

    for oid, obox in imu_boxes.items():
        obj = objects_by_id[oid]
        x0, y0, x1, y1 = [int(round(v)) for v in obox]
        if not obj["graspable"]:
            draw_dashed_rect(left_full, (x0, y0), (x1, y1), (185, 145, 70), thickness=1, dash=10)
            put_tag(left_full, f"{obj['label']}", (x0, y0 - 2), (90, 70, 35), scale=0.45)
        elif oid in active_oids:
            draw_dashed_rect(left_full, (x0, y0), (x1, y1), (80, 220, 255), thickness=2, dash=8)
            put_tag(left_full, f"{obj['label']} (IMU)", (x0, y0 - 2), (40, 110, 130), scale=0.46)
        else:
            cv2.rectangle(left_full, (x0, y0), (x1, y1), (60, 215, 90), 2)
            put_tag(left_full, f"{obj['label']} ({depths[oid]:.2f}m)", (x0, y0 - 2), (25, 115, 45), scale=0.46)

    for hi in hands_info:
        side = hi["side"]
        h = hi["hand"]
        b_full = cv2.resize(h["blob"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(b_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(left_full, cs, -1, (255, 140, 30), 2, cv2.LINE_AA)
        hx0, hy0, hx1, hy1 = [int(round(v)) for v in hi["hand_box_vid"]]
        hand_col = (255, 210, 0) if side == "left" else (0, 215, 255)
        cv2.rectangle(left_full, (hx0, hy0), (hx1, hy1), hand_col, 2)
        put_tag(left_full, f"{side.upper()} HAND", (hx0, hy1 + 18), (110, 85, 15) if side == "left" else (15, 95, 120), scale=0.50)

    left_panel = cv2.resize(left_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # ---------- RIGHT PANEL: ONLY detected held instrument bounding box(es) + zoomed crop ----------
    held_items = []
    for side in ("left", "right"):
        sres = assoc.get(side)
        if sres and sres["held"] is not None:
            held_items.append((side, sres["held"], sres["raw_overlap"]))

    if held_items:
        # Slightly dim background outside held instrument boxes so held instruments pop out clearly
        right_full = (frame_bgr.astype(np.float32) * 0.62).astype(np.uint8)
        for side, held, _ in held_items:
            bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1, by1 = min(W, bx1), min(H, by1)
            if bx1 > bx0 and by1 > by0:
                right_full[by0:by1, bx0:bx1] = frame_bgr[by0:by1, bx0:bx1]
    else:
        right_full = frame_bgr.copy()

    # Subtle hand boxes for spatial reference
    for hi in hands_info:
        side = hi["side"]
        hx0, hy0, hx1, hy1 = [int(round(v)) for v in hi["hand_box_vid"]]
        hand_col = (255, 210, 0) if side == "left" else (0, 215, 255)
        draw_dashed_rect(right_full, (hx0, hy0), (hx1, hy1), hand_col, thickness=2, dash=8)

    # Draw prominent detected held instrument bounding boxes
    for side, held, raw_ov in held_items:
        bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
        bx0, by0 = max(2, bx0), max(2, by0)
        bx1, by1 = min(W - 3, bx1), min(H - 3, by1)
        hl_col = (40, 55, 255) if "OVERLAP" in held["mode"] else (235, 65, 255)
        cv2.rectangle(right_full, (bx0, by0), (bx1, by1), hl_col, 3, cv2.LINE_AA)
        draw_corner_brackets(right_full, bx0, by0, bx1, by1, (255, 255, 255), length=22, thickness=3)
        mode_txt = held["mode"]
        if raw_ov is not None:
            mode_txt += f" ov={raw_ov['score']:.2f}"
        put_tag(
            right_full,
            f"{side.upper()} HELD: {held['label']} [{mode_txt}]",
            (bx0, max(28, by0 - 8)),
            hl_col,
            scale=0.68,
            thickness=2,
        )
        put_tag(
            right_full,
            f"bbox=[{bx0},{by0},{bx1},{by1}]",
            (bx0, min(H - 8, by1 + 22)),
            (28, 30, 38),
            fg_color=(230, 235, 245),
            scale=0.50,
            thickness=1,
        )

    right_panel = cv2.resize(right_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # Draw zoomed-in crop inset(s) of detected held instrument(s) in top-right of right_panel
    inset_w, inset_h = 216, 152
    inset_x = panel_w - inset_w - 14
    inset_y = 14
    if held_items:
        for idx_i, (side, held, _) in enumerate(held_items):
            iy = inset_y + idx_i * (inset_h + 32)
            if iy + inset_h + 24 > panel_h:
                break
            bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
            pad = 16
            cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
            cx1, cy1 = min(W, bx1 + pad), min(H, by1 + pad)
            if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                continue
            crop = frame_bgr[cy0:cy1, cx0:cx1]
            # Letterbox crop into inset_w x inset_h preserving aspect ratio
            ch, cw = crop.shape[:2]
            scale_c = min((inset_w - 4) / max(1, cw), (inset_h - 4) / max(1, ch))
            nw, nh = max(1, int(round(cw * scale_c))), max(1, int(round(ch * scale_c)))
            crop_rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            card = np.full((inset_h, inset_w, 3), (20, 22, 28), dtype=np.uint8)
            ox = (inset_w - nw) // 2
            oy = (inset_h - nh) // 2
            card[oy:oy + nh, ox:ox + nw] = crop_rs
            hl_col = (40, 55, 255) if "OVERLAP" in held["mode"] else (235, 65, 255)
            # Header bar above crop card
            cv2.rectangle(right_panel, (inset_x, iy), (inset_x + inset_w, iy + 22), hl_col, -1)
            cv2.putText(
                right_panel,
                f"{side[0].upper()} CROP: {held['label']}",
                (inset_x + 6, iy + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            right_panel[iy + 22:iy + 22 + inset_h, inset_x:inset_x + inset_w] = card
            cv2.rectangle(right_panel, (inset_x, iy), (inset_x + inset_w, iy + 22 + inset_h), hl_col, 2)
    else:
        put_tag(
            right_panel,
            "No held instrument detected",
            (panel_w - 255, 32),
            (38, 42, 52),
            fg_color=(180, 190, 205),
            scale=0.54,
            thickness=1,
        )

    # Assemble left & right panels with center divider
    y_panels = hud_h + sub_h
    canvas[y_panels:y_panels + panel_h, 0:panel_w] = left_panel
    canvas[y_panels:y_panels + panel_h, panel_w:total_w] = right_panel
    cv2.line(canvas, (panel_w, hud_h), (panel_w, total_h), (95, 105, 125), 2)

    # Panel sub-headers
    cv2.putText(
        canvas,
        "LEFT: Egocentric Video + IMU Object Boxes (1x Det) + Classical Hands",
        (16, hud_h + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (215, 235, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "RIGHT: Detected Held Instrument Bounding Box + Zoomed Crop",
        (panel_w + 16, hud_h + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 205, 220),
        1,
        cv2.LINE_AA,
    )

    # Top HUD bar
    line1 = (
        f"Exp0 Nanodrop Ego (1-min) | t={t_sec:5.1f}s (+{rel_sec:4.1f}s, f={frame_idx}) | "
        f"ObjDet: 1x at start ONLY (0 calls/frame) | "
        f"IMU({motion_mode}): dRot={rot_deg:4.1f}deg dPos={trans_m*100:4.1f}cm"
    )
    cv2.putText(canvas, line1, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 250), 1, cv2.LINE_AA)

    def fmt_side(side_name: str) -> tuple[str, tuple[int, int, int]]:
        r = assoc.get(side_name)
        if r is None:
            return f"{side_name.upper()}: no hand", (140, 145, 155)
        if r["held"] is not None:
            h = r["held"]
            col = (95, 120, 255) if "OVERLAP" in h["mode"] else (240, 125, 255)
            return f"{side_name.upper()} HELD -> {h['label']} ({h['mode']})", col
        return f"{side_name.upper()}: empty / no overlap", (140, 220, 170)

    l_txt, l_col = fmt_side("left")
    r_txt, r_col = fmt_side("right")
    cv2.putText(canvas, l_txt, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, l_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, r_txt, (560, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, r_col, 2, cv2.LINE_AA)
    legend = "LEFT: Green=IMU Obj, Cyan/Yellow=Hand  |  RIGHT: Red=Overlap Box, Magenta=Carried Box"
    cv2.putText(canvas, legend, (1120, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 192, 205), 1, cv2.LINE_AA)
    return canvas


def draw_dashed_poly(img, pts_int: np.ndarray, color, thickness=2, dash=10):
    n = len(pts_int)
    if n < 2:
        return
    for i in range(n):
        a = pts_int[i]
        b = pts_int[(i + 1) % n]
        dist = max(1, int(np.hypot(float(b[0] - a[0]), float(b[1] - a[1]))))
        for s in range(0, dist, dash * 2):
            t0 = s / dist
            t1 = min(1.0, (s + dash) / dist)
            q0 = (int(round(a[0] + (b[0] - a[0]) * t0)), int(round(a[1] + (b[1] - a[1]) * t0)))
            q1 = (int(round(a[0] + (b[0] - a[0]) * t1)), int(round(a[1] + (b[1] - a[1]) * t1)))
            cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)


def _draw_classical_hands(img: np.ndarray, hands_info: list[dict], W: int, H: int):
    """Draw HandPoints contours, palm/fingertips, and classical hand boxes."""
    sx, sy = W / 640.0, H / 480.0
    for hi in hands_info:
        side = hi["side"]
        h = hi["hand"]
        b_full = cv2.resize(h["blob"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(b_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (255, 140, 30), 2, cv2.LINE_AA)
        px, py = int(round(h["palm"][0] * sx)), int(round(h["palm"][1] * sy))
        cv2.circle(img, (px, py), 5, (255, 220, 0), -1, cv2.LINE_AA)
        for tx, ty in h["tips"]:
            cv2.circle(img, (int(round(tx * sx)), int(round(ty * sy))), 4, (0, 255, 255), -1, cv2.LINE_AA)
        hx0, hy0, hx1, hy1 = [int(round(v)) for v in hi["hand_box_vid"]]
        hand_col = (255, 210, 0) if side == "left" else (0, 215, 255)
        cv2.rectangle(img, (hx0, hy0), (hx1, hy1), hand_col, 2)
        tag = f"{side.upper()} HAND" + (" [moving]" if hi["holding"] else "")
        put_tag(img, tag, (hx0, hy1 + 18), (110, 85, 15) if side == "left" else (15, 95, 120), scale=0.48)


def _render_held_right_panel(
    frame_bgr: np.ndarray,
    hands_info: list[dict],
    assoc: dict[str, dict],
    panel_w: int,
    panel_h: int,
    use_poly_shape: bool = False,
) -> np.ndarray:
    """Clean right-hand panel highlighting ONLY detected held object(s) (polygon or bbox) + zoomed crop inset."""
    H, W = frame_bgr.shape[:2]
    held_items = []
    for side in ("left", "right"):
        sres = assoc.get(side)
        if sres and sres["held"] is not None:
            held_items.append((side, sres["held"], sres["raw_overlap"]))

    if held_items:
        right_full = (frame_bgr.astype(np.float32) * 0.60).astype(np.uint8)
        for side, held, _ in held_items:
            poly = held.get("poly") if use_poly_shape else None
            if poly is not None and len(poly) >= 3:
                mask = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
                right_full[mask > 0] = frame_bgr[mask > 0]
            else:
                bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
                bx0, by0 = max(0, bx0), max(0, by0)
                bx1, by1 = min(W, bx1), min(H, by1)
                if bx1 > bx0 and by1 > by0:
                    right_full[by0:by1, bx0:bx1] = frame_bgr[by0:by1, bx0:bx1]
    else:
        right_full = frame_bgr.copy()

    # Subtle hand boxes for spatial reference
    for hi in hands_info:
        side = hi["side"]
        hx0, hy0, hx1, hy1 = [int(round(v)) for v in hi["hand_box_vid"]]
        hand_col = (255, 210, 0) if side == "left" else (0, 215, 255)
        draw_dashed_rect(right_full, (hx0, hy0), (hx1, hy1), hand_col, thickness=2, dash=8)

    for side, held, raw_ov in held_items:
        hl_col = (40, 55, 255) if "OVERLAP" in held["mode"] else (235, 65, 255)
        poly = held.get("poly") if use_poly_shape else None
        mode_txt = held["mode"]
        if raw_ov is not None:
            mode_txt += f" ov={raw_ov['score']:.2f}"
        if poly is not None and len(poly) >= 3:
            pts = np.round(poly).astype(np.int32)
            cv2.polylines(right_full, [pts], isClosed=True, color=hl_col, thickness=4, lineType=cv2.LINE_AA)
            top_idx = int(np.argmin(poly[:, 1]))
            tx, ty = float(poly[top_idx, 0]), float(poly[top_idx, 1])
            put_tag(
                right_full,
                f"{side.upper()} HELD: {held['label']} [{mode_txt}]",
                (tx - 40, max(28, ty - 10)),
                hl_col,
                scale=0.66,
                thickness=2,
            )
        else:
            bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
            bx0, by0 = max(2, bx0), max(2, by0)
            bx1, by1 = min(W - 3, bx1), min(H - 3, by1)
            cv2.rectangle(right_full, (bx0, by0), (bx1, by1), hl_col, 3, cv2.LINE_AA)
            draw_corner_brackets(right_full, bx0, by0, bx1, by1, (255, 255, 255), length=22, thickness=3)
            put_tag(
                right_full,
                f"{side.upper()} HELD: {held['label']} [{mode_txt}]",
                (bx0, max(28, by0 - 8)),
                hl_col,
                scale=0.66,
                thickness=2,
            )

    right_panel = cv2.resize(right_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # Zoomed crop inset(s) in top-right corner
    inset_w, inset_h = 188, 130
    inset_x = panel_w - inset_w - 12
    inset_y = 12
    if held_items:
        for idx_i, (side, held, _) in enumerate(held_items):
            iy = inset_y + idx_i * (inset_h + 28)
            if iy + inset_h + 22 > panel_h:
                break
            bx0, by0, bx1, by1 = [int(round(v)) for v in held["box"]]
            pad = 16
            cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
            cx1, cy1 = min(W, bx1 + pad), min(H, by1 + pad)
            if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                continue
            crop = frame_bgr[cy0:cy1, cx0:cx1]
            ch, cw = crop.shape[:2]
            scale_c = min((inset_w - 4) / max(1, cw), (inset_h - 4) / max(1, ch))
            nw, nh = max(1, int(round(cw * scale_c))), max(1, int(round(ch * scale_c)))
            crop_rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            card = np.full((inset_h, inset_w, 3), (20, 22, 28), dtype=np.uint8)
            ox = (inset_w - nw) // 2
            oy = (inset_h - nh) // 2
            card[oy:oy + nh, ox:ox + nw] = crop_rs
            hl_col = (40, 55, 255) if "OVERLAP" in held["mode"] else (235, 65, 255)
            cv2.rectangle(right_panel, (inset_x, iy), (inset_x + inset_w, iy + 20), hl_col, -1)
            cv2.putText(
                right_panel,
                f"{side[0].upper()} CROP: {held['label']}",
                (inset_x + 5, iy + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            right_panel[iy + 20:iy + 20 + inset_h, inset_x:inset_x + inset_w] = card
            cv2.rectangle(right_panel, (inset_x, iy), (inset_x + inset_w, iy + 20 + inset_h), hl_col, 2)
    else:
        put_tag(
            right_panel,
            "No held object detected",
            (panel_w - 215, 28),
            (38, 42, 52),
            fg_color=(180, 190, 205),
            scale=0.50,
            thickness=1,
        )
    return right_panel


def render_poly_vs_aabb_frame(
    frame_bgr: np.ndarray,
    t_sec: float,
    rel_sec: float,
    frame_idx: int,
    motion_mode: str,
    rot_deg: float,
    trans_m: float,
    objects_by_id: dict[int, dict],
    depths: dict[int, float],
    imu_boxes: dict[int, list[float]],
    imu_polys: dict[int, np.ndarray],
    imu_corners: dict[int, np.ndarray],
    hands_info: list[dict],
    poly_assoc: dict[str, dict],
    aabb_assoc: dict[str, dict],
    panel_w: int = 800,
    panel_h: int = 600,
) -> np.ndarray:
    """1600x1312 2x2 grid comparison:
    TOP ROW    (Warped Polygon): [TL] Tilted/Curved IMU Polygons + Classical HandPoints | [TR] Held Object (Polygon overlap)
    BOTTOM ROW (AABB)          : [BL] Axis-Aligned IMU AABBs     + Classical HandPoints | [BR] Held Object (AABB overlap)
    """
    H, W = frame_bgr.shape[:2]
    hud_h = 56
    sub_h = 28
    total_w = panel_w * 2
    total_h = hud_h + sub_h + panel_h + sub_h + panel_h
    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    canvas[:hud_h] = (22, 24, 30)

    # Compute AABB/Polygon area inflation ratio across visible objects
    ratios = []
    for oid, poly in imu_polys.items():
        if len(poly) < 4 or oid not in imu_boxes:
            continue
        poly_area = float(cv2.contourArea(poly.astype(np.float32)))
        x0, y0, x1, y1 = imu_boxes[oid]
        aabb_area = float(max(1.0, (x1 - x0) * (y1 - y0)))
        if poly_area > 50.0:
            ratios.append(aabb_area / poly_area)
    med_ratio = float(np.median(ratios)) if ratios else 1.0

    # ---------- TOP-LEFT: True Warped Polygon + Classical HandPoints ----------
    tl_full = frame_bgr.copy()
    ov_tl = tl_full.copy()
    for oid, poly in imu_polys.items():
        obj = objects_by_id[oid]
        pts = np.round(poly).astype(np.int32)
        if len(pts) < 3:
            continue
        cv2.fillPoly(ov_tl, [pts], (55, 225, 110) if obj["graspable"] else (190, 150, 70))
    tl_full = cv2.addWeighted(ov_tl, 0.13, tl_full, 0.87, 0.0)

    for oid, poly in imu_polys.items():
        obj = objects_by_id[oid]
        pts = np.round(poly).astype(np.int32)
        if len(pts) < 3:
            continue
        if obj["graspable"]:
            cv2.polylines(tl_full, [pts], isClosed=True, color=(60, 235, 115), thickness=2, lineType=cv2.LINE_AA)
            tag_bg = (25, 125, 50)
        else:
            draw_dashed_poly(tl_full, pts, (215, 175, 85), thickness=2, dash=10)
            tag_bg = (95, 75, 35)
        for cu, cv_ in imu_corners.get(oid, []):
            if 0 <= cu < W and 0 <= cv_ < H:
                cv2.circle(tl_full, (int(round(cu)), int(round(cv_))), 4, (0, 240, 255), -1, cv2.LINE_AA)
        top_idx = int(np.argmin(poly[:, 1]))
        put_tag(tl_full, f"{obj['label']}", (float(poly[top_idx, 0]) - 14, float(poly[top_idx, 1]) - 4), tag_bg, scale=0.45)
    _draw_classical_hands(tl_full, hands_info, W, H)
    tl_panel = cv2.resize(tl_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # ---------- TOP-RIGHT: Detected Held Object (Warped Polygon Overlap) ----------
    tr_panel = _render_held_right_panel(frame_bgr, hands_info, poly_assoc, panel_w, panel_h, use_poly_shape=True)

    # ---------- BOTTOM-LEFT: Axis-Aligned AABB + Classical HandPoints ----------
    bl_full = frame_bgr.copy()
    ov_bl = bl_full.copy()
    for oid, obox in imu_boxes.items():
        obj = objects_by_id[oid]
        x0, y0, x1, y1 = [int(round(v)) for v in obox]
        cv2.rectangle(ov_bl, (x0, y0), (x1, y1), (70, 170, 255) if obj["graspable"] else (185, 145, 70), -1)
    bl_full = cv2.addWeighted(ov_bl, 0.13, bl_full, 0.87, 0.0)

    for oid, obox in imu_boxes.items():
        obj = objects_by_id[oid]
        x0, y0, x1, y1 = [int(round(v)) for v in obox]
        if obj["graspable"]:
            cv2.rectangle(bl_full, (x0, y0), (x1, y1), (70, 180, 255), 2, cv2.LINE_AA)
            tag_bg = (30, 95, 150)
        else:
            draw_dashed_rect(bl_full, (x0, y0), (x1, y1), (215, 175, 85), thickness=2, dash=10)
            tag_bg = (95, 75, 35)
        for cu, cv_ in imu_corners.get(oid, []):
            if 0 <= cu < W and 0 <= cv_ < H:
                cv2.circle(bl_full, (int(round(cu)), int(round(cv_))), 4, (0, 240, 255), -1, cv2.LINE_AA)
        put_tag(bl_full, f"{obj['label']}", (x0, y0 - 2), tag_bg, scale=0.45)
    _draw_classical_hands(bl_full, hands_info, W, H)
    bl_panel = cv2.resize(bl_full, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # ---------- BOTTOM-RIGHT: Detected Held Object (AABB Overlap) ----------
    br_panel = _render_held_right_panel(frame_bgr, hands_info, aabb_assoc, panel_w, panel_h, use_poly_shape=False)

    # Assemble 2x2 grid
    y_sub1 = hud_h
    y_top = y_sub1 + sub_h
    y_sub2 = y_top + panel_h
    y_bot = y_sub2 + sub_h

    canvas[y_sub1:y_top] = (28, 52, 38)
    canvas[y_top:y_sub2, 0:panel_w] = tl_panel
    canvas[y_top:y_sub2, panel_w:total_w] = tr_panel
    canvas[y_sub2:y_bot] = (52, 40, 28)
    canvas[y_bot:total_h, 0:panel_w] = bl_panel
    canvas[y_bot:total_h, panel_w:total_w] = br_panel

    # Dividers
    cv2.line(canvas, (panel_w, hud_h), (panel_w, total_h), (105, 115, 135), 2)
    cv2.line(canvas, (0, y_sub2), (total_w, y_sub2), (105, 115, 135), 2)

    def fmt_row_held(assoc_d: dict[str, dict]) -> str:
        parts = []
        for s in ("left", "right"):
            r = assoc_d.get(s)
            if r and r["held"] is not None:
                h = r["held"]
                parts.append(f"{s[0].upper()}:{h['label']}({h['mode']})")
            elif r is not None:
                parts.append(f"{s[0].upper()}:empty")
        return " | ".join(parts) if parts else "no hand"

    cv2.putText(
        canvas,
        "TOP-LEFT: Warped IMU Polygon (tilted/curved) + Classical HandPoints",
        (12, y_sub1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (195, 255, 210),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"TOP-RIGHT: Held Object (Polygon Overlap) -> {fmt_row_held(poly_assoc)}",
        (panel_w + 12, y_sub1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 215, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"BOTTOM-LEFT: Axis-Aligned AABB (Area {med_ratio:.2f}x) + Classical HandPoints",
        (12, y_sub2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 225, 185),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"BOTTOM-RIGHT: Held Object (AABB Overlap) -> {fmt_row_held(aabb_assoc)}",
        (panel_w + 12, y_sub2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 215, 225),
        1,
        cv2.LINE_AA,
    )

    line1 = (
        f"Exp0 Nanodrop (1-min, 2x2) | t={t_sec:5.1f}s (+{rel_sec:4.1f}s, f={frame_idx}) | "
        f"ObjDet: 1x at start ONLY (0 calls/frame) | IMU({motion_mode}): dRot={rot_deg:4.1f}deg dPos={trans_m*100:4.1f}cm"
    )
    cv2.putText(canvas, line1, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 240, 250), 1, cv2.LINE_AA)
    line2 = (
        f"TOP: True Tilted/Curved Polygon vs HandPoints  |  BOTTOM: Axis-Aligned AABB vs HandPoints "
        f"(AABB median area inflation = {(med_ratio - 1.0)*100:+.1f}%)  |  RIGHT: Detected Held Object"
    )
    cv2.putText(canvas, line2, (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 210, 235), 1, cv2.LINE_AA)
    return canvas


def ffmpeg_writer(path: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vrs", type=Path, required=True)
    ap.add_argument("--ego-dir", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True, help="JSON produced by detect_objects_keyframe.py")
    ap.add_argument("--start-frame", type=int, default=400, help="Start frame of the clip (default 400 -> t=40s)")
    ap.add_argument("--duration", type=float, default=60.0, help="Clip duration in seconds (default 60s)")
    ap.add_argument("--warmup-frames", type=int, default=50, help="Warm-up frames before start-frame for HandPoints")
    ap.add_argument("--motion-mode", choices=["vio_imu", "gyro"], default="vio_imu")
    ap.add_argument("--layout", choices=["single", "side_by_side", "poly_vs_aabb"], default="side_by_side")
    ap.add_argument("--out-video", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    video_path = args.ego_dir / "ego_rgb.mp4"
    meta = json.loads((args.ego_dir / "meta.json").read_text())
    fps = float(meta["rgb_fps"])
    vid_w, vid_h = int(meta["video_size"][0]), int(meta["video_size"][1])

    dets_payload = json.loads(args.dets.read_text())
    objects = dets_payload["objects"]
    objects_by_id = {o["id"]: o for o in objects}
    monitor_ids = [o["id"] for o in objects if o["label"] == "monitor"]

    print(f"Loading Aria VRS calibration & IMU/VIO sensors...", flush=True)
    sensors = load_sensors(args.vrs, args.ego_dir)
    cam = Fisheye624Camera(sensors["rgb_cal"], vid_w, vid_h)

    n_clip = int(round(args.duration * fps))
    end_frame = min(len(sensors["rgb_t"]), args.start_frame + n_clip)
    warmup_start = max(0, args.start_frame - args.warmup_frames)

    print(f"Estimating per-object metric depths via KLT + VIO triangulation...", flush=True)
    depths = estimate_object_depths(video_path, args.start_frame, objects, cam, sensors)
    for o in objects:
        print(f"  #{o['id']:02d} {o['label']:14s} Z={depths[o['id']]:.2f}m grasp={o['graspable']}", flush=True)
    anchors = build_object_3d_anchors(objects, depths, cam)

    T_W_C0 = interp_T_W_C(sensors, sensors["rgb_t"][args.start_frame])
    t0 = float(sensors["rgb_t"][args.start_frame])

    hp = FisheyeIMUHandPoints(cam, fps=fps, learn_every=1, gap=1, min_area_full=850)
    ho = HeldObjects(gap=3, every=1, topup=1)
    assoc_engine = HeldObjectAssociator(overlap_thr=0.14)
    poly_assoc_engine = HeldObjectAssociator(overlap_thr=0.14)

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, warmup_start)

    if args.layout == "side_by_side":
        out_w, out_h = 1920, 720 + 64 + 32
    elif args.layout == "poly_vs_aabb":
        out_w, out_h = 1600, 56 + 28 + 600 + 28 + 600
    else:
        out_w, out_h = vid_w, vid_h + 68
    writer = ffmpeg_writer(args.out_video, out_w, out_h, fps)
    jsonl_f = open(args.out_jsonl, "w") if args.out_jsonl is not None else None
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    stats = dict(
        frames=0,
        detector_calls=1,
        frames_with_hand=0,
        frames_with_overlap=0,
        frames_with_held=0,
        overlap_label_counts={},
        held_label_counts={},
    )

    sx_v, sy_v = vid_w / 640.0, vid_h / 480.0
    print(
        f"Running pipeline: warmup [{warmup_start}..{args.start_frame}), "
        f"clip [{args.start_frame}..{end_frame}) ({(end_frame - args.start_frame)/fps:.1f}s @ {fps:.2f} fps)...",
        flush=True,
    )

    for fidx in range(warmup_start, end_frame):
        ok, frame = cap.read()
        if not ok:
            break
        fr640 = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

        # Frame-to-frame IMU rotation for HandPoints.learn head-motion removal
        if fidx > warmup_start:
            R_C1_C0_step = integrate_gyro_R_C1_C0(sensors, sensors["rgb_t"][fidx - 1], sensors["rgb_t"][fidx])
            R_C0_C1_step = R_C1_C0_step.T
        else:
            R_C0_C1_step = np.eye(3, dtype=np.float64)

        # Propagate all initial object boxes via IMU/VIO from start_frame -> fidx
        if fidx >= args.start_frame:
            if args.motion_mode == "vio_imu":
                T_W_Ct = interp_T_W_C(sensors, sensors["rgb_t"][fidx])
                T_Ct_C0 = np.linalg.inv(T_W_Ct) @ T_W_C0
                pure_rot = False
            else:
                R_Ct_C0 = integrate_gyro_R_C1_C0(sensors, t0, sensors["rgb_t"][fidx])
                T_Ct_C0 = np.eye(4, dtype=np.float64)
                T_Ct_C0[:3, :3] = R_Ct_C0
                pure_rot = True

            imu_boxes = {}
            imu_polys = {}
            imu_corners = {}
            for oid, pts3d in anchors.items():
                res_p = project_anchors_to_poly_and_box(pts3d, T_Ct_C0, cam, pure_rotation=pure_rot)
                if res_p is not None:
                    imu_polys[oid], imu_corners[oid], imu_boxes[oid] = res_p
            mon_box = imu_boxes.get(monitor_ids[0]) if monitor_ids else None
        else:
            # During warmup, also project monitor backward using VIO so HandPoints doesn't learn monitor pixels
            T_W_Ct = interp_T_W_C(sensors, sensors["rgb_t"][fidx])
            T_Ct_C0 = np.linalg.inv(T_W_Ct) @ T_W_C0
            mon_box = project_anchors_to_box(anchors[monitor_ids[0]], T_Ct_C0, cam, pure_rotation=False) if monitor_ids else None
            imu_boxes, imu_polys, imu_corners = {}, {}, {}

        hands = hp.step_imu(fr640, R_C0_C1_step, monitor_box_vid=mon_box)
        objs = ho.step(fr640, hands, fidx - warmup_start)

        if fidx < args.start_frame:
            continue

        # Build scaled hand boxes & associate with IMU-tracked objects
        hands_info = []
        for h, o in zip(hands, objs):
            hb_small = _box(h["blob"])
            if hb_small is None:
                continue
            hb640 = ho.full_box(hb_small)
            gb640 = o["grasp_box"]
            hb_vid = [hb640[0] * sx_v, hb640[1] * sy_v, hb640[2] * sx_v, hb640[3] * sy_v]
            gb_vid = [gb640[0] * sx_v, gb640[1] * sy_v, gb640[2] * sx_v, gb640[3] * sy_v]
            hands_info.append(
                dict(
                    side=h["side"],
                    hand=h,
                    hand_box_vid=hb_vid,
                    grasp_box_vid=gb_vid,
                    holding=o["holding"],
                    held_score=o["held_score"],
                )
            )

        assoc = assoc_engine.update(hands_info, imu_boxes, objects_by_id)
        poly_assoc = (
            poly_assoc_engine.update(hands_info, imu_boxes, objects_by_id, imu_polys=imu_polys, vid_w=vid_w, vid_h=vid_h)
            if args.layout == "poly_vs_aabb"
            else assoc
        )

        rot_deg = float(np.degrees(Rotation.from_matrix(T_Ct_C0[:3, :3]).magnitude()))
        trans_m = float(np.linalg.norm(T_Ct_C0[:3, 3]))
        t_cur = float(sensors["rgb_t"][fidx])
        rel_sec = t_cur - t0

        if args.layout == "poly_vs_aabb":
            vis = render_poly_vs_aabb_frame(
                frame,
                t_cur,
                rel_sec,
                fidx,
                args.motion_mode,
                rot_deg,
                trans_m,
                objects_by_id,
                depths,
                imu_boxes,
                imu_polys,
                imu_corners,
                hands_info,
                poly_assoc,
                assoc,
            )
        else:
            render_fn = render_side_by_side_frame if args.layout == "side_by_side" else render_frame
            vis = render_fn(
                frame,
                t_cur,
                rel_sec,
                fidx,
                args.motion_mode,
                rot_deg,
                trans_m,
                objects_by_id,
                depths,
                imu_boxes,
                hands_info,
                assoc,
            )
        writer.stdin.write(vis.tobytes())

        # Save selected keyframe previews for quick visual QA
        rel_f = fidx - args.start_frame
        if args.preview_dir is not None and rel_f in (0, 50, 100, 150, 200, 300, 400, 500, 590):
            cv2.imwrite(str(args.preview_dir / f"frame_{fidx:04d}_t{t_cur:.0f}s.jpg"), vis)

        # Stats & JSONL
        stats["frames"] += 1
        if hands_info:
            stats["frames_with_hand"] += 1
        any_ov, any_held = False, False
        for side, r in assoc.items():
            if r["raw_overlap"] is not None:
                any_ov = True
                lbl = r["raw_overlap"]["label"]
                stats["overlap_label_counts"][lbl] = stats["overlap_label_counts"].get(lbl, 0) + 1
            if r["held"] is not None:
                any_held = True
                lbl = r["held"]["label"]
                stats["held_label_counts"][lbl] = stats["held_label_counts"].get(lbl, 0) + 1
        if any_ov:
            stats["frames_with_overlap"] += 1
        if any_held:
            stats["frames_with_held"] += 1

        if jsonl_f is not None:
            rec = dict(
                frame=fidx,
                t=round(t_cur, 3),
                rel_t=round(rel_sec, 3),
                rot_deg=round(rot_deg, 2),
                trans_m=round(trans_m, 4),
                n_imu_boxes=len(imu_boxes),
                hands={
                    hi["side"]: dict(
                        hand_box=[round(v, 1) for v in hi["hand_box_vid"]],
                        grasp_box=[round(v, 1) for v in hi["grasp_box_vid"]],
                        holding_motion=hi["holding"],
                        held_score=round(hi["held_score"], 3),
                        raw_overlap=assoc[hi["side"]]["raw_overlap"],
                        held=assoc[hi["side"]]["held"],
                    )
                    for hi in hands_info
                },
            )
            jsonl_f.write(json.dumps(rec) + "\n")

    cap.release()
    writer.stdin.close()
    writer.wait()
    if jsonl_f is not None:
        jsonl_f.close()

    print("Done! Summary:", json.dumps(stats, indent=2), flush=True)
    print(f"Wrote video: {args.out_video}", flush=True)


if __name__ == "__main__":
    main()
