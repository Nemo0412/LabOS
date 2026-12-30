#!/usr/bin/env python3
"""Rolling 2s-vs-2s IMU-Aligned RGB-Diff Event-Triggered Object Detection + IMU Tracking + Right-Side Hand Tracking.

Mechanism:
  1. Run clean open-vocabulary object detection (GroundingDINO) once on frame 0 of the clip.
  2. On every subsequent frame:
     - Propagate all object bounding boxes purely via 6-DoF IMU/VIO pose (ZERO detector calls!).
     - Run classical HandPoints + HeldObjects hand tracking (displayed in two clean boxes on the right panel).
     - Compare the current 2-second window [t-2s, t] against the previous 2-second window [t-4s, t-2s],
       ALL aligned into current camera frame C_t via exact FISHEYE624 IMU/VIO warping with hand regions masked out.
     - Compute the unified 2s-vs-2s scene change ratio (illumination-normalized RGB diff + newly revealed bench FOV).
     - ONLY when a major scene/object change (>= 28%, matching ~19-20s big transition scale) occurs for
       `confirm_frames` consecutive frames (with a 4.0s cooldown), re-run object detection on frame t.
     - Newly appeared objects flash in bright RED for ~0.4s (4 frames) and immediately turn GREEN as IMU takes over.

Usage:
  /home/lls/workspace/LabOS/ar_agent/.venv/bin/python imu_triggered_object_tracker.py \
    --vrs "/path/to/recording.vrs" \
    --ego-dir "/path/to/ego" \
    --detector-python /mnt/ssd_ext/lls/handtrack/venv/bin/python \
    --start-frame 400 --duration 60 \
    --out-video /home/lls/workspace/Labos_Handobject/outputs/Exp0_Nanodrop_imu_2s_triggered_clean_1min.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from held_object import HeldObjects, _box
from imu_object_hand_tracker import (
    Fisheye624Camera,
    FisheyeIMUHandPoints,
    HeldObjectAssociator,
    build_object_3d_anchors,
    draw_corner_brackets,
    estimate_object_depths,
    ffmpeg_writer,
    integrate_gyro_R_C1_C0,
    interp_T_W_C,
    load_sensors,
    project_anchors_to_box,
    project_anchors_to_poly_and_box,
    put_tag,
    white_balance_gray_world,
)


# -------------------- persistent GPU detector client --------------------

class DetectorClient:
    """Keeps GroundingDINO loaded once in a persistent worker subprocess (~0.15s per triggered call)."""

    def __init__(
        self,
        video_path: Path,
        detector_python: str,
        model_id: str = "IDEA-Research/grounding-dino-base",
        cuda_visible_devices: str | None = None,
        clean_mode: bool = True,
        max_objects: int | None = 10,
    ):
        env = os.environ.copy()
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        cmd = [
            detector_python,
            str(SCRIPT_DIR / "detect_objects_keyframe.py"),
            "--video",
            str(video_path),
            "--server",
            "--model-id",
            model_id,
        ]
        if clean_mode:
            cmd.append("--clean")
        if max_objects is not None:
            cmd.extend(["--max-objects", str(int(max_objects))])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Detector server failed to start:\n{err}")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"Unexpected detector server handshake: {info}")
        self.device = info.get("device", "unknown")

    def detect(self, frame_idx: int) -> list[dict]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"frame": int(frame_idx)}) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Detector server exited unexpectedly:\n{err}")
        resp = json.loads(resp_line)
        if "error" in resp:
            raise RuntimeError(f"Detector server error on frame {frame_idx}: {resp['error']}")
        return resp["objects"]

    def close(self):
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


# -------------------- Rolling 2s-vs-2s IMU-aligned RGB scene-change detector --------------------

class IMUSceneChangeDetector:
    """Compares the current 2-second window [t-2s, t] against the previous 2-second window [t-4s, t-2s],
    warping all frames into current camera frame C_t using exact FISHEYE624 IMU/VIO poses and masking out hands.
    """

    def __init__(
        self,
        cam: Fisheye624Camera,
        flat_rays: np.ndarray,
        flat_valid_idx: np.ndarray,
        valid_work: np.ndarray,
        fps: float = 10.0,
        work_w: int = 160,
        work_h: int = 120,
        bench_depth_m: float = 0.65,
        window_sec: float = 2.0,
        px_diff_thr: float = 26.0,
        unified_change_thr: float = 0.28,
        confirm_frames: int = 2,
        cooldown_frames: int = 40,
    ):
        self.cam = cam
        self.w = work_w
        self.h = work_h
        self.fps = float(fps)
        self.win_frames = max(6, int(round(window_sec * fps)))
        self.valid_work = valid_work
        self.flat_rays = flat_rays
        self.flat_valid_idx = flat_valid_idx
        self.flat_pts_bench = flat_rays * (bench_depth_m / np.maximum(flat_rays[:, 2:3], 1e-4))

        self.px_diff_thr = px_diff_thr
        self.unified_change_thr = unified_change_thr
        self.confirm_frames = confirm_frames
        self.cooldown_frames = cooldown_frames

        self.bench_mask = np.zeros((self.h, self.w), dtype=bool)
        self.bench_mask[int(0.30 * self.h):, :] = True

        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_hand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

        # Ring buffer of (small_bgr, wb_blur, hand_excl_mask, T_W_C, t_sec) spanning 2 * window_sec
        self.buf: deque = deque(maxlen=2 * self.win_frames + 2)
        self.t_ref: float = 0.0
        self.last_det_frame: int = -10**9
        self.streak: int = 0

    def _prep_frame(self, frame_bgr: np.ndarray, hands: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        small = cv2.resize(frame_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        wb = cv2.GaussianBlur(white_balance_gray_world(small), (5, 5), 0)
        hmask = np.zeros((self.h, self.w), dtype=np.uint8)
        for h in hands:
            bm = h["blob"].astype(np.uint8)
            if bm.shape != (self.h, self.w):
                bm = cv2.resize(bm, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            hmask |= bm
            ys, xs = np.nonzero(bm)
            if len(xs):
                x0 = max(0, int(xs.min()) - 8)
                x1 = min(self.w, int(xs.max()) + 8)
                y0 = max(0, int(ys.min()) - 6)
                hmask[y0:, x0:x1] = 1
        hand_excl = cv2.dilate(hmask, self.k_hand) > 0
        return small, wb, hand_excl

    def push_frame(self, frame_bgr: np.ndarray, T_W_C: np.ndarray, t_sec: float, hands: list[dict]):
        small, wb, hand_excl = self._prep_frame(frame_bgr, hands)
        self.buf.append((small, wb, hand_excl, T_W_C.copy(), float(t_sec)))

    def mark_detected(self, t_sec: float, frame_idx: int):
        self.t_ref = float(t_sec)
        self.last_det_frame = int(frame_idx)
        self.streak = 0

    def _warp_to_cur(
        self,
        src_wb: np.ndarray,
        src_excl: np.ndarray,
        T_Csrc_Ct: np.ndarray,
        is_identity: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if is_identity:
            ov = self.valid_work & (src_wb.max(axis=2) > 25)
            return src_wb, ov & (~src_excl), ov
        p = self.flat_pts_bench @ T_Csrc_Ct[:3, :3].T + T_Csrc_Ct[:3, 3]
        uv, ok = self.cam.project_vid_batch(p)
        mx = np.full(self.h * self.w, -1.0, dtype=np.float32)
        my = np.full(self.h * self.w, -1.0, dtype=np.float32)
        good = self.flat_valid_idx[ok]
        mx[good] = (uv[ok, 0] * (self.w / float(self.cam.vid_w)) - 0.5).astype(np.float32)
        my[good] = (uv[ok, 1] * (self.h / float(self.cam.vid_h)) - 0.5).astype(np.float32)
        mx = mx.reshape(self.h, self.w)
        my = my.reshape(self.h, self.w)
        w_img = cv2.remap(src_wb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_ex = (
            cv2.remap(
                src_excl.astype(np.uint8),
                mx,
                my,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=1,
            )
            > 0
        )
        ov = (mx >= 1) & (mx < self.w - 2) & (my >= 1) & (my < self.h - 2) & self.valid_work & (w_img.max(axis=2) > 25)
        return w_img, ov & (~w_ex), ov

    def _window_composite(self, samples: list[tuple], T_W_Ct: np.ndarray, first_is_cur: bool = False):
        acc = np.zeros((self.h, self.w, 3), dtype=np.float32)
        cnt = np.zeros((self.h, self.w), dtype=np.float32)
        ov_any = np.zeros((self.h, self.w), dtype=bool)
        for i, (_, wb, ex, T_W_Cs, _) in enumerate(samples):
            is_id = first_is_cur and (i == 0)
            T_Cs_Ct = np.eye(4, dtype=np.float64) if is_id else (np.linalg.inv(T_W_Cs) @ T_W_Ct)
            w_img, valid, ov = self._warp_to_cur(wb, ex, T_Cs_Ct, is_identity=is_id)
            acc[valid] += w_img[valid]
            cnt[valid] += 1.0
            ov_any |= ov
        ok = cnt >= 1.0
        out = np.zeros((self.h, self.w, 3), dtype=np.float32)
        out[ok] = acc[ok] / cnt[ok, None]
        return out, ok, ov_any

    def evaluate(self, frame_idx: int) -> dict:
        """Evaluate current 2s window [t-2s, t] vs previous 2s window [t-4s, t-2s] from ring buffer."""
        small, _, hand_excl, T_W_Ct, _ = self.buf[-1]
        n = len(self.buf)
        W_f = self.win_frames

        rgb_diff = np.zeros((self.h, self.w), dtype=np.float32)
        changed_clean = np.zeros((self.h, self.w), dtype=np.uint8)
        bench_valid = self.valid_work & self.bench_mask & (small.max(axis=2) > 25) & (~hand_excl)
        overlap_prv = np.zeros((self.h, self.w), dtype=bool)
        eval_mask = np.zeros((self.h, self.w), dtype=bool)

        unified_change = 0.0
        rgb_ov_ratio = 0.0
        new_fov_ratio = 0.0
        mean_rgb_diff = 0.0

        if n >= 2 * W_f:
            # Sample 4 evenly spaced frames from [t-2s..t] and 4 from [t-4s..t-2s]
            cur_offsets = [1, int(round(0.35 * W_f)), int(round(0.68 * W_f)), W_f]
            prv_offsets = [W_f + 1, int(round(1.35 * W_f)), int(round(1.68 * W_f)), 2 * W_f]
            cur_samples = [self.buf[n - k] for k in cur_offsets]
            prv_samples = [self.buf[n - k] for k in prv_offsets]

            m_cur, ok_cur, _ = self._window_composite(cur_samples, T_W_Ct, first_is_cur=True)
            m_prv, ok_prv, overlap_prv = self._window_composite(prv_samples, T_W_Ct, first_is_cur=False)

            eval_mask = ok_cur & ok_prv & bench_valid
            new_fov_mask = bench_valid & (~overlap_prv)
            denom = max(1.0, float(bench_valid.sum()))
            new_fov_ratio = float(new_fov_mask.sum()) / denom

            if eval_mask.sum() >= 150:
                gain = m_cur[eval_mask].mean(axis=0) / np.maximum(m_prv[eval_mask].mean(axis=0), 1.0)
                gain = np.clip(gain, 0.70, 1.45)
                m_prv_g = np.clip(m_prv * gain[None, None, :], 0.0, 255.0)
                diff_map = np.linalg.norm(m_cur - m_prv_g, axis=2) / np.sqrt(3.0)
                rgb_diff = np.where(eval_mask, diff_map, 0.0).astype(np.float32)
                mean_rgb_diff = float(diff_map[eval_mask].mean())

                ch_raw = ((diff_map > self.px_diff_thr) & eval_mask).astype(np.uint8)
                changed_clean = cv2.morphologyEx(ch_raw, cv2.MORPH_OPEN, self.k_open)
                rgb_ov_ratio = float(changed_clean.sum()) / float(eval_mask.sum())

            unified_change = (float(changed_clean.sum()) + float(new_fov_mask.sum())) / denom

        above_thr = unified_change >= self.unified_change_thr
        if above_thr:
            self.streak += 1
        else:
            self.streak = 0

        cooldown_ok = (frame_idx - self.last_det_frame) >= self.cooldown_frames
        trigger = above_thr and (self.streak >= self.confirm_frames) and cooldown_ok

        reason = "2s_SCENE_CHANGE" if above_thr else "OK"
        return dict(
            trigger=trigger,
            above_thr=above_thr,
            reason=reason,
            unified_change=unified_change,
            rgb_ov_ratio=rgb_ov_ratio,
            new_fov_ratio=new_fov_ratio,
            mean_rgb_diff=mean_rgb_diff,
            streak=self.streak,
            rgb_diff=rgb_diff,
            changed_mask=changed_clean,
            eval_mask=eval_mask,
            hand_mask=hand_excl,
            overlap_mask=overlap_prv,
        )


# -------------------- dynamic 3D object registry --------------------

def _iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _center_dist_norm(a: list[float], b: list[float], vid_w: float) -> float:
    ax, ay = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bx, by = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return float(np.hypot(ax - bx, ay - by)) / max(1.0, vid_w)


def _lift_box_to_world(box: list[float], depth_m: float, T_W_Ct: np.ndarray, cam: Fisheye624Camera) -> np.ndarray:
    """Lift a 2D box perimeter into 32 clockwise-ordered 3D points in WORLD frame."""
    fake_obj = [{"id": 0, "box": box}]
    pts_Ct = build_object_3d_anchors(fake_obj, {0: depth_m}, cam)[0]
    finite = np.isfinite(pts_Ct).all(axis=1)
    pts_W = np.full_like(pts_Ct, np.nan)
    pts_W[finite] = pts_Ct[finite] @ T_W_Ct[:3, :3].T + T_W_Ct[:3, 3]
    return pts_W


class DynamicObjectRegistry:
    """Maintains clean 3D object anchors across event-triggered re-detections:
    - On normal frames: projects existing 3D anchors purely via IMU/VIO (0 detector calls).
    - On triggered frames: matches fresh detections against IMU-propagated boxes, keeps existing objects GREEN,
      highlights brand-new / relocated objects in RED for `new_flash_frames` frames, then immediately turns them GREEN.
    """

    def __init__(self, cam: Fisheye624Camera, new_flash_frames: int = 4):
        self.cam = cam
        self.new_flash_frames = max(1, int(new_flash_frames))
        self.next_id = 0
        self.objects: dict[int, dict] = {}
        self.depths: dict[int, float] = {}
        self.anchors_W: dict[int, np.ndarray] = {}
        self.anchors_Cref: dict[int, np.ndarray] = {}
        self.new_until: dict[int, int] = {}

    def initialize(
        self,
        dets: list[dict],
        depths_by_det_id: dict[int, float],
        T_W_C0: np.ndarray,
        frame_idx: int,
    ):
        self.objects.clear()
        self.depths.clear()
        self.anchors_W.clear()
        self.anchors_Cref.clear()
        self.new_until.clear()
        self.next_id = 0
        for d in dets:
            oid = self.next_id
            self.next_id += 1
            z = float(depths_by_det_id.get(d["id"], 0.65))
            obj = dict(id=oid, label=d["label"], score=d["score"], box=d["box"], graspable=d["graspable"])
            self.objects[oid] = obj
            self.depths[oid] = z
            self.anchors_W[oid] = _lift_box_to_world(d["box"], z, T_W_C0, self.cam)
            self.anchors_Cref[oid] = build_object_3d_anchors([obj], {oid: z}, self.cam)[oid]
            self.new_until[oid] = frame_idx - 1

    def project(
        self,
        T_W_Ct: np.ndarray,
        R_Ct_Cref: np.ndarray | None = None,
        pure_rotation: bool = False,
    ) -> tuple[dict[int, list[float]], dict[int, np.ndarray], dict[int, np.ndarray]]:
        T_Ct_W = np.linalg.inv(T_W_Ct)
        imu_boxes: dict[int, list[float]] = {}
        imu_polys: dict[int, np.ndarray] = {}
        imu_corners: dict[int, np.ndarray] = {}
        for oid in list(self.objects.keys()):
            if pure_rotation and R_Ct_Cref is not None:
                T_rot = np.eye(4, dtype=np.float64)
                T_rot[:3, :3] = R_Ct_Cref
                res = project_anchors_to_poly_and_box(self.anchors_Cref[oid], T_rot, self.cam, pure_rotation=True)
            else:
                res = project_anchors_to_poly_and_box(self.anchors_W[oid], T_Ct_W, self.cam, pure_rotation=False)
            if res is not None:
                imu_polys[oid], imu_corners[oid], imu_boxes[oid] = res

        # Light projected-box dedup so no two active boxes stack on top of each other
        ordered = sorted(imu_boxes.keys(), key=lambda i: (-self.new_until.get(i, -1), -self.objects[i]["score"]))
        kept_ids: list[int] = []
        for oid in ordered:
            dup = False
            for kid in kept_ids:
                if _iou(imu_boxes[oid], imu_boxes[kid]) > 0.42:
                    dup = True
                    break
            if not dup:
                kept_ids.append(oid)
        kept_set = set(kept_ids)
        return (
            {i: imu_boxes[i] for i in kept_ids},
            {i: imu_polys[i] for i in kept_ids},
            {i: imu_corners[i] for i in kept_ids},
        )

    def merge_redetection(
        self,
        new_dets: list[dict],
        cur_imu_boxes: dict[int, list[float]],
        T_W_Ct: np.ndarray,
        frame_idx: int,
    ) -> list[dict]:
        """Match fresh detections on frame `frame_idx` against IMU-predicted boxes.
        Returns list of newly appeared / relocated objects.
        """
        matched_old: set[int] = set()
        new_events: list[dict] = []

        def bench_depth_prior(box: list[float], label: str) -> float:
            cy = 0.5 * (box[1] + box[3]) / float(self.cam.vid_h)
            z = float(np.clip(0.95 - 0.50 * cy, 0.45, 0.95))
            if label == "monitor":
                z = max(z, 0.80)
            return z

        for d in new_dets:
            best_oid, best_score = None, 0.0
            # 1) Same-label match (IoU >= 0.20 OR nearby center < 8% frame width)
            for oid, obox in cur_imu_boxes.items():
                if oid in matched_old or self.objects[oid]["label"] != d["label"]:
                    continue
                iou_v = _iou(d["box"], obox)
                cd = _center_dist_norm(d["box"], obox, float(self.cam.vid_w))
                if iou_v >= 0.20 or cd < 0.08:
                    sc = iou_v + max(0.0, 0.25 - cd)
                    if sc > best_score:
                        best_score, best_oid = sc, oid

            # 2) Cross-label spatial match so static object isn't flagged NEW under a synonym label
            if best_oid is None:
                best_iou_any = 0.0
                for oid, obox in cur_imu_boxes.items():
                    if oid in matched_old:
                        continue
                    v = _iou(d["box"], obox)
                    if v > best_iou_any:
                        best_iou_any, best_oid = v, oid
                if best_iou_any < 0.35:
                    best_oid = None

            if best_oid is not None:
                matched_old.add(best_oid)
                z = self.depths[best_oid]
                self.objects[best_oid]["score"] = d["score"]
                self.objects[best_oid]["box"] = d["box"]
                self.anchors_W[best_oid] = _lift_box_to_world(d["box"], z, T_W_Ct, self.cam)
                self.anchors_Cref[best_oid] = build_object_3d_anchors(
                    [self.objects[best_oid]], {best_oid: z}, self.cam
                )[best_oid]
            else:
                oid = self.next_id
                self.next_id += 1
                z = bench_depth_prior(d["box"], d["label"])
                obj = dict(id=oid, label=d["label"], score=d["score"], box=d["box"], graspable=d["graspable"])
                self.objects[oid] = obj
                self.depths[oid] = z
                self.anchors_W[oid] = _lift_box_to_world(d["box"], z, T_W_Ct, self.cam)
                self.anchors_Cref[oid] = build_object_3d_anchors([obj], {oid: z}, self.cam)[oid]
                # Flash RED briefly (e.g. 4 frames = 0.4s), then immediately turn GREEN!
                self.new_until[oid] = frame_idx + (self.new_flash_frames - 1)
                new_events.append(obj)

        # Prune stale objects whose predicted center is inside current FOV but wasn't re-detected
        for oid, obox in list(cur_imu_boxes.items()):
            if oid in matched_old:
                continue
            cx = 0.5 * (obox[0] + obox[2])
            cy = 0.5 * (obox[1] + obox[3])
            in_fov = (0.03 * self.cam.vid_w < cx < 0.97 * self.cam.vid_w) and (
                0.08 * self.cam.vid_h < cy < 0.95 * self.cam.vid_h
            )
            if in_fov:
                del self.objects[oid]
                del self.depths[oid]
                del self.anchors_W[oid]
                del self.anchors_Cref[oid]
                self.new_until.pop(oid, None)

        return new_events


# -------------------- right-side dedicated Hand Tracking card --------------------

def _render_hand_card(
    frame_bgr: np.ndarray,
    side: str,
    hi: dict | None,
    assoc_res: dict | None,
    card_w: int,
    card_h: int,
) -> np.ndarray:
    """Render one clean dedicated Hand Tracking box (LEFT or RIGHT) for the right panel."""
    H, W = frame_bgr.shape[:2]
    card = np.full((card_h, card_w, 3), (18, 21, 28), dtype=np.uint8)
    hdr_h = 26
    ftr_h = 26
    img_h = card_h - hdr_h - ftr_h
    hdr_col = (195, 130, 20) if side == "left" else (25, 130, 210)
    box_col = (255, 210, 0) if side == "left" else (0, 200, 255)

    cv2.rectangle(card, (0, 0), (card_w, hdr_h), hdr_col, -1)
    cv2.putText(
        card,
        f"{side.upper()} HAND TRACKING",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if hi is None:
        cv2.putText(
            card,
            "Hand not in view",
            (max(12, card_w // 2 - 68), hdr_h + img_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (115, 125, 140),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(card, (0, card_h - ftr_h), (card_w, card_h), (26, 30, 38), -1)
        cv2.putText(card, "Status: idle", (8, card_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 148, 162), 1, cv2.LINE_AA)
        cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (70, 78, 92), 1)
        return card

    # Zoomed crop centered around the tracked hand (+ generous padding so held object is visible!)
    hx0, hy0, hx1, hy1 = hi["hand_box_vid"]
    cx, cy = 0.5 * (hx0 + hx1), 0.5 * (hy0 + hy1)
    bw, bh = max(90.0, hx1 - hx0), max(90.0, hy1 - hy0)
    # Match card aspect ratio
    aspect = card_w / float(max(1, img_h))
    span_h = max(bh * 1.9, bw * 1.9 / aspect, 210.0)
    span_w = span_h * aspect
    x0 = int(round(np.clip(cx - 0.5 * span_w, 0, max(0, W - span_w))))
    y0 = int(round(np.clip(cy - 0.5 * span_h, 0, max(0, H - span_h))))
    x1 = int(round(min(W, x0 + span_w)))
    y1 = int(round(min(H, y0 + span_h)))

    crop = frame_bgr[y0:y1, x0:x1].copy()
    ch, cw = crop.shape[:2]
    if ch > 4 and cw > 4:
        # Draw crisp hand contour + palm dot + hand box ONLY inside this right-side hand-tracking card
        h = hi["hand"]
        b_full = cv2.resize(h["blob"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        b_crop = b_full[y0:y1, x0:x1]
        cs, _ = cv2.findContours(b_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(crop, cs, -1, box_col, 2, cv2.LINE_AA)

        sx, sy = W / 640.0, H / 480.0
        px = int(round(h["palm"][0] * sx)) - x0
        py = int(round(h["palm"][1] * sy)) - y0
        cv2.circle(crop, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(crop, (px, py), 4, box_col, -1, cv2.LINE_AA)

        rx0, ry0 = int(round(hx0)) - x0, int(round(hy0)) - y0
        rx1, ry1 = int(round(hx1)) - x0, int(round(hy1)) - y0
        cv2.rectangle(crop, (rx0, ry0), (rx1, ry1), box_col, 2, cv2.LINE_AA)

        resized = cv2.resize(crop, (card_w, img_h), interpolation=cv2.INTER_AREA)
        card[hdr_h:hdr_h + img_h, 0:card_w] = resized

    # Footer: held object or tracking status
    held = assoc_res["held"] if (assoc_res is not None) else None
    if held is not None:
        cv2.rectangle(card, (0, card_h - ftr_h), (card_w, card_h), (35, 115, 55), -1)
        ftr_txt = f"Holding: {held['label']}"
        ftr_col = (240, 255, 240)
    else:
        cv2.rectangle(card, (0, card_h - ftr_h), (card_w, card_h), (28, 33, 42), -1)
        ftr_txt = "Tracking (empty hand)"
        ftr_col = (195, 210, 225)
    cv2.putText(card, ftr_txt, (8, card_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ftr_col, 1, cv2.LINE_AA)
    cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), box_col, 2)
    return card


# -------------------- clean dashboard rendering (1600x844) --------------------

def render_triggered_dashboard(
    frame_bgr: np.ndarray,
    t_sec: float,
    rel_sec: float,
    frame_idx: int,
    motion_mode: str,
    rot_deg: float,
    trans_m: float,
    registry: DynamicObjectRegistry,
    imu_boxes: dict[int, list[float]],
    hands_info: list[dict],
    assoc: dict[str, dict],
    chg: dict,
    history: deque,
    det_calls: int,
    total_processed: int,
    just_triggered: bool,
    redetect_pill_ttl: int,
    last_trigger_info: str,
    unified_thr: float,
) -> np.ndarray:
    """Clean 1600x844 visualization:
    LEFT         (1040x780): ONLY clean object detection boxes (GREEN=IMU tracked, RED=brand new -> turns GREEN!)
    RIGHT-TOP    (560x240) : Live 2s-vs-2s IMU-Aligned RGB Diff Heatmap ([t-2s..t] vs [t-4s..t-2s])
    RIGHT-MID    (560x170) : Rolling 2s-vs-2s Scene Change Signal vs Threshold (28%) + RED trigger markers
    RIGHT-BOTTOM (560x370) : TWO clean dedicated Hand Tracking boxes (LEFT HAND + RIGHT HAND)
    """
    hud_h = 64
    left_w, left_h = 1040, 780
    right_w = 560
    rt_h = 240
    rm_h = 170
    rb_h = left_h - rt_h - rm_h  # 370
    total_w = left_w + right_w
    total_h = hud_h + left_h

    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    canvas[:hud_h] = (20, 22, 28)

    # ---------- LEFT PANEL: ONLY Clean Object Detection Boxes ----------
    vis = frame_bgr.copy()
    n_new_red = 0
    for oid, obox in imu_boxes.items():
        obj = registry.objects[oid]
        x0, y0, x1, y1 = [int(round(v)) for v in obox]
        is_new = frame_idx <= registry.new_until.get(oid, -1)
        if is_new:
            n_new_red += 1
            # Brand-new detected object: bright RED box (briefly flashes red, then immediately turns green!)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (20, 20, 255), 3, cv2.LINE_AA)
            draw_corner_brackets(vis, x0, y0, x1, y1, (255, 255, 255), length=14, thickness=2)
            put_tag(vis, f"NEW: {obj['label']}", (x0, max(22, y0 - 4)), (15, 15, 225), scale=0.58, thickness=2)
        else:
            # Clean green IMU-tracked object box
            cv2.rectangle(vis, (x0, y0), (x1, y1), (55, 220, 90), 2, cv2.LINE_AA)
            put_tag(vis, f"{obj['label']}", (x0, max(20, y0 - 3)), (24, 118, 44), scale=0.50, thickness=1)

    # Compact non-intrusive pill on trigger flash (no full-screen red wash!)
    if just_triggered or redetect_pill_ttl > 0:
        put_tag(
            vis,
            f"RE-DETECTED ({last_trigger_info})",
            (18, 38),
            (15, 15, 220),
            fg_color=(255, 255, 255),
            scale=0.65,
            thickness=2,
        )

    left_panel = cv2.resize(vis, (left_w, left_h), interpolation=cv2.INTER_AREA)

    # ---------- RIGHT-TOP: 2s-vs-2s IMU-Aligned RGB Diff Heatmap ----------
    diff_norm = np.clip(chg["rgb_diff"] * (255.0 / 65.0), 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(diff_norm, cv2.COLORMAP_INFERNO)
    # Show new FOV (unseen in previous 2s window) in deep cyan-blue, hands in muted gray
    heat[~chg["overlap_mask"]] = (110, 60, 20)
    heat[chg["hand_mask"]] = (48, 52, 62)
    h_bench = int(0.30 * heat.shape[0])
    heat[:h_bench] = (heat[:h_bench].astype(np.float32) * 0.30).astype(np.uint8)
    cs_ch, _ = cv2.findContours(chg["changed_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(heat, cs_ch, -1, (0, 255, 255), 1, cv2.LINE_AA)

    rt_panel = cv2.resize(heat, (right_w, rt_h), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(rt_panel, (0, 0), (right_w, 26), (24, 28, 36), -1)
    cv2.putText(
        rt_panel,
        "2s-vs-2s IMU-Aligned RGB Diff: [t-2s..t] vs [t-4s..t-2s]",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (230, 236, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(rt_panel, (0, rt_h - 26), (right_w, rt_h), (20, 24, 30), -1)
    m_col = (60, 90, 255) if chg["above_thr"] else (165, 230, 185)
    m_txt = (
        f"2sChange={chg['unified_change']*100:4.1f}% (thr {unified_thr*100:.0f}%) | "
        f"RGBdiff={chg['rgb_ov_ratio']*100:4.1f}%  NewFOV={chg['new_fov_ratio']*100:4.1f}%"
    )
    cv2.putText(rt_panel, m_txt, (8, rt_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, m_col, 1, cv2.LINE_AA)

    # ---------- RIGHT-MIDDLE: Rolling 2s-vs-2s Scene Change Signal ----------
    plot = np.full((rm_h, right_w, 3), (22, 25, 32), dtype=np.uint8)
    cv2.putText(
        plot,
        "2s-vs-2s Scene Change Signal vs Threshold (RED = Re-Detect Trigger)",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (218, 226, 238),
        1,
        cv2.LINE_AA,
    )
    px0, py0, px1, py1 = 42, 26, right_w - 14, rm_h - 20
    cv2.rectangle(plot, (px0, py0), (px1, py1), (55, 62, 76), 1)
    y_max = 0.70

    def val_to_y(v: float) -> int:
        f = float(np.clip(v / y_max, 0.0, 1.0))
        return int(round(py1 - f * (py1 - py0)))

    y_thr = val_to_y(unified_thr)
    for x in range(px0, px1, 10):
        cv2.line(plot, (x, y_thr), (min(px1, x + 5), y_thr), (80, 195, 255), 1)
    cv2.putText(plot, f"{unified_thr*100:.0f}%", (4, y_thr + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 210, 255), 1)
    cv2.putText(plot, "0%", (16, py1 + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 155, 170), 1)
    cv2.putText(plot, f"{y_max*100:.0f}%", (6, py0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 155, 170), 1)

    if len(history) >= 2:
        n_pts = len(history)
        max_hist = history.maxlen or 220
        xs = [int(round(px0 + (px1 - px0) * (i / max(1, max_hist - 1)))) for i in range(n_pts)]
        pts_u = []
        for i, item in enumerate(history):
            x = xs[i]
            pts_u.append((x, val_to_y(item["unified_change"])))
            if item["triggered"]:
                cv2.line(plot, (x, py0), (x, py1), (20, 20, 255), 2)
                cv2.putText(plot, "DET", (max(px0, x - 10), py0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 80, 255), 1)
        cv2.polylines(plot, [np.array(pts_u, dtype=np.int32)], False, (90, 240, 165), 2, cv2.LINE_AA)

    cv2.putText(
        plot,
        "Green=2s-vs-2s SceneChange%   CyanDash=28% Threshold   RED=New Obj Detection",
        (8, rm_h - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (170, 178, 192),
        1,
        cv2.LINE_AA,
    )

    # ---------- RIGHT-BOTTOM: TWO Clean Hand Tracking Boxes (LEFT & RIGHT) ----------
    rb = np.full((rb_h, right_w, 3), (16, 19, 25), dtype=np.uint8)
    imu_pct = 100.0 * max(0, total_processed - det_calls) / max(1, total_processed)
    cv2.putText(
        rb,
        f"Hand Tracking (Left & Right) | Det Calls: {det_calls}/{total_processed} (IMU: {imu_pct:.1f}%)",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 232, 245),
        1,
        cv2.LINE_AA,
    )

    by_side = {hi["side"]: hi for hi in hands_info}
    pad_x = 10
    gap_x = 10
    card_w = (right_w - 2 * pad_x - gap_x) // 2  # 265
    card_h = rb_h - 34  # 336

    left_card = _render_hand_card(frame_bgr, "left", by_side.get("left"), assoc.get("left"), card_w, card_h)
    right_card = _render_hand_card(frame_bgr, "right", by_side.get("right"), assoc.get("right"), card_w, card_h)
    rb[28:28 + card_h, pad_x:pad_x + card_w] = left_card
    rb[28:28 + card_h, pad_x + card_w + gap_x:pad_x + 2 * card_w + gap_x] = right_card

    # Assemble full canvas
    canvas[hud_h:hud_h + left_h, 0:left_w] = left_panel
    canvas[hud_h:hud_h + rt_h, left_w:total_w] = rt_panel
    canvas[hud_h + rt_h:hud_h + rt_h + rm_h, left_w:total_w] = plot
    canvas[hud_h + rt_h + rm_h:total_h, left_w:total_w] = rb
    cv2.line(canvas, (left_w, hud_h), (left_w, total_h), (85, 95, 115), 2)
    cv2.line(canvas, (left_w, hud_h + rt_h), (total_w, hud_h + rt_h), (85, 95, 115), 2)
    cv2.line(canvas, (left_w, hud_h + rt_h + rm_h), (total_w, hud_h + rt_h + rm_h), (85, 95, 115), 2)

    # Top HUD bar
    if just_triggered:
        canvas[:hud_h] = (20, 20, 125)
    mode_badge = "RE-DETECTING NEW OBJECTS" if (just_triggered or n_new_red > 0) else "PURE IMU TRACKING (0 det)"
    badge_col = (90, 95, 255) if (just_triggered or n_new_red > 0) else (90, 235, 140)
    line1 = (
        f"Exp0 Nanodrop (2s-vs-2s IMU-Aligned RGB Trigger) | t={t_sec:5.1f}s (+{rel_sec:4.1f}s, f={frame_idx}) | "
        f"IMU({motion_mode}): dRot={rot_deg:4.1f}deg dPos={trans_m*100:4.1f}cm | "
        f"DetCalls={det_calls}/{total_processed} (IMU {imu_pct:.1f}%)"
    )
    cv2.putText(canvas, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (235, 240, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"MODE: {mode_badge}", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_col, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Objects: {len(imu_boxes)} (GREEN=Tracked, RED=New Object -> Immediately Green)",
        (460, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (225, 232, 242),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vrs", type=Path, required=True)
    ap.add_argument("--ego-dir", type=Path, required=True)
    ap.add_argument("--detector-python", type=str, default="/mnt/ssd_ext/lls/handtrack/venv/bin/python")
    ap.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES for detector worker")
    ap.add_argument("--start-frame", type=int, default=400)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--warmup-frames", type=int, default=50)
    ap.add_argument("--motion-mode", choices=["vio_imu", "gyro"], default="vio_imu")
    # Rolling 2s-vs-2s scene-change trigger parameters (calibrated to ~19-20s major transition scale)
    ap.add_argument("--window-sec", type=float, default=2.0, help="Compare [t-W..t] against [t-2W..t-W] (seconds)")
    ap.add_argument("--px-diff-thr", type=float, default=26.0, help="Per-pixel RGB diff threshold (0..255)")
    ap.add_argument("--unified-thr", type=float, default=0.28, help="Unified 2s-vs-2s scene change threshold (0..1)")
    ap.add_argument("--confirm-frames", type=int, default=2, help="Consecutive frames above thr before triggering")
    ap.add_argument("--cooldown-sec", type=float, default=4.0, help="Minimum seconds between consecutive detections")
    ap.add_argument("--new-flash-frames", type=int, default=4, help="Frames to flash NEW object box RED before turning GREEN")
    ap.add_argument("--max-objects", type=int, default=10, help="Max clean non-overlapping objects per detection")
    ap.add_argument("--out-video", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    video_path = args.ego_dir / "ego_rgb.mp4"
    meta = json.loads((args.ego_dir / "meta.json").read_text())
    fps = float(meta["rgb_fps"])
    vid_w, vid_h = int(meta["video_size"][0]), int(meta["video_size"][1])

    print("Starting persistent GroundingDINO detector server (clean mode)...", flush=True)
    det_client = DetectorClient(
        video_path,
        args.detector_python,
        cuda_visible_devices=args.gpu,
        clean_mode=True,
        max_objects=args.max_objects,
    )
    print(f"Detector server ready on device={det_client.device}", flush=True)

    try:
        print("Loading Aria VRS calibration & IMU/VIO sensors...", flush=True)
        sensors = load_sensors(args.vrs, args.ego_dir)
        cam = Fisheye624Camera(sensors["rgb_cal"], vid_w, vid_h)

        n_clip = int(round(args.duration * fps))
        end_frame = min(len(sensors["rgb_t"]), args.start_frame + n_clip)
        min_warmup = max(args.warmup_frames, int(round(2.2 * args.window_sec * fps)))
        warmup_start = max(0, args.start_frame - min_warmup)

        # 1) Initial clean object detection on start_frame
        print(f"Running initial clean object detection on start frame {args.start_frame}...", flush=True)
        init_dets = det_client.detect(args.start_frame)
        print(f"  Initial detection found {len(init_dets)} clean objects.", flush=True)
        init_depths = estimate_object_depths(video_path, args.start_frame, init_dets, cam, sensors)

        T_W_C0 = interp_T_W_C(sensors, sensors["rgb_t"][args.start_frame])
        t0 = float(sensors["rgb_t"][args.start_frame])

        registry = DynamicObjectRegistry(cam, new_flash_frames=args.new_flash_frames)
        registry.initialize(init_dets, init_depths, T_W_C0, args.start_frame)

        hp = FisheyeIMUHandPoints(cam, fps=fps, learn_every=1, gap=1, min_area_full=850)
        ho = HeldObjects(gap=3, every=1, topup=1)
        assoc_engine = HeldObjectAssociator(overlap_thr=0.14)

        change_det = IMUSceneChangeDetector(
            cam=cam,
            flat_rays=hp.flat_rays,
            flat_valid_idx=hp.flat_valid_idx,
            valid_work=hp.valid_work,
            fps=fps,
            work_w=hp.w,
            work_h=hp.h,
            window_sec=args.window_sec,
            px_diff_thr=args.px_diff_thr,
            unified_change_thr=args.unified_thr,
            confirm_frames=args.confirm_frames,
            cooldown_frames=int(round(args.cooldown_sec * fps)),
        )

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, warmup_start)

        writer = ffmpeg_writer(args.out_video, 1600, 844, fps)
        jsonl_f = open(args.out_jsonl, "w") if args.out_jsonl is not None else None
        if args.preview_dir is not None:
            args.preview_dir.mkdir(parents=True, exist_ok=True)

        det_calls = 1
        trigger_events: list[dict] = [
            dict(frame=args.start_frame, t=round(t0, 2), rel_t=0.0, reason="INITIAL", n_objects=len(init_dets), new_labels=[])
        ]
        history: deque = deque(maxlen=220)
        redetect_pill_ttl = 0
        last_trigger_info = "INITIAL"
        sx_v, sy_v = vid_w / 640.0, vid_h / 480.0
        pure_rot = args.motion_mode == "gyro"
        recent_trigger_frame = -10**9

        print(
            f"Running 2s-vs-2s triggered pipeline: warmup [{warmup_start}..{args.start_frame}), "
            f"clip [{args.start_frame}..{end_frame}) ({(end_frame - args.start_frame)/fps:.1f}s @ {fps:.2f} fps), "
            f"unified_thr={args.unified_thr*100:.0f}%, new_flash={args.new_flash_frames}f...",
            flush=True,
        )

        for fidx in range(warmup_start, end_frame):
            ok, frame = cap.read()
            if not ok:
                break
            fr640 = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

            if fidx > warmup_start:
                R_C1_C0_step = integrate_gyro_R_C1_C0(sensors, sensors["rgb_t"][fidx - 1], sensors["rgb_t"][fidx])
                R_C0_C1_step = R_C1_C0_step.T
            else:
                R_C0_C1_step = np.eye(3, dtype=np.float64)

            T_W_Ct = interp_T_W_C(sensors, sensors["rgb_t"][fidx])
            t_cur = float(sensors["rgb_t"][fidx])

            if fidx < args.start_frame:
                mon_ids = [oid for oid, o in registry.objects.items() if o["label"] == "monitor"]
                if mon_ids:
                    T_Ct_W = np.linalg.inv(T_W_Ct)
                    mon_box = project_anchors_to_box(registry.anchors_W[mon_ids[0]], T_Ct_W, cam, pure_rotation=False)
                else:
                    mon_box = None
                hands = hp.step_imu(fr640, R_C0_C1_step, monitor_box_vid=mon_box)
                ho.step(fr640, hands, fidx - warmup_start)
                # Prime the 4-second rolling buffer during warmup
                change_det.push_frame(frame, T_W_Ct, t_cur, hands)
                continue

            if fidx == args.start_frame:
                change_det.mark_detected(t_cur, fidx)

            # 1) Propagate existing object boxes purely via IMU/VIO (0 detector calls!)
            R_Ct_Cref = integrate_gyro_R_C1_C0(sensors, change_det.t_ref, t_cur) if pure_rot else None
            imu_boxes, _, _ = registry.project(T_W_Ct, R_Ct_Cref=R_Ct_Cref, pure_rotation=pure_rot)
            mon_ids = [oid for oid, o in registry.objects.items() if o["label"] == "monitor" and oid in imu_boxes]
            mon_box = imu_boxes[mon_ids[0]] if mon_ids else None

            # 2) Classical HandPoints + HeldObjects (for the two right-side hand tracking boxes)
            hands = hp.step_imu(fr640, R_C0_C1_step, monitor_box_vid=mon_box)
            objs = ho.step(fr640, hands, fidx - warmup_start)

            # 3) Push current frame into 4s ring buffer and evaluate [t-2s..t] vs [t-4s..t-2s]
            change_det.push_frame(frame, T_W_Ct, t_cur, hands)
            chg = change_det.evaluate(fidx)

            just_triggered = False
            new_objs_this_frame: list[dict] = []
            if fidx > args.start_frame and chg["trigger"]:
                just_triggered = True
                recent_trigger_frame = fidx
                det_calls += 1
                fresh_dets = det_client.detect(fidx)
                new_objs_this_frame = registry.merge_redetection(fresh_dets, imu_boxes, T_W_Ct, fidx)
                change_det.mark_detected(t_cur, fidx)
                # Refresh projected boxes immediately from updated registry
                R_Ct_Cref = np.eye(3, dtype=np.float64) if pure_rot else None
                imu_boxes, _, _ = registry.project(T_W_Ct, R_Ct_Cref=R_Ct_Cref, pure_rotation=pure_rot)

                new_lbls = [o["label"] for o in new_objs_this_frame]
                last_trigger_info = f"2s={chg['unified_change']*100:.0f}% | +{len(new_lbls)} new"
                redetect_pill_ttl = args.new_flash_frames - 1
                ev = dict(
                    frame=fidx,
                    t=round(t_cur, 2),
                    rel_t=round(t_cur - t0, 2),
                    reason=chg["reason"],
                    unified_change=round(chg["unified_change"], 4),
                    rgb_ov_ratio=round(chg["rgb_ov_ratio"], 4),
                    new_fov_ratio=round(chg["new_fov_ratio"], 4),
                    n_objects=len(fresh_dets),
                    new_labels=new_lbls,
                )
                trigger_events.append(ev)
                print(
                    f"  [TRIGGER #{det_calls}] f={fidx} (t={t_cur:.1f}s, +{t_cur - t0:.1f}s) "
                    f"2sChange={chg['unified_change']*100:.1f}% (RGB={chg['rgb_ov_ratio']*100:.1f}%, "
                    f"NewFOV={chg['new_fov_ratio']*100:.1f}%) -> {len(fresh_dets)} dets, new={new_lbls}",
                    flush=True,
                )
            elif redetect_pill_ttl > 0:
                redetect_pill_ttl -= 1

            history.append(
                dict(
                    frame=fidx,
                    unified_change=chg["unified_change"],
                    rgb_ov_ratio=chg["rgb_ov_ratio"],
                    new_fov_ratio=chg["new_fov_ratio"],
                    triggered=just_triggered or (fidx == args.start_frame),
                )
            )

            # 4) Classical hand boxes & held object association (for right-side hand tracking cards)
            hands_info = []
            for h, o in zip(hands, objs):
                hb_small = _box(h["blob"])
                if hb_small is None:
                    continue
                hb640 = ho.full_box(hb_small)
                gb640 = o["grasp_box"]
                hands_info.append(
                    dict(
                        side=h["side"],
                        hand=h,
                        hand_box_vid=[hb640[0] * sx_v, hb640[1] * sy_v, hb640[2] * sx_v, hb640[3] * sy_v],
                        grasp_box_vid=[gb640[0] * sx_v, gb640[1] * sy_v, gb640[2] * sx_v, gb640[3] * sy_v],
                        holding=o["holding"],
                        held_score=o["held_score"],
                    )
                )
            assoc = assoc_engine.update(hands_info, imu_boxes, registry.objects)

            T_Ct_C0 = np.linalg.inv(T_W_Ct) @ T_W_C0
            rot_deg = float(np.degrees(Rotation.from_matrix(T_Ct_C0[:3, :3]).magnitude()))
            trans_m = float(np.linalg.norm(T_Ct_C0[:3, 3]))
            rel_sec = t_cur - t0
            total_proc = fidx - args.start_frame + 1

            vis = render_triggered_dashboard(
                frame,
                t_cur,
                rel_sec,
                fidx,
                args.motion_mode,
                rot_deg,
                trans_m,
                registry,
                imu_boxes,
                hands_info,
                assoc,
                chg,
                history,
                det_calls,
                total_proc,
                just_triggered,
                redetect_pill_ttl,
                last_trigger_info,
                args.unified_thr,
            )
            writer.stdin.write(vis.tobytes())

            # Save previews: trigger frames (RED new boxes), +5 frames after trigger (turned GREEN!), & key times
            rel_f = fidx - args.start_frame
            if args.preview_dir is not None and (
                just_triggered
                or (fidx == recent_trigger_frame + args.new_flash_frames)
                or rel_f in (0, 120, 300, 550)
            ):
                if just_triggered:
                    tag = "_TRIGGER_RED"
                elif fidx == recent_trigger_frame + args.new_flash_frames:
                    tag = "_AFTER_GREEN"
                else:
                    tag = ""
                cv2.imwrite(str(args.preview_dir / f"frame_{fidx:04d}_rel{rel_sec:.1f}s{tag}.jpg"), vis)

            if jsonl_f is not None:
                rec = dict(
                    frame=fidx,
                    t=round(t_cur, 3),
                    rel_t=round(rel_sec, 3),
                    triggered=just_triggered,
                    unified_change=round(chg["unified_change"], 4),
                    rgb_ov_ratio=round(chg["rgb_ov_ratio"], 4),
                    new_fov_ratio=round(chg["new_fov_ratio"], 4),
                    det_calls_so_far=det_calls,
                    n_active_objects=len(imu_boxes),
                    new_labels=[o["label"] for o in new_objs_this_frame],
                )
                jsonl_f.write(json.dumps(rec) + "\n")

        cap.release()
        assert writer.stdin is not None
        writer.stdin.close()
        writer.wait()
        if jsonl_f is not None:
            jsonl_f.close()

        total_frames = end_frame - args.start_frame
        summary = dict(
            total_frames=total_frames,
            detector_calls=det_calls,
            imu_only_frames=total_frames - det_calls,
            imu_only_pct=round(100.0 * (total_frames - det_calls) / max(1, total_frames), 2),
            triggers=trigger_events,
        )
        print("Done! Summary:", json.dumps(summary, indent=2), flush=True)
        print(f"Wrote video: {args.out_video}", flush=True)
    finally:
        det_client.close()


if __name__ == "__main__":
    main()
