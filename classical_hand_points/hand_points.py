#!/usr/bin/env python3
"""Classical hand points from an egocentric RGB stream (Aria-style subset). No learned parts, no setup step.

Input: RGB frames in order (BGR uint8, 640x480 here). Head motion is fitted from the image; on a headset the
IMU rotation can replace that fit (see ops_per_frame). Nothing is calibrated: the hand colour is learned from the
video itself while it runs (any glove colour; it starts giving output once the hands have moved).

Per hand, Aria-style (2D image pixels, not 3D):  side ("left"/"right"), confidence 0-1, palm centre, wrist,
fingertips (unnamed candidates, 0-5). Aria's other landmarks (finger joints, normals, 3D) are reported missing.

How it works, all at 160x120 (every 4th pixel):
  learn, every 3rd frame
    1. head motion t-2 -> t: corners, optical flow forward + backward, RANSAC homography (or IMU rotation on a headset)
    2. changed pixels the head motion doesn't explain: |warped t-2 - t| > 30 grey levels, 3x3 open, then filled
       with a 13 px disc (a moving plain glove only changes at its edges)
    3. per colour bin (YCrCb, 4 bits luma + 5 + 5 bits chroma = 16384 bins) count how often it is in the changed
       area vs everywhere, with exponential forgetting (30 s). A bin is "hand colour" if it changes >= 1.6x as often
       as the average pixel. Dark-grey (bench) and near-neutral bright (lab coat, paper) bins never are.
  every frame
    4. colour lookup -> 3x3 open + close -> connected components -> up to 2 blobs with the largest summed colour strength
    5. per blob: distance transform; palm = centre of the thick part (distance >= 0.7 x max); arm axis = long axis of
       the blob, pointed to where the blob leaves the picture (else toward the bottom centre); wrist = palm + 1 palm
       radius along it; fingertips = far ends of thin parts that stick out beyond 1.4 palm radii, not on the arm side
       and not on the picture edge; side = forearm direction + position in the picture.

Usage:  python hand_points.py video.mp4 out.jsonl
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

CFG = dict(step=4, bits=(4, 5, 5), lift=1.6, smin=3.0, window_s=30.0, learn_every=3, gap=2, change_thr=30, fill=13,
           dark=50, dark_chroma=12, white_chroma=10, min_area_full=1500, max_hands=2, palm_top=0.7, wrist_k=1.0,
           tip_r=1.4, arm_cut=0.3, fps=30.0)
K3 = np.ones((3, 3), np.uint8)
_LK = dict(winSize=(9, 9), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
ARIA_LANDMARKS = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip", "wrist", "thumb_intermediate",
                  "thumb_distal", "index_proximal", "index_intermediate", "index_distal", "middle_proximal",
                  "middle_intermediate", "middle_distal", "ring_proximal", "ring_intermediate", "ring_distal",
                  "pinky_proximal", "pinky_intermediate", "pinky_distal", "palm_center"]


def fit_head_motion(g0, g1, n=150, fb=0.5, ransac_px=1.0, min_in=20):
    """Homography g0 -> g1 from the static scene; identity if unsure."""
    c = cv2.goodFeaturesToTrack(g0, n, 0.01, 5)
    if c is None or len(c) < min_in:
        return np.eye(3)
    c1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, c, None, **_LK)
    c0, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, c1, None, **_LK)
    ok = s1.ravel().astype(bool) & s2.ravel().astype(bool) & (np.linalg.norm((c0 - c).reshape(-1, 2), axis=1) <= fb)
    if ok.sum() < min_in:
        return np.eye(3)
    H, inl = cv2.findHomography(c.reshape(-1, 2)[ok], c1.reshape(-1, 2)[ok], cv2.RANSAC, ransac_px)
    if H is None or inl.sum() < max(min_in, 0.5 * ok.sum()):
        return np.eye(3)
    return H


class HandPoints:
    def __init__(self, **kw):
        self.c = c = dict(CFG, **kw)
        by, bc, _ = c["bits"]
        self.nb = 1 << (by + 2 * bc)
        i = np.arange(self.nb)
        Y = ((i >> (2 * bc)) << (8 - by)) + (1 << (7 - by))
        cr = (((i >> bc) & ((1 << bc) - 1)) << (8 - bc)) + (1 << (7 - bc))
        cb = ((i & ((1 << bc) - 1)) << (8 - bc)) + (1 << (7 - bc))
        chroma = np.hypot(cr - 128, cb - 128)
        self.never = ((Y < c["dark"]) & (chroma < c["dark_chroma"])) | ((Y >= 170) & (chroma <= c["white_chroma"]))
        self.S = np.zeros(self.nb)          # changed-pixel counts per colour bin (forgetting)
        self.N = np.zeros(self.nb)          # all-pixel counts per colour bin
        self.table = np.zeros(self.nb, np.uint8)
        self.strength = np.zeros(self.nb)
        self.decay = np.exp(-c["learn_every"] / (c["window_s"] * c["fps"]))
        self.fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c["fill"], c["fill"]))
        self.o = c["step"] // 2
        self.w, self.h = 640 // c["step"], 480 // c["step"]
        self.amin = c["min_area_full"] / c["step"] ** 2
        self.grey, self.t = [], -1

    def colour_bin(self, img):
        by, bc, _ = self.c["bits"]
        y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.int32)
        return ((y[..., 0] >> (8 - by)) << (2 * bc)) | ((y[..., 1] >> (8 - bc)) << bc) | (y[..., 2] >> (8 - bc))

    def learn(self, x, g0, g1, H=None):
        c = self.c
        if H is None:
            H = fit_head_motion(g0, g1)
        size = g1.shape[::-1]
        warped = cv2.warpPerspective(cv2.GaussianBlur(g0, (3, 3), 0), H, size)
        valid = cv2.erode(cv2.warpPerspective(np.full_like(g1, 255), H, size, flags=cv2.INTER_NEAREST), K3) > 0
        m = ((cv2.absdiff(warped, cv2.GaussianBlur(g1, (3, 3), 0)) > c["change_thr"]) & valid).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, self.fill)
        good = ~self.never[x] & valid
        self.S = self.S * self.decay + np.bincount(x[(m > 0) & good], minlength=self.nb)
        self.N = self.N * self.decay + np.bincount(x[good], minlength=self.nb)
        ratio = self.S / np.maximum(self.N, 1e-9) / max(self.S.sum() / max(1.0, self.N.sum()), 1e-12)
        self.table = ((ratio >= c["lift"]) & (self.S >= c["smin"])).astype(np.uint8)
        self.strength = np.minimum(ratio / c["lift"], 4.0) * self.table

    def hand(self, b):
        c, step = self.c, self.c["step"]
        p = np.pad(b.astype(np.uint8), 1)
        d = cv2.distanceTransform(p, cv2.DIST_L2, 3)[1:-1, 1:-1]
        y0, x0 = np.unravel_index(d.argmax(), d.shape)
        r = float(d.max())
        yy, xx = np.nonzero(d >= c["palm_top"] * r)
        P = np.array([xx.mean(), yy.mean()])                                   # palm: centre of the thick part
        ys, xs = np.nonzero(b)
        edge = (xs == 0) | (xs == self.w - 1) | (ys == self.h - 1) | (ys == 0)
        X = np.stack([xs - xs.mean(), ys - ys.mean()], 1)
        u = np.linalg.eigh(X.T @ X)[1][:, 1]                                    # long axis of the blob
        if u @ (np.array([self.w / 2, self.h * 1.25]) - P) < 0:
            u = -u
        if edge.sum() >= 2 and u @ (np.array([xs[edge].mean(), ys[edge].mean()]) - P) < 0:
            u = -u                                                              # arm side = where the blob leaves the picture
        u = u / max(1e-6, np.linalg.norm(u))
        W = P + u * r * c["wrist_k"]
        k = max(3, int(r * 0.55) * 2 + 1)                                       # fingers: thin parts outside a palm-sized opening
        body = cv2.morphologyEx(p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[1:-1, 1:-1]
        n, lab = cv2.connectedComponents((b & (body == 0)).astype(np.uint8), connectivity=8)
        tips = []
        for j in range(1, n):
            ty, tx = np.nonzero(lab == j)
            if len(tx) < 2:
                continue
            q = np.hypot(tx - x0, ty - y0)
            i = q.argmax()
            t = np.array([tx[i], ty[i]], float)
            if q[i] > c["tip_r"] * r and 0 < t[0] < self.w - 1 and 0 < t[1] < self.h - 1 \
                    and (t - P) @ u < c["arm_cut"] * np.linalg.norm(t - P):
                tips.append(t)
        full = lambda a: (float(a[0]) * step + self.o, float(a[1]) * step + self.o)
        return dict(palm=full(P), wrist=full(W), tips=[full(t) for t in tips], u=u, r=r * step)

    def step(self, frame_bgr, H_imu=None):
        """One frame -> list of hands (dicts). H_imu: optional head-motion homography t-gap -> t at the working size."""
        c = self.c
        self.t += 1
        small = frame_bgr[self.o::c["step"], self.o::c["step"]]
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.grey = (self.grey + [g])[-(c["gap"] + 1):]
        x = self.colour_bin(small)
        if self.t % c["learn_every"] == 0 and len(self.grey) > c["gap"]:
            self.learn(x, self.grey[0], g, H_imu)
        m = cv2.morphologyEx(cv2.morphologyEx(self.table[x], cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        score = np.bincount(lab.ravel(), weights=self.strength[x].ravel(), minlength=n)
        ids = [j for j in sorted(range(1, n), key=lambda j: -score[j]) if st[j, 4] >= self.amin][:c["max_hands"]]
        hands = []
        for j in ids:
            h = self.hand(lab == j)
            h["blob"] = lab == j                                                # hand pixels at the working size
            h["confidence"] = float(min(1.0, score[j] / max(1, st[j, 4]) / 4.0))
            h["side"] = "right" if h["u"][0] + (h["palm"][0] - 320) / 320 > 0 else "left"
            hands.append(h)
        if len(hands) == 2 and hands[0]["side"] == hands[1]["side"]:
            a, b = sorted(hands, key=lambda h: h["palm"][0])
            a["side"], b["side"] = "left", "right"
        self.mask = m
        return hands


def aria_record(t, hands):
    """Aria-like record: 21 named landmarks per side, missing = None; fingertips unnamed (Aria names them)."""
    out = {"frame": t}
    for side in ("left", "right"):
        h = next((h for h in hands if h["side"] == side), None)
        lm = {k: None for k in ARIA_LANDMARKS}
        if h is not None:
            lm["palm_center"], lm["wrist"] = h["palm"], h["wrist"]
        out[side] = None if h is None else dict(confidence=h["confidence"], landmarks_2d=lm, fingertip_candidates=h["tips"])
    return out


def ops_per_frame(c=CFG, imu=False, blob_px=1600, n_hands=2, corners=150):
    """Rough operation count (one op = one add / compare / multiply / lookup), averaged per frame. Assumptions in comments."""
    N = (640 // c["step"]) * (480 // c["step"])
    detect = N * (15 + 1 + 16 + 10 + 3)                     # colour bin (3 MACs x3 + shifts), table, open+close 3x3, CC, per-blob sums
    points = n_hands * blob_px * 70                         # distance transform, thick-part centre, axis, palm-sized opening, finger parts
    fit = 0 if imu else N * 40 + corners * 2 * 3 * 10 * 81 * 8 + 150_000   # corners, LK fwd+back (3 levels, ~10 iters, 9x9), RANSAC
    learn_once = N * (3 + 8 + 20 + 4 + 8 + 52 + 4 + 4) + 16384 * 16 + fit   # grey, blur, warp, diff, open, 13 px fill, erode, histograms, table
    return dict(detect=detect, points=points, learn=learn_once / c["learn_every"], total=detect + points + learn_once / c["learn_every"])


if __name__ == "__main__":
    cap, hp, t = cv2.VideoCapture(sys.argv[1]), HandPoints(), 0
    with open(sys.argv[2], "w") as f:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            f.write(json.dumps(aria_record(t, hp.step(fr))) + "\n")
            t += 1
