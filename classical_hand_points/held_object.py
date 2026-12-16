#!/usr/bin/env python3
"""Held object for each hand found by hand_points.py: classical, no learned parts, no setup step.

What it gives per hand (2D pixels at 640x480):
  object_mask   pixels next to the hand that move with it (at the 160x120 working size), or None
  object_box    box around object_mask, or None
  held_score    how much the hand looks like it is holding something (about -3..3; higher = more likely)
  holding       held_score >= HOLD_THR and an object was found
  grasp_box     box around hand + object when holding, else the hand's box: the region to crop for a VLM

How it works, at 160x120 (the hand method's working size), every 3rd frame, comparing frame t with frame t-9 (0.3 s):
  1. head motion t-9 -> t: same corner / optical flow / RANSAC homography fit as the hand method
  2. dense optical flow t -> t-9 (DIS, OpenCV); the hand's own motion = a similarity transform (move, turn, scale)
     fitted with RANSAC to the flow on the hand blob
  3. the picture near the hand is cut into small regions that follow edges (watershed from a grid of seeds 4 px apart)
  4. each region near the hand (within 4 palm radii, on the finger side of the wrist) is predicted twice from frame
     t-9: moved like the head (scene) and moved like the hand. If the hand's prediction is clearly better
     (mean error < 0.85 x scene error - 1 grey level) the region votes "held"; the reverse votes "scene"
  5. votes go into a map per hand that moves with the palm and fades (x0.85 per step, ~1 s); the object is the part of
     the map with net "held" votes that touches the hand. Between steps the last mask moves with the palm.
  6. holding or empty: a hand curled around something is less solid (blob area / convex hull area) and leaves gaps
     inside its hull, and a held object reaches further from it. held_score = -(solidity - 0.887) / 0.161
     + (gap - 0.239) / 0.204 + (reach - 2.49) / 2.53 (gap = hull pixels not on the blob / blob area; reach = farthest
     object pixel from the blob, in palm radii). Constants: medians and spreads on tuning clips A; HOLD_THR keeps 80%
     of carrying hands on A.
A held object is found once it has moved with the hand; a hand that has not moved yet gives no object.

Usage:  python held_object.py video.mp4 out.jsonl     (one Aria-like record per frame plus "held_object" per side)
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from hand_points import HandPoints, aria_record, fit_head_motion

OBJ_CFG = dict(gap=9, every=3, seed=4, ratio=0.85, margin=1.0, vmin=1.0, reach=4.0, decay=0.85, keep=0.5, link=1,
               min_px=6, max_age=30, flow_preset=cv2.DISOPTICAL_FLOW_PRESET_FAST)
HOLD = dict(solidity=(0.887, 0.161), gap=(0.239, 0.204), reach=(2.49, 2.53))     # (median, spread) on tuning clips A
HOLD_THR = -0.49
K3 = np.ones((3, 3), np.uint8)


def held_score(blob, obj, r):
    """Holding vs empty from the hand's shape and how far the object reaches (see step 6 above). r: palm radius px."""
    b = blob.astype(np.uint8)
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return -9.0
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    hm = np.zeros_like(b)
    cv2.fillConvexPoly(hm, hull, 1)
    area = max(1.0, float(b.sum()))
    solidity = area / max(1.0, cv2.contourArea(hull))
    gap = float(((hm > 0) & (b == 0)).sum()) / area
    reach = 0.0
    if obj is not None:
        dist = cv2.distanceTransform((b == 0).astype(np.uint8), cv2.DIST_L2, 3)
        reach = float(dist[obj].max()) / max(1.0, r)
    z = lambda v, k: (v - HOLD[k][0]) / HOLD[k][1]
    return -z(solidity, "solidity") + z(gap, "gap") + z(reach, "reach")


def _disc(d):
    d = max(1, int(round(d)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))


def _box(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


class HeldObjects:
    """Call `step(small, hands, t)` once per frame with the 160x120 image and the hands from HandPoints.step."""

    def __init__(self, step=4, size=(160, 120), **kw):
        self.c = dict(OBJ_CFG, **kw)
        self.step_px, (self.w, self.h) = step, size
        self.dis = cv2.DISOpticalFlow_create(self.c["flow_preset"])
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.grid = np.stack([xx, yy], -1)
        s = self.c["seed"]
        ys, xs = np.mgrid[s // 2:self.h:s, s // 2:self.w:s]
        self.markers = np.zeros((self.h, self.w), np.int32)
        self.markers[ys, xs] = np.arange(1, ys.size + 1).reshape(ys.shape)
        self.nseg = ys.size + 1
        self.grey, self.maps = [], {}

    def small_xy(self, p):
        return (np.asarray(p, float) - self.step_px // 2) / self.step_px

    def full_box(self, b):
        s = self.step_px
        return None if b is None else (s * b[0], s * b[1], s * b[2] + s - 1, s * b[3] + s - 1)

    def region(self, h):
        """Search area: within `reach` palm radii of the hand blob, not on it, on the finger side of the wrist."""
        r = h["r"] / self.step_px
        R = (cv2.dilate(h["blob"].astype(np.uint8), _disc(self.c["reach"] * r)) > 0) & ~h["blob"]
        W = self.small_xy(h["wrist"])
        return R & (((self.grid[..., 0] - W[0]) * h["u"][0] + (self.grid[..., 1] - W[1]) * h["u"][1]) < 0)

    def votes(self, small, g, hands):
        """One learning step: per hand, +1 / -1 / 0 per region (held / scene / undecided), or None if the hand barely moved."""
        c = self.c
        g0 = self.grey[0]
        Hh = fit_head_motion(g0, g)
        g0b, gb = cv2.GaussianBlur(g0, (3, 3), 0).astype(np.float32), cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
        size = (self.w, self.h)
        e_head = np.abs(gb - cv2.warpPerspective(g0b, Hh, size))
        valid = cv2.warpPerspective(np.ones((self.h, self.w), np.uint8), Hh, size, flags=cv2.INTER_NEAREST) > 0
        src = self.grid + self.dis.calc(g, g0, None)                         # where each pixel of t was at t-gap
        head = cv2.perspectiveTransform(self.grid.reshape(-1, 1, 2), np.linalg.inv(Hh)).reshape(self.h, self.w, 2)
        lab = cv2.watershed(np.ascontiguousarray(small), self.markers.copy())
        lab[lab < 0] = 0
        out = []
        for h in hands:
            core = cv2.erode(h["blob"].astype(np.uint8), K3) > 0
            if core.sum() < 5:
                core = h["blob"]
            ys, xs = np.nonzero(core)
            A = None
            if len(xs) >= 6:
                if len(xs) > 300:
                    j = np.linspace(0, len(xs) - 1, 300).astype(int)
                    ys, xs = ys[j], xs[j]
                A, _ = cv2.estimateAffinePartial2D(np.stack([xs, ys], 1).astype(np.float32), src[ys, xs].astype(np.float32),
                                                   method=cv2.RANSAC, ransacReprojThreshold=1.0)
            if A is None:
                v = np.median(src[core] - self.grid[core], axis=0)
                A = np.float32([[1, 0, v[0]], [0, 1, v[1]]])
            pred = self.grid @ A[:, :2].T + A[:, 2]                          # hand-motion prediction of the source
            if np.linalg.norm((pred - head)[core], axis=-1).mean() < c["vmin"]:
                out.append(None)                                             # hand did not move against the scene
                continue
            e_hand = np.abs(gb - cv2.remap(g0b, pred[..., 0].astype(np.float32), pred[..., 1].astype(np.float32), cv2.INTER_LINEAR))
            R = self.region(h)
            L = np.where((R | h["blob"]) & valid, lab, 0)
            n = np.maximum(np.bincount(L.ravel(), minlength=self.nseg), 1)
            sh = np.bincount(L.ravel(), weights=e_hand.ravel(), minlength=self.nseg) / n
            sb = np.bincount(L.ravel(), weights=e_head.ravel(), minlength=self.nseg) / n
            vote = np.zeros(self.nseg, np.float32)
            vote[sh < c["ratio"] * sb - c["margin"]] = 1.0
            vote[sb < c["ratio"] * sh - c["margin"]] = -1.0
            vote[0] = 0
            out.append(vote[L] * R)
        return out

    def step(self, small, hands, t):
        """-> one dict per hand (same order): object_mask (working size) or None, object_box, held_score, holding,
        grasp_box (640x480)."""
        c = self.c
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.grey = (self.grey + [g])[-(c["gap"] + 1):]
        learn = t % c["every"] == 0 and len(self.grey) == c["gap"] + 1 and hands
        V = self.votes(small, g, hands) if learn else [None] * len(hands)
        res, new = [], {}
        for h, v in zip(hands, V):
            P, prev = np.asarray(h["palm"], float), self.maps.get(h["side"])
            M, age = None, 0
            if prev is not None:                                             # the map moves with the palm
                d = (P - prev["palm"]) / self.step_px
                M = cv2.warpAffine(prev["M"], np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (self.w, self.h))
                age = prev["age"] + 1
            if v is not None:
                M = (M * c["decay"] if M is not None else np.zeros((self.h, self.w), np.float32)) + v * (1 - c["decay"])
                age = 0
            obj = None
            if M is not None and age <= c["max_age"]:
                new[h["side"]] = dict(M=M, palm=P, age=age)
                obj = (M >= c["keep"] * (1 - c["decay"])) & self.region(h)
                joined = (cv2.dilate(obj.astype(np.uint8), _disc(c["link"])) > 0) | h["blob"]
                _, lab = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
                obj &= np.isin(lab, list(set(np.unique(lab[h["blob"]])) - {0}))
                if obj.sum() < c["min_px"]:
                    obj = None
            score = held_score(h["blob"], obj, h["r"] / self.step_px)
            holding = obj is not None and score >= c.get("hold_thr", HOLD_THR)
            both = h["blob"] | obj if holding else h["blob"]
            res.append(dict(object_mask=obj, object_box=None if obj is None else self.full_box(_box(obj)),
                            held_score=float(score), holding=bool(holding), grasp_box=self.full_box(_box(both))))
        self.maps = new
        return res


def record(t, hands, objs):
    """aria_record plus, per side, {holding, held_score, object_box, grasp_box} (object_box None when no object)."""
    out = aria_record(t, hands)
    for h, o in zip(hands, objs):
        if out.get(h["side"]) is not None:
            out[h["side"]]["held_object"] = dict(holding=o["holding"], held_score=round(o["held_score"], 3),
                                                 object_box=o["object_box"], grasp_box=o["grasp_box"])
    return out


if __name__ == "__main__":
    cap, hp, ho, t = cv2.VideoCapture(sys.argv[1]), HandPoints(), HeldObjects(), 0
    with open(sys.argv[2], "w") as f:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            hands = hp.step(fr)
            objs = ho.step(fr[hp.o::hp.c["step"], hp.o::hp.c["step"]], hands, t)
            f.write(json.dumps(record(t, hands, objs)) + "\n")
            t += 1
