#!/usr/bin/env python3
"""Held object for each hand found by hand_points.py: classical, no learned parts, no setup step.

What it gives per hand (2D pixels at 640x480):
  object_mask   rough object region next to the hand (at the 160x120 working size), or None
  object_box    box around object_mask, or None
  points        number of tracked points that move with the hand (the object evidence)
  held_score    how much the hand looks like it is holding something (about -4..4; higher = more likely)
  holding       held_score >= HOLD_THR and an object was found
  grasp_box     box around hand + object when holding, else the hand's box: the tight box
  crop_box      region to crop for a VLM, meant to take in everything relevant to the hand (held, touched, or pointed at
                by a held tool): the hand's box grown by CROP palm radii (most toward the other hand, none toward the
                wearer), joined with the held object's box when holding

How it works (grouping by common motion over time, as in GenMatter, with classical parts):
  1. corners are tracked frame to frame at 320x240 (pyramidal Lucas-Kanade, kept only if tracking back lands within
     0.5 px), topped up every 3rd frame to 1500 points
  2. every 3rd frame, over the last 9 frames (0.3 s): head motion = homography (RANSAC) fitted to all points alive
     over the window; hand motion = similarity (move, turn, scale) fitted with RANSAC to dense optical flow (DIS) on
     the hand blob at 160x120
  3. each point near the hand (within 8 palm radii, not on the blob, not on the arm's side) is predicted back
     9 frames twice, moved like the head and moved like the hand. Where the two predictions differ by >= 2 px:
     score = (scene error - hand error) / (scene error + hand error + 0.5), about +1 = moves with the hand.
     Each point keeps, per hand, a decayed mean of its scores (x0.8 per step), so the evidence travels with the point
  4. object points: mean score > 0.1. The object region is the convex hull of the object points that chain to the hand
     (each within 2 palm radii of the blob or of a point already chained) plus the blob pixels near them, minus the
     blob. Between steps the last region moves with the palm
     The arm's side = more than 1.25 palm radii from the palm toward the wearer's body (a fixed spot far below the
     picture): the sleeve moves with the hand too and would count as object
  5. long thin objects (pipettes) have few corners: straight segments (LSD, 320x240) that start at the hand or object,
     point away from the palm and lie where the picture changed against 0.6-3 s ago (head motion removed) are added
  6. holding or empty: held_score = z(log(1 + object points)) + z(share of the points within 1.5 palm radii that are
     object points) + z(hand shape), the shape term being
     -z(solidity) + z(gap) + z(reach) as before (a hand curled around something is less solid, leaves gaps inside its
     hull, and the object reaches further). Constants: means and spreads on tuning clips A; HOLD_THR keeps 80% of
     carrying hands on A.
A held object is found once it has moved with the hand; a hand that has not moved yet gives no object.

Published methods used (all classical):
  corners                 Shi & Tomasi, Good features to track, CVPR 1994
  point tracking          Lucas & Kanade, IJCAI 1981; pyramidal version: Bouguet, Intel 2000
  forward-backward check  Kalal, Mikolajczyk & Matas, Forward-backward error, ICPR 2010
  robust motion fitting   Fischler & Bolles, RANSAC, CACM 1981
  dense flow on the hand  Kroeger et al., Fast optical flow using dense inverse search (DIS), ECCV 2016
  line segments           Grompone von Gioi et al., LSD, PAMI 2010
The rest (point scores, arm cut, newness, holding score, crop shape) is this project's own glue, set on tuning clips.

Usage:  python held_object.py video.mp4 out.jsonl     (one Aria-like record per frame plus "held_object" per side)
"""
from __future__ import annotations

import json
import sys
import warnings

import cv2
import numpy as np

from hand_points import HandPoints, aria_record, fit_head_motion

OBJ_CFG = dict(max_pts=1500, min_dist=3, quality=0.002, lk_win=9, lk_levels=3, lk_iters=10, fb=0.5, topup=3, fit_pts=400,
               gap=9, every=3, mv_min=2.0, decay=0.8, thr=0.1, reach=8.0, chain=2.0, min_px=6, max_age=30, arm=(0.6, 2.5), arm_off=1.25, past_s=(2, 4, 6, 8, 10), new_min=5.0,
               line_gap=0.7, line_len=1.0, line_ang=60.0,
               flow_preset=cv2.DISOPTICAL_FLOW_PRESET_FAST)
SHAPE = dict(solidity=(0.887, 0.161), gap=(0.239, 0.204), reach=(2.49, 2.53))     # (median, spread) on tuning clips A
HOLD = dict(points=(2.842, 1.210), shape=(0.262, 1.753), share=(0.394, 0.291))     # (mean, spread) on tuning clips A
HOLD_THR = -0.070
CROP = dict(up=2.0, inward=3.5, outward=1.0, down=0.0)          # palm radii; chosen on tuning clips A + B
K3 = np.ones((3, 3), np.uint8)


def shape_score(blob, obj, r):
    """Hand shape + object reach (higher = more like holding). r: palm radius in working-size pixels."""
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
    z = lambda v, k: (v - SHAPE[k][0]) / SHAPE[k][1]
    return -z(solidity, "solidity") + z(gap, "gap") + z(reach, "reach")


def held_score(blob, obj, r, n_points, share):
    z = lambda v, k: (v - HOLD[k][0]) / HOLD[k][1]
    return z(np.log1p(n_points), "points") + z(shape_score(blob, obj, r), "shape") + z(share, "share")


def _box(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def crop_box(hand_box, r, side, object_box=None, size=(640, 480)):
    """Hand box grown by CROP palm radii (r in pixels), joined with object_box if given, cut to the picture."""
    left, right = (CROP["inward"], CROP["outward"]) if side == "right" else (CROP["outward"], CROP["inward"])
    x0, y0, x1, y1 = hand_box
    x0, y0, x1, y1 = x0 - left * r, y0 - CROP["up"] * r, x1 + right * r, y1 + CROP["down"] * r
    if object_box is not None:
        x0, y0, x1, y1 = min(x0, object_box[0]), min(y0, object_box[1]), max(x1, object_box[2]), max(y1, object_box[3])
    return max(0, int(round(x0))), max(0, int(round(y0))), min(size[0] - 1, int(round(x1))), min(size[1] - 1, int(round(y1)))


class HeldObjects:
    """Call `step(frame, hands, t)` once per frame with the 640x480 BGR frame and the hands from HandPoints.step."""

    def __init__(self, step=4, size=(160, 120), **kw):
        self.c = dict(OBJ_CFG, **kw)
        self.step_px, (self.w, self.h) = step, size
        self.dis = cv2.DISOpticalFlow_create(self.c["flow_preset"])
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.grid = np.stack([xx, yy], -1)
        self.lk = dict(winSize=(self.c["lk_win"],) * 2, maxLevel=self.c["lk_levels"],
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.c["lk_iters"], 0.03))
        self.keep_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.c["min_dist"] + 1,) * 2)
        self.pts, self.ids, self.next_id = np.zeros((0, 2), np.float32), np.zeros(0, np.int64), 0
        self.ev, self.cnt = {}, {}                      # per hand side: decayed score sum / count, aligned with pts
        self.past, self.small = [], []                  # (ids, pts) and 160x120 frames of the last `gap` + 1 frames
        self.prev, self.last, self.win = None, {}, None
        self.old = []                                   # (blurred 160x120 frame, homography to the one 9 frames before)
        self.lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        s = self.step_px / 2.0                          # 160x120 pixel x <-> 320x240 pixel s*x + (s-1)/2
        self.S = np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]])

    def small_xy(self, p):
        return (np.asarray(p, float) - self.step_px // 2) / self.step_px

    def full_box(self, b):
        s = self.step_px
        return None if b is None else (s * b[0], s * b[1], s * b[2] + s - 1, s * b[3] + s - 1)

    def body_dir(self, h):
        """Palm (working size) and unit direction from it to the wearer's body, a fixed spot far below the picture."""
        P = self.small_xy(h["palm"])
        d = np.array([self.c["arm"][0] * self.w, self.c["arm"][1] * self.h]) - P
        return P, d / (np.linalg.norm(d) + 1e-9)

    def region(self, h):
        """Search area: within `reach` palm radii of the hand blob, not on it, not on the arm's side of the palm (the
        forearm and sleeve move with the hand too)."""
        r = h["r"] / self.step_px
        R = (cv2.distanceTransform((~h["blob"]).astype(np.uint8), cv2.DIST_L2, 3) <= self.c["reach"] * r) & ~h["blob"]
        P, d = self.body_dir(h)
        return R & (((self.grid[..., 0] - P[0]) * d[0] + (self.grid[..., 1] - P[1]) * d[1]) < self.c["arm_off"] * r)

    # --- 1. point tracking ----------------------------------------------------------------------------------------
    def track(self, g, t):
        c = self.c
        if self.prev is not None and len(self.pts):
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.pts.reshape(-1, 1, 2), None, **self.lk)
            pb, s2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, **self.lk)
            p1 = p1.reshape(-1, 2)
            H2, W2 = g.shape
            ok = s1.ravel().astype(bool) & s2.ravel().astype(bool) & (np.linalg.norm(pb.reshape(-1, 2) - self.pts, axis=1) < c["fb"]) \
                & (p1[:, 0] >= 0) & (p1[:, 0] < W2) & (p1[:, 1] >= 0) & (p1[:, 1] < H2)
            self.pts, self.ids = p1[ok], self.ids[ok]
            for k in self.ev:
                self.ev[k], self.cnt[k] = self.ev[k][ok], self.cnt[k][ok]
        if t % c["topup"] == 0 and len(self.pts) < c["max_pts"]:
            taken = np.zeros(g.shape, np.uint8)
            q = np.rint(self.pts).astype(int)
            taken[np.clip(q[:, 1], 0, g.shape[0] - 1), np.clip(q[:, 0], 0, g.shape[1] - 1)] = 1
            mask = (cv2.dilate(taken, self.keep_out) == 0).astype(np.uint8) * 255            # no new corner next to an old one
            new = cv2.goodFeaturesToTrack(g, c["max_pts"] - len(self.pts), c["quality"], c["min_dist"], mask=mask)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                self.pts = np.vstack([self.pts, new])
                self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + len(new))])
                self.next_id += len(new)
                for k in self.ev:
                    self.ev[k] = np.concatenate([self.ev[k], np.zeros(len(new))])
                    self.cnt[k] = np.concatenate([self.cnt[k], np.zeros(len(new))])
        self.past = (self.past + [(self.ids.copy(), self.pts.copy())])[-(c["gap"] + 1):]
        self.prev = g

    # --- 2. head and hand motion over the window -------------------------------------------------------------------
    def window(self, small):
        """Points alive over the window, head homography t -> t-gap (320x240), dense flow t -> t-gap (160x120)."""
        self.win = None
        if len(self.past) <= self.c["gap"]:
            return
        ids0, pts0 = self.past[0]
        _, i1, i0 = np.intersect1d(self.ids, ids0, return_indices=True)
        if len(i1) < 8:
            return
        p1, p0 = self.pts[i1], pts0[i0]
        j = np.linspace(0, len(p1) - 1, min(len(p1), self.c["fit_pts"])).astype(int)    # an even subsample is enough
        Hs, _ = cv2.findHomography(p1[j], p0[j], cv2.RANSAC, 1.0)
        if Hs is None:
            return
        g0, g1 = cv2.cvtColor(self.small[0], cv2.COLOR_BGR2GRAY), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.win = dict(idx=i1, p0=p0, p1=p1, Hs=Hs, src=self.grid + self.dis.calc(g1, g0, None))

    def hand_motion(self, blob):
        """Similarity t -> t-gap of the hand, at 320x240, from dense flow on the eroded blob; None if not found."""
        core = cv2.erode(blob.astype(np.uint8), K3) > 0
        if core.sum() < 5:
            core = blob
        ys, xs = np.nonzero(core)
        if len(xs) < 6:
            return None
        if len(xs) > 300:
            j = np.linspace(0, len(xs) - 1, 300).astype(int)
            ys, xs = ys[j], xs[j]
        A, _ = cv2.estimateAffinePartial2D(np.stack([xs, ys], 1).astype(np.float32), self.win["src"][ys, xs].astype(np.float32),
                                           method=cv2.RANSAC, ransacReprojThreshold=1.0)
        return None if A is None else self.S @ np.vstack([A, [0, 0, 1]]) @ np.linalg.inv(self.S)

    # --- 3. per-point evidence ---------------------------------------------------------------------------------------
    def score_points(self, h):
        """Update the evidence of the points alive over the window for this hand side."""
        c, w, side = self.c, self.win, h["side"]
        if side not in self.ev:
            self.ev[side], self.cnt[side] = np.zeros(len(self.pts)), np.zeros(len(self.pts))
        if w is None:
            return
        A = self.hand_motion(h["blob"])
        if A is None:
            return
        P1 = np.c_[w["p1"], np.ones(len(w["p1"]))]
        qh = (P1 @ A.T)[:, :2]
        qs = P1 @ w["Hs"].T
        qs = qs[:, :2] / qs[:, 2:3]
        ok = np.linalg.norm(qs - qh, axis=1) >= c["mv_min"]
        es, eh = np.linalg.norm(w["p0"] - qs, axis=1), np.linalg.norm(w["p0"] - qh, axis=1)
        i = w["idx"][ok]
        self.ev[side][i] = self.ev[side][i] * c["decay"] + ((es - eh) / (es + eh + 0.5))[ok]
        self.cnt[side][i] = self.cnt[side][i] * c["decay"] + 1

    # --- 4. object region --------------------------------------------------------------------------------------------
    def object_region(self, h):
        """-> object mask or None, number of object points, share of the points within 1.5 palm radii that are object points"""
        c, side = self.c, h["side"]
        R = self.region(h)
        if side not in self.ev or not len(self.pts):
            return None, 0, 0.0
        q = np.clip(np.rint((self.pts - self.S[0, 2]) / self.S[0, 0]), [0, 0], [self.w - 1, self.h - 1]).astype(int)
        seen = self.cnt[side] > 0
        mean = np.where(seen, self.ev[side] / np.maximum(self.cnt[side], 1e-9), 0.0)
        sel = seen & (mean > c["thr"]) & R[q[:, 1], q[:, 0]]
        n = int(sel.sum())
        if not n:
            return None, 0, 0.0
        r = h["r"] / self.step_px
        dist = cv2.distanceTransform((~h["blob"]).astype(np.uint8), cv2.DIST_L2, 3)[q[:, 1], q[:, 0]]
        near_hand = seen & R[q[:, 1], q[:, 0]] & (dist <= 1.5 * r)
        share = float(sel[near_hand].mean()) if near_hand.any() else 0.0
        link = c["chain"] * r
        Q = q[sel].astype(np.float32)
        keep = dist[sel] <= link
        while keep.any() and not keep.all():
            add = ~keep & (np.linalg.norm(Q[:, None] - Q[None, keep], axis=-1).min(1) <= link)
            if not add.any():
                break
            keep |= add
        if not keep.any():
            return None, n, share
        bp = np.argwhere(h["blob"])[:, ::-1].astype(np.float32)
        near = bp[np.linalg.norm(bp[:, None] - Q[None, keep], axis=-1).min(1) <= link]
        hull = np.zeros((self.h, self.w), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack([Q[keep], near]).astype(np.int32)), 1)
        obj = (hull > 0) & R
        return (obj if obj.sum() >= c["min_px"] else None), n, share

    # --- 5. long straight objects (pipettes) ---------------------------------------------------------------------------
    def newness(self, small):
        """How different each pixel is from the same place 0.6-3 s ago (median over the past frames, head motion removed
        by chaining the 9-frame homographies; 1 px of misalignment is forgiven). None until 0.6 s have passed."""
        every, gap = self.c["every"], self.c["gap"]
        cur = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        Hs = None if self.win is None else np.linalg.inv(self.S) @ self.win["Hs"] @ self.S
        self.old = (self.old + [(cur, Hs)])[-(max(self.c["past_s"]) * gap // every + 1):]
        out, H, i, hop = [], np.eye(3), len(self.old) - 1, gap // every
        for n in range(1, max(self.c["past_s"]) + 1):
            if i - hop < 0 or self.old[i][1] is None:
                break
            H, i = self.old[i][1] @ H, i - hop
            if n in self.c["past_s"]:
                f = dict(flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                w = cv2.warpPerspective(self.old[i][0], H, (self.w, self.h), **f)
                seen = cv2.warpPerspective(np.ones((self.h, self.w), np.float32), H, (self.w, self.h), **f) > 0.99
                d = np.maximum(np.maximum(cv2.erode(w, K3) - cur, cur - cv2.dilate(w, K3)), 0).max(-1)
                d[~seen] = np.nan
                out.append(d)
        if not out:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                  # pixels never seen before: all NaN
            return np.nan_to_num(np.nanmedian(np.stack(out), 0))

    def add_lines(self, h, obj, segs, new):
        """Extend the object along straight segments that start at the hand or object, point away from the palm and lie
        where the picture is new (a line already on the bench is not)."""
        if new is None or not len(segs):
            return obj
        c, r = self.c, h["r"] / self.step_px
        P, d = self.body_dir(h)
        have = h["blob"] if obj is None else h["blob"] | obj
        D = cv2.distanceTransform((~have).astype(np.uint8), cv2.DIST_L2, 3)
        lim = [self.w - 1, self.h - 1]
        at = lambda M, z: M[tuple(np.clip(np.rint(z), 0, lim).astype(int).T[::-1])]
        p, q = segs[:, :2], segs[:, 2:]
        dp, dq = at(D, p), at(D, q)
        swap = (dp > dq)[:, None]
        p, q, dp, dq = np.where(swap, q, p), np.where(swap, p, q), np.minimum(dp, dq), np.maximum(dp, dq)
        L, w = np.linalg.norm(q - p, axis=1), p - P
        cos = ((q - p) * w).sum(1) / (L * np.linalg.norm(w, axis=1) + 1e-9)
        ok = (dp <= c["line_gap"] * r) & (dq >= 0.3 * r) & (L >= c["line_len"] * r) & ((q - P) @ d <= c["arm_off"] * r) \
            & (cos >= np.cos(np.radians(c["line_ang"]))) & (np.linalg.norm(q - P, axis=1) <= c["reach"] * r)
        m = np.zeros((self.h, self.w), np.uint8)
        for a, b in zip(p[ok], q[ok]):
            if np.median(at(new, a + (b - a) * np.linspace(0, 1, 12)[:, None])) >= c["new_min"]:
                cv2.line(m, tuple(int(v) for v in np.rint(a)), tuple(int(v) for v in np.rint(b)), 1, 1)
        m = (m > 0) & ~h["blob"]
        if not m.any():
            return obj
        return m if obj is None else m | obj

    def step(self, frame, hands, t):
        """frame: 640x480 BGR. -> one dict per hand (same order): object_mask (working size) or None, object_box,
        points, held_score, holding, grasp_box, crop_box (640x480)."""
        c, s = self.c, self.step_px
        small = np.ascontiguousarray(frame[s // 2::s, s // 2::s])
        self.small = (self.small + [small])[-(c["gap"] + 1):]
        g = cv2.cvtColor(np.ascontiguousarray(frame[s // 4::s // 2, s // 4::s // 2]), cv2.COLOR_BGR2GRAY)
        self.track(g, t)
        update = t % c["every"] == 0
        if update:
            self.window(small)
            new = self.newness(small)
            segs = self.lsd.detect(g)[0] if hands and new is not None else None
            segs = np.zeros((0, 4)) if segs is None else (segs.reshape(-1, 4) - self.S[0, 2]) / self.S[0, 0]
        res, last = [], {}
        for h in hands:
            P = np.asarray(h["palm"], float)
            obj, n, share = None, 0, 0.0
            if update:
                self.score_points(h)
                obj, n, share = self.object_region(h)
                obj = self.add_lines(h, obj, segs, new)
                age = 0
            else:                                                            # between steps: move with the palm
                prev = self.last.get(h["side"])
                age = 0 if prev is None else prev["age"] + 1
                if prev is not None and prev["obj"] is not None and age <= c["max_age"]:
                    d = (P - prev["palm"]) / s
                    obj = cv2.warpAffine(prev["obj"].astype(np.uint8), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (self.w, self.h)) > 0
                    obj &= ~h["blob"]
                    n, share = prev["n"], prev["share"]
                    if obj.sum() < c["min_px"]:
                        obj = None
            last[h["side"]] = dict(obj=obj, palm=P, n=n, share=share, age=age)
            score = held_score(h["blob"], obj, h["r"] / s, n, share)
            holding = obj is not None and score >= c.get("hold_thr", HOLD_THR)
            both = h["blob"] | obj if holding else h["blob"]
            obox = None if obj is None else self.full_box(_box(obj))
            res.append(dict(object_mask=obj, object_box=obox, points=n, held_score=float(score), holding=bool(holding),
                            grasp_box=self.full_box(_box(both)),
                            crop_box=crop_box(self.full_box(_box(h["blob"])), h["r"], h["side"], obox if holding else None)))
        self.last = last
        return res


def record(t, hands, objs):
    """aria_record plus, per side, {holding, held_score, object_box, grasp_box, crop_box} (object_box None when no object)."""
    out = aria_record(t, hands)
    for h, o in zip(hands, objs):
        if out.get(h["side"]) is not None:
            out[h["side"]]["held_object"] = dict(holding=o["holding"], held_score=round(o["held_score"], 3),
                                                 object_box=o["object_box"], grasp_box=o["grasp_box"], crop_box=o["crop_box"])
    return out


if __name__ == "__main__":
    cap, hp, ho, t = cv2.VideoCapture(sys.argv[1]), HandPoints(), HeldObjects(), 0
    with open(sys.argv[2], "w") as f:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[:2] != (480, 640):
                fr = cv2.resize(fr, (640, 480), interpolation=cv2.INTER_AREA)
            hands = hp.step(fr)
            f.write(json.dumps(record(t, hands, ho.step(fr, hands, t))) + "\n")
            t += 1
