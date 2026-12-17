#!/usr/bin/env python3
"""How the held-object step works, drawn on one frame: (1) tracked points + hand + search area, (2) one step's point
scores (green = moved with the hand over the last 0.3 s, red = moved with the scene), (3) evidence each point carries
(decayed mean of its scores) -> object points, (4) object region (hull of object points chained to the hand), object box
and hand+object box.

Usage:  python figures_objects.py [--clip P18_01_01] [--frame 258] [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from hand_points import HandPoints
from held_object import HeldObjects

BLUE, CYAN, YELLOW, GREEN, RED, GREY = (255, 120, 0), (255, 255, 0), (0, 230, 255), (0, 200, 0), (0, 0, 230), (170, 170, 170)


class Probe(HeldObjects):
    """Keeps each update's raw point scores for drawing."""
    def score_points(self, h):
        before = (self.ev.get(h["side"], np.zeros(len(self.pts))).copy(), self.cnt.get(h["side"], np.zeros(len(self.pts))).copy())
        super().score_points(h)
        ev, cnt = self.ev[h["side"]], self.cnt[h["side"]]
        moved = cnt != before[1] * 1.0
        raw = np.full(len(self.pts), np.nan)
        raw[moved] = ev[moved] - before[0][moved] * self.c["decay"]
        self.raw = getattr(self, "raw", {})
        self.raw[h["side"]] = raw


def up(m):
    return cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0


def panel(img, title):
    v = img.copy()
    cv2.rectangle(v, (0, 0), (640, 30), (0, 0, 0), -1)
    cv2.putText(v, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return v


def dots(img, pts, colours, r=3):
    for p, c in zip(pts, colours):
        if c is not None:
            cv2.circle(img, (int(2 * p[0] + 1), int(2 * p[1] + 1)), r, c, -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="P18_01_01")
    ap.add_argument("--frame", type=int, default=258)
    ap.add_argument("--out", default=str(C.WORK / "figures"))
    a = ap.parse_args()
    F = np.load(C.frames_path(a.clip), mmap_mode="r")
    hp, ho = HandPoints(), Probe()
    target = a.frame - a.frame % 3
    for t in range(target + 1):
        f = np.array(F[t])
        hands = hp.step(f)
        objs = ho.step(f, hands, t)
    f = np.array(F[target])
    p1, p2, p3, p4 = f.copy(), f.copy(), f.copy(), f.copy()
    near = np.zeros((480, 640), bool)
    for h in hands:
        near |= up(ho.region(h))
    p1[near] = (p1[near] * 0.6 + 255 * 0.4).astype(np.uint8)
    dots(p1, ho.pts, [GREY] * len(ho.pts), 2)
    for h in hands:
        raw = getattr(ho, "raw", {}).get(h["side"])
        if raw is not None:
            dots(p2, ho.pts, [None if np.isnan(v) else (GREEN if v > ho.c["thr"] else RED) for v in raw])
        if h["side"] in ho.ev:
            cnt = ho.cnt[h["side"]]
            mean = np.where(cnt > 0, ho.ev[h["side"]] / np.maximum(cnt, 1e-9), np.nan)
            dots(p3, ho.pts, [None if np.isnan(v) else (GREEN if v > ho.c["thr"] else RED) for v in mean])
        cs, _ = cv2.findContours(up(h["blob"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for p in (p1, p2, p3, p4):
            cv2.drawContours(p, cs, -1, BLUE, 2, cv2.LINE_AA)
    for h, o in zip(hands, objs):
        if o["object_mask"] is not None:
            m = up(o["object_mask"])
            p4[m] = (p4[m] * 0.45 + np.array(CYAN) * 0.55).astype(np.uint8)
            b = o["object_box"]
            cv2.rectangle(p4, b[:2], b[2:], CYAN, 2)
        g = o["grasp_box"]
        cv2.rectangle(p4, g[:2], g[2:], YELLOW, 2)
    top = np.hstack([panel(p1, "1. tracked points, hand (blue), search area (light)"),
                     panel(p2, "2. one step (0.3 s): green = moved with hand, red = scene")])
    bot = np.hstack([panel(p3, "3. evidence kept by each point -> object points (green)"),
                     panel(p4, "4. object region (cyan), hand+object box (yellow)")])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "held_object_how_it_works.png"), np.vstack([top, bot]))
    print("wrote", out / "held_object_how_it_works.png")


if __name__ == "__main__":
    main()
