#!/usr/bin/env python3
"""How the held-object step works, drawn on one frame: (1) hand + search area, (2) regions that follow edges,
(3) one step's votes (green = moves with the hand, red = moves with the scene), (4) votes kept over ~1 s -> object,
object box and hand+object box.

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

BLUE, CYAN, YELLOW, GREEN, RED = (255, 120, 0), (255, 255, 0), (0, 230, 255), (0, 200, 0), (0, 0, 230)


class Probe(HeldObjects):
    def votes(self, small, g, hands):
        V = super().votes(small, g, hands)
        self.last_votes = V
        self.last_lab = cv2.watershed(np.ascontiguousarray(small), self.markers.copy())
        return V


def up(m):
    return cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0


def panel(img, title):
    v = img.copy()
    cv2.rectangle(v, (0, 0), (640, 30), (0, 0, 0), -1)
    cv2.putText(v, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return v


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
        objs = ho.step(f[hp.o::4, hp.o::4], hands, t)
    f = np.array(F[target])
    p1, p2, p3, p4 = f.copy(), f.copy(), f.copy(), f.copy()
    for h in hands:
        R = up(ho.region(h))
        p1[R] = (p1[R] * 0.6 + 255 * 0.4).astype(np.uint8)
        cs, _ = cv2.findContours(up(h["blob"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for p in (p1, p2, p3, p4):
            cv2.drawContours(p, cs, -1, BLUE, 2, cv2.LINE_AA)
    lab = cv2.resize(ho.last_lab.astype(np.float32), (640, 480), interpolation=cv2.INTER_NEAREST)
    edges = (cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)
    near = np.zeros((480, 640), bool)
    for h in hands:
        near |= up(ho.region(h))
    p2[edges & near] = (255, 255, 255)
    for v in (ho.last_votes or []):
        if v is None:
            continue
        p3[up(v > 0)] = (p3[up(v > 0)] * 0.4 + np.array(GREEN) * 0.6).astype(np.uint8)
        p3[up(v < 0)] = (p3[up(v < 0)] * 0.4 + np.array(RED) * 0.6).astype(np.uint8)
    for h, o in zip(hands, objs):
        if o["object_mask"] is not None:
            m = up(o["object_mask"])
            p4[m] = (p4[m] * 0.45 + np.array(CYAN) * 0.55).astype(np.uint8)
            b = o["object_box"]
            cv2.rectangle(p4, b[:2], b[2:], CYAN, 2)
        g = o["grasp_box"]
        cv2.rectangle(p4, g[:2], g[2:], YELLOW, 2)
    top = np.hstack([panel(p1, "1. hand (blue) + search area (light)"), panel(p2, "2. regions that follow edges")])
    bot = np.hstack([panel(p3, "3. one step: green = moves with hand, red = scene"),
                     panel(p4, "4. votes kept ~1 s: object (cyan), hand+object box (yellow)")])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "held_object_how_it_works.png"), np.vstack([top, bot]))
    print("wrote", out / "held_object_how_it_works.png")


if __name__ == "__main__":
    main()
