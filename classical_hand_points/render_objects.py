#!/usr/bin/env python3
"""Side-by-side held-object videos per clip: left = ours (blue hand outline, green dots = tracked points that move with
the hand, cyan held object when the hand is judged to be holding something, yellow hand+object box),
right = SAM 3 (green hands, red = the object each hand touches most), 30 fps, 20 s from a cold start. The reference
exists every 3rd frame and is held between. Needs reference_objects.py first.

Usage:  python render_objects.py [--sets A B test] [--out DIR]
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import config as C
from hand_points import HandPoints
from held_object import HeldObjects
from reference_objects import HELD, hand_masks, unpack
from render import BLUE, GAP, GREEN, Writer, _label

CYAN, YELLOW, RED = (255, 255, 0), (0, 230, 255), (0, 0, 230)


def touched(hands, objs, p=HELD):
    """Per SAM 3 hand (score >= 0.5) the object mask it touches most, as in reference_objects.carried."""
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["contact_px"] + 1,) * 2)
    H = [m for s, m in hands if s >= p["hand_score"]]
    allhand = np.zeros((480, 640), bool)
    for m in H:
        allhand |= m
    cand = []
    for o in objs:
        if o["mask"] is None or o["area"] > p["max_area_frac"] * 307200:
            continue
        m = unpack(o["mask"])
        if (m & allhand).sum() <= p["max_in_hand"] * o["area"]:
            cand.append(m & ~allhand)
    out = []
    for hm in H:
        hd = cv2.dilate(hm.astype(np.uint8), K) > 0
        best = max(cand, key=lambda m: (m & hd).sum(), default=None)
        if best is not None and (best & hd).sum() >= p["min_contact"]:
            out.append(best)
    return H, out


def ours(frame, hands, objs, ho):
    v = frame.copy()
    for h, o in zip(hands, objs):
        if h["side"] in ho.ev and len(ho.pts):
            cnt = ho.cnt[h["side"]]
            on = (cnt > 0) & (ho.ev[h["side"]] > ho.c["thr"] * np.maximum(cnt, 1e-9))
            R = cv2.resize(ho.region(h).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
            for p in ho.pts[on]:
                x, y = int(2 * p[0] + 1), int(2 * p[1] + 1)
                if 0 <= x < 640 and 0 <= y < 480 and R[y, x]:
                    cv2.circle(v, (x, y), 2, GREEN, -1, cv2.LINE_AA)
        if o["holding"]:
            m = cv2.resize(o["object_mask"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
            v[m] = (v[m] * 0.45 + np.array(CYAN) * 0.55).astype(np.uint8)
        b = cv2.resize(h["blob"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, cs, -1, BLUE, 2, cv2.LINE_AA)
        g = o["grasp_box"]
        cv2.rectangle(v, g[:2], g[2:], YELLOW, 2)
    _label(v, "Ours: blue hand, green points move with it, cyan object, yellow box", (255, 230, 120))
    return v


def reference(frame, H, T):
    v = frame.copy()
    for m in H:
        v[m] = (v[m] * 0.55 + np.array(GREEN) * 0.45).astype(np.uint8)
    for m in T:
        v[m] = (v[m] * 0.45 + np.array(RED) * 0.55).astype(np.uint8)
    _label(v, "SAM 3: green hand, red object it touches", (120, 160, 255))
    return v


def render(args):
    vid, out_dir = args
    cv2.setNumThreads(2)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    hm = hand_masks(vid)
    ob = {f["k"]: f["objs"] for f in pickle.load(open(C.objref_path(vid), "rb"))["frames"]}
    hp, ho, last = HandPoints(), HeldObjects(), None
    w = Writer(out_dir / f"{vid}.mp4", (1280 + GAP, 480))
    for k in range(len(F)):
        f = np.array(F[k])
        hands = hp.step(f)
        objs = ho.step(f, hands, k)
        if k in ob:
            last = reference(f, *touched(hm[k], ob[k]))
        im = np.full((480, 1280 + GAP, 3), 255, np.uint8)
        im[:, :640] = ours(f, hands, objs, ho)
        im[:, 640 + GAP:] = last if last is not None else f
        w.write(im)
    w.close()
    return vid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    ap.add_argument("--out", default=str(C.WORK / "videos_objects"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = [v for s in args.sets for v in C.SETS[s]]
    with Pool(min(18, len(vids))) as p:
        for v in p.imap_unordered(render, [(v, out) for v in vids]):
            print("wrote", out / f"{v}.mp4", flush=True)


if __name__ == "__main__":
    main()
