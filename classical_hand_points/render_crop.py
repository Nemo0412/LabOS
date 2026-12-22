#!/usr/bin/env python3
"""Crop videos per clip, 30 fps, 20 s from a cold start, plus accuracy with missed hands counted.
  left    ours: thick = crop_box, thin = hand box, cyan = held object (green = right hand, blue = left)
  middle  objects relevant to each hand (SAM 3, as in evaluate_crop.py; every 3rd frame, held between), coloured by the
          share inside that hand's crop: green >= 90%, yellow >= 50%, red less (or the hand was missed)
  right   the two crops
Printed per clip and overall, every 3rd frame from 1 s on:
  holds       mean share of the relevant objects' box area inside the crop, hands we found
  holds_all   the same with missed hands counted as 0        whole_all   objects >= 90% inside, missed hands counted
  every_all   hands with every relevant object >= 90% inside, missed hands counted
  missed      hands with a relevant object that we miss      false       our hands that lie on no SAM 3 hand
Needs reference_objects.py's outputs.

Usage:  python render_crop.py [--sets A B test] [--out DIR]
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import config as C
from evaluate_crop import inside, relevant
from evaluate_objects import DIL
from hand_points import HandPoints
from held_object import HeldObjects
from reference_objects import box_of, hand_masks
from render import Writer, _label

SIDE = {"left": (255, 130, 0), "right": (0, 200, 0)}          # BGR


def on(mask, h):
    return mask[int(np.clip(h["palm"][1], 0, 479)), int(np.clip(h["palm"][0], 0, 639))]


def ours(frame, hands, res, ho):
    v = frame.copy()
    for h, o in zip(hands, res):
        if o["holding"]:
            m = cv2.resize(o["object_mask"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
            v[m] = (v[m] * 0.5 + np.array((255, 255, 0)) * 0.5).astype(np.uint8)
        for b, w in ((ho.full_box(box_of(h["blob"])), 1), (o["crop_box"], 3)):
            cv2.rectangle(v, b[:2], b[2:], SIDE[h["side"]], w)
    _label(v, "Ours: thick = crop, thin = hand, cyan = held", (255, 230, 120))
    return v


def check(frame, marks):
    v = frame.copy()
    for g, s in marks:
        cv2.rectangle(v, g[:2], g[2:], (0, 220, 0) if s >= 0.9 else (0, 200, 255) if s >= 0.5 else (0, 0, 230), 2)
    _label(v, "Relevant objects (SAM 3): green >=90% in crop, yellow half, red less", (200, 255, 200))
    return v


def crops(frame, hands, res):
    v = np.full((480, 320, 3), 40, np.uint8)
    box = {h["side"]: o["crop_box"] for h, o in zip(hands, res)}
    for i, side in enumerate(SIDE):
        if side in box:
            b = box[side]
            q = frame[b[1]:b[3] + 1, b[0]:b[2] + 1]
            k = min(316 / q.shape[1], 236 / q.shape[0])
            q = cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            y, x = i * 240 + (240 - q.shape[0]) // 2, (320 - q.shape[1]) // 2
            v[y:y + q.shape[0], x:x + q.shape[1]] = q
        cv2.putText(v, f"{side} crop" + ("" if side in box else ": no hand"), (6, i * 240 + 18), 0, 0.5, SIDE[side], 1, cv2.LINE_AA)
    return v


def render(args):
    vid, out = args
    cv2.setNumThreads(1)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    obj = {f["k"]: f["objs"] for f in pickle.load(open(C.objref_path(vid), "rb"))["frames"]}
    car, hm = pickle.load(open(C.carried_path(vid), "rb")), hand_masks(vid)
    hp, ho, w = HandPoints(), HeldObjects(), Writer(out / f"{vid}_crop.mp4", (1600, 480))
    rows, false, total, marks = [], 0, 0, []
    for t in range(len(F)):
        f = np.array(F[t])
        hands = hp.step(f)
        res = ho.step(f, hands, t)
        if t in obj:
            H, marks = [m for s, m in hm.get(t, []) if s >= 0.5], []
            D = [cv2.dilate(m.astype(np.uint8), DIL) > 0 for m in H]
            if t >= 30:
                total += len(hands)
                false += sum(not any(on(d, h) for d in D) for h in hands)
            for d, boxes in zip(D, relevant(t, obj[t], H, car) if H else []):
                j = next((j for j, h in enumerate(hands) if on(d, h)), None)
                s = [0.0 if j is None else inside(res[j]["crop_box"], g) for g in boxes]
                marks += zip(boxes, s)
                if t >= 30 and boxes:
                    rows.append((j is not None, s))
        w.write(np.hstack([ours(f, hands, res, ho), check(f, marks), crops(f, hands, res)]))
    w.close()
    return vid, rows, false, total


def report(name, R):
    rows, false, total = sum((r[1] for r in R), []), sum(r[2] for r in R), sum(r[3] for r in R)
    mean = [np.mean(s) for _, s in rows]
    found = [m for m, (ok, _) in zip(mean, rows) if ok]
    print(f"{name:12s}{np.mean(found):8.3f}{np.mean(mean):11.3f}{np.mean([v >= 0.9 for _, s in rows for v in s]):11.3f}"
          f"{np.mean([min(s) >= 0.9 for _, s in rows]):11.3f}{1 - len(found) / len(rows):8.3f}{false / max(1, total):8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    ap.add_argument("--out", default=str(C.WORK / "videos_crop"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = [v for s in args.sets for v in C.SETS[s]]
    with Pool(min(18, len(vids))) as p:
        R = {r[0]: r for r in p.map(render, [(v, out) for v in vids], chunksize=1)}
    print(f"{'':12s}{'holds':>8s}{'holds_all':>11s}{'whole_all':>11s}{'every_all':>11s}{'missed':>8s}{'false':>8s}")
    for s in args.sets:
        for v in C.SETS[s]:
            report(v, [R[v]])
        report(s, [R[v] for v in C.SETS[s]])


if __name__ == "__main__":
    main()
