#!/usr/bin/env python3
"""Does crop_box (held_object.py) take in the objects relevant to each hand? Needs reference_objects.py's outputs.

Relevant (offline, from SAM 3 masks): objects the hand holds (carried reference) or touches (>= 40 px within 7 px of the
hand mask), and objects within 15 px of the far tip of a touched long thin object (axis ratio >= 3), e.g. the plate
under a pipette tip. Scored every 3rd frame from 1 s on, on hands with at least one relevant object:
  holds   mean share of the relevant objects' box area inside the box     whole   share of them >= 90% inside
  area    mean box area / picture area                     (hands we miss are left out and counted in "missed")
  grown   "holds" of the hand box grown equally on all sides to the same mean area (the control to beat)

Usage:  python evaluate_crop.py [--sets A B test]
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import Pool

import cv2
import numpy as np

import config as C
from evaluate_objects import DIL
from hand_points import HandPoints
from held_object import HeldObjects
from reference_objects import HELD, box_of, hand_masks, unpack

NEAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def relevant(k, objs, hands, car):
    """-> per hand mask, list of boxes of the relevant objects at frame k."""
    allhand = np.any(hands, 0)
    M = [unpack(o["mask"]) for o in objs if o["mask"] is not None and o["area"] <= HELD["max_area_frac"] * 307200]
    M = [m & ~allhand for m in M if (m & allhand).sum() <= HELD["max_in_hand"] * m.sum() and (m & ~allhand).sum() >= 100]
    out = []
    for i, h in enumerate(hands):
        near = cv2.dilate(h.astype(np.uint8), NEAR) > 0
        held = [unpack(o["m"]) for o in car.get(k, []) if o["hand"] == i and o["status"] == "carried"]
        rel = {j for j, m in enumerate(M) if (m & near).sum() >= HELD["min_contact"]
               or any((g & m).sum() > 0.5 * (g | m).sum() for g in held)}
        c = np.argwhere(h).mean(0)[::-1]
        for j in list(rel):
            p = np.argwhere(M[j])[:, ::-1].astype(float)
            w, V = np.linalg.eigh(np.cov((p - p.mean(0)).T))
            if w[1] < 9 * w[0]:
                continue
            t = (p - p.mean(0)) @ V[:, 1]
            tip = max((p[t.argmin()], p[t.argmax()]), key=lambda z: np.linalg.norm(z - c))
            T = np.zeros((480, 640), np.uint8)
            cv2.circle(T, (int(tip[0]), int(tip[1])), 15, 1, -1)
            rel |= {q for q, m in enumerate(M) if (m & (T > 0)).sum() >= HELD["min_contact"]}
        out.append([box_of(M[j]) for j in sorted(rel)])
    return out


def run_clip(vid):
    cv2.setNumThreads(1)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    obj = {f["k"]: f["objs"] for f in pickle.load(open(C.objref_path(vid), "rb"))["frames"]}
    car, hm = pickle.load(open(C.carried_path(vid), "rb")), hand_masks(vid)
    hp, ho, rows, missed = HandPoints(), HeldObjects(), [], 0
    for t in range(len(F)):
        f = np.array(F[t])
        hands = hp.step(f)
        res = ho.step(f, hands, t)
        H = [m for s, m in hm.get(t, []) if s >= 0.5]
        if t < 30 or t not in obj or not H:
            continue
        for m, boxes in zip(H, relevant(t, obj[t], H, car)):
            if not boxes:
                continue
            md = cv2.dilate(m.astype(np.uint8), DIL) > 0
            j = next((j for j, h in enumerate(hands)
                      if md[int(np.clip(h["palm"][1], 0, 479)), int(np.clip(h["palm"][0], 0, 639))]), None)
            if j is None:
                missed += 1
                continue
            rows.append(dict(hand=ho.full_box(box_of(hands[j]["blob"])), grasp=res[j]["grasp_box"], crop=res[j]["crop_box"],
                             r=hands[j]["r"], rel=boxes))
    return vid, rows, missed


def inside(b, g):
    w, h = min(b[2], g[2]) - max(b[0], g[0]) + 1, min(b[3], g[3]) - max(b[1], g[1]) + 1
    return max(0, w) * max(0, h) / ((g[2] - g[0] + 1) * (g[3] - g[1] + 1))


def stats(rows, fn):
    B = [fn(r) for r in rows]
    I = [[inside(b, g) for g in r["rel"]] for b, r in zip(B, rows)]
    return (np.mean([np.mean(i) for i in I]), np.mean([v >= 0.9 for i in I for v in i]),
            np.mean([(b[2] - b[0] + 1) * (b[3] - b[1] + 1) / 307200 for b in B]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    sets = ap.parse_args().sets
    vids = [v for s in sets for v in C.SETS[s]]
    with Pool(min(18, len(vids))) as p:
        R = {v: (r, m) for v, r, m in p.map(run_clip, vids)}
    grow = lambda k: lambda r: (max(0, r["hand"][0] - k * r["r"]), max(0, r["hand"][1] - k * r["r"]),
                                min(639, r["hand"][2] + k * r["r"]), min(479, r["hand"][3] + k * r["r"]))
    print(f"{'set':6s}{'box':10s}{'holds':>8s}{'whole':>8s}{'area':>8s}{'grown':>8s}")
    for s in sets:
        rows, missed = sum((R[v][0] for v in C.SETS[s]), []), sum(R[v][1] for v in C.SETS[s])
        curve = np.array([stats(rows, grow(k)) for k in np.arange(0, 5.1, 0.5)])
        for name in ("hand", "grasp", "crop"):
            a, b, c = stats(rows, lambda r: r[name])
            print(f"{s:6s}{name:10s}{a:8.2f}{b:8.2f}{c:8.3f}{np.interp(c, curve[:, 2], curve[:, 0]):8.2f}")
        print(f"{s:6s}{len(rows)} hands scored, missed {missed / max(1, missed + len(rows)):.2f}; per clip crop holds "
              + " ".join(f"{v[:3]}:{stats(R[v][0], lambda r: r['crop'])[0]:.2f}" for v in C.SETS[s] if R[v][0]))


if __name__ == "__main__":
    main()
