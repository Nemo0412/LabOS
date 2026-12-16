#!/usr/bin/env python3
"""Score held_object.HeldObjects against the carried-object reference (run reference_objects.py first).

The hand method and the held-object step see each clip frame by frame from a cold start; scored from 1 s on, on the
SAM 3 hands whose carried / empty status was decided (reference_objects.py). Each such hand is matched to our hand
whose palm lies on its SAM 3 mask (dilated 15 px).
  carrying hands:  found   share where we report an object
                   objIoU  box IoU of our object box with the carried object's box (0 if none / hand missed)
                   gripIoU box IoU of our hand+object box with the box around SAM 3 hand + carried object
                   cover   share of the carried object's pixels inside our hand+object box
  empty hands:     false   share where we report an object although the hand carries nothing
Rows: "hand box" = no object step (hand+object box = our hand box); "any object" = every object the step finds;
"holding" = only when held_object's holding flag is set (the default output; grasp_box grows only then).
Scores are agreement with SAM 3, not with human labels.

Usage:  python evaluate_objects.py [--sets A B test]
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import Pool

import cv2
import numpy as np

import config as C
from hand_points import HandPoints
from held_object import HeldObjects
from reference_objects import box_of, hand_masks, unpack

DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))


def iou_box(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1), max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    ar = lambda z: (z[2] - z[0] + 1) * (z[3] - z[1] + 1)
    return ix * iy / (ar(a) + ar(b) - ix * iy)


def score(car, hands, ours, k_min=30):
    c = {m: dict(nC=0, found=0, obj=[], grip=[], cover=[], nE=0, false=0) for m in ("hand box", "any object", "holding")}
    for k, lst in car.items():
        if k < k_min:
            continue
        H = [m for s, m in hands[k] if s >= 0.5]
        for o in lst:
            md = cv2.dilate(H[o["hand"]].astype(np.uint8), DIL) > 0
            q = next((q for q in ours[k] if md[int(np.clip(q["palm"][1], 0, 479)), int(np.clip(q["palm"][0], 0, 639))]), None)
            for name in c:
                s = c[name]
                obj_box = None if q is None or name == "hand box" else q["object_box"]
                if q is not None and name == "holding" and not q["holding"]:
                    obj_box = None
                grip = None if q is None else {"hand box": q["hand_box"], "any object": q["grasp_any"], "holding": q["grasp_box"]}[name]
                if o["status"] == "empty":
                    s["nE"] += 1
                    s["false"] += obj_box is not None
                    continue
                m = unpack(o["m"])
                s["nC"] += 1
                s["found"] += obj_box is not None
                s["obj"].append(0.0 if obj_box is None else iou_box(obj_box, o["box"]))
                s["grip"].append(0.0 if grip is None else iou_box(grip, box_of(H[o["hand"]] | m)))
                s["cover"].append(0.0 if grip is None else m[grip[1]:grip[3] + 1, grip[0]:grip[2] + 1].sum() / max(1, m.sum()))
    return c


def run_clip(vid):
    cv2.setNumThreads(1)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    hp, ho, ours = HandPoints(), HeldObjects(), {}
    for t in range(len(F)):
        f = np.array(F[t])
        hands = hp.step(f)
        objs = ho.step(f[hp.o::hp.c["step"], hp.o::hp.c["step"]], hands, t)
        if t % C.SCORE_EVERY == 0:
            ours[t] = [dict(palm=h["palm"], object_box=o["object_box"], grasp_box=o["grasp_box"], holding=o["holding"],
                            grasp_any=ho.full_box(box_of(h["blob"] if o["object_mask"] is None else h["blob"] | o["object_mask"])),
                            hand_box=ho.full_box(box_of(h["blob"]))) for h, o in zip(hands, objs)]
    return vid, score(pickle.load(open(C.carried_path(vid), "rb")), hand_masks(vid), ours)


def summarise(cs):
    t = {k: (sum((x[k] for x in cs), []) if isinstance(cs[0][k], list) else sum(x[k] for x in cs)) for k in cs[0]}
    mean = lambda a: float(np.mean(a)) if a else float("nan")
    return dict(found=t["found"] / max(1, t["nC"]), objIoU=mean(t["obj"]), gripIoU=mean(t["grip"]), cover=mean(t["cover"]),
                false=t["false"] / max(1, t["nE"]), carrying=t["nC"], empty=t["nE"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    sets = ap.parse_args().sets
    vids = [v for s in sets for v in C.SETS[s]]
    with Pool(min(18, len(vids))) as p:
        R = dict(p.map(run_clip, vids))
    cols = ["found", "objIoU", "gripIoU", "cover", "false", "carrying", "empty"]
    print(f"{'set':6s}{'method':12s}" + "".join(f"{c:>9s}" for c in cols))
    for s in sets:
        for name in ("hand box", "any object", "holding"):
            S = summarise([R[v][name] for v in C.SETS[s]])
            print(f"{s:6s}{name:12s}" + "".join(f"{S[c]:9.2f}" if isinstance(S[c], float) else f"{S[c]:9d}" for c in cols))


if __name__ == "__main__":
    main()
