#!/usr/bin/env python3
"""Offline held-object reference for scoring held_object.py. SAM 3 is used ONLY here, never in the method.

Needs reference.py's clips and hand masks first. For every clip:
  1. SAM 3, text prompts for lab objects (PROMPTS), every 3rd frame; instances with score >= 0.4 and >= 150 px; the
     same object found under several prompts is kept once (best score). Masks are stored for objects within 40 px of a
     SAM 3 hand.                                                                  -> WORK/objref/<vid>.pkl
  2. Carried objects. Held = touching the hand (>= 40 object pixels within 7 px of the SAM 3 hand mask; objects larger
     than 20% of the frame or mostly covered by hands are ignored) AND carried by it. Carried is decided only where the
     SAM 3 hand moved >= 12 px since frame k-9 after removing head motion: the object at k must match an object mask
     from k-9 moved like the hand (IoU >= 0.3) better than one left in place (by 0.1). A hand is "empty" when every
     object it touches clearly stayed in place; otherwise undecided (not scored).  -> WORK/carried/<vid>.pkl
     {k: [{hand (index into SAM hands with score >= 0.5), status carried|empty, m (bit-packed) or None, box, cls}]}

Usage:  python reference_objects.py [--sets A B test]
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np

import config as C
from hand_points import fit_head_motion

PROMPTS = ["pipette", "pipette tip", "tube", "bottle", "dish", "scraper", "tip box", "tube rack", "flask", "beaker",
           "lid", "pen", "container", "plate", "box", "bag", "spray bottle", "centrifuge", "tray"]
HELD = dict(contact_px=7, min_contact=40, max_area_frac=0.2, max_in_hand=0.5, hand_score=0.5, lag=9, min_move=12.0)
T4 = np.array([[4, 0, 2], [0, 4, 2], [0, 0, 1]], float)          # 160x120 working size -> 640x480


def unpack(b, shape=(480, 640)):
    return np.unpackbits(b)[:shape[0] * shape[1]].reshape(shape).astype(bool)


def box_of(m):
    ys, xs = np.nonzero(m)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def hand_masks(vid):
    d = pickle.load(open(C.ref_path(vid), "rb"))
    return {fr["k"]: [(h["score"], unpack(h["mask"])) for h in fr["hands"]] for fr in d["frames"]}


def sam_objects(vids):
    from ultralytics.models.sam import SAM3SemanticPredictor
    pred = SAM3SemanticPredictor(overrides=dict(conf=0.4, task="segment", mode="predict", model=str(C.SAM3_WEIGHTS),
                                                imgsz=1008, half=True, save=False, verbose=False))
    near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    for vid in vids:
        if C.objref_path(vid).exists():
            continue
        F, hands = np.load(C.frames_path(vid), mmap_mode="r"), hand_masks(vid)
        frames = []
        for k in range(0, C.CLIP_FRAMES, C.SCORE_EVERY):
            hm = np.zeros((480, 640), np.uint8)
            for _, m in hands[k]:
                hm |= m.astype(np.uint8)
            near = cv2.dilate(hm, near_k) > 0
            pred.set_image(np.array(F[k]))
            r = pred(text=PROMPTS)[0]
            cand = []
            if r.masks is not None and len(r.masks):
                for m, c, j in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    if m.shape != (480, 640):
                        m = cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
                    if m.sum() >= 150:
                        cand.append((float(c), int(j), m, int(m.sum())))
            kept = []
            for c, j, m, a in sorted(cand, key=lambda z: -z[0]):
                if not any((m & km).sum() > 0.6 * min(a, ka) for _, _, km, ka in kept):
                    kept.append((c, j, m, a))
            frames.append(dict(k=k, objs=[dict(score=c, cls=PROMPTS[j], area=a, box=box_of(m),
                                               mask=np.packbits(m) if (m & near).any() else None) for c, j, m, a in kept]))
        C.objref_path(vid).parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(vid=vid, every=C.SCORE_EVERY, prompts=PROMPTS, frames=frames), open(C.objref_path(vid), "wb"))
        print("SAM 3 objects", vid, sum(len(f["objs"]) for f in frames), flush=True)


def carried(vid, p=HELD):
    ob = {f["k"]: f for f in pickle.load(open(C.objref_path(vid), "rb"))["frames"]}
    hands = hand_masks(vid)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["contact_px"] + 1,) * 2)
    iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
    out = {}
    for k in sorted(ob):
        out[k], kp = [], k - p["lag"]
        if kp not in ob:
            continue
        g0, g1 = (cv2.cvtColor(np.array(F[i])[2::4, 2::4], cv2.COLOR_BGR2GRAY) for i in (kp, k))
        Hf = T4 @ fit_head_motion(g0, g1) @ np.linalg.inv(T4)                 # head motion kp -> k at 640x480
        warp = lambda m: cv2.warpPerspective(m.astype(np.uint8), Hf, (640, 480), flags=cv2.INTER_NEAREST) > 0
        H = [m for s, m in hands[k] if s >= p["hand_score"]]
        Hp = [warp(m) for s, m in hands[kp] if s >= p["hand_score"]]
        prev = [warp(unpack(o["mask"])) for o in ob[kp]["objs"] if o["mask"] is not None and o["area"] <= p["max_area_frac"] * 307200]
        allhand = np.zeros((480, 640), bool)
        for m in H:
            allhand |= m
        for i, hm in enumerate(H):
            if not Hp:
                continue
            q0 = max(Hp, key=lambda q: iou(hm, q))
            if iou(hm, q0) < 0.1:
                continue
            ys, xs = np.nonzero(hm)
            ys0, xs0 = np.nonzero(q0)
            d = np.array([xs.mean() - xs0.mean(), ys.mean() - ys0.mean()])
            if np.linalg.norm(d) < p["min_move"]:
                continue
            move = lambda q: cv2.warpAffine(q.astype(np.uint8), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (640, 480), flags=cv2.INTER_NEAREST) > 0
            hd = cv2.dilate(hm.astype(np.uint8), K) > 0
            found, unsure = [], 0
            for o in ob[k]["objs"]:
                if o["mask"] is None or o["area"] > p["max_area_frac"] * 307200:
                    continue
                m = unpack(o["mask"])
                if (m & allhand).sum() > p["max_in_hand"] * o["area"]:
                    continue
                m &= ~allhand
                ct = int((m & hd).sum())
                if ct < p["min_contact"] or m.sum() < 100:
                    continue
                s_static = max((iou(m, q & ~allhand) for q in prev), default=0)
                s_car = max((iou(m, move(q) & ~allhand) for q in prev), default=0)
                if s_car >= 0.3 and s_car > s_static + 0.1:
                    found.append((ct, m, o["cls"]))
                elif not (s_static >= 0.3 and s_static > s_car + 0.1):
                    unsure += 1
            if found:
                _, m, cls = max(found, key=lambda z: z[0])
                out[k].append(dict(hand=i, status="carried", m=np.packbits(m), box=box_of(m), cls=cls))
            elif not unsure:
                out[k].append(dict(hand=i, status="empty", m=None, box=None, cls=None))
    C.carried_path(vid).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(C.carried_path(vid), "wb"))
    n = [o["status"] for v in out.values() for o in v]
    print("carried", vid, n.count("carried"), "empty", n.count("empty"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    vids = [v for s in ap.parse_args().sets for v in C.SETS[s]]
    sam_objects(vids)
    for v in vids:
        carried(v)


if __name__ == "__main__":
    main()
