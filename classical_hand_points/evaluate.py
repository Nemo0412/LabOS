#!/usr/bin/env python3
"""Score hand_points.HandPoints against the offline reference (run reference.py first).

The method sees each clip frame by frame from a cold start. Scored on frames from 1 s on (and separately 0-1 s,
1-5 s, 5-20 s). Reference hands R = SAM 3 hands with score >= 0.9 and >= 1500 px; any SAM hand (>= 0.5) or extra
MediaPipe hand counts as a real hand.
  prec      share of our hands that lie on a real hand (our palm inside its SAM mask dilated 15 px; 2 on one = 1 wrong)
  recall    share of R hands with one of our hands on them
  palm      share of R hands with MediaPipe points whose palm centre (midpoint of wrist and middle knuckle) we hit
            within 0.5 x hand scale (wrist-to-middle-knuckle length, ~60-90 px); missed hands count as failures
  wrist     same for MediaPipe's wrist point
  pointF    2 * prec * palm / (prec + palm): the main number
  palm_px / wrist_px  median error of found hands; tip_prec / tip_rec  fingertips within 0.5 x scale of a MediaPipe tip
  wobble    median frame-to-frame move of our palm minus the reference palm's move (px)
  side      share of hands whose left/right equals MediaPipe's label
Scores are agreement with SAM 3 + MediaPipe, not with human labels.

Usage:  python evaluate.py [--sets A B test] [--set-option key=value ...]
"""
from __future__ import annotations

import argparse
import json
import pickle
from multiprocessing import Pool

import cv2
import numpy as np

import config as C
from hand_points import HandPoints

DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
WINDOWS = {"main (1-20 s)": (30, 10 ** 9), "0-1 s": (0, 30), "1-5 s": (30, 150), "5-20 s": (150, 10 ** 9)}


def load_ref(vid):
    d = pickle.load(open(C.ref_path(vid), "rb"))
    for fr in d["frames"]:
        for h in fr["hands"]:
            m = np.unpackbits(h.pop("mask"))[:307200].reshape(480, 640).astype(bool)
            ys, xs = np.nonzero(m)
            h.update(m=m, area=int(m.sum()), md=cv2.dilate(m.astype(np.uint8), DIL) > 0, cen=np.array([xs.mean(), ys.mean()]))
            h["R"] = h["score"] >= 0.9 and h["area"] >= 1500
            if h["mp"] is not None:
                p = h["mp"]
                h.update(palm=(p[0] + p[9]) / 2, wrist=p[0], tips=p[[4, 8, 12, 16, 20]], s=float(np.linalg.norm(p[0] - p[9])))
        fr["extra"] = [((p[0] + p[9]) / 2, float(np.linalg.norm(p[0] - p[9]))) for p in fr["mp_extra"]]
    return d


def score_clip(ref, out, k_min, k_max):
    c = dict(nR=0, hitR=0, nOur=0, okOur=0, nKP=0, palm=0, wrist=0, nTip=0, tipHit=0, tipRef=0, sideN=0, sideOK=0,
             palm_px=[], wrist_px=[], wob=[])
    prev, last_k = [], None
    for fr in ref["frames"]:
        k = fr["k"]
        if not k_min <= k < k_max:
            continue
        if last_k is not None and k - last_k != ref["every"]:
            prev = []
        H, ours, owner, cur = fr["hands"], out[k], {}, []
        c["nOur"] += len(ours)
        for j, o in enumerate(ours):                                   # which real hand is each of ours on?
            x, y = int(np.clip(o["palm"][0], 0, 639)), int(np.clip(o["palm"][1], 0, 479))
            cand = [i for i, h in enumerate(H) if h["md"][y, x]]
            if not cand:
                c["okOur"] += any(np.linalg.norm(np.asarray(o["palm"]) - p) <= 0.6 * s for p, s in fr["extra"])
                continue
            dist = lambda i: np.linalg.norm(np.asarray(o["palm"]) - H[i].get("palm", H[i]["cen"]))
            i = min(cand, key=dist)
            if i not in owner or dist(i) < owner[i][1]:
                owner[i] = (j, dist(i))
        c["okOur"] += len(owner)
        for i, h in enumerate(H):
            if not h["R"]:
                continue
            c["nR"] += 1
            c["hitR"] += i in owner
            if h["mp"] is None:
                continue
            c["nKP"] += 1
            if i not in owner:
                continue
            o, s = ours[owner[i][0]], h["s"]
            op = np.asarray(o["palm"], float)
            cur.append((h["palm"], op))
            for rp, pp in prev:
                if np.linalg.norm(rp - h["palm"]) <= 0.5 * s:
                    c["wob"].append(np.linalg.norm((op - pp) - (h["palm"] - rp)))
            if o.get("side") and h.get("hand"):
                c["sideN"] += 1
                c["sideOK"] += o["side"] == h["hand"].lower()
            e = np.linalg.norm(op - h["palm"])
            c["palm"] += e <= 0.5 * s
            c["palm_px"].append(e)
            if o.get("wrist") is not None:
                e = np.linalg.norm(np.asarray(o["wrist"]) - h["wrist"])
                c["wrist"] += e <= 0.5 * s
                c["wrist_px"].append(e)
            T = [np.asarray(t) for t in o.get("tips", [])]
            c["nTip"] += len(T)
            c["tipRef"] += 5
            used = set()
            for dd, a, b in sorted((np.linalg.norm(t - q), a, b) for a, t in enumerate(T) for b, q in enumerate(h["tips"])):
                if dd > 0.5 * s:
                    break
                if a not in used and ("q", b) not in used:
                    used.update([a, ("q", b)])
                    c["tipHit"] += 1
        prev, last_k = cur, k
    return c


def summarise(cs):
    t = {k: (sum((x[k] for x in cs), []) if isinstance(cs[0][k], list) else sum(x[k] for x in cs)) for k in cs[0]}
    P, R = t["okOur"] / max(1, t["nOur"]), t["palm"] / max(1, t["nKP"])
    med = lambda a: float(np.median(a)) if a else float("nan")
    return dict(pointF=2 * P * R / max(1e-9, P + R), prec=P, recall=t["hitR"] / max(1, t["nR"]), palm=R,
                wrist=t["wrist"] / max(1, t["nKP"]), palm_px=med(t["palm_px"]), wrist_px=med(t["wrist_px"]),
                tip_prec=t["tipHit"] / max(1, t["nTip"]), tip_rec=t["tipHit"] / max(1, t["tipRef"]),
                wobble=med(t["wob"]), side=t["sideOK"] / max(1, t["sideN"]))


def run_clip(args):
    vid, options = args
    cv2.setNumThreads(1)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    m = HandPoints(**options)
    out = [m.step(np.array(F[k])) for k in range(len(F))]
    ref = load_ref(vid)
    return vid, {w: score_clip(ref, out, *rng) for w, rng in WINDOWS.items()}


def evaluate(sets=("A", "B", "test"), options=None, procs=18):
    vids = [v for s in sets for v in C.SETS[s]]
    with Pool(min(procs, len(vids))) as p:
        R = dict(p.map(run_clip, [(v, options or {}) for v in vids]))
    return {s: {w: summarise([R[v][w] for v in C.SETS[s]]) for w in WINDOWS} for s in sets}, R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    ap.add_argument("--set-option", nargs="*", default=[], help="override a HandPoints setting, e.g. lift=1.8 fill=9")
    args = ap.parse_args()
    options = {k: json.loads(v) for k, v in (o.split("=", 1) for o in args.set_option)}
    S, R = evaluate(args.sets, options)
    cols = ["pointF", "prec", "recall", "palm", "wrist", "palm_px", "wrist_px", "tip_prec", "tip_rec", "wobble", "side"]
    print(f"{'set':6s}" + "".join(f"{c:>9s}" for c in cols))
    for s in args.sets:
        x = S[s]["main (1-20 s)"]
        print(f"{s:6s}" + "".join(f"{x[c]:9.2f}" if "px" not in c and c != "wobble" else f"{x[c]:9.1f}" for c in cols))
    for s in args.sets:
        print(f"{s} warm-up pointF: " + ", ".join(f"{w} {S[s][w]['pointF']:.2f}" for w in WINDOWS if w != "main (1-20 s)"))
    for s in args.sets:
        print(f"{s} per clip pointF: " + ", ".join(f"{v[:3]} {summarise([R[v]['main (1-20 s)']])['pointF']:.2f}" for v in C.SETS[s]))


if __name__ == "__main__":
    main()
