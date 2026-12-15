#!/usr/bin/env python3
"""Offline reference labels for scoring the method. Neural networks are used ONLY here, never in hand_points.py.

For every clip (config.SETS):
  1. save the 20 s clip from the middle of the video as frames  -> WORK/frames/<vid>.npy (600 x 480 x 640 x 3)
  2. SAM 3, text prompt "hand", every 3rd frame: instance masks with score >= 0.5 and >= 800 px (score kept)
  3. MediaPipe Hands (21 points) on the full frame and on a square crop around each SAM hand. MediaPipe was trained on
     bare skin and cannot read blue gloves, so each crop is also tried with red/blue swapped and with the SAM hand
     painted skin-tone. A MediaPipe hand is kept only if >= 70% of its points lie on the SAM mask (dilated 9 px).
  -> WORK/ref/<vid>.pkl : {vid, s0, set, every, frames: [{k, hands: [{score, mask (bit-packed), mp (21x2 or None),
     hand, mp_score, inside, src}], mp_extra: [21x2 MediaPipe hands on no SAM hand]}]}

Install notes (2026-12-15, WSL, conda env labos):
  pip install --no-deps mediapipe absl-py flatbuffers      # --no-deps: avoids a second OpenCV (opencv-contrib-python)
  model: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  MediaPipe's library links libGLESv2.so.2, which WSL lacks. Its CPU path never calls it, so a no-op stand-in works:
    nm -D --undefined-only .../mediapipe/tasks/c/libmediapipe.so | grep -E " gl[A-Z]"  -> one `long f(){return 0;}` each,
    gcc -shared -fPIC -o glstub/libGLESv2.so.2 stub.c -Wl,-soname,libGLESv2.so.2 ; run with LD_LIBRARY_PATH=glstub
  SAM 3 needs the gated facebook/sam3 weights (ultralytics SAM3SemanticPredictor).

Usage:  LD_LIBRARY_PATH=<glstub> python reference.py [--sets A B test]
"""
from __future__ import annotations

import argparse
import pickle
from multiprocessing import get_context

import cv2
import numpy as np

import config as C

SKIN_RGB = np.array([224, 172, 140], np.float32)


def extract_clip(vid: str):
    cap = cv2.VideoCapture(str(C.VIDEOS / f"{vid}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s0 = max(0, n // 2 - C.CLIP_FRAMES // 2)
    C.frames_path(vid).parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(C.frames_path(vid), "w+", np.uint8, (C.CLIP_FRAMES, 480, 640, 3))
    i, k = -1, 0
    while k < C.CLIP_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i >= s0:
            out[k] = f
            k += 1
    out.flush()
    return vid, s0


def sam_hands(vids):
    from ultralytics.models.sam import SAM3SemanticPredictor
    pred = SAM3SemanticPredictor(overrides=dict(conf=0.5, task="segment", mode="predict", model=str(C.SAM3_WEIGHTS),
                                                imgsz=1008, half=True, save=False, verbose=False))
    out = {}
    for vid in vids:
        F = np.load(C.frames_path(vid), mmap_mode="r")
        out[vid] = []
        for k in range(0, C.CLIP_FRAMES, C.SCORE_EVERY):
            f = np.array(F[k])
            pred.set_image(f)
            r = pred(text=["hand"])[0]
            hands = []
            if r.masks is not None and len(r.masks):
                for m, c in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()):
                    if m.shape != (480, 640):
                        m = cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
                    if m.sum() >= 800:
                        hands.append((float(c), np.packbits(m)))
            out[vid].append((k, hands))
        print("SAM 3", vid, sum(len(h) for _, h in out[vid]), "hands", flush=True)
    return out


def recolour(crop_bgr, how, mask):
    """reference-only colour tricks so MediaPipe can read gloves"""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if how == "as is":
        return rgb
    if how == "swap R/B":
        return crop_bgr.copy()
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0      # "skin tone in mask": keep shading
    out = rgb.astype(np.float32)
    out[mask] = (g[mask, None] * 1.4).clip(0, 1.2) * SKIN_RGB * 0.85
    return out.clip(0, 255).astype(np.uint8)


def mediapipe_points(args):
    vid, s0, set_name, sam = args
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opt = lambda n: vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(C.MP_HAND_TASK), delegate=BaseOptions.Delegate.CPU),
        num_hands=n, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)
    full, one = vision.HandLandmarker.create_from_options(opt(2)), vision.HandLandmarker.create_from_options(opt(1))
    detect = lambda lm, rgb: lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    F = np.load(C.frames_path(vid), mmap_mode="r")
    frames = []
    for k, hands in sam:
        f = np.array(F[k])
        r = detect(full, cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cand_full = [(np.array([[p.x * 640, p.y * 480] for p in h]), hd[0].category_name, hd[0].score)
                     for h, hd in zip(r.hand_landmarks, r.handedness)]
        used, rec = set(), []
        for score, packed in hands:
            m = np.unpackbits(packed)[:307200].reshape(480, 640).astype(bool)
            dm = cv2.dilate(m.astype(np.uint8), disc) > 0
            inside = lambda p: float(np.mean([0 <= x < 640 and 0 <= y < 480 and dm[int(y), int(x)] for x, y in p]))
            ys, xs = np.nonzero(m)
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            side = max(120.0, 2.0 * max(xs.max() - xs.min(), ys.max() - ys.min()))
            A = np.array([[1, 0, side / 2 - cx], [0, 1, side / 2 - cy]], np.float32)
            crop = cv2.warpAffine(f, A, (int(side), int(side)))
            cmask = cv2.warpAffine(m.astype(np.uint8), A, (int(side), int(side))) > 0
            cands = [(inside(p), 3, j, p, lab, s, "full") for j, (p, lab, s) in enumerate(cand_full)]
            for prio, how in enumerate(("as is", "swap R/B", "skin tone in mask")):
                rr = detect(one, recolour(crop, how, cmask))
                for lm, hd in zip(rr.hand_landmarks, rr.handedness):
                    p = np.array([[q.x * side + cx - side / 2, q.y * side + cy - side / 2] for q in lm])
                    cands.append((inside(p), 2 - prio, -1, p, hd[0].category_name, hd[0].score, "crop " + how))
            best = max(cands, key=lambda t: (t[0], t[1]), default=None)
            if best is not None and best[0] >= 0.7:
                if best[2] >= 0:
                    used.add(best[2])
                rec.append(dict(score=score, mask=packed, mp=best[3].astype(np.float32), hand=best[4],
                                mp_score=best[5], inside=best[0], src=best[6]))
            else:
                rec.append(dict(score=score, mask=packed, mp=None))
        extra = [p.astype(np.float32) for j, (p, _, _) in enumerate(cand_full) if j not in used]
        frames.append(dict(k=k, hands=rec, mp_extra=extra))
    C.ref_path(vid).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(vid=vid, s0=s0, set=set_name, every=C.SCORE_EVERY, frames=frames), open(C.ref_path(vid), "wb"))
    g = sum(h["score"] >= 0.9 for fr in frames for h in fr["hands"])
    mg = sum(h["score"] >= 0.9 and h["mp"] is not None for fr in frames for h in fr["hands"])
    return vid, g, mg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(C.SETS))
    args = ap.parse_args()
    vids = [v for s in args.sets for v in C.SETS[s]]
    set_of = {v: s for s in C.SETS for v in C.SETS[s]}
    with get_context("fork").Pool(min(9, len(vids))) as p:
        s0 = dict(p.map(extract_clip, vids))
    sam = sam_hands(vids)
    with get_context("spawn").Pool(min(16, len(vids))) as p:            # spawn: MediaPipe workers after CUDA was used
        for vid, g, mg in p.imap_unordered(mediapipe_points, [(v, s0[v], set_of[v], sam[v]) for v in vids]):
            print(f"{vid}: SAM 3 hands (score >= 0.9) {g}, with MediaPipe points {mg / max(1, g):.0%}", flush=True)


if __name__ == "__main__":
    main()
