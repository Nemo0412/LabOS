#!/usr/bin/env python3
"""Side-by-side videos per clip: left = our method (blue outline + points), right = offline reference (SAM 3 hand in
green + MediaPipe points), 30 fps, full 20 s from a cold start. The reference exists every 3rd frame and is held between.
Dots: large = palm, medium = wrist, small = fingertips.

Usage:  python render.py [--sets A B test] [--out DIR]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import config as C
from evaluate import load_ref
from hand_points import HandPoints

BLUE, GREEN, GAP = (255, 120, 0), (0, 210, 0), 8          # BGR


class KeepBlobs(HandPoints):
    def hand(self, b):
        h = super().hand(b)
        h["blob"] = b
        return h


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _dot(im, p, col, r):
    cv2.circle(im, _pt(p), r, col, -1, cv2.LINE_AA)
    cv2.circle(im, _pt(p), r, (255, 255, 255), 1, cv2.LINE_AA)


def _points(im, palm, wrist, tips, col):
    for t in tips:
        cv2.line(im, _pt(palm), _pt(t), col, 1, cv2.LINE_AA)
        _dot(im, t, col, 4)
    cv2.line(im, _pt(palm), _pt(wrist), col, 2, cv2.LINE_AA)
    _dot(im, wrist, col, 6)
    _dot(im, palm, col, 8)


def _label(im, text, col):
    (w, h), _ = cv2.getTextSize(text, 0, 0.6, 1)
    cv2.rectangle(im, (0, 480 - h - 16), (w + 16, 480), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 472), 0, 0.6, col, 1, cv2.LINE_AA)


def ours(frame, hands):
    v = frame.copy()
    sel = np.zeros((480, 640), np.uint8)
    for h in hands:
        sel |= cv2.resize(h["blob"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(sel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(v, cs, -1, BLUE, 2, cv2.LINE_AA)
    for h in hands:
        _points(v, h["palm"], h["wrist"], h["tips"], BLUE)
    _label(v, "Ours: blue outline", (255, 170, 60))
    return v


def reference(frame, fr):
    v = frame.copy()
    for h in fr["hands"]:
        v[h["m"]] = (v[h["m"]] * 0.55 + np.array(GREEN) * 0.45).astype(np.uint8)
    for h in fr["hands"]:
        if h["mp"] is not None:
            _points(v, h["palm"], h["wrist"], h["tips"], GREEN)
    _label(v, "SAM + MediaPipe: green hand", (60, 230, 60))
    return v


class Writer:
    """H.264 through ffmpeg if available (plays everywhere), else OpenCV's mp4v."""
    def __init__(self, path, size, fps=30000 / 1001):
        self.ff = shutil.which(C.FFMPEG) or (C.FFMPEG if Path(C.FFMPEG).exists() else None)
        if self.ff:
            self.p = subprocess.Popen([self.ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                                       "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                                       "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, im):
        self.p.stdin.write(im.tobytes()) if self.ff else self.w.write(im)

    def close(self):
        if self.ff:
            self.p.stdin.close()
            self.p.wait()
        else:
            self.w.release()


def render(args):
    vid, out_dir = args
    cv2.setNumThreads(2)
    F = np.load(C.frames_path(vid), mmap_mode="r")
    R = {fr["k"]: fr for fr in load_ref(vid)["frames"]}
    m, last = KeepBlobs(), None
    w = Writer(out_dir / f"{vid}.mp4", (1280 + GAP, 480))
    for k in range(len(F)):
        f = np.array(F[k])
        hands = m.step(f)
        if k in R:
            last = reference(f, R[k])
        im = np.full((480, 1280 + GAP, 3), 255, np.uint8)
        im[:, :640] = ours(f, hands)
        im[:, 640 + GAP:] = last if last is not None else f
        w.write(im)
    w.close()
    return vid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["A", "B", "test"])
    ap.add_argument("--out", default=str(C.WORK / "videos"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = [v for s in args.sets for v in C.SETS[s]]
    with Pool(min(18, len(vids))) as p:
        for v in p.imap_unordered(render, [(v, out) for v in vids]):
            print("wrote", out / f"{v}.mp4", flush=True)


if __name__ == "__main__":
    main()
