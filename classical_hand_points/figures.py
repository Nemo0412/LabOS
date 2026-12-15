#!/usr/bin/env python3
"""Figures that show how the method works, on real frames (needs the clips + reference from reference.py).

  how_it_works_<P>.png       every step on one frame: learning (head motion, change, fill, learned colours),
                             finding (lookup, blobs), measuring (palm, wrist, fingertips), output vs reference.
                             The frame is picked automatically: most motion between 5 and 18 s, two hands found,
                             one fully inside the picture.
  learning_over_time_<P>.png cold start: what the colour model marks after 0.1 ... 5 s
  outputs_by_glove.png       output 8 s after start, one clip per glove colour, above the reference

Usage:  python figures.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
import hand_points as HP  # noqa: E402
from evaluate import load_ref  # noqa: E402

BLUE, GREY, RED = (0, 0.47, 1), (0.6, 0.6, 0.6), (0.85, 0.1, 0.1)           # matplotlib RGB
PINK, YELLOW, TIPRED, OURS, REF = (230, 0, 230), (255, 220, 0), (220, 30, 30), (0, 120, 255), (0, 210, 0)   # RGB images


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def up4(a):
    return cv2.resize(a.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)


def ipt(p):
    return int(p[0]), int(p[1])


def touches_edge(b):
    return b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any()


def change_mask(p, g0, g1, H):
    size = g1.shape[::-1]
    w = cv2.warpPerspective(cv2.GaussianBlur(g0, (3, 3), 0), H, size)
    valid = cv2.erode(cv2.warpPerspective(np.full_like(g1, 255), H, size, flags=cv2.INTER_NEAREST), HP.K3) > 0
    raw = ((cv2.absdiff(w, cv2.GaussianBlur(g1, (3, 3), 0)) > p.c["change_thr"]) & valid).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, HP.K3)
    return raw, cv2.morphologyEx(raw, cv2.MORPH_CLOSE, p.fill)


class Probe(HP.HandPoints):
    """The real method, plus a record of its intermediate results (at frame `at`) and of the change area per learning step."""
    def __init__(self, at=-1, **kw):
        super().__init__(**kw)
        self.at, self.rec, self.area = at, {}, {}

    def learn(self, x, g0, g1, H=None):
        H = HP.fit_head_motion(g0, g1) if H is None else H
        raw, filled = change_mask(self, g0, g1, H)
        self.area[self.t] = int(filled.sum())
        if self.t == self.at:
            c = cv2.goodFeaturesToTrack(g0, 150, 0.01, 5)
            c1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, c, None, **HP._LK)
            c0, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, c1, None, **HP._LK)
            ok = s1.ravel().astype(bool) & s2.ravel().astype(bool) & (np.linalg.norm((c0 - c).reshape(-1, 2), axis=1) <= 0.5)
            pred = cv2.perspectiveTransform(c.reshape(-1, 1, 2)[ok], H).reshape(-1, 2)
            self.rec.update(c1=c1.reshape(-1, 2)[ok], agree=np.linalg.norm(pred - c1.reshape(-1, 2)[ok], axis=1) <= 1.0, raw=raw, filled=filled)
        super().learn(x, g0, g1, H)

    def hand(self, b):
        h = super().hand(b)
        h["blob"] = b
        return h

    def step(self, f, H_imu=None):
        hands = super().step(f, H_imu)
        if self.t == self.at:
            x = self.colour_bin(f[self.o::4, self.o::4])
            self.rec.update(lookup=self.table[x], clean=self.mask.copy(), hands=hands, table=self.table.copy(), strength=self.strength.copy())
        return hands


def pick_frame(vid):
    F = np.load(C.frames_path(vid), mmap_mode="r")
    p, ok = Probe(), {}
    for i in range(540):
        hands = p.step(np.array(F[i]))
        ok[i] = len(hands) == 2 and any(not touches_edge(h["blob"]) for h in hands)
    return max((k for k in p.area if 150 <= k < 540 and ok.get(k) and k % 3 == 0), key=lambda k: p.area[k])


def swatches(p, n=96):
    """learned hand colours, strongest first; one square per colour bin"""
    by, bc, _ = p.c["bits"]
    idx = np.argsort(-p.rec["strength"])[:n]
    idx = idx[p.rec["table"][idx] > 0]
    Y = ((idx >> (2 * bc)) << (8 - by)) + (1 << (7 - by))
    cr, cb = (((idx >> bc) & 31) << 3) + 4, ((idx & 31) << 3) + 4
    cols = cv2.cvtColor(np.stack([Y, cr, cb], 1).astype(np.uint8)[None], cv2.COLOR_YCrCb2RGB)[0]
    rows = int(np.ceil(len(cols) / 12))
    im = np.full((rows * 12, 144, 3), 255, np.uint8)
    for i, col in enumerate(cols):
        r, q = divmod(i, 12)
        im[r * 12 + 1:r * 12 + 11, q * 12 + 1:q * 12 + 11] = col
    return im, int(p.rec["table"].sum())


def draw_output(img_rgb, hands, outline=True):
    for h in hands:
        if outline:
            cs, _ = cv2.findContours(up4(h["blob"]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img_rgb, cs, -1, OURS, 2)
        for t in h["tips"]:
            cv2.line(img_rgb, ipt(h["palm"]), ipt(t), OURS, 1)
            cv2.circle(img_rgb, ipt(t), 5, TIPRED, -1)
        cv2.line(img_rgb, ipt(h["palm"]), ipt(h["wrist"]), OURS, 2)
        cv2.circle(img_rgb, ipt(h["wrist"]), 7, YELLOW, -1)
        cv2.circle(img_rgb, ipt(h["palm"]), 9, PINK, -1)
    return img_rgb


def draw_reference(img_rgb, fr):
    for h in fr["hands"]:
        img_rgb[h["m"]] = (img_rgb[h["m"]] * 0.55 + np.array(REF) * 0.45).astype(np.uint8)
        if h["mp"] is not None:
            cv2.circle(img_rgb, ipt(h["palm"]), 9, PINK, -1)
            cv2.circle(img_rgb, ipt(h["wrist"]), 7, YELLOW, -1)
            for t in h["tips"]:
                cv2.circle(img_rgb, ipt(t), 5, TIPRED, -1)
    return img_rgb


def how_it_works(vid, out, k=None):
    k = pick_frame(vid) if k is None else k
    F = np.load(C.frames_path(vid), mmap_mode="r")
    p = Probe(k)
    for i in range(k + 1):
        p.step(np.array(F[i]))
    f, r = np.array(F[k]), p.rec
    hands = r["hands"]
    h = max(hands, key=lambda h: (not touches_edge(h["blob"]), h["blob"].sum()))
    b = h["blob"]
    ys, xs = np.nonzero(b)
    x0, x1, y0, y1 = max(0, xs.min() - 6), min(160, xs.max() + 7), max(0, ys.min() - 6), min(120, ys.max() + 7)
    crop = lambda a: a[y0:y1, x0:x1]
    zoom = lambda q: ((q[0] - 2) / 4 - x0, (q[1] - 2) / 4 - y0)
    d = cv2.distanceTransform(np.pad(b.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    R = d.max()
    fig, ax = plt.subplots(3, 4, figsize=(15, 10.5))
    ax = ax.ravel()
    title = lambda i, s: ax[i].set_title(s, fontsize=10.5, loc="left")
    ax[0].imshow(rgb(f)); title(0, "1  Input (every 4th pixel used: 160x120)")
    ax[1].imshow(rgb(f))
    c1 = r["c1"] * 4 + 2
    ax[1].scatter(c1[r["agree"], 0], c1[r["agree"], 1], s=9, c=[GREY])
    ax[1].scatter(c1[~r["agree"], 0], c1[~r["agree"], 1], s=12, c=[RED])
    title(1, "2  Head motion from tracked corners\n    grey = moves with head, red = moves on its own")
    ax[2].imshow(up4(r["raw"]), cmap="gray"); title(2, "3  Changed after removing head motion\n    (plain gloves change mostly at edges)")
    ov = rgb(f).copy(); M = up4(r["filled"]) > 0
    ov[M] = (ov[M] * 0.4 + np.array([255, 200, 0]) * 0.6).astype(np.uint8)
    ax[3].imshow(ov); title(3, "4  Filled in: colours here count as moving")
    sw, n_on = swatches(p)
    ax[4].imshow(sw, interpolation="nearest"); title(4, f"5  Learned hand colours: {n_on} of 16,384\n    move >= 1.6x as often as average")
    ax[5].imshow(up4(r["lookup"]), cmap="gray"); title(5, "6  Every pixel looked up in the table")
    bl = np.zeros((120, 160, 3), np.uint8)
    bl[r["clean"] > 0] = (150, 150, 150)
    for hh in hands:
        bl[hh["blob"]] = (0, 120, 255)
    ax[6].imshow(cv2.resize(bl, (640, 480), interpolation=cv2.INTER_NEAREST)); title(6, "7  Blobs: 2 strongest = hands (blue)\n    others ignored (grey)")
    ax[7].imshow(crop(d), cmap="Blues", interpolation="nearest")
    ax[7].contour(crop(d >= 0.7 * R), levels=[0.5], colors=[BLUE], linewidths=1.5)
    pz = zoom(h["palm"])
    ax[7].scatter([pz[0]], [pz[1]], s=90, c=[BLUE], edgecolors="white", zorder=3)
    title(7, "8  Distance to edge (darker = deeper)\n    palm = centre of thickest part")
    ax[8].imshow(crop(b), cmap="gray_r", alpha=0.35, interpolation="nearest")
    u, L = h["u"], (x1 - x0) * 0.6
    ax[8].plot([pz[0] - u[0] * L, pz[0] + u[0] * L], [pz[1] - u[1] * L, pz[1] + u[1] * L], "--", c=GREY)
    ax[8].annotate("", xy=(pz[0] + u[0] * L * 0.9, pz[1] + u[1] * L * 0.9), xytext=pz, arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    wz = zoom(h["wrist"])
    ax[8].scatter([pz[0], wz[0]], [pz[1], wz[1]], s=[90, 60], c=[BLUE], edgecolors="white", zorder=3)
    title(8, "9  Long axis, pointed to the arm;\n    wrist = 1 palm radius from palm")
    kk = max(3, int(R * 0.55) * 2 + 1)
    body = cv2.morphologyEx(np.pad(b.astype(np.uint8), 1), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))[1:-1, 1:-1] > 0
    fv = np.full(b.shape + (3,), 255, np.uint8)
    fv[b], fv[body], fv[b & ~body] = (200, 200, 200), (120, 170, 230), (255, 170, 60)
    ax[9].imshow(crop(fv), interpolation="nearest")
    for t in h["tips"]:
        tz = zoom(t)
        ax[9].plot([pz[0], tz[0]], [pz[1], tz[1]], c=BLUE, lw=1)
        ax[9].scatter([tz[0]], [tz[1]], s=45, c=[RED], edgecolors="white", zorder=3)
    title(9, "10 Remove palm-sized core (light blue);\n     thin parts left = fingers, ends = tips")
    ov = draw_output(rgb(f).copy(), hands)
    for hh in hands:
        cv2.putText(ov, "L" if hh["side"] == "left" else "R", (int(hh["palm"][0]) + 12, int(hh["palm"][1]) - 10), 0, 0.9, (255, 255, 255), 2)
    ax[10].imshow(ov); title(10, "11 Output: palm (pink), wrist (yellow),\n     fingertips (red), L/R")
    fr = next((q for q in load_ref(vid)["frames"] if q["k"] == k), None)
    ax[11].imshow(draw_reference(rgb(f).copy(), fr) if fr else rgb(f)); title(11, "12 Reference (offline only):\n     SAM 3 hand (green) + MediaPipe points")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"How the classical hand-point method works ({vid[:3]}, {k / 30:.1f} s after start; no setup, no learned model)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"how_it_works_{vid[:3]}.png", dpi=110)
    plt.close(fig)


def learning_over_time(vid, out, times=(0.1, 0.3, 0.5, 1, 2, 5)):
    F = np.load(C.frames_path(vid), mmap_mode="r")
    p, want, shots = HP.HandPoints(), {int(round(t * 30)): t for t in times}, []
    for i in range(max(want) + 1):
        hands = p.step(np.array(F[i]))
        if i in want:
            ov = rgb(np.array(F[i])).copy(); M = up4(p.mask) > 0
            ov[M] = (ov[M] * 0.45 + np.array([255, 200, 0]) * 0.55).astype(np.uint8)
            for h in hands:
                cv2.circle(ov, ipt(h["palm"]), 9, PINK, -1)
            shots.append((want[i], ov, int(p.table.sum())))
    fig, ax = plt.subplots(1, len(shots), figsize=(3.2 * len(shots), 3))
    for a, (t, ov, n) in zip(ax, shots):
        a.imshow(ov); a.set_title(f"{t:g} s: {n} hand colours", fontsize=10, loc="left"); a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Cold start ({vid[:3]}): the colour model learns from motion; yellow = pixels marked as hand colour, pink = palm", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"learning_over_time_{vid[:3]}.png", dpi=110)
    plt.close(fig)


def outputs_by_glove(picks, out, k=240):
    fig, ax = plt.subplots(2, len(picks), figsize=(3.4 * len(picks), 5.4))
    for j, (vid, glove) in enumerate(picks):
        F = np.load(C.frames_path(vid), mmap_mode="r")
        p = Probe()
        hands = [p.step(np.array(F[i])) for i in range(k + 1)][-1]
        f = np.array(F[k])
        ax[0, j].imshow(draw_output(rgb(f).copy(), hands)); ax[0, j].set_title(f"{glove} gloves ({vid[:3]})", fontsize=10, loc="left")
        fr = next(q for q in load_ref(vid)["frames"] if q["k"] == k)
        ax[1, j].imshow(draw_reference(rgb(f).copy(), fr))
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("ours (blue)", fontsize=11); ax[1, 0].set_ylabel("SAM 3 + MediaPipe (green)", fontsize=11)
    fig.suptitle("Same method, no per-glove setup: output 8 s after start", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "outputs_by_glove.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.WORK / "figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for vid in ("P20_01_01", "P15_01_01", "P08_01_01"):
        how_it_works(vid, out)
    for vid in ("P20_01_01", "P01_01_01"):
        learning_over_time(vid, out)
    outputs_by_glove([("P08_01_01", "purple"), ("P01_01_01", "white"), ("P15_01_01", "light blue"),
                      ("P18_02_01", "dark blue"), ("P10_01_01", "beige")], out)
    print("figures in", out)


if __name__ == "__main__":
    main()
