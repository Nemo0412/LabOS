#!/usr/bin/env python3
"""Small DL cutout: FastSAM on hand-region crop -> instrument PNG (RGBA)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import FastSAM


def glove_frac(bgr: np.ndarray, mask: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # purple / magenta nitrile
    m1 = cv2.inRange(hsv, (120, 40, 40), (160, 255, 255))
    # also blue-ish gloves
    m2 = cv2.inRange(hsv, (95, 40, 40), (125, 255, 255))
    g = ((m1 > 0) | (m2 > 0)) & (mask > 0)
    return float(g.sum()) / max(1, int((mask > 0).sum()))


def white_sleeve_frac(bgr: np.ndarray, mask: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 180), (180, 50, 255))
    # lower half of image often sleeve
    h = bgr.shape[0]
    lower = np.zeros_like(mask)
    lower[int(0.55 * h) :, :] = 255
    g = (white > 0) & (mask > 0) & (lower > 0)
    return float(g.sum()) / max(1, int((mask > 0).sum()))


def yellow_plastic_frac(bgr: np.ndarray, mask: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y = cv2.inRange(hsv, (15, 60, 80), (40, 255, 255))
    g = (y > 0) & (mask > 0)
    return float(g.sum()) / max(1, int((mask > 0).sum()))


def mask_score(bgr: np.ndarray, mask: np.ndarray) -> float:
    ys, xs = np.where(mask > 0)
    if len(xs) < 80:
        return -1e9
    area = len(xs)
    H, W = bgr.shape[:2]
    area_frac = area / (H * W)
    if area_frac < 0.01 or area_frac > 0.85:
        return -1e9
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    aspect = max(bw, bh) / max(1, min(bw, bh))
    g = glove_frac(bgr, mask)
    sleeve = white_sleeve_frac(bgr, mask)
    yel = yellow_plastic_frac(bgr, mask)
    # prefer elongated tool / tip-box yellow; penalize glove+sleeve
    score = 1.2 * aspect + 3.0 * yel - 4.0 * g - 2.5 * sleeve
    # mild preference for mid-size objects
    score -= abs(area_frac - 0.25) * 1.5
    return float(score)


def run_fastsam_cutout(image_bgr: np.ndarray, device: str = "cuda:0"):
    model = FastSAM("FastSAM-s.pt")  # small
    # strip text overlays if present (green STEP labels) — optional soft ignore top strip
    img = image_bgr.copy()
    results = model(img, device=device, retina_masks=True, imgsz=640, conf=0.25, iou=0.7, verbose=False)
    if not results or results[0].masks is None:
        return None, []
    masks = results[0].masks.data.cpu().numpy()  # [N,h,w] possibly resized
    mh, mw = masks.shape[-2:]
    H, W = img.shape[:2]
    cands = []
    for i, m in enumerate(masks):
        if (mh, mw) != (H, W):
            m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        mask = (m > 0.5).astype(np.uint8) * 255
        sc = mask_score(img, mask)
        cands.append({"i": i, "score": sc, "mask": mask})
    cands = [c for c in cands if c["score"] > -1e8]
    cands.sort(key=lambda x: x["score"], reverse=True)
    if not cands:
        return None, []
    best = cands[0]
    mask = best["mask"]
    # clean
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask
    # also opaque cutout on black
    cut_black = img.copy()
    cut_black[mask == 0] = 0
    overlay = img.copy()
    overlay[mask > 0] = (0.35 * overlay[mask > 0] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
    return {
        "mask": mask,
        "rgba": rgba,
        "cut_black": cut_black,
        "overlay": overlay,
        "score": best["score"],
        "n_masks": len(masks),
    }, cands


def main():
    ap = argparse.ArgumentParser()
    from paths import STEPS_OUT

    ap.add_argument(
        "--image",
        type=str,
        default=str(STEPS_OUT / "step6a_region_crop_c1.png"),
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(STEPS_OUT),
    )
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    # remove green title strip if present (top ~28px often has STEP text)
    if img.shape[0] > 40:
        # detect mostly-black title bar
        top = img[:28]
        if top.mean() < 40:
            img = img[28:]

    out, cands = run_fastsam_cutout(img, device=args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if out is None:
        print("FastSAM found no usable instrument mask", flush=True)
        return
    cv2.imwrite(str(out_dir / "step6e_fastsam_overlay.png"), out["overlay"])
    cv2.imwrite(str(out_dir / "step6e_fastsam_mask.png"), out["mask"])
    cv2.imwrite(str(out_dir / "step6e_instrument_cutout_rgba.png"), out["rgba"])
    cv2.imwrite(str(out_dir / "step6e_instrument_cutout_black.png"), out["cut_black"])
    # also save top-3 candidate overlays for debug
    for rank, c in enumerate(cands[:3]):
        ov = img.copy()
        m = c["mask"]
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov[m > 0] = (0.35 * ov[m > 0] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.putText(ov, f"cand{rank} score={c['score']:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / f"step6e_cand{rank}.png"), ov)
    print(
        f"ok score={out['score']:.2f} n_masks={out['n_masks']} "
        f"wrote step6e_* into {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
