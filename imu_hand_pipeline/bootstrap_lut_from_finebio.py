#!/usr/bin/env python3
"""Bootstrap instrument LUT patches from FineBio using hand YOLO crops + heuristics."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from paths import DATA, HANDTRACK_ROOT, LUT_DIR, ROOT

LUT = LUT_DIR
YOLO_WEIGHTS = HANDTRACK_ROOT / "models" / "hand_yolov9c.pt"


def classify_crop(crop: np.ndarray) -> str | None:
    h, w = crop.shape[:2]
    if h < 30 or w < 20:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    aspect = h / max(1, w)
    mean_v = float(hsv[:, :, 2].mean())
    mean_s = float(hsv[:, :, 1].mean())
    blue = cv2.inRange(hsv, (90, 40, 40), (130, 255, 255))
    blue_frac = blue.mean() / 255.0
    if aspect > 1.8 and mean_v < 120:
        return "pipette"
    if blue_frac > 0.12:
        return "tip_box"
    if 0.7 < aspect < 1.5 and mean_v > 140 and mean_s < 50:
        return "plate"
    if aspect > 1.2 and mean_v > 130:
        return "tube"
    return None


def main():
    from ultralytics import YOLO

    LUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(YOLO_WEIGHTS))
    vids = sorted((DATA / "videos").glob("*.mp4"))[:12]
    buckets = {"pipette": [], "tube": [], "tip_box": [], "plate": []}
    for vp in vids:
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30)
        # sample ~8 frames mid video
        for t in np.linspace(0.15, 0.75, 8):
            fi = int(t * n)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            det = model(fr, conf=0.25, verbose=False)[0]
            if det.boxes is None:
                continue
            for b in det.boxes.xyxy.cpu().numpy():
                x0, y0, x1, y1 = map(int, b)
                # expand upward a bit (instrument often above hand)
                hh = y1 - y0
                y0 = max(0, y0 - hh // 2)
                crop = fr[y0:y1, x0:x1]
                name = classify_crop(crop)
                if name and len(buckets[name]) < 6:
                    buckets[name].append(crop)
        cap.release()

    meta = []
    for name, crops in buckets.items():
        if not crops:
            continue
        # pick median-sized
        crops = sorted(crops, key=lambda c: c.shape[0] * c.shape[1])
        chosen = crops[len(crops) // 2]
        path = LUT / f"fb_{name}.png"
        cv2.imwrite(str(path), chosen)
        meta.append({"name": name, "path": str(path), "source": "finebio_yolo"})
        print(f"saved {name} {chosen.shape} -> {path}", flush=True)

    (LUT / "lut_index.json").write_text(json.dumps(meta, indent=2))
    print("LUT index", len(meta), flush=True)


if __name__ == "__main__":
    main()
