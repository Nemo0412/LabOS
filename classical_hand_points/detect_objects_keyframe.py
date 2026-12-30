#!/usr/bin/env python3
"""Run open-vocabulary object detection ONCE on the initial keyframe(s) of a video clip.

Uses GroundingDINO-base to recognize lab instruments and bench objects on frame 0 of the clip,
then saves NMS-filtered bounding boxes to JSON so downstream frames track them purely via IMU/VIO.

Usage:
  python detect_objects_keyframe.py --video ego_rgb.mp4 --frame 400 --out dets_f400.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

# (canonical_label, groundingdino_prompt, box_thr, graspable, priority, min_area, max_area_frac)
LAB_QUERIES = [
    ("pipette",     "pipette . micropipette . syringe . white pipette .",                0.15, True,  14,  1200, 0.06),
    ("bottle",      "clear bottle . plastic bottle . reagent bottle . bottle .",         0.28, True,  12,  2000, 0.08),
    ("tip box",     "pipette tip box . pink plastic box . plastic container .",          0.25, True,  11,  2000, 0.06),
    ("tissue",      "folded tissue . white tissue . napkin . paper towel .",             0.24, True,  11,  1500, 0.06),
    ("microtube",   "tiny microcentrifuge tube . tiny eppendorf tube . tiny vial .",     0.18, True,  10,   300, 0.0025),
    ("tube rack",   "white tube rack . test tube rack . rack of test tubes .",           0.22, True,  10,  4000, 0.10),
    ("nanodrop",    "white lab instrument . spectrophotometer . small white machine .",  0.24, True,   9,  8000, 0.12),
    ("mouse",       "computer mouse .",                                                  0.35, True,   9,  1500, 0.05),
    ("hard drive",  "orange hard drive . silver hard drive . external hard drive .",     0.25, True,   9,  2500, 0.025),
    ("paper",       "sheet of paper . sticky note .",                                    0.32, True,   4,  1500, 0.03),
    ("keyboard",    "keyboard .",                                                        0.35, False,  4,  8000, 0.15),
    ("pc tower",    "black computer tower . desktop pc .",                               0.40, False,  3, 15000, 0.20),
    ("monitor",     "computer monitor .",                                                0.45, False,  2, 30000, 0.35),
    ("lab balance", "analytical balance . lab scale .",                                  0.26, False,  2, 10000, 0.15),
]

# Cleaner, higher-confidence subset for uncluttered real-time bench visualization (max ~10 boxes)
CLEAN_LAB_QUERIES = [
    ("pipette",    "pipette . micropipette . white pipette .",                          0.18, True,  14,  1500, 0.06),
    ("bottle",     "clear bottle . plastic bottle . reagent bottle . bottle .",         0.34, True,  12,  2500, 0.08),
    ("tip box",    "pipette tip box . pink plastic box . plastic container .",          0.30, True,  11,  2500, 0.06),
    ("tissue",     "folded tissue . white tissue . napkin .",                           0.30, True,  11,  2000, 0.06),
    ("tube rack",  "white tube rack . test tube rack .",                                0.28, True,  10,  4500, 0.10),
    ("nanodrop",   "white lab instrument . spectrophotometer . small white machine .",  0.30, True,   9,  8000, 0.12),
    ("mouse",      "computer mouse .",                                                  0.40, True,   9,  2000, 0.05),
    ("hard drive", "orange hard drive . external hard drive .",                         0.34, True,   9,  2500, 0.025),
    ("keyboard",   "keyboard .",                                                        0.42, False,  4, 10000, 0.15),
    ("monitor",    "computer monitor .",                                                0.50, False,  2, 35000, 0.35),
]


def box_iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


def box_contain(small: list[float], big: list[float]) -> float:
    ix0, iy0 = max(small[0], big[0]), max(small[1], big[1])
    ix1, iy1 = min(small[2], big[2]), min(small[3], big[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    sa = max(1e-9, (small[2] - small[0]) * (small[3] - small[1]))
    return inter / sa


def detect_frame(
    frame_bgr,
    processor,
    model,
    device: str,
    queries=LAB_QUERIES,
    clean_mode: bool = False,
    max_objects: int | None = None,
) -> list[dict]:
    if clean_mode and queries is LAB_QUERIES:
        queries = CLEAN_LAB_QUERIES
    h, w = frame_bgr.shape[:2]
    frame_area = float(w * h)
    img_rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    raw = []
    for cname, prompt, thr, graspable, prio, min_area, max_frac in queries:
        inputs = processor(images=img_rgb, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=thr,
            text_threshold=0.15,
            target_sizes=[(h, w)],
        )[0]
        for s, b in zip(res["scores"], res["boxes"]):
            x0, y0, x1, y1 = [float(v) for v in b.tolist()]
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(w - 1), x1), min(float(h - 1), y1)
            area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            cy = 0.5 * (y0 + y1)
            if area < min_area or area > max_frac * frame_area:
                continue
            # Ignore ceiling / upper cabinet false detections for bench objects
            if graspable and cy < 0.30 * h:
                continue
            # Pipettes / microtubes / tissues / mice live on the bench surface, not on the upper wall
            if cname in ("pipette", "microtube", "tissue", "mouse", "hard drive") and cy < 0.48 * h:
                continue
            if clean_mode and cname == "nanodrop" and cy < 0.42 * h:
                continue
            raw.append(
                dict(
                    label=cname,
                    score=float(s),
                    box=[x0, y0, x1, y1],
                    graspable=graspable,
                    prio=prio,
                )
            )

    # Cross-class NMS: rank by confidence + priority bonus so specific lab tools beat generic labels
    # while high-confidence fixtures (monitor/pc tower) stay clean
    iou_thr = 0.30 if clean_mode else 0.42
    cont_thr = 0.65 if clean_mode else 0.75
    kept: list[dict] = []
    for d in sorted(raw, key=lambda x: -(x["score"] + 0.03 * x["prio"])):
        dup = False
        for k in kept:
            if box_iou(d["box"], k["box"]) > iou_thr:
                dup = True
                break
            # Drop nested / heavily overlapping duplicate boxes
            same_group = (d["graspable"] == k["graspable"]) if clean_mode else (d["label"] == k["label"])
            if same_group and (
                box_contain(d["box"], k["box"]) > cont_thr or box_contain(k["box"], d["box"]) > cont_thr
            ):
                dup = True
                break
        if not dup:
            kept.append(d)

    if max_objects is not None and len(kept) > max_objects:
        kept = kept[:max_objects]

    # Assign stable object IDs sorted left-to-right for readability
    kept.sort(key=lambda d: (0 if d["graspable"] else 1, d["box"][0]))
    out = []
    for oid, d in enumerate(kept):
        out.append(
            dict(
                id=oid,
                label=d["label"],
                score=round(d["score"], 4),
                box=[round(v, 1) for v in d["box"]],
                graspable=d["graspable"],
            )
        )
    return out


def run_server(video_path: Path, model_id: str, device: str, clean_mode: bool = False, max_objects: int | None = None):
    """Persistent stdin/stdout JSON-lines server: loads GroundingDINO once on GPU,
    then detects objects on any requested frame_idx in ~0.15s per call.
    Request:  {"frame": 450}
    Response: {"frame": 450, "width": 1280, "height": 960, "objects": [...]}
    """
    import sys

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    # Signal ready to parent process
    print(json.dumps({"ready": True, "device": device, "model_id": model_id}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        fidx = int(req["frame"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            print(json.dumps({"frame": fidx, "error": f"Failed to read frame {fidx}"}), flush=True)
            continue
        dets = detect_frame(frame, processor, model, device, clean_mode=clean_mode, max_objects=max_objects)
        resp = dict(
            frame=fidx,
            width=int(frame.shape[1]),
            height=int(frame.shape[0]),
            objects=dets,
        )
        print(json.dumps(resp), flush=True)
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--frame", type=int, default=400, help="Frame index to run initial object detection on")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (required unless --server)")
    ap.add_argument("--vis", type=Path, default=None, help="Optional annotated preview PNG/JPG path")
    ap.add_argument("--server", action="store_true", help="Run persistent JSON-lines detection server on stdin/stdout")
    ap.add_argument("--clean", action="store_true", help="Use high-confidence non-overlapping clean bench filter")
    ap.add_argument("--max-objects", type=int, default=None, help="Optional cap on max detected objects per frame")
    ap.add_argument("--model-id", type=str, default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.server:
        run_server(args.video, args.model_id, args.device, clean_mode=args.clean, max_objects=args.max_objects)
        return
    if args.out is None:
        ap.error("--out is required unless --server is set")

    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {args.frame} from {args.video}")

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(args.device)
    model.eval()

    dets = detect_frame(frame, processor, model, args.device, clean_mode=args.clean, max_objects=args.max_objects)
    payload = dict(
        video=str(args.video),
        frame=args.frame,
        width=int(frame.shape[1]),
        height=int(frame.shape[0]),
        model_id=args.model_id,
        objects=dets,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Detected {len(dets)} objects on frame {args.frame} -> {args.out}")
    for d in dets:
        print(f"  #{d['id']:02d} {d['label']:14s} conf={d['score']:.2f} grasp={str(d['graspable']):5s} box={d['box']}")

    if args.vis is not None:
        vis = frame.copy()
        for d in dets:
            x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
            col = (0, 230, 80) if d["graspable"] else (210, 170, 60)
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
            cv2.putText(
                vis,
                f"#{d['id']} {d['label']} {d['score']:.2f}",
                (x0, max(18, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2,
                cv2.LINE_AA,
            )
        args.vis.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.vis), vis)


if __name__ == "__main__":
    main()
