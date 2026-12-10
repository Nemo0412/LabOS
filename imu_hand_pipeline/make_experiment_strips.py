#!/usr/bin/env python3
"""Run multi-step IMU-hand-instrument pipeline and stitch one long strip per experiment."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

from paths import DATA, IMU_DPVO_DIR, MOBILE_SAM_WEIGHTS, STRIPS_OUT
from pipeline import (
    K_from_meta,
    classify_move,
    cluster_move_bboxes,
    load_imu,
    lk_track,
    project_points_by_R,
    side_dense_grid,
    _pt,
)

OUT = STRIPS_OUT
IMU_DIR = IMU_DPVO_DIR
PANEL_H = 360  # uniform strip height


def resize_h(img: np.ndarray, h: int = PANEL_H) -> np.ndarray:
    if img is None or img.size == 0:
        return np.zeros((h, h, 3), np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    r = h / img.shape[0]
    w = max(1, int(img.shape[1] * r))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def banner(img: np.ndarray, text: str, color=(0, 255, 0)) -> np.ndarray:
    vis = img.copy()
    H, W = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (W, 34), (0, 0, 0), -1)
    cv2.putText(vis, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def hstack_labeled(panels: list[tuple[str, np.ndarray]], gap: int = 6) -> np.ndarray:
    imgs = []
    for title, im in panels:
        im = resize_h(im)
        im = banner(im, title)
        imgs.append(im)
        imgs.append(np.full((PANEL_H, gap, 3), 30, np.uint8))
    if imgs:
        imgs = imgs[:-1]
    return np.hstack(imgs)


def sam_cutouts(crop: np.ndarray, device: str = "cuda:0"):
    """Return (hand_tool_cut, instrument_cut, compare3)."""
    if crop is None or crop.size == 0:
        z = np.zeros((120, 80, 3), np.uint8)
        return z, z, z
    img = crop.copy()
    # strip title if dark bar
    if img.shape[0] > 40 and img[:28].mean() < 40:
        img = img[28:]
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(hsv, (115, 35, 35), (170, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 145), (180, 55, 255))
    yellow = cv2.inRange(hsv, (18, 70, 90), (40, 255, 255))
    gy, gx = np.where(purple > 0)
    if len(gx) < 30:
        gcx, gcy = W * 0.5, H * 0.45
    else:
        gcx, gcy = float(np.median(gx)), float(np.median(gy))
    x1 = int(max(0, gcx - 0.4 * W))
    x2 = int(min(W - 1, gcx + 0.4 * W))
    y1, y2 = 0, int(min(H - 1, gcy + 0.55 * H))
    model = SAM(str(MOBILE_SAM_WEIGHTS))
    pts = [
        [int(gcx), int(gcy)],
        [int(gcx), int(max(5, gcy - 70))],
        [int(gcx - 8), int(min(H - 5, gcy + 40))],
        [int(0.12 * W), int(0.55 * H)],
        [int(0.88 * W), int(0.55 * H)],
        [int(0.5 * W), int(0.95 * H)],
    ]
    labs = [1, 1, 1, 0, 0, 0]
    res = model.predict(
        img, bboxes=[[x1, y1, x2, y2]], points=[pts], labels=[labs], device=device, verbose=False
    )
    m = res[0].masks.data[0].cpu().numpy()
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.float32), (W, H)) > 0.5
    else:
        m = m > 0.5
    hand_tool = (m.astype(np.uint8) * 255)
    hand_tool = cv2.morphologyEx(hand_tool, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), 2)
    cut_ht = img.copy()
    cut_ht[hand_tool == 0] = 0

    inst = np.zeros_like(hand_tool)
    mat = ((white > 0) | (yellow > 0)) & (hand_tool > 0) & (purple == 0)
    inst[mat] = 255
    inst = cv2.bitwise_or(inst, cv2.bitwise_and(hand_tool, ((white > 0) & (purple == 0)).astype(np.uint8) * 255))
    inst = cv2.morphologyEx(inst, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), 2)
    grow = cv2.dilate(inst, np.ones((5, 5), np.uint8), 1)
    inst[((grow > 0) & (hand_tool > 0) & (purple == 0))] = 255
    cut_inst = img.copy()
    cut_inst[inst == 0] = 0

    # mini compare
    c = np.zeros((H, W * 3, 3), np.uint8)
    c[:, :W] = img
    c[:, W : 2 * W] = cut_ht
    c[:, 2 * W :] = cut_inst
    cv2.putText(c, "crop", (4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(c, "hand+tool", (W + 4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(c, "instrument", (2 * W + 4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    return cut_ht, cut_inst, c


def run_one(tid: str, a: int, b: int, sam_model_warm=None) -> dict:
    meta, imu = load_imu(IMU_DIR / f"{tid}.jsonl")
    K = K_from_meta(meta)
    if a not in imu or b not in imu:
        raise KeyError(f"missing imu frames {a},{b} for {tid}")
    R = np.array(imu[b]["R"], dtype=np.float64).reshape(3, 3)

    cap = cv2.VideoCapture(str(DATA / "videos" / f"{tid}.mp4"))
    buf, idx, need = {}, -1, {a, b}
    while need:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx in need:
            buf[idx] = fr
            need.discard(idx)
    cap.release()
    if a not in buf or b not in buf:
        raise RuntimeError(f"could not read frames {a},{b}")

    f0, f1 = buf[a], buf[b]
    h, w = f1.shape[:2]
    gray0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    pts = side_dense_grid(w, h)
    pred = project_points_by_R(pts, R, K)
    obs, tracked, _ = lk_track(gray0, gray1, pts)
    labels, move_mask = classify_move(pts, pred, obs, tracked, move_thresh_px=5.5)
    move_pts = obs[move_mask]

    if len(move_pts) >= 3:
        dens = []
        for x, y in move_pts:
            for dx in (-18, -12, -6, 0, 6, 12, 18):
                for dy in (-18, -12, -6, 0, 6, 12, 18):
                    dens.append((x + dx, y + dy))
        dens = np.asarray(dens, np.float32)
        dens[:, 0] = np.clip(dens[:, 0], 0, w - 1)
        dens[:, 1] = np.clip(dens[:, 1], 0, h - 1)
        dens_obs, dens_ok, _ = lk_track(gray0, gray1, dens)
        dens_pred = project_points_by_R(dens, R, K)
        keep = [
            dens_obs[i]
            for i in range(len(dens))
            if dens_ok[i] and np.linalg.norm(dens_obs[i] - dens_pred[i]) >= 5.0
        ]
        if keep:
            move_pts = np.vstack([move_pts, np.asarray(keep)])

    boxes = cluster_move_bboxes(move_pts, w, h) if len(move_pts) else []

    # ---- panels ----
    p0 = banner(f0.copy(), f"Step1 frame T idx={a}")
    p1 = banner(f1.copy(), f"Step2 frame T+1 idx={b}")

    s_grid = f0.copy()
    xs = int(0.34 * w)
    cv2.line(s_grid, (xs, 0), (xs, h - 1), (0, 200, 0), 2)
    cv2.line(s_grid, (w - xs, 0), (w - xs, h - 1), (0, 200, 0), 2)
    for x, y in pts:
        pp = _pt((x, y), w, h)
        if pp:
            cv2.circle(s_grid, pp, 2, (0, 255, 255), -1)
    s_grid = banner(s_grid, f"Step1 generate keypoints n={len(pts)} (sides denser)")

    s_imu = f1.copy()
    for i, (x, y) in enumerate(pts):
        p_a = _pt((x, y), w, h)
        p_b = _pt(pred[i], w, h)
        if not p_a or not p_b:
            continue
        cv2.circle(s_imu, p_a, 2, (255, 255, 255), -1)
        cv2.circle(s_imu, p_b, 2, (0, 255, 255), -1)
        cv2.arrowedLine(s_imu, p_a, p_b, (0, 255, 255), 1, tipLength=0.3)
    s_imu = banner(s_imu, "Step2 IMU predicts T+1 point positions")

    s_fix = f1.copy()
    for i, (x, y) in enumerate(pts):
        if not tracked[i]:
            continue
        pp = _pt((x, y), w, h)
        if not pp:
            continue
        col = (255, 0, 0) if labels[i] == "move" else (0, 0, 255)
        cv2.circle(s_fix, pp, 3 if labels[i] == "move" else 2, col, -1)
    # movement box on move seeds
    seed_pts = obs[move_mask]
    if len(seed_pts) >= 3:
        bx0, by0 = seed_pts.min(0).astype(int)
        bx1, by1 = seed_pts.max(0).astype(int)
        cv2.rectangle(s_fix, (bx0 - 8, by0 - 8), (bx1 + 8, by1 + 8), (255, 128, 0), 2)
        cv2.putText(s_fix, "Movement Point", (bx0, max(40, by0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2)
    s_fix = banner(
        s_fix,
        f"Step3 RGB vs IMU residual Fix(red)={int((labels=='fix').sum())} Move(blue)={int(move_mask.sum())}",
    )

    s_flow = f1.copy()
    for i in np.where(move_mask)[0]:
        pa = _pt(pts[i], w, h)
        pb = _pt(obs[i], w, h)
        if pa and pb:
            cv2.arrowedLine(s_flow, pa, pb, (255, 128, 0), 2, tipLength=0.35)
            cv2.circle(s_flow, pb, 3, (255, 0, 0), -1)
    for p in move_pts[::4]:
        pp = _pt(p, w, h)
        if pp:
            cv2.circle(s_flow, pp, 1, (0, 200, 255), -1)
    s_flow = banner(s_flow, f"Step4 Optical-flow track Move points n={len(move_pts)}")

    s_box = f1.copy()
    for p in move_pts[::3]:
        pp = _pt(p, w, h)
        if pp:
            cv2.circle(s_box, pp, 2, (255, 128, 0), -1)
    for bi, box in enumerate(boxes):
        x0, y0, x1, y1 = box
        cv2.rectangle(s_box, (x0, y0), (x1, y1), (0, 255, 0), 3)
        cv2.putText(s_box, f"move region {bi}", (x0, max(40, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    s_box = banner(s_box, f"Step5 Move area detection boxes={len(boxes)}")

    # ALL move regions: crop each + run SAM on each
    region_crops = []
    hand_panels = []
    sam_panels = []
    if boxes:
        for bi, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            crop = f1[y0:y1, x0:x1].copy()
            region_crops.append(crop)
            hand_panels.append((f"Step6 region{bi} crop", banner(crop.copy(), f"Step6 region{bi} crop {crop.shape[1]}x{crop.shape[0]}")))
            if crop.size > 0 and crop.shape[0] >= 16 and crop.shape[1] >= 16:
                cut_ht, cut_inst, compare = sam_cutouts(crop)
                sam_panels.append((f"Step7 SAM region{bi}", banner(compare, f"Step7 SAM r{bi}: crop|hand+tool|instrument")))
            else:
                sam_panels.append((f"Step7 SAM region{bi}", banner(np.zeros((120, 240, 3), np.uint8), f"Step7 SAM r{bi} skipped")))
    else:
        hand_panels.append(("Step6 no region", banner(np.zeros((240, 160, 3), np.uint8), "Step6 no move region")))
        sam_panels.append(("Step7 SAM skipped", banner(np.zeros((240, 480, 3), np.uint8), "Step7 SAM skipped")))

    # stacked preview of all region crops / all SAM results (for strip compactness)
    def vstack_panels(items: list[tuple[str, np.ndarray]]) -> np.ndarray:
        imgs = [resize_h(im, max(160, PANEL_H // max(1, len(items)))) for _, im in items]
        # make equal width
        mw = max(im.shape[1] for im in imgs)
        norm = []
        for im in imgs:
            if im.shape[1] < mw:
                pad = np.zeros((im.shape[0], mw - im.shape[1], 3), np.uint8)
                im = np.hstack([im, pad])
            norm.append(im)
        return np.vstack(norm)

    s_hand_all = vstack_panels(hand_panels) if len(hand_panels) > 1 else hand_panels[0][1]
    s_sam_all = vstack_panels(sam_panels) if len(sam_panels) > 1 else sam_panels[0][1]
    if len(hand_panels) > 1:
        s_hand_all = banner(s_hand_all, f"Step6 ALL {len(hand_panels)} region crops")
    if len(sam_panels) > 1:
        s_sam_all = banner(s_sam_all, f"Step7 SAM on ALL {len(sam_panels)} regions")

    # Two long strips matching user's figure layout, then one mega strip
    strip_a = hstack_labeled(
        [
            ("Step1 frame T", p0),
            ("Step2 frame T+1", p1),
            ("Step1 keypoints", s_grid),
            ("Step2 IMU T+1 predict", s_imu),
        ]
    )
    strip_b = hstack_labeled(
        [
            ("Step3 Fix vs Move", s_fix),
            ("Step4 Optical flow", s_flow),
        ]
    )
    strip_c_panels = [("Step5 Move regions", s_box)] + hand_panels + sam_panels
    strip_c = hstack_labeled(strip_c_panels)

    # one ultra-long strip: all steps in order; every region gets its own SAM panel
    strip_all_panels = [
        ("1.FrameT", p0),
        ("2.FrameT+1", p1),
        ("3.Keypoints", s_grid),
        ("4.IMU predict", s_imu),
        ("5.Fix/Move", s_fix),
        ("6.OpticFlow", s_flow),
        ("7.MoveArea", s_box),
    ]
    for title, im in hand_panels:
        strip_all_panels.append((title.replace("Step6 ", "8."), im))
    for title, im in sam_panels:
        strip_all_panels.append((title.replace("Step7 ", "9."), im))
    strip_all = hstack_labeled(strip_all_panels)

    return {
        "tid": tid,
        "pair": [a, b],
        "n_move": int(move_mask.sum()),
        "n_boxes": len(boxes),
        "n_sam_regions": len(region_crops),
        "strip_all": strip_all,
        "strip_a": strip_a,
        "strip_b": strip_b,
        "strip_c": strip_c,
        "panels": {
            "frame_t": p0,
            "frame_t1": p1,
            "grid": s_grid,
            "imu": s_imu,
            "fixmove": s_fix,
            "flow": s_flow,
            "boxes": s_box,
            "hand_all": s_hand_all,
            "sam_all": s_sam_all,
            **{f"hand_r{i}": im for i, (_, im) in enumerate(hand_panels)},
            **{f"sam_r{i}": im for i, (_, im) in enumerate(sam_panels)},
        },
        "region_crops": region_crops,
    }


def pick_pairs(tid: str, n: int = 3, stride_pairs: int = 8, start: int = 8):
    meta, imu = load_imu(IMU_DIR / f"{tid}.jsonl")
    frames = sorted(imu.keys())
    pairs = []
    for i in range(len(frames) - 1):
        if i % stride_pairs == 0:
            pairs.append((frames[i], frames[i + 1]))
    pairs = pairs[start : start + n * 3]  # take a pool
    # prefer pairs with later frames (more action) — just return evenly spaced
    if len(pairs) <= n:
        return pairs
    idxs = np.linspace(0, len(pairs) - 1, n).astype(int)
    return [pairs[i] for i in idxs]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    experiments = [
        ("P08_04_01", 3),
        ("P03_04_02", 3),
        ("P01_01_01", 2),
        ("P22_04_01", 2),
    ]
    summary = []
    exp_id = 0
    for tid, n in experiments:
        if not (IMU_DIR / f"{tid}.jsonl").exists():
            print(f"skip {tid}: no IMU", flush=True)
            continue
        if not (DATA / "videos" / f"{tid}.mp4").exists():
            print(f"skip {tid}: no video", flush=True)
            continue
        pairs = pick_pairs(tid, n=n)
        for a, b in pairs:
            exp_id += 1
            name = f"exp{exp_id:02d}_{tid}_{a:06d}_{b:06d}"
            print(f"== {name} ==", flush=True)
            try:
                out = run_one(tid, a, b)
            except Exception as e:
                print(f"  FAIL {e}", flush=True)
                continue
            exp_dir = OUT / name
            exp_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(exp_dir / "strip_ALL_steps.png"), out["strip_all"])
            cv2.imwrite(str(exp_dir / "strip_part1_keypoints_imu.png"), out["strip_a"])
            cv2.imwrite(str(exp_dir / "strip_part2_fixmove_flow.png"), out["strip_b"])
            cv2.imwrite(str(exp_dir / "strip_part3_hand_sam.png"), out["strip_c"])
            # also copy main strip to flat folder for easy browsing
            cv2.imwrite(str(OUT / f"{name}.png"), out["strip_all"])
            for k, im in out["panels"].items():
                cv2.imwrite(str(exp_dir / f"panel_{k}.png"), im)
            for ri, crop in enumerate(out.get("region_crops") or []):
                cv2.imwrite(str(exp_dir / f"region_crop_r{ri}.png"), crop)
            meta = {
                "tid": tid,
                "pair": [a, b],
                "n_move": out["n_move"],
                "n_boxes": out["n_boxes"],
                "n_sam_regions": out.get("n_sam_regions", out["n_boxes"]),
            }
            (exp_dir / "meta.json").write_text(json.dumps(meta, indent=2))
            summary.append({"name": name, **meta, "strip": str(OUT / f"{name}.png")})
            print(
                f"  wrote {OUT / (name + '.png')} move={out['n_move']} "
                f"boxes={out['n_boxes']} sam_regions={out.get('n_sam_regions', 0)}",
                flush=True,
            )

    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(f"done n={len(summary)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
