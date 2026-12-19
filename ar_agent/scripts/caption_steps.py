"""Caption the visible content of every FineBio step with a VLM (offline vLLM).

For each step segment in the FineBio action file: 8 frames spread over the step,
the protocol context, and the step's timed atomic operations (hand, verb, objects)
go to the VLM, which describes what is actually done in that step.

Output: $LABAGENT_DATA/content/{trial}.json

  python scripts/caption_steps.py --tp 2 [--trials P01_01_01,P05_02_01] [--limit 5]
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labagent.protocols import PROTOCOL_NAMES, TECHNIQUE  # noqa: E402

DATA = Path(os.environ.get("LABAGENT_DATA", "/home/ubuntu/finebio_data"))
ACTIONS = Path(os.environ.get("FINEBIO_ACTIONS", DATA / "action_annotations"))
N_FRAMES = 8

SYSTEM = """You caption one step of a first-person molecular-biology lab video.
You see frames from the start to the end of the step, in order, with timestamps, plus the dataset's timed hand operations for this step.
Describe what is visibly done, in order: which hand does what, with which tool, container and reagent.
Use the hand operations as ground truth for verbs and objects; use the frames for how it looks (where, how many tubes, tilt, caps, tips).
Do not invent volumes, times, speeds, temperatures or brand names. Do not give advice.
Dataset spelling: "lystate" means cell lysis buffer; "8_tube_stripes" means 8-tube PCR strips; "70pct" means 70%.
Reply with one JSON object and nothing else:
{"caption":"2-4 sentences, what happens in this step, in order","left_hand":"what the left hand does","right_hand":"what the right hand does","objects":["tools, containers and reagents involved"],"end_state":"what is true when the step ends"}"""


def read_actions(trial: str) -> tuple[list[dict], list[dict]]:
    steps, atomics = [], []
    with (ACTIONS / f"{trial}.txt").open(newline="") as f:
        for r in csv.DictReader(f):
            rec = {"start": float(r["start_sec"]), "end": float(r["end_sec"]), "task": (r.get("task") or "").strip(),
                   "hand": (r.get("hand_side") or "").strip(), "verb": (r.get("verb") or "").strip(),
                   "manip": (r.get("manipulated_object") or "").strip(),
                   "affected": (r.get("affected_object") or "").strip()}
            if rec["task"]:
                steps.append(rec)
            elif rec["verb"]:
                atomics.append(rec)
    steps.sort(key=lambda s: s["start"])
    return steps, atomics


def atomics_in(step: dict, atomics: list[dict]) -> list[dict]:
    out = [a for a in atomics if min(a["end"], step["end"]) - max(a["start"], step["start"]) > 0]
    return sorted(out, key=lambda a: a["start"])


def atomic_line(a: dict) -> str:
    s = f"{a['start']:.1f}-{a['end']:.1f}s {a['hand'] or '?'} hand: {a['verb']} {a['manip']}"
    return s + (f" -> {a['affected']}" if a["affected"] else "")


def frame_times(start: float, end: float) -> list[float]:
    span = max(end - start, 0.1)
    return [round(start + span * (i + 0.5) / N_FRAMES, 2) for i in range(N_FRAMES)]


def extract(trial: str, times_per_step: list[list[float]]) -> list[list[str]]:
    cap = cv2.VideoCapture(str(DATA / "videos" / f"{trial}.mp4"))
    thumbs = DATA / "content" / "thumbs" / trial
    thumbs.mkdir(parents=True, exist_ok=True)
    out = []
    for i, times in enumerate(times_per_step):
        imgs = []
        for k, t in enumerate(times):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, img = cap.read()
            if not ok:
                continue
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
            imgs.append(base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
            cv2.imwrite(str(thumbs / f"{i:03d}_{k}.jpg"), cv2.resize(img, (240, 180), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        out.append(imgs)
    cap.release()
    return out


def prepare_trial(trial: str) -> dict:
    gt = json.loads((DATA / "annotations" / f"{trial}.json").read_text())
    pid = gt["protocol_id"]
    steps, atomics = read_actions(trial)
    seen: dict[str, int] = {}
    items = []
    for i, s in enumerate(steps):
        seen[s["task"]] = seen.get(s["task"], 0) + 1
        acts = atomics_in(s, atomics)
        items.append({"index": i, "step": s["task"], "occurrence": seen[s["task"]], "start_sec": s["start"],
                      "end_sec": s["end"], "frame_times": frame_times(s["start"], s["end"]),
                      "atomic": [{k: a[k] for k in ("start", "end", "hand", "verb", "manip", "affected")} for a in acts]})
    frames = extract(trial, [it["frame_times"] for it in items])
    return {"trial": trial, "protocol_id": pid, "protocol_name": PROTOCOL_NAMES[pid],
            "steps_order": [s["task"] for s in steps], "items": items, "frames": frames}


def build_messages(tr: dict, it: dict, imgs: list[str]) -> list[dict]:
    content = []
    for t, b in zip(it["frame_times"], imgs):
        content.append({"type": "text", "text": f"t={t:.1f}s"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    order = ", ".join(tr["steps_order"])
    acts = "\n".join(atomic_line(a | {"start": a["start"], "end": a["end"]}) for a in it["atomic"]) or "(none labeled)"
    content.append({"type": "text", "text": (
        f"Protocol: {tr['protocol_name']}\nStep order in this trial: {order}\n"
        f"This is step {it['index'] + 1}: {it['step']} (occurrence {it['occurrence']}), "
        f"{it['start_sec']:.1f}-{it['end_sec']:.1f}s.\nProtocol note for this step: {TECHNIQUE.get(it['step'], '')}\n"
        f"Hand operations in this step:\n{acts}\n\nCaption this step.")})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def parse(text: str) -> dict:
    sys.path.insert(0, str(ROOT))
    from labagent.vlm import parse_json
    d = parse_json(text)
    if "_parse_error" in d:
        return {"caption": text.strip()[:600], "parse_error": True}
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-72B-Instruct")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--quant", default=None, help="e.g. fp8 to fit 72B on 2x80GB GPUs")
    ap.add_argument("--trials", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=24, help="trials per vLLM batch")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = DATA / "content"
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = args.trials.split(",") if args.trials else sorted(p.stem for p in (DATA / "annotations").glob("*.json"))
    trials = [t for t in trials if not (out_dir / f"{t}.json").exists()]
    if args.limit:
        trials = trials[: args.limit]
    print(f"[caption] {len(trials)} trials to do -> {out_dir}", flush=True)
    if not trials:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=16384,
              limit_mm_per_prompt={"image": N_FRAMES}, mm_processor_kwargs={"max_pixels": 640 * 480},
              gpu_memory_utilization=0.92, enable_prefix_caching=True, quantization=args.quant)
    sp = SamplingParams(temperature=0.0, max_tokens=400)

    pool = ProcessPoolExecutor(args.workers)
    chunks = [trials[i:i + args.chunk] for i in range(0, len(trials), args.chunk)]
    nxt = pool.map(prepare_trial, chunks[0])
    for ci in range(len(chunks)):
        t0 = time.time()
        prepared = list(nxt)
        if ci + 1 < len(chunks):
            nxt = pool.map(prepare_trial, chunks[ci + 1])
        convs, refs = [], []
        for tr in prepared:
            for it, imgs in zip(tr["items"], tr["frames"]):
                convs.append(build_messages(tr, it, imgs))
                refs.append((tr, it))
        outs = llm.chat(convs, sp, use_tqdm=False)
        for (tr, it), o in zip(refs, outs):
            it.update(parse(o.outputs[0].text))
        for tr in prepared:
            rec = {"trial_id": tr["trial"], "protocol_id": tr["protocol_id"], "protocol_name": tr["protocol_name"],
                   "captioner_vlm": args.model, "frames_per_step": N_FRAMES, "steps": tr["items"]}
            (out_dir / f"{tr['trial']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(f"[caption] chunk {ci + 1}/{len(chunks)}: {len(prepared)} trials, {len(convs)} steps, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
