"""Pre-label an annotation demo with a VLM so the website starts from a draft:
protocol step segments, per-step content, and per-second assistant output.

1. every 2 s, 4 frames from each synchronized view -> which protocol step (0 = none)
2. ordered decoding (steps only move forward) -> step segments
3. per segment: content caption (8 frames) and the spoken cue at its start (VLM);
   a segment whose start the VLM was unsure about gets a "Starting X?" question first.

Writes $LABAGENT_DEMOS/<id>/labels.json (refuses to overwrite human labels without --force)
and vlm_windows.json with the raw window predictions.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labagent.vlm import parse_json  # noqa: E402

DEMOS = Path(os.environ.get("LABAGENT_DEMOS", ROOT / "demos"))
WIN = 2.0  # window stride and half-width, seconds

SYSTEM = ("You annotate a wet-lab experiment recorded by synchronized cameras (a third-person view of the bench "
          "and a top-down view). Look carefully at the hands, the instrument and the screen. Reply with JSON only.")

CUE_SYSTEM = """You write the spoken cue of a lab-bench AR assistant, heard through an earpiece.
English, one or two short sentences. Name the step and the single most important handling constraint.
Do not invent volumes, times, speeds or temperatures beyond what the protocol step states. Do not mention that you are an AI.
Reply as JSON: {"text": "..."}"""


def frames(views: list[dict], d: Path, times: list[float]) -> list[list[str]]:
    """JPEG base64 per view for the shared-clock times."""
    out = []
    for v in views:
        cap = cv2.VideoCapture(str(d / v["file"]))
        imgs = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, (t + v["offset"]) * 1000)
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            s = 640 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)))
            imgs.append(base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
        cap.release()
        out.append(imgs)
    return out


def message(views: list[dict], imgs: list[list[str]], text: str, system: str = SYSTEM) -> list[dict]:
    content = []
    for v, vi in zip(views, imgs):
        content.append({"type": "text", "text": f"{v['name']}:"})
        content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in vi]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def protocol_text(p: dict) -> str:
    return f"Protocol: {p['name']}\n" + "\n".join(f"{j + 1}. {s}" for j, s in enumerate(p["steps"]))


def decode(preds: list[dict], n: int) -> list[int]:
    """Best non-decreasing state sequence: 0 = before the protocol, 1..n steps, n+1 = after it."""
    conf_w = {"high": 2.0, "medium": 1.5, "low": 1.0}
    S = n + 2
    def emit(p, s):
        k = p["step"]
        if 1 <= s <= n:
            return conf_w.get(p.get("confidence"), 1.0) if k == s else (0.3 if k == 0 else 0.0)
        return 1.0 if k == 0 else 0.0
    NEG = -1e9
    score = [[NEG] * S for _ in preds]
    back = [[0] * S for _ in preds]
    for s in range(S):
        score[0][s] = emit(preds[0], s) - 0.5 * max(0, s - 1)  # starting past step 1 = skipped steps
    for w in range(1, len(preds)):
        for s in range(S):
            best, arg = NEG, 0
            for r in range(s + 1):
                v = score[w - 1][r] - (0.2 if r != s else 0.0) - 0.5 * max(0, s - r - 1)
                if v > best:
                    best, arg = v, r
            score[w][s] = best + emit(preds[w], s)
            back[w][s] = arg
    s = max(range(S), key=lambda x: score[-1][x])
    path = [s]
    for w in range(len(preds) - 1, 0, -1):
        s = back[w][s]
        path.append(s)
    return path[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo_id")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-72B-Instruct")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing labels")
    ap.add_argument("--server", help="OpenAI-compatible VLM endpoint instead of loading the model; "
                                     "'auto' = $LABAGENT_DEMOS/vlm_endpoint.json (scripts/serve_vlm.sbatch)")
    ap.add_argument("--keep-segments", action="store_true",
                    help="keep the step spans already in labels.json, only regenerate content and outputs")
    a = ap.parse_args()

    d = DEMOS / a.demo_id
    meta = json.loads((d / "demo.json").read_text())
    lab_p = d / "labels.json"
    cur = json.loads(lab_p.read_text()) if lab_p.exists() else {}
    if (cur.get("segments") or cur.get("outputs")) and not (a.force or a.keep_segments):
        sys.exit(f"{lab_p} already has labels; use --force to overwrite (a backup is kept)")
    if a.keep_segments and not cur.get("segments"):
        sys.exit("--keep-segments: no step spans in labels.json yet")
    views, proto, dur = meta["views"], meta["protocol"], meta["duration"]

    if a.server:
        from concurrent.futures import ThreadPoolExecutor
        from openai import OpenAI
        ep = json.loads((DEMOS / "vlm_endpoint.json").read_text()) if a.server == "auto" else {"url": a.server, "model": a.model}
        a.model = ep["model"]
        client = OpenAI(base_url=ep["url"], api_key="EMPTY", timeout=600)
        def one(m):
            try:
                r = client.chat.completions.create(model=a.model, messages=m, temperature=0, max_tokens=300)
                return parse_json(r.choices[0].message.content or "")
            except Exception as e:
                return {"_parse_error": f"{type(e).__name__}: {e}"}
        ask = lambda convs: list(ThreadPoolExecutor(16).map(one, convs))
        print(f"[server] {ep['url']} {a.model}", flush=True)
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=16384,
                  limit_mm_per_prompt={"image": 8}, mm_processor_kwargs={"max_pixels": 640 * 480},
                  gpu_memory_utilization=0.92, enable_prefix_caching=True, quantization=a.quant)
        sp = SamplingParams(temperature=0, max_tokens=300)
        ask = lambda convs: [parse_json(o.outputs[0].text) for o in llm.chat(convs, sp, use_tqdm=False)]

    if a.keep_segments:
        segs = [{"step": s["step"], "start": s["start"], "end": s["end"], "start_confidence": "high"}
                for s in sorted(cur["segments"], key=lambda s: s["start"])]
        centers, preds = [], []
        print("[segments] kept from labels.json:", [(s["step"] + 1, s["start"], s["end"]) for s in segs], flush=True)
    else:
        centers, preds, segs = segment(a, ask, views, d, proto, dur)
    write_labels(a, ask, views, d, proto, dur, segs, centers, preds, lab_p)


def segment(a, ask, views, d, proto, dur):
    steps = proto["steps"]
    # 1. window classification
    centers = [round(c, 2) for c in [WIN / 2 + i * WIN for i in range(int(dur // WIN))] if c < dur]
    q1 = (protocol_text(proto) + "\n\nThe frames above (4 per camera, in time order) cover {a:.1f}-{b:.1f}s. "
          "Which protocol step is the person performing in this window? Use 0 if they are not doing any protocol "
          "step (idle, preparing, reaching for something unrelated). Reply as JSON: "
          '{{"step": <0-%d>, "activity": "<one sentence: what the hands are doing>", "confidence": "high|medium|low"}}' % len(steps))
    convs = []
    for c in centers:
        ts = [max(0, min(dur - 0.05, c + o)) for o in (-1.5, -0.5, 0.5, 1.5)]
        convs.append(message(views, frames(views, d, ts), q1.format(a=c - WIN / 2 - 1, b=c + WIN / 2 + 1)))
    t0 = time.time()
    preds = ask(convs)
    for p in preds:
        try:
            p["step"] = max(0, min(len(steps), int(p.get("step", 0))))
        except (TypeError, ValueError):
            p["step"] = 0
    print(f"[windows] {len(preds)} in {time.time() - t0:.0f}s:", [p["step"] for p in preds], flush=True)

    # 2. ordered segmentation
    path = decode(preds, len(steps))
    segs = []
    for w, s in enumerate(path):
        if not 1 <= s <= len(steps):
            continue
        lo, hi = max(0.0, centers[w] - WIN / 2), min(dur, centers[w] + WIN / 2)
        if segs and segs[-1]["step"] == s - 1 and abs(segs[-1]["end"] - lo) < 1e-6:
            segs[-1]["end"] = hi
        else:
            conf = preds[w].get("confidence", "low")
            segs.append({"step": s - 1, "start": round(lo, 2), "end": round(hi, 2), "start_confidence": conf})
    print("[segments]", [(s["step"] + 1, s["start"], s["end"]) for s in segs], flush=True)
    return centers, preds, segs


def write_labels(a, ask, views, d, proto, dur, segs, centers, preds, lab_p):
    steps = proto["steps"]
    # 3. content + cue per segment
    cap_q = (protocol_text(proto) + "\n\nThe frames above show step {j}: \"{step}\" ({a:.1f}-{b:.1f}s). "
             "Describe what is visibly done. Reply as JSON: {{\"caption\": \"<2-3 sentences>\", \"left_hand\": \"...\", "
             "\"right_hand\": \"...\", \"objects\": [\"...\"], \"end_state\": \"<state at the end of the step>\"}}")
    cue_q = ("Protocol: {name}. Next step ({j} of {n}): {step}. Tell the person what to do now.")
    cap_convs, cue_convs = [], []
    for s in segs:
        a_, b_ = s["start"], s["end"]
        ts = [a_ + (b_ - a_) * (k + 0.5) / 4 for k in range(4)]
        cap_convs.append(message(views, frames(views, d, ts), cap_q.format(j=s["step"] + 1, step=steps[s["step"]], a=a_, b=b_)))
        cue_convs.append(message(views, frames(views, d, [a_, min(b_, a_ + 1)]),
                                 cue_q.format(name=proto["name"], j=s["step"] + 1, n=len(steps), step=steps[s["step"]]), CUE_SYSTEM))
    done_conv = message(views, frames(views, d, [max(0, segs[-1]["end"] - 1)]) if segs else [[] for _ in views],
                        f"Protocol: {proto['name']}. All steps are finished (last step: {steps[segs[-1]['step']] if segs else ''}). "
                        "Tell the person the protocol is complete in one short sentence.", CUE_SYSTEM)
    res = ask(cap_convs + cue_convs + [done_conv])
    caps, cues, done = res[:len(segs)], res[len(segs):2 * len(segs)], res[-1]

    outputs = {}
    for s, c, q in zip(segs, caps, cues):
        objs = c.get("objects") or []
        s.update({"caption": c.get("caption") or c.get("_parse_error", ""), "left_hand": c.get("left_hand", ""),
                  "right_hand": c.get("right_hand", ""), "objects": ", ".join(objs) if isinstance(objs, list) else str(objs),
                  "end_state": c.get("end_state", ""), "source": a.model})
        k = int(s["start"])
        if s["start_confidence"] != "high":
            outputs[str(k)] = {"type": "question", "text": f"Starting '{steps[s['step']]}'?",
                               "options": "Yes, starting it, Not yet, Already past this step", "answer": "", "source": a.model}
            k += 1
        while str(k) in outputs:
            k += 1
        outputs[str(k)] = {"type": "assistant", "kind": "next_step", "text": (q.get("text") or "").strip()
                           or f"Next: {steps[s['step']]}.", "source": a.model}
    if segs:
        k = min(int(dur), int(segs[-1]["end"]))
        while str(k) in outputs and k < int(dur):
            k += 1
        outputs[str(k)] = {"type": "assistant", "kind": "done", "text": (done.get("text") or "").strip()
                           or "The protocol is complete.", "source": a.model}

    if lab_p.exists():
        (d / "labels.before_prefill.json").write_text(lab_p.read_text())
    labels = {"segments": segs, "outputs": outputs, "updated": time.time(),
              "prefill": {"model": a.model, "created": time.time(), "window_sec": WIN}}
    lab_p.write_text(json.dumps(labels, indent=1, ensure_ascii=False))
    if preds:
        (d / "vlm_windows.json").write_text(json.dumps([{"center": c, **p} for c, p in zip(centers, preds)], indent=1))
    print(f"[done] {len(segs)} segments, {len(outputs)} non-silent seconds -> {lab_p}", flush=True)


if __name__ == "__main__":
    main()
