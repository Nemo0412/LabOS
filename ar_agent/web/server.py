"""LabAgent website: collect human answers to the agent's questions and show
the final AR assistant output next to the video.

Run:  .venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labagent import pipeline  # noqa: E402
from labagent.vlm import MODEL  # noqa: E402

RUNS_ROOT = ROOT / "runs"
DB = ROOT / "web" / "answers.db"
app = FastAPI(title="LabAgent")
_lock = threading.Lock()


def db():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS answers(qid TEXT PRIMARY KEY, model TEXT, trial TEXT, condition TEXT,
                 answer TEXT, note TEXT, who TEXT, ts REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS reruns(id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT, trial TEXT,
                 condition TEXT, ts REAL, recall REAL, n_questions INTEGER)""")
    c.execute("""CREATE TABLE IF NOT EXISTS edits(trial TEXT, key TEXT, value TEXT, ts REAL, PRIMARY KEY(trial, key))""")
    return c


def web_answers(model: str, trial: str, cond: str) -> dict[str, str]:
    with db() as c:
        rows = c.execute("SELECT qid, answer FROM answers WHERE model=? AND trial=? AND condition=?",
                         (model, trial, cond)).fetchall()
    return dict(rows)


def models() -> list[str]:
    return sorted(p.name for p in RUNS_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_"))


def load_run(model: str, trial: str, cond: str) -> dict:
    p = RUNS_ROOT / model / trial / f"{cond}.json"
    if not p.exists():
        raise HTTPException(404, "run not found")
    return json.loads(p.read_text())


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "web" / "index.html").read_text()


@app.get("/api/overview")
def overview():
    out = {"active_model": MODEL, "models": {}, "conditions": pipeline.CONDITIONS,
           "experiment_conditions": pipeline.EXPERIMENT_CONDITIONS}
    for m in models():
        rows = []
        for tdir in sorted(p for p in (RUNS_ROOT / m).iterdir() if p.is_dir()):
            for cond in pipeline.CONDITIONS:
                f = tdir / f"{cond}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    mt = {k: v for k, v in r["metrics"].items() if k != "per_gt"}
                    pending = sum(1 for q in r["questions"] if q.get("status") == "pending")
                    rows.append({"trial": tdir.name, "condition": cond, "protocol": r["protocol"]["name"],
                                 "metrics": mt, "pending": pending, "views": r.get("views", ["ego"]),
                                 "halted": r.get("halted"),
                                 "n_answered": sum(1 for q in r["questions"] if q.get("status") == "answered")})
        if rows:
            out["models"][m] = rows
    with db() as c:
        out["n_human_answers"] = c.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
    return out


@app.get("/api/run/{model}/{trial}/{cond}")
def run(model: str, trial: str, cond: str):
    r = load_run(model, trial, cond)
    wa = web_answers(model, trial, cond)
    for q in r["questions"]:
        q["web_answer"] = wa.get(q["qid"])
    r["model"] = model
    r["editable"] = model == MODEL and cond == "agent_interactive"  # experiment runs are read-only
    return r


@app.get("/api/questions")
def questions(model: str | None = None):
    model = model or MODEL
    out = []
    mdir = RUNS_ROOT / model
    if not mdir.exists():
        return {"model": model, "questions": []}
    for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
      for cond in ("agent_interactive",):
        f = tdir / f"{cond}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        wa = web_answers(model, tdir.name, cond)
        for q in r["questions"]:
            q = dict(q)
            q["web_answer"] = wa.get(q["qid"])
            q["protocol"] = r["protocol"]["name"]
            out.append(q)
    return {"model": model, "editable": model == MODEL, "questions": out}


class Answer(BaseModel):
    qid: str
    answer: str
    note: str = ""
    who: str = ""


@app.post("/api/answer")
def answer(a: Answer):
    trial, cond = a.qid.split("|")[0], a.qid.split("|")[1]
    if cond != "agent_interactive":
        raise HTTPException(403, "experiment runs are read-only; answer in the interactive session")
    with db() as c:
        c.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?)",
                  (a.qid, MODEL, trial, cond, a.answer, a.note, a.who, time.time()))
    # re-run the agent policy with every human answer for this trial (cached perception: fast)
    with _lock:
        out = pipeline.run_condition(trial, cond, web_answers(MODEL, trial, cond))
    with db() as c:
        c.execute("INSERT INTO reruns(model, trial, condition, ts, recall, n_questions) VALUES (?,?,?,?,?,?)",
                  (MODEL, trial, cond, time.time(), out["metrics"]["recall"], out["metrics"]["questions"]))
    new_q = [q for q in out["questions"] if q.get("status") == "pending"]
    return {"ok": True, "metrics": {k: v for k, v in out["metrics"].items() if k != "per_gt"},
            "pending": len(new_q)}


@app.delete("/api/answer/{qid:path}")
def clear_answer(qid: str):
    trial, cond = qid.split("|")[0], qid.split("|")[1]
    with db() as c:
        c.execute("DELETE FROM answers WHERE qid=?", (qid,))
    with _lock:
        pipeline.run_condition(trial, cond, web_answers(MODEL, trial, cond))
    return {"ok": True}


@app.post("/api/reset/{trial}/{cond}")
def reset(trial: str, cond: str):
    """Start an interactive session over: drop every human answer for it and re-run."""
    with db() as c:
        c.execute("DELETE FROM answers WHERE model=? AND trial=? AND condition=?", (MODEL, trial, cond))
    with _lock:
        pipeline.run_condition(trial, cond, {})
    return {"ok": True}


@app.get("/docs/{name}")
def docs(name: str):
    p = ROOT / "docs" / name
    if not p.exists() or p.parent != ROOT / "docs":
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/prompts")
def prompts():
    """The prompts each module actually sends, read from the code (with a filled-in example)."""
    import dataclasses
    from labagent import baseline, perception, writer
    from labagent.agent import ANSWER_LATENCY, Params
    from labagent.hmm import D_MAX
    from labagent.protocols import COARSE_ACTIONS, PRECONDITIONS, load_protocol

    proto = load_protocol(4)
    checks = sorted({c for st in proto["steps"] for c in st["preconditions"]})
    fake = {"ego": [(28.0 + 0.57 * i, b"") for i in range(8)]}
    content = perception.build_prompt(proto, fake, 32.0, checks)
    user_lines = []
    for c in content:
        if c["type"] == "image_url":
            user_lines[-1] += "  [image 640×480]"
        else:
            user_lines.append(c["text"])
    perception_user = "\n".join(user_lines)

    ex_next = {"kind": "next_step", "step_index": 4,
               "preconditions": {"cap_closed": {"status": "confirmed"}, "rotor_balanced": {"status": "unknown"}}}
    ex_dev = {"kind": "deviation", "expected": ["pipetting"], "observed": "vortex",
              "technique": proto["steps"][3]["technique"]}
    ex_warn = {"kind": "warning", "step": "vortex", "text_hint": PRECONDITIONS["cap_closed"]["text"]}
    ex_done = {"kind": "done", "text_hint": proto["done_fact"]}
    sop = "\n".join(f"{x['index'] + 1}. {x['type']} — {x['technique']}" for x in proto["steps"][:3]) + "\n…"

    return {
        "model": MODEL,
        "example_protocol": proto["name"],
        "modules": [
            {"id": "perception", "name": "① Video → observation (Perception)", "file": "labagent/perception.py",
             "model": MODEL, "llm": True, "when": "every second, on the last 4 s of every view (8 frames / view)",
             "settings": {"temperature": 0.0, "max_tokens": 350, "output": "JSON, enforced by schema (vLLM structured outputs)"},
             "system": perception.SYSTEM, "user": perception_user,
             "schema": perception.schema(proto["step_types"], checks)},
            {"id": "state", "name": "② SOP → evidence state (State Tracking / Memory)", "file": "labagent/hmm.py + agent.py",
             "model": "no LLM — explicit-duration HMM (numpy) + precondition memory", "llm": False,
             "when": "every second, after each observation and each human answer",
             "settings": {"eps_skip": 0.03, "emission_temper": 0.8, "max_tracked_seconds_per_step": D_MAX,
                          "durations": "lognormal fit per step type, FineBio training split",
                          "emissions": "P(coarse_action | step), P(step_guess | step) counted on 8 training-split trials"},
             "memory": ["P(person is at SOP step k) for every k", "P(arrived by skipping a step)",
                        "which steps were cued, when, or skipped",
                        "every precondition: confirmed / conflict / unknown + source (video@t / human@t)",
                        "conditions a person confirmed once (e.g. rotor balanced)", "open questions"]},
            {"id": "policy", "name": "③ State → interrupt? (Policy)", "file": "labagent/agent.py",
             "model": "no LLM — rules on the state", "llm": False, "when": "every second",
             "settings": {**dataclasses.asdict(Params()), "answer_latency_s": ANSWER_LATENCY},
             "rules": [
                 "P(reached next step u) ≥ cue_thr (0.5) and ≥ confirm_hi (0.85) → speak the cue",
                 "cue_thr ≤ P < confirm_hi → speak it as a check: \"Starting X?\"; 'not yet' → retract and wait reconfirm_gap",
                 "P(skip) ≥ skip_ask_lo (0.15) → ask \"Did you do Y first?\"; without a person act only if P(skip) ≥ 0.5",
                 "P in [amb_lo, cue_thr) for amb_ticks seconds → ask \"Have you started X yet?\"",
                 "on a step longer than stall_factor × p90 → ask \"Are you still on X?\"",
                 "precondition: ≥2 'no' from video → warning; still unknown and critical → ask a person; 'no' → hold, hand over",
                 "an answer showing the agent was ahead → correction, roll back, re-cue later"],
             "question_templates": [
                 "Starting '{step}'?", "Have you started '{step}' yet?", "Are you still on '{step}'?",
                 "It looks like you moved on to '{next+1}'. Did you do '{next}' first?",
                 *[f"{k}: {v['ask']}  (ask_policy={v['ask_policy']})" for k, v in PRECONDITIONS.items()]]},
            {"id": "writer", "name": "④ Cue wording (Writer)", "file": "labagent/writer.py",
             "model": MODEL, "llm": True, "when": "only when ③ decides to speak a cue",
             "settings": {"temperature": 0.2, "max_tokens": 120, "input": "current frame + one of the prompts below"},
             "system": writer.SYSTEM,
             "user_examples": {"next_step": writer._prompt(ex_next, proto), "deviation": writer._prompt(ex_dev, proto),
                               "warning": writer._prompt(ex_warn, proto), "done": writer._prompt(ex_done, proto)}},
            {"id": "baseline", "name": "Baseline: VLM decides directly (no state)", "file": "labagent/baseline.py",
             "model": MODEL, "llm": True, "when": "every second (comparison condition only)",
             "settings": {"temperature": 0.0, "max_tokens": 200},
             "system": baseline.SYSTEM,
             "user": "[8 frames with timestamps]\nProtocol: " + proto["name"] + "\n" + sop +
                     "\n\nCues you already gave:\nt=1.0s [next_step] step 1: add_magnetic_beads\n\nCurrent time t=12.0s. Decide now.",
             "schema": baseline.schema(proto["step_types"])},
        ],
    }


CONTENT = pipeline.DATA / "content"


def _attach_cues(steps: list[dict], interrupts: list[dict]) -> None:
    """Give every step the assistant cue (FineBio interrupt label) that announces it."""
    for s in steps:
        s["assistant"] = []
    if not steps:
        return
    for it in interrupts:
        if it["kind"] == "done":
            steps[-1]["assistant"].append(it)
            continue
        cands = [s for s in steps if s["step"] == it["step"]] or steps
        best = min(cands, key=lambda s: abs(s["start_sec"] - it.get("best_time_sec", it["time_sec"])))
        best["assistant"].append(it)


_content_rows: dict[str, dict] = {}
INTERACTIVE = "agent_interactive"


def _content_trials() -> list[str]:
    """Trials shown on the content page: captioned and with an interactive agent session."""
    if not CONTENT.exists():
        return []
    return [p.stem for p in sorted(CONTENT.glob("*.json")) if (RUNS_ROOT / MODEL / p.stem / f"{INTERACTIVE}.json").exists()]


@app.on_event("startup")
def _warm_up():
    """Load perception, emission model and video handles so the first answer re-runs in well under a second."""
    def go():
        for t in _content_trials():
            with _lock:
                pipeline.run_condition(t, INTERACTIVE, web_answers(MODEL, t, INTERACTIVE))
    threading.Thread(target=go, daemon=True).start()


@app.get("/api/content")
def content_list():
    rows = []
    for trial in _content_trials():
        if trial not in _content_rows:
            r = json.loads((CONTENT / f"{trial}.json").read_text())
            _content_rows[trial] = {"trial": r["trial_id"], "protocol_id": r["protocol_id"],
                                    "protocol": r["protocol_name"], "n_steps": len(r["steps"]),
                                    "captioner": r.get("captioner_vlm")}
        run = load_run(MODEL, trial, INTERACTIVE)
        rows.append({**_content_rows[trial], "n_answered": len(web_answers(MODEL, trial, INTERACTIVE)),
                     "halted": run.get("halted")})
    return {"trials": rows, "model": MODEL}


@app.get("/api/content/{trial}")
def content_trial(trial: str):
    if trial not in _content_trials():
        raise HTTPException(404, "only trials with an interactive agent session are shown")
    r = json.loads((CONTENT / f"{trial}.json").read_text())
    gt = json.loads((pipeline.DATA / "annotations" / f"{trial}.json").read_text())
    _attach_cues(r["steps"], gt["interrupts"])
    r["edits"] = _edits(trial)
    return r


# Edit keys: "c:{step}:{caption|left_hand|right_hand|end_state|objects}" content fields,
# "o:{second}" = what the assistant says in that second, or SILENCE to keep it silent.
SILENCE = "<silence>"
def _edits(trial: str) -> dict[str, str]:
    with db() as c:
        return dict(c.execute("SELECT key, value FROM edits WHERE trial=?", (trial,)).fetchall())


class Edit(BaseModel):
    trial: str
    key: str
    value: str | None = None  # None reverts to the generated value


@app.post("/api/edits")
def save_edit(e: Edit):
    with db() as c:
        if e.value is None:
            c.execute("DELETE FROM edits WHERE trial=? AND key=?", (e.trial, e.key))
        else:
            c.execute("INSERT OR REPLACE INTO edits VALUES (?,?,?,?)", (e.trial, e.key, e.value, time.time()))
    return {"ok": True}


SPOKEN_KINDS = ("next_step", "deviation", "warning", "done", "retract", "correction", "escalate")


@app.get("/api/content/{trial}/export")
def export_trial(trial: str):
    """Per-step labels with every edit applied: content, and one output per second
    (assistant text / question / silence) up to where the agent has run."""
    r = content_trial(trial)
    ed = r.pop("edits")
    run = load_run(MODEL, trial, INTERACTIVE)
    wa = web_answers(MODEL, trial, INTERACTIVE)
    qmap = {q["qid"]: q for q in run["questions"]}
    starts = [s["start_sec"] for s in r["steps"]]
    seg = lambda t: max([i for i, s in enumerate(starts) if s <= t], default=0)
    halted = (run.get("halted") or {}).get("t")
    end = min(halted if halted is not None else float("inf"), r["steps"][-1]["end_sec"] + 2 - 0.01)
    seconds = [{"t": k, "said": [], "question": None} for k in range(int(end) + 1)]
    for e in run["events"]:
        k = int(e["t"] + 1e-6)
        if e["t"] > end + 0.05 or k >= len(seconds):
            continue
        if e["kind"] == "question" and seconds[k]["question"] is None:
            q = qmap.get(e.get("qid"), {})
            seconds[k]["question"] = {"text": e.get("text"), "options": q.get("options"),
                                      "answer": wa.get(e.get("qid")) or q.get("answer")}
        elif e["kind"] in SPOKEN_KINDS and e.get("text"):
            seconds[k]["said"].append(e)
    steps = [{k: s.get(k) for k in ("index", "step", "occurrence", "start_sec", "end_sec", "caption",
                                    "left_hand", "right_hand", "end_state", "objects")} | {"outputs": []}
             for s in r["steps"]]
    for i, s in enumerate(steps):
        for f in ("caption", "left_hand", "right_hand", "end_state"):
            s[f] = ed.get(f"c:{i}:{f}", s[f])
        if f"c:{i}:objects" in ed:
            s["objects"] = [x.strip() for x in ed[f"c:{i}:objects"].split(",") if x.strip()]
    for sec in seconds:
        k, gen = sec["t"], " ".join(e["text"] for e in sec["said"])
        edit = ed.get(f"o:{k}")
        text = gen if edit is None else ("" if edit == SILENCE else edit)
        out = {"t": k, "output": "assistant" if text else ("question" if sec["question"] else "silence"),
               "text": text or None, "edited": edit is not None}
        if sec["said"] and text == gen:
            out["kind"], out["label"] = sec["said"][0]["kind"], sec["said"][0].get("label")
        if sec["question"]:
            out["question"] = sec["question"]
        steps[seg(k)]["outputs"].append(out)
    return {"trial_id": trial, "protocol_name": r["protocol_name"], "agent_halted_at": halted,
            "n_edits": len(ed), "steps": steps}


# ------------------------------------------------------------------ annotation demos
# A demo = synchronized videos + protocol (scripts/make_demo.py); labels are written next to it.
DEMOS = Path(os.environ.get("LABAGENT_DEMOS", ROOT / "demos"))


def _demo_dir(demo: str) -> Path:
    d = DEMOS / demo
    if d.parent != DEMOS or not (d / "demo.json").exists():
        raise HTTPException(404, "no such demo")
    return d


def _labels(d: Path) -> dict:
    p = d / "labels.json"
    return json.loads(p.read_text()) if p.exists() else {"segments": [], "outputs": {}}


@app.get("/api/demos")
def demos():
    out = []
    for p in sorted(DEMOS.glob("*/demo.json")) if DEMOS.exists() else []:
        m, lab = json.loads(p.read_text()), _labels(p.parent)
        out.append({"id": m["id"], "title": m["title"], "protocol": m["protocol"]["name"],
                    "n_steps": len(m["protocol"]["steps"]), "duration": m["duration"],
                    "views": [v["name"] for v in m["views"]], "n_segments": len(lab["segments"]),
                    "n_outputs": len(lab["outputs"]), "updated": lab.get("updated")})
    return {"demos": out}


@app.get("/api/demo/{demo}")
def demo(demo: str):
    d = _demo_dir(demo)
    return json.loads((d / "demo.json").read_text()) | {"labels": _labels(d)}


@app.put("/api/demo/{demo}/labels")
def save_labels(demo: str, labels: dict):
    d = _demo_dir(demo)
    labels["updated"] = time.time()
    with _lock:
        p = d / "labels.json"
        if p.exists():
            (d / "labels.prev.json").write_text(p.read_text())
        tmp = d / "labels.json.tmp"
        tmp.write_text(json.dumps(labels, indent=1, ensure_ascii=False))
        tmp.replace(p)
    return {"ok": True, "updated": labels["updated"]}


@app.get("/api/demo/{demo}/export")
def export_demo(demo: str):
    """Protocol steps with their annotated time span and content, plus one output per second."""
    m = json.loads((_demo_dir(demo) / "demo.json").read_text())
    lab = _labels(_demo_dir(demo))
    segs = sorted(lab["segments"], key=lambda s: s["start"])
    step_at = lambda t: next((s for s in segs if s["start"] <= t < s["end"]), None)
    seconds = []
    for k in range(int(m["duration"]) + 1):
        o, s = lab["outputs"].get(str(k)), step_at(k)
        seconds.append({"t": k, "step": None if s is None else s["step"],
                        "output": o["type"] if o else "silence", **({k2: v for k2, v in o.items() if k2 != "type"} if o else {})})
    return {"demo": demo, "title": m["title"], "protocol": m["protocol"],
            "sync": [{"view": v["name"], "file": v["file"], "starts_at_sec": v["offset"],
                      "ends_at_sec": round(v["offset"] + m["duration"], 2)} for v in m["views"]],
            "duration": m["duration"],
            "segments": [s | {"step_text": m["protocol"]["steps"][s["step"]]} for s in segs],
            "seconds": seconds, "updated": lab.get("updated")}


@app.get("/demo_video/{demo}/{file}")
def demo_video(demo: str, file: str):
    d = _demo_dir(demo)
    names = {v["file"] for v in json.loads((d / "demo.json").read_text())["views"]}
    if file not in names:
        raise HTTPException(404)
    return FileResponse(d / file, media_type="video/mp4")


@app.get("/content_thumb/{trial}/{step}/{k}.jpg")
def content_thumb(trial: str, step: int, k: int, t: float = 0.0):
    p = CONTENT / "thumbs" / trial / f"{step:03d}_{k}.jpg"
    if p.exists():
        return FileResponse(p, media_type="image/jpeg")
    return frame(trial, t)


@app.get("/video/{trial}.mp4")
def video(trial: str):
    p = pipeline.DATA / "videos" / f"{trial}.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


_caps: dict[str, cv2.VideoCapture] = {}


@app.get("/frame/{trial}/{t}.jpg")
def frame(trial: str, t: float):
    p = pipeline.DATA / "videos" / f"{trial}.mp4"
    if not p.exists():
        raise HTTPException(404)
    with _lock:
        cap = _caps.get(trial) or cv2.VideoCapture(str(p))
        _caps[trial] = cap
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, img = cap.read()
    if not ok:
        raise HTTPException(404)
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), media_type="image/jpeg")
