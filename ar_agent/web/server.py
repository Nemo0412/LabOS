"""LabAgent website: collect human answers to the agent's questions and show
the final AR assistant output next to the video.

Run:  .venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import json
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


@app.get("/api/content")
def content_list():
    rows = []
    for p in sorted(CONTENT.glob("*.json")) if CONTENT.exists() else []:
        if p.stem not in _content_rows:
            r = json.loads(p.read_text())
            _content_rows[p.stem] = {"trial": r["trial_id"], "protocol_id": r["protocol_id"],
                                     "protocol": r["protocol_name"], "n_steps": len(r["steps"]),
                                     "captioner": r.get("captioner_vlm")}
        rows.append(_content_rows[p.stem])
    total = len(list((pipeline.DATA / "annotations").glob("*.json")))
    return {"trials": rows, "total_trials": total}


@app.get("/api/content/{trial}")
def content_trial(trial: str):
    p = CONTENT / f"{trial}.json"
    if not p.exists():
        raise HTTPException(404, "no content captions for this trial yet")
    r = json.loads(p.read_text())
    gt = json.loads((pipeline.DATA / "annotations" / f"{trial}.json").read_text())
    _attach_cues(r["steps"], gt["interrupts"])
    return r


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
