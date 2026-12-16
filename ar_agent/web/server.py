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
    r["editable"] = model == MODEL and cond in ("agent_ask", "agent_interactive")
    return r


@app.get("/api/questions")
def questions(model: str | None = None):
    model = model or MODEL
    out = []
    mdir = RUNS_ROOT / model
    if not mdir.exists():
        return {"model": model, "questions": []}
    for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
      for cond in ("agent_interactive", "agent_ask"):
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
