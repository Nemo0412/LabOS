"""Glue: configure a trial, run perception / baseline / agent conditions, write runs/."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from . import baseline, perception
from .agent import Agent, CombinedHuman, OracleHuman
from .hmm import EmissionModel
from .evaluate import evaluate
from .protocols import duration_stats, load_protocol
from .video import MultiView
from .writer import write_texts

DATA = Path(os.environ.get("LABAGENT_DATA", "/home/ubuntu/finebio_data"))
ROOT = Path(__file__).resolve().parent.parent
from .vlm import MODEL
RUNS = ROOT / "runs" / MODEL

CONDITIONS = {
    "vlm_direct": "VLM decides directly from video + SOP (no evidence state, questions not answered)",
    "agent_noask": "Evidence-state agent, never asks: acts on the best visual guess",
    "agent_ask": "Evidence-state agent, asks when the decision depends on something vision cannot settle "
                 "(step questions answered by a GT-simulated operator, precondition questions by the website human)",
    "agent_interactive": "Same agent, every question goes to a person on the website; generation stops at the first "
                         "unanswered question and continues after the answer",
}
EXPERIMENT_CONDITIONS = ["vlm_direct", "agent_noask", "agent_ask"]


def trial_config(trial_id: str, extra_views: dict[str, str] | None = None) -> dict:
    gt = json.loads((DATA / "annotations" / f"{trial_id}.json").read_text())
    views = {"ego": DATA / "videos" / f"{trial_id}.mp4"}
    for k, v in (extra_views or {}).items():  # third-person / other cameras, if available
        views[k] = Path(v)
    return {"trial": trial_id, "gt": gt, "protocol": load_protocol(gt["protocol_id"]), "views": views}


def _stats(exclude: set[str]) -> dict:
    p = RUNS / "duration_stats.json"
    if not p.exists():
        val = {json.loads(l)["trial_id"] for l in (DATA / "splits" / "val.jsonl").read_text().splitlines()}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(duration_stats(DATA / "annotations", val | exclude), indent=1))
    return json.loads(p.read_text())


_MV: dict[str, MultiView] = {}


def mv_of(cfg) -> MultiView:
    if cfg["trial"] not in _MV:
        _MV[cfg["trial"]] = MultiView(cfg["views"])
    return _MV[cfg["trial"]]


def video_duration(cfg) -> float:
    import cv2
    cap = cv2.VideoCapture(str(cfg["views"]["ego"]))
    d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return round(d, 2)


def observations(cfg) -> list[dict]:
    path = RUNS / cfg["trial"] / "observations.jsonl"
    if path.exists():
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return asyncio.run(perception.observe_trial(cfg["protocol"], mv_of(cfg), path))


CALIBRATION = ["P01_01_01", "P02_01_01", "P04_01_01", "P08_01_01",
               "P01_04_02", "P02_04_01", "P06_04_01", "P09_04_01"]  # training split only


def gt_type_at(gt: dict, t: float) -> str:
    ev = sorted([i for i in gt["interrupts"] if i["kind"] != "done"], key=lambda i: i["best_time_sec"])
    return [e["step"] for e in ev if e["best_time_sec"] <= t][-1] if ev and ev[0]["best_time_sec"] <= t else ev[0]["step"]


def emission_model() -> EmissionModel:
    path = RUNS / "emission.json"
    if path.exists():
        return EmissionModel.load(path)
    pairs = []
    for tr in CALIBRATION:
        cfg = trial_config(tr)
        for o in observations(cfg):
            pairs.append((gt_type_at(cfg["gt"], o["t"]), o))
    em = EmissionModel.fit(pairs)
    em.save(path)
    return em


def run_baseline(cfg) -> dict:
    path = RUNS / cfg["trial"] / "vlm_direct.raw.json"
    if not path.exists():
        res = asyncio.run(baseline.run_trial(cfg["protocol"], mv_of(cfg)))
        path.write_text(json.dumps(res, indent=1))
    return json.loads(path.read_text())


def finalize(cfg, cond: str, res: dict, with_video: bool = True) -> dict:
    res["events"].sort(key=lambda e: e["t"])
    asyncio.run(write_texts(cfg["trial"], cfg["protocol"], res["events"], mv_of(cfg) if with_video else None,
                            RUNS / "text_cache.json"))
    out = {
        "trial": cfg["trial"], "condition": cond, "condition_desc": CONDITIONS[cond],
        "protocol": {"id": cfg["protocol"]["protocol_id"], "name": cfg["protocol"]["name"],
                     "steps": [s["type"] for s in cfg["protocol"]["steps"]]},
        "views": list(cfg["views"]),
        "events": res["events"], "questions": res["questions"],
        "metrics": evaluate(res["events"], cfg["gt"]),
        "gt": cfg["gt"]["interrupts"],
        "halted": res.get("halted"),
        "trace": res.get("trace", []),
    }
    q = res["questions"]
    out["metrics"]["questions"] = len(q)
    out["metrics"]["questions_by_kind"] = {k: sum(1 for x in q if x["kind"] == k) for k in sorted({x["kind"] for x in q})}
    out["metrics"]["questions_pending"] = sum(1 for x in q if x.get("status") == "pending")
    (RUNS / cfg["trial"]).mkdir(parents=True, exist_ok=True)
    (RUNS / cfg["trial"] / f"{cond}.json").write_text(json.dumps(out, indent=1))
    return out


def run_condition(trial_id: str, cond: str, web_answers: dict[str, str] | None = None) -> dict:
    cfg = trial_config(trial_id)
    if cond == "vlm_direct":
        return finalize(cfg, cond, run_baseline(cfg))
    obs = observations(cfg)
    stats = _stats({trial_id})
    em = emission_model()
    if cond == "agent_noask":
        agent = Agent(cfg["protocol"], stats, em, mode="noask", trial_id=trial_id, condition=cond)
    elif cond == "agent_interactive":
        agent = Agent(cfg["protocol"], stats, em, mode="ask", human=CombinedHuman(web_answers or {}, None),
                      trial_id=trial_id, condition=cond, halt_on_unanswered=True)
    else:
        human = CombinedHuman(web_answers or {}, OracleHuman(cfg["gt"], [s["type"] for s in cfg["protocol"]["steps"]]))
        agent = Agent(cfg["protocol"], stats, em, mode="ask", human=human, trial_id=trial_id, condition=cond)
    return finalize(cfg, cond, agent.run(obs, end_t=video_duration(cfg)))
