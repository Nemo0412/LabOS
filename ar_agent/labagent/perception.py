"""Module 1: video -> step & state observation.

At each decision time t the VLM sees only the last `span` seconds of every view
(never the future) and reports what is visibly happening, using reagent-agnostic
coarse actions plus a guess of the SOP step type, evidence, and yes/no/unclear
answers to the protocol's visual precondition checks. Observations do not depend
on the agent's internal state, so all ticks of a trial can be computed in one
batch and the policy (agent.py) replayed cheaply under different conditions.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .protocols import COARSE_ACTIONS, PRECONDITIONS
from .video import MultiView, b64
from .vlm import chat_json, gather_limited

SYSTEM = """You are the perception module of a lab-bench AR assistant.
You watch short first-person (and possibly third-person) clips of a molecular-biology protocol.
Report ONLY what is visible in the frames. Reagent identity (which liquid) is usually not
visible; do not guess it from the protocol, put it in "unclear" instead.
Reply with one JSON object only."""


def schema(step_types: list[str], checks: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "coarse_action": {"type": "string", "enum": list(COARSE_ACTIONS)},
            "coarse_confidence": {"type": "number"},
            "step_guess": {"type": "string", "enum": step_types + ["none"]},
            "step_confidence": {"type": "number"},
            "phase": {"type": "string", "enum": ["starting", "in_progress", "finishing", "between_steps"]},
            "objects": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "evidence": {"type": "string"},
            "unclear": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
            "checks": {
                "type": "object",
                "properties": {c: {"type": "string", "enum": ["yes", "no", "unclear", "n/a"]} for c in checks},
                "required": checks,
            },
        },
        "required": ["coarse_action", "coarse_confidence", "step_guess", "step_confidence", "phase",
                     "objects", "evidence", "unclear", "checks"],
    }


def build_prompt(protocol: dict, clips: dict, t: float, checks: list[str]) -> list[dict]:
    content: list[dict] = []
    for view, frames in clips.items():
        content.append({"type": "text", "text": f"View '{view}':"})
        for ts, jpg in frames:
            content.append({"type": "text", "text": f"t={ts:.1f}s"})
            content.append({"type": "image_url", "image_url": {"url": b64(jpg)}})
    coarse = "\n".join(f"- {k}: {v}" for k, v in COARSE_ACTIONS.items())
    steps = ", ".join(protocol["step_types"])
    chk = "\n".join(f"- {c}: {PRECONDITIONS[c]['visual']}" for c in checks)
    content.append({"type": "text", "text": f"""Current time t={t:.1f}s. Protocol: {protocol['name']}.
Describe the action in the LAST 1-2 seconds of the clip.

coarse_action (pick one):
{coarse}

step_guess: which protocol step type this is most likely part of (or "none"): {steps}

phase: whether that action is starting, in progress, finishing, or the person is between steps.
objects: objects in or near the hands. evidence: one short sentence citing what you see and at which t.
unclear: facts that matter but cannot be seen (e.g. which reagent, whether a tip is fresh).
checks (yes / no / unclear / n/a if not applicable right now):
{chk}
Confidences are 0..1."""})
    return content


async def observe_trial(protocol: dict, mv: MultiView, out_path: Path, stride: float = 1.0,
                        span: float = 4.0, n_frames: int = 8, concurrency: int = 48) -> list[dict]:
    checks = sorted({c for s in protocol["steps"] for c in s["preconditions"]}) or ["cap_closed"]
    sch = schema(protocol["step_types"], checks)
    times = [round(stride * k, 2) for k in range(1, int(mv.duration / stride) + 1)]
    done: dict[float, dict] = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            o = json.loads(line)
            if "_parse_error" not in o:
                done[o["t"]] = o
    todo = [t for t in times if t not in done]

    async def one(t: float) -> dict:
        clips = mv.clip(t, span, n_frames)
        o = await chat_json(SYSTEM, build_prompt(protocol, clips, t, checks), sch, max_tokens=350)
        o["t"] = t
        o["frames"] = {v: [round(ts, 2) for ts, _ in fr] for v, fr in clips.items()}
        return o

    res = await gather_limited([one(t) for t in todo], concurrency)
    for o in res:
        done[o["t"]] = o
    obs = [done[t] for t in times if t in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(o) for o in obs) + "\n")
    return obs


def run(protocol: dict, views: dict[str, Path], out_path: Path, **kw) -> list[dict]:
    mv = MultiView(views)
    return asyncio.run(observe_trial(protocol, mv, out_path, **kw))
