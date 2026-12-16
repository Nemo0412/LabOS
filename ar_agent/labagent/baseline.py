"""Baseline: video + SOP, the VLM decides directly at every tick whether to speak.
No explicit evidence state. Same causal clips and stride as the agent."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .video import MultiView, b64
from .vlm import chat_json

SYSTEM = """You are a proactive AR assistant for a person doing a molecular-biology protocol.
You see the last few seconds of their first-person video and the approved protocol.
Decide whether to speak RIGHT NOW. Most of the time the right answer is to stay silent (speak=false).
Speak only when:
 - the person has visibly finished the step you last announced and is about to start / has just started the
   NEXT protocol step (kind=next_step). Announce only the single next step after the last one you announced,
   never several steps ahead, and never a step whose predecessor is still in progress;
 - they are clearly doing something the protocol does not call for at this point (kind=deviation);
 - the whole protocol is finished (kind=done).
Never repeat a cue you already gave.
ask_human: if something that matters for the next instruction cannot be seen, a short question for the person;
otherwise an empty string "". Do not ask small talk.
Reply with one JSON object only."""


def schema(step_types: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "speak": {"type": "boolean"},
            "kind": {"type": "string", "enum": ["next_step", "deviation", "done", "none"]},
            "step": {"type": "string", "enum": step_types + ["none"]},
            "step_number": {"type": "integer"},
            "text": {"type": "string"},
            "ask_human": {"type": "string"},
        },
        "required": ["speak", "kind", "step", "step_number", "text", "ask_human"],
    }


async def run_trial(protocol: dict, mv: MultiView, stride: float = 1.0, span: float = 4.0, n: int = 8) -> dict:
    sop = "\n".join(f"{s['index'] + 1}. {s['type']} — {s['technique']}" for s in protocol["steps"])
    sch = schema(protocol["step_types"])
    said: list[dict] = []
    events, questions = [], []
    t = stride
    while t <= mv.duration:
        clips = mv.clip(t, span, n)
        content = []
        for view, frames in clips.items():
            content.append({"type": "text", "text": f"View '{view}':"})
            for ts, jpg in frames:
                content += [{"type": "text", "text": f"t={ts:.1f}s"}, {"type": "image_url", "image_url": {"url": b64(jpg)}}]
        hist = "\n".join(f"t={e['t']:.1f}s [{e['kind']}] step {e.get('step_number')}: {e['step']}" for e in said[-12:]) or "(nothing yet)"
        content.append({"type": "text", "text": f"Protocol: {protocol['name']}\n{sop}\n\nCues you already gave:\n{hist}\n\nCurrent time t={t:.1f}s. Decide now."})
        o = await chat_json(SYSTEM, content, sch, max_tokens=200)
        if o.get("speak") and o.get("kind") in ("next_step", "deviation", "done"):
            ev = {"t": round(t, 2), "kind": o["kind"], "step": o.get("step"), "step_number": o.get("step_number"),
                  "text": o.get("text", ""), "trigger": "vlm-direct", "evidence": None}
            said.append(ev)
            events.append(ev)
        ah = (o.get("ask_human") or "").strip()
        if ah and ah.lower().strip(" .") not in ("none", "n/a", "no", "null") and "anything else" not in ah.lower():
            qid = f"{len(questions)}@{t:.1f}"
            questions.append({"qid": qid, "t": round(t, 2), "kind": "vlm_question", "text": o["ask_human"].strip(),
                              "status": "unanswered"})
            events.append({"t": round(t, 2), "kind": "question", "text": o["ask_human"].strip(), "qid": qid, "trigger": "vlm-direct"})
        t = round(t + stride, 3)
    return {"events": events, "questions": questions}
