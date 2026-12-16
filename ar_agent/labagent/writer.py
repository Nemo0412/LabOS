"""Turns agent decisions into the spoken AR cue text (VLM, grounded on the
current frame + SOP technique note). Cached so re-running the policy after a
human answer only generates text for cues that are new."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .protocols import PRECONDITIONS
from .video import MultiView, b64
from .vlm import chat_json, gather_limited

SYSTEM = """You write the spoken cue of a lab-bench AR assistant, heard through an earpiece.
English, one or two short sentences. Name the step/reagent and the single most important handling constraint.
Do not invent volumes, times, speeds or temperatures. Do not mention that you are an AI.
Reply as JSON: {"text": "..."}"""

SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


def _prompt(ev: dict, protocol: dict) -> str:
    k = ev["kind"]
    if k == "next_step":
        s = protocol["steps"][ev["step_index"]]
        occ = f" This is occurrence {s['occurrence']} of {s['n_occurrences']} of this step; say which one." if s["n_occurrences"] > 1 else ""
        unk = [PRECONDITIONS[p]["text"] for p, v in (ev.get("preconditions") or {}).items() if v["status"] != "confirmed"]
        pre = f" Before it, the person must make sure: {'; '.join(unk)}." if unk else ""
        return f"Next step: {s['type']}. Technique note: {s['technique']}{occ}{pre} Tell the person what to do now."
    if k == "deviation":
        exp = ", ".join(ev.get("expected") or [])
        return (f"The protocol expects '{exp}' next, but the person appears to be doing '{ev.get('observed')}'. "
                f"Point out the difference politely and say what the protocol requires. Technique note for what they are doing: {ev.get('technique', '')}")
    if k == "warning":
        return f"Video evidence conflicts with a requirement before step '{ev['step']}': '{ev.get('text_hint')}'. Ask them to fix it before continuing."
    if k == "done":
        return f"The protocol '{protocol['name']}' is finished. Closing fact: {ev.get('text_hint')}"
    return ""


def key(trial: str, ev: dict) -> str:
    raw = json.dumps([trial, ev["kind"], ev.get("step_index"), ev.get("expected"), ev.get("observed"),
                      ev.get("precondition"), sorted((ev.get("preconditions") or {}).keys()),
                      [v["status"] for v in (ev.get("preconditions") or {}).values()]], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


async def write_texts(trial: str, protocol: dict, events: list[dict], mv: MultiView | None, cache_path: Path) -> None:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = []
    for ev in events:
        if ev["kind"] not in ("next_step", "deviation", "warning", "done") or ev.get("text"):
            continue
        kk = key(trial, ev)
        if kk in cache:
            ev["text"] = cache[kk]
        else:
            todo.append((kk, ev))

    async def one(kk, ev):
        content = []
        if mv is not None:
            view = next(iter(mv.views))
            content.append({"type": "image_url", "image_url": {"url": b64(mv.frame(view, ev["t"]))}})
        content.append({"type": "text", "text": _prompt(ev, protocol)})
        o = await chat_json(SYSTEM, content, SCHEMA, max_tokens=120, temperature=0.2)
        return kk, ev, (o.get("text") or "").strip()

    for kk, ev, txt in await gather_limited([one(kk, ev) for kk, ev in todo], 32):
        ev["text"] = txt
        cache[kk] = txt
    cache_path.write_text(json.dumps(cache, indent=0))
