"""Online metrics against the FineBio interrupt windows.

A spoken cue (next_step / deviation / done) is a hit for a GT interrupt if it is
inside [window_start, window_end] and names the same step (deviation: same
observed step; done: kind done). Every GT interrupt matches at most one cue.
"""
from __future__ import annotations

SPOKEN = ("next_step", "deviation", "done", "warning")


def evaluate(events: list[dict], gt: dict, tol: float = 0.0) -> dict:
    gts = sorted(gt["interrupts"], key=lambda i: i["best_time_sec"])
    cues = sorted([e for e in events if e["kind"] in SPOKEN], key=lambda e: e["t"])
    used_gt, hit_cue, delays, per_gt = set(), set(), [], []
    for c in cues:
        c["hit"] = False
        c.pop("gt_index", None)
    timing_only = 0
    for gi, g in enumerate(gts):
        ws, we = g["window_start_sec"] - tol, g["window_end_sec"] + tol
        cand = [ci for ci, c in enumerate(cues) if ci not in hit_cue and ws <= c["t"] <= we and _same(c, g)]
        if any(ws <= c["t"] <= we for c in cues):
            timing_only += 1
        if cand:
            ci = cand[0]
            hit_cue.add(ci)
            cues[ci]["hit"] = True
            cues[ci]["gt_index"] = gi
            used_gt.add(gi)
            delays.append(cues[ci]["t"] - g["best_time_sec"])
            per_gt.append({"gt": gi, "hit": True, "cue_t": cues[ci]["t"], "delay": round(cues[ci]["t"] - g["best_time_sec"], 2)})
        else:
            near = [c for c in cues if _same(c, g)]
            nt = min(near, key=lambda c: abs(c["t"] - g["best_time_sec"]))["t"] if near else None
            per_gt.append({"gt": gi, "hit": False, "nearest_same_step_cue_t": nt})
    n_gt, n_cue = len(gts), len(cues)
    hits = len(used_gt)
    # a cue is "useless" if it matched no GT window
    useless = n_cue - len(hit_cue)
    ordered = {(e.get("step_index")) for e in events if e["kind"] == "next_step" and e.get("step_index") is not None}
    by_kind = {}
    for kind in ("next_step", "deviation", "done"):
        idx = [i for i, g in enumerate(gts) if g["kind"] == kind]
        by_kind[kind] = {"n": len(idx), "hit": sum(1 for i in idx if per_gt[i]["hit"])}
    dur = max(1.0, gts[-1]["window_end_sec"])
    # a confirm-cue answered "yes" IS the cue (one utterance): do not count it twice
    confirmed = sum(1 for e in events if e["kind"] in ("next_step", "deviation") and e.get("confirmed"))
    n_q = sum(1 for e in events if e["kind"] in ("question", "correction", "retract")) - confirmed
    return {
        "n_gt": n_gt, "n_cues": n_cue, "hits": hits,
        "recall": round(hits / n_gt, 3) if n_gt else 0.0,
        "precision": round(len(hit_cue) / n_cue, 3) if n_cue else 0.0,
        "timing_recall": round(timing_only / n_gt, 3) if n_gt else 0.0,
        "useless_cues": useless,
        "useless_per_min": round(60 * useless / dur, 2),
        "interruptions": n_cue + n_q,
        "extra_utterances": n_q,
        "non_hit_interruptions": useless + n_q,
        "mean_delay": round(sum(delays) / len(delays), 2) if delays else None,
        "by_kind": by_kind,
        "per_gt": per_gt,
    }


def _same(c: dict, g: dict) -> bool:
    if g["kind"] == "done":
        return c["kind"] == "done"
    if g["kind"] == "deviation":
        return c["kind"] == "deviation" and c.get("step") == g["step"]
    return c["kind"] in ("next_step",) and c.get("step") == g["step"]
