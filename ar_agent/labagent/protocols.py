"""Module 2 input: approved SOPs as steps + a few key preconditions.

Step order, technique notes and end-of-protocol facts are read from the FineBio
annotation script (_finebio_ref.py) so the agent's SOP is the same one the
dataset labels were written from. Visual descriptions, coarse-action
compatibility and preconditions are added here.
"""
from __future__ import annotations

import ast
import json
import statistics
from collections import defaultdict
from pathlib import Path

_REF = Path(__file__).with_name("_finebio_ref.py")


def _literals(names: set[str]) -> dict:
    tree = ast.parse(_REF.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in names:
                out[t.id] = ast.literal_eval(node.value)
    return out


_L = _literals({"PROTOCOL_NAMES", "CANONICAL", "TECHNIQUE", "DONE_FACT"})
PROTOCOL_NAMES: dict[int, str] = _L["PROTOCOL_NAMES"]
CANONICAL: dict[int, list[str]] = _L["CANONICAL"]
TECHNIQUE: dict[str, str] = _L["TECHNIQUE"]
DONE_FACT: dict[int, str] = _L["DONE_FACT"]

# Coarse, reagent-agnostic actions the VLM can actually see. Reagent identity
# (PBS vs medium vs lysis buffer) is usually NOT visible; the SOP order supplies it.
COARSE_ACTIONS = {
    "pipette_at_plate": "pipette tip at / inside a well of the cell-culture plate (drawing or dispensing, either)",
    "pipette_at_reagent": "pipette tip inside a reagent bottle or stock tube (taking reagent)",
    "pipette_at_tube": "pipette tip at / inside a microtube, spin column or PCR strip (dispensing, drawing or mixing)",
    "holding_plate": "both hands holding, tilting or rocking the cell-culture plate, no pipette in it",
    "vortex": "pressing a tube or strip on a vortex mixer",
    "centrifuge": "putting tubes into / taking them out of a small centrifuge, or closing / opening its lid",
    "magnetic_rack": "placing a tube into / taking it from a magnetic stand",
    "close_caps": "pressing tube or strip caps closed",
    "pcr_machine": "opening the thermal cycler or seating strips in its block",
    "discard_liquid": "emptying a collection tube into waste",
    "move_column": "lifting a spin column out and inserting it into a new tube, or discarding a column",
    "change_tip": "attaching a new tip or ejecting a used tip",
    "idle_or_reaching": "no protocol action: reaching, looking around, writing, waiting",
}

_ADD = ["pipette_at_reagent", "pipette_at_tube", "change_tip"]
_PCR = ["pipette_at_reagent", "pipette_at_tube", "change_tip"]
# Which coarse actions are compatible with each FineBio step type.
COMPAT = {
    "remove_culture_medium": ["pipette_at_plate", "holding_plate"],
    "add_pbs": ["pipette_at_reagent", "pipette_at_plate"],
    "shake_plate": ["holding_plate"],
    "aspirate_pbs": ["pipette_at_plate", "holding_plate"],
    "add_cell_lystate": ["pipette_at_reagent", "pipette_at_plate"],
    "transfer_cell_lystate_to_tube": ["pipette_at_plate", "pipette_at_tube", "holding_plate"],
    "spindown": ["centrifuge"],
    "aspirate_supernatant": ["pipette_at_tube", "change_tip"],
    "add_magnetic_beads": _ADD,
    "pipetting": ["pipette_at_tube"],
    "vortex": ["vortex"],
    "place_in_magnetic_rack": ["magnetic_rack"],
    "add_wash_buffer": _ADD,
    "add_70pct_ethanol": _ADD,
    "add_sterile_water": _ADD,
    "transfer_supernatant_to_empty_tube": ["pipette_at_tube", "magnetic_rack"],
    "transfer_sample_to_8_tube_stripes": _PCR,
    "transfer_pcrmix_to_8_tube_stripes": _PCR,
    "transfer_forward_primer_to_8_tube_stripes": _PCR,
    "transfer_reverse_primer_to_8_tube_stripes": _PCR,
    "transfer_template_dna_to_8_tube_stripes": _PCR,
    "transfer_water_to_8_tube_stripes": _PCR,
    "close_8_tube_stripes_lid": ["close_caps"],
    "vortex_8_tube_stripes": ["vortex"],
    "spindown_8_tube_stripes": ["centrifuge"],
    "load_8_tube_stripes_to_pcr_machine": ["pcr_machine"],
    "add_binding_buffer": _ADD,
    "transfer_sample_tube_to_spin_column_tube": ["pipette_at_tube"],
    "dispense_solution": ["discard_liquid"],
    "detach_spin_column_and_insert_to_new_tube": ["move_column"],
    "add_extract": _ADD,
    "dispense_spin_column": ["move_column", "discard_liquid"],
}

# Key preconditions. status per occurrence: confirmed / conflict / unknown.
#   visual: question the perception VLM answers each tick (yes / no / unclear)
#   ask:    question for a human when the status is still unknown at decision time
#   ask_policy: "never" (just mention it in the cue), "once" (one human confirmation
#               covers the trial), "each" (every occurrence)
PRECONDITIONS = {
    "cap_closed": {
        "text": "Tube / strip caps are fully closed",
        "visual": "Are the caps of the tube(s) being handled fully closed?",
        "ask": "Are the tube caps fully closed?",
        "ask_policy": "never",
    },
    "rotor_balanced": {
        "text": "Centrifuge rotor is balanced with a tube of equal volume opposite",
        "visual": "Is a second (balance) tube visibly placed opposite in the centrifuge rotor?",
        "ask": "Before spinning: is there a balance tube of equal volume opposite yours in the rotor?",
        "ask_policy": "once",
    },
    "supernatant_clear": {
        "text": "Beads have pelleted on the magnet and the supernatant is clear",
        "visual": "Is the liquid in the tube on the magnet clear (not brown / cloudy)?",
        "ask": "Is the supernatant clear (beads pelleted on the magnet wall) before you aspirate?",
        "ask_policy": "each",
    },
    "rotor_stopped": {
        "text": "Centrifuge rotor has fully stopped before the lid is opened",
        "visual": "Is the centrifuge lid open with the rotor stationary?",
        "ask": "Has the rotor fully stopped?",
        "ask_policy": "never",
    },
    "strip_caps_closed": {
        "text": "Every cap of the 8-tube strip is pressed shut",
        "visual": "Are all caps of the 8-tube PCR strip pressed shut?",
        "ask": "Are all 8 strip caps pressed shut before loading?",
        "ask_policy": "once",
    },
}

STEP_PRECONDITIONS = {
    "spindown": ["cap_closed", "rotor_balanced"],
    "spindown_8_tube_stripes": ["strip_caps_closed", "rotor_balanced"],
    "vortex": ["cap_closed"],
    "vortex_8_tube_stripes": ["strip_caps_closed"],
    "load_8_tube_stripes_to_pcr_machine": ["strip_caps_closed"],
}


def step_preconditions(protocol_id: int, steps: list[str], index: int) -> list[str]:
    step = steps[index]
    pre = list(STEP_PRECONDITIONS.get(step, []))
    if step == "aspirate_supernatant":
        prev = steps[index - 1] if index > 0 else ""
        pre.append("supernatant_clear" if prev == "place_in_magnetic_rack" else "rotor_stopped")
    return pre


def load_protocol(protocol_id: int) -> dict:
    steps = CANONICAL[protocol_id]
    seen: dict[str, int] = defaultdict(int)
    out = []
    for i, s in enumerate(steps):
        seen[s] += 1
        out.append({
            "index": i,
            "type": s,
            "occurrence": seen[s],
            "n_occurrences": steps.count(s),
            "technique": TECHNIQUE.get(s, ""),
            "compat": COMPAT.get(s, []),
            "preconditions": step_preconditions(protocol_id, steps, i),
        })
    return {
        "protocol_id": protocol_id,
        "name": PROTOCOL_NAMES[protocol_id],
        "steps": out,
        "step_types": sorted(set(steps)),
        "done_fact": DONE_FACT[protocol_id],
    }


def duration_stats(annotation_dir: Path, exclude: set[str]) -> dict[str, dict]:
    """Per step type: p10 / p50 / p90 of (next cue time - this cue time), from training trials."""
    d = defaultdict(list)
    for p in sorted(annotation_dir.glob("*.json")):
        a = json.loads(p.read_text())
        if a["trial_id"] in exclude:
            continue
        ints = [i for i in a["interrupts"] if i["kind"] != "done"] + [i for i in a["interrupts"] if i["kind"] == "done"]
        ints.sort(key=lambda i: i["best_time_sec"])
        for cur, nxt in zip(ints, ints[1:]):
            if cur["kind"] == "done":
                continue
            d[cur["step"]].append(nxt["best_time_sec"] - cur["best_time_sec"])
    out = {}
    for k, v in d.items():
        v = sorted(v)
        q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
        out[k] = {"p10": q(0.1), "p50": statistics.median(v), "p90": q(0.9), "n": len(v),
                  "durs": [round(x, 2) for x in v]}
    return out
