# LabAgent — when should a lab AR assistant speak, and when should it ask?

![architecture](docs/architecture.png)

Input: FineBio video (one or more views) + the approved protocol (SOP).
Output: an online timeline of AR assistant events — **when** to speak, **what** to say — and a
**question to a person** whenever the right decision depends on something the video cannot settle.
A website collects the answers and shows the final assistant output on the video.

Everything is causal: the decision at time *t* only uses video ≤ *t* and answers that have arrived by *t*.

## Architecture (three modules)

| Module | Question it answers | Implementation | Evidence kept |
|---|---|---|---|
| 1 · Video → observation | What is visibly happening right now? | `labagent/perception.py`: Qwen3-VL (local vLLM) sees the last 4 s of every view (8 frames/view) each second and returns a reagent-agnostic coarse action (pipette at plate / reagent / tube, holding plate, vortex, centrifuge, magnet, …), a step guess, evidence sentence, things it cannot see (`unclear`), and yes/no/unclear precondition checks. | timestamps of frames, evidence text |
| 2 · SOP → evidence state | Where in the SOP is the person? Which conditions are confirmed? | `labagent/hmm.py`: causal explicit-duration HMM over SOP positions. Durations: lognormal fit of each step type on FineBio **training** trials. Emissions P(observation \| step): fit on perception outputs of 8 training-split trials (`pipeline.CALIBRATION`). Skips (deviations) are a low-prior transition with a flag. Preconditions (`protocols.PRECONDITIONS`) tracked as **confirmed / conflict / unknown** with source `video@t` / `human@t`. | posterior over steps, P(skip), precondition status + source |
| 3 · State → interrupt? | Continue, cue, ask, or hand over? | `labagent/agent.py`, deliberately simple rules: cue step *u* when P(reached *u*) ≥ 0.5; in ask mode, if P < 0.85 the cue is spoken as a check ("Starting X?"); ask when a skip is plausible (P(skip) ≥ 0.15); ask when P hovers in an ambiguous band; ask when a step lasts > 1.6 × p90; precondition in conflict → warning; unknown & critical → confirmation question; "no" → hold and hand over to the supervisor. Answers that show the agent was ahead → retract / roll back and re-cue later. | every event stores trigger, evidence, belief |

The SOP (step order, technique notes, closing facts) is read from the same script that produced the
FineBio interrupt labels (`labagent/_finebio_ref.py`), so agent and labels use one protocol.

### Why not just let the VLM decide?

The `vlm_direct` baseline (`labagent/baseline.py`) gives the VLM the SOP, its own past cues and the clip every
second and asks "speak now?". It has no explicit state, so it cannot tell *what is visible* from *what the SOP
says should be happening*; in practice it races ahead or repeats cues.

## Conditions

* `vlm_direct` — VLM decides directly from video + SOP.
* `agent_noask` — evidence-state agent, never asks: acts on the best guess.
* `agent_ask` — evidence-state agent that asks. Step questions are answered by a **simulated operator** built from
  the FineBio labels (`agent.OracleHuman`, answering about the moment the question is asked);
  precondition questions are not in the labels and wait for a real person on the website.
  Website answers override the simulated ones.

## Metrics (`labagent/evaluate.py`)

A cue is correct if it names the right step (or deviation / done) inside the 5-second ground-truth window.
Reported: recall, precision, useless cues, questions, extra utterances (questions that did not themselves become
the correct cue + retractions/corrections), mean delay. `scripts/sweep.py` traces operating curves.

## Run

```bash
# 1. VLM server (8B on one GPU, or 32B-FP8 across two)
CUDA_VISIBLE_DEVICES=0 .venv/bin/vllm serve /home/ubuntu/models/Qwen3-VL-8B-Instruct --served-model-name qwen3-vl-8b --port 8001 \
    --max-model-len 16384 --limit-mm-per-prompt '{"image":12,"video":0}'
# 2. experiments (perception is cached in runs/<model>/<trial>/observations.jsonl)
export LABAGENT_VLM_MODEL=qwen3-vl-8b
.venv/bin/python scripts/run_experiments.py P07_01_01,P03_04_02
.venv/bin/python scripts/sweep.py
# 3. website
.venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8080
```

Extra camera views: `pipeline.trial_config(trial, extra_views={"side": "/path/side.mp4"})`; every view is
passed to perception with its name. The FineBio release used here contains only the egocentric view.

## Files

```
labagent/protocols.py   SOP, coarse actions, step↔action compatibility, preconditions, duration stats
labagent/video.py       multi-view causal frame access
labagent/perception.py  module 1
labagent/hmm.py         module 2 (SOP-position filter, emission model)
labagent/agent.py       modules 2+3 (evidence state, interrupt policy, simulated / web humans)
labagent/agent_rules.py earlier rule-only tracker (kept for reference)
labagent/baseline.py    VLM-direct baseline
labagent/writer.py      spoken cue text (VLM, grounded on frame + SOP note; cached)
labagent/evaluate.py    online metrics vs FineBio interrupt windows
labagent/pipeline.py    glue; runs/<model>/<trial>/<condition>.json
web/                    FastAPI + single-page UI (questions inbox, run viewer with AR overlay)
scripts/                run_experiments, sweep, perceive, diag, oracle_perception (perfect-perception upper bound)
```
