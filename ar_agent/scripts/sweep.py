"""Operating curves: pooled over the experiment trials, replaying cached perception.
noask: vary the cue threshold. ask: vary the confirm-cue upper bound (cue_thr fixed 0.5)."""
import json, sys
sys.path.insert(0, "/home/ubuntu/labos_agent")
from labagent import pipeline
from labagent.agent import Agent, Params, OracleHuman, CombinedHuman
from labagent.evaluate import evaluate

TRIALS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["P07_01_01", "P03_04_02"]
em = pipeline.emission_model()
cfgs = {t: pipeline.trial_config(t) for t in TRIALS}
obs = {t: pipeline.observations(cfgs[t]) for t in TRIALS}
end = {t: pipeline.video_duration(cfgs[t]) for t in TRIALS}

def pooled(mode, params):
    agg = {"gt": 0, "hits": 0, "cues": 0, "useless": 0, "questions": 0, "other": 0}
    for t in TRIALS:
        c = cfgs[t]
        h = CombinedHuman({}, OracleHuman(c["gt"], [s["type"] for s in c["protocol"]["steps"]]))
        r = Agent(c["protocol"], pipeline._stats({t}), em, mode=mode, human=h, params=params, trial_id=t).run(obs[t], end[t])
        m = evaluate(r["events"], c["gt"])
        agg["gt"] += m["n_gt"]; agg["hits"] += m["hits"]; agg["cues"] += m["n_cues"]; agg["useless"] += m["useless_cues"]
        agg["questions"] += sum(1 for e in r["events"] if e["kind"] == "question")
        agg["other"] += sum(1 for e in r["events"] if e["kind"] in ("correction", "retract"))
        agg["confirmed"] = agg.get("confirmed", 0) + sum(1 for e in r["events"] if e.get("confirmed"))
    agg["recall"] = round(agg["hits"] / agg["gt"], 3)
    agg["confirmed"] = agg.get("confirmed", 0)
    agg["bad_interruptions"] = agg["useless"] + agg["questions"] - agg["confirmed"] + agg["other"]
    agg["utterances"] = agg["cues"] + agg["questions"] - agg["confirmed"] + agg["other"]
    return agg

rows = []
for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    rows.append({"variant": "agent_noask", "param": f"cue_thr={thr}", **pooled("noask", Params(cue_thr=thr))})
for hi in (0.5, 0.6, 0.7, 0.85, 0.95):
    rows.append({"variant": "agent_ask", "param": f"confirm_hi={hi}", **pooled("ask", Params(confirm_hi=hi))})
print(f"{'variant':12s} {'param':16s} recall  useless_cues  questions(confirmed)  retract/corr  wasted_utterances  all_utterances")
for r in rows:
    print(f"{r['variant']:12s} {r['param']:16s} {r['recall']:.2f}   {r['useless']:5d}        {r['questions']:4d} ({r['confirmed']:2d})          {r['other']:4d}          {r['bad_interruptions']:5d}            {r['utterances']:5d}")
json.dump(rows, open(pipeline.RUNS / "sweep.json", "w"), indent=1)
