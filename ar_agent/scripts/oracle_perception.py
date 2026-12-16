"""Upper bound: feed the tracker perfect observations built from GT step labels."""
import json, sys
sys.path.insert(0, "/home/ubuntu/labos_agent")
from labagent import pipeline
from labagent.agent import Agent, OracleHuman, CombinedHuman
from labagent.evaluate import evaluate
from labagent.hmm import EmissionModel
from labagent.protocols import COMPAT
for trial in sys.argv[1].split(","):
    cfg = pipeline.trial_config(trial)
    obs = []
    for o in (json.loads(l) for l in open(pipeline.RUNS / trial / "observations.jsonl")):
        g = pipeline.gt_type_at(cfg["gt"], o["t"])
        obs.append({"t": o["t"], "coarse_action": COMPAT[g][0], "step_guess": g, "phase": "in_progress", "checks": {}})
    stats = pipeline._stats({trial})
    for mode in ("noask", "ask"):
        h = CombinedHuman({}, OracleHuman(cfg["gt"], [s["type"] for s in cfg["protocol"]["steps"]]))
        r = Agent(cfg["protocol"], stats, EmissionModel(), mode=mode, human=h, trial_id=trial).run(obs, pipeline.video_duration(cfg))
        m = evaluate(r["events"], cfg["gt"])
        print(trial, mode, "recall", m["recall"], "prec", m["precision"], "delay", m["mean_delay"], "q", len(r["questions"]), m["by_kind"])
