"""Run all conditions on the experiment trials and print a summary table."""
import json, sys, time
sys.path.insert(0, "/home/ubuntu/labos_agent")
from labagent import pipeline

TRIALS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["P07_01_01", "P03_04_02"]
CONDS = sys.argv[2].split(",") if len(sys.argv) > 2 else pipeline.EXPERIMENT_CONDITIONS
rows = []
for t in TRIALS:
    for c in CONDS:
        t0 = time.time()
        out = pipeline.run_condition(t, c)
        m = out["metrics"]
        rows.append((t, c, m))
        print(f"{t} {c:12s} recall={m['recall']:.2f} prec={m['precision']:.2f} timing_recall={m['timing_recall']:.2f} "
              f"cues={m["n_cues"]} useless={m["useless_cues"]} interrupts={m["interruptions"]} delay={m['mean_delay']} q={m['questions']} "
              f"{m['by_kind']} ({time.time()-t0:.0f}s)", flush=True)
json.dump([{"trial": t, "condition": c, **{k: v for k, v in m.items() if k != 'per_gt'}} for t, c, m in rows],
          open(pipeline.RUNS / "summary.json", "w"), indent=1)
