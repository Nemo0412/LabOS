import json, sys, collections
sys.path.insert(0, "/home/ubuntu/labos_agent")
from labagent.protocols import COMPAT
for trial in sys.argv[1].split(","):
    obs=[json.loads(l) for l in open(f"runs/{__import__('labagent.vlm').vlm.MODEL}/{trial}/observations.jsonl")]
    gt=json.load(open(f"/home/ubuntu/finebio_data/annotations/{trial}.json"))
    ev=sorted([i for i in gt["interrupts"] if i["kind"]!="done"],key=lambda i:i["best_time_sec"])
    def gstep(t): return [e["step"] for e in ev if e["best_time_sec"]<=t][-1]
    n=compat=guess=idle=0; conf=collections.Counter()
    for o in obs:
        g=gstep(o["t"]); n+=1
        compat+= o.get("coarse_action") in COMPAT[g]; guess+= o.get("step_guess")==g; idle+= o.get("coarse_action")=="idle_or_reaching"
        conf[(g,o.get("coarse_action"))]+=1
    print(trial, f"ticks={n} coarse∈compat(GT)={compat/n:.2f} step_guess==GT={guess/n:.2f} idle={idle/n:.2f}")
    by=collections.defaultdict(collections.Counter)
    for (g,c),v in conf.items(): by[g][c]+=v
    for g,c in by.items(): print("  ",g.ljust(36), dict(c.most_common(4)))
