import sys, time
sys.path.insert(0, "/home/ubuntu/labos_agent")
from labagent import pipeline
for t in sys.argv[1].split(","):
    t0 = time.time(); o = pipeline.observations(pipeline.trial_config(t)); print(t, len(o), f"{time.time()-t0:.0f}s", flush=True)
