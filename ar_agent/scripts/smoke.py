import asyncio, json, time, sys
sys.path.insert(0,'/home/ubuntu/labos_agent')
from pathlib import Path
from labagent.protocols import load_protocol
from labagent.video import MultiView
from labagent import perception
from labagent.vlm import chat_json
p=load_protocol(1); mv=MultiView({'ego':Path('/home/ubuntu/finebio_data/videos/P07_01_01.mp4')})
gt=json.load(open('/home/ubuntu/finebio_data/annotations/P07_01_01.json'))
checks=sorted({c for s in p['steps'] for c in s['preconditions']})
sch=perception.schema(p['step_types'],checks)
async def one(t):
    return t, await chat_json(perception.SYSTEM, perception.build_prompt(p, mv.clip(t,4,6), t, checks), sch, 350)
async def main():
    ts=[5,15,30,45,60,75,90,105,118,128]
    t0=time.time(); r=await asyncio.gather(*[one(t) for t in ts]); print('secs',time.time()-t0)
    ev=sorted(gt['interrupts'],key=lambda i:i['best_time_sec'])
    for t,o in r:
        g=[e['step'] for e in ev if e['best_time_sec']<=t][-1]
        print(t,'GT=',g,'|',o.get('coarse_action'),o.get('coarse_confidence'),o.get('step_guess'),o.get('step_confidence'),o.get('phase'),'|',o.get('evidence'),o.get('checks'), o.get('_parse_error'))
asyncio.run(main())
