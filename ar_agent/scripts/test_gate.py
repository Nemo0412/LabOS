import asyncio
from playwright.async_api import async_playwright
OUT="/tmp/claude-1000/s/820837424405/scratchpad"
async def state(pg):
    return await pg.evaluate("({t: +document.querySelector('#v').currentTime.toFixed(1), paused: document.querySelector('#v').paused, gate: GATE && GATE.t})")
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"]); pg=await b.new_page(viewport={"width":1440,"height":950})
        errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
        # --- interactive
        await pg.goto("http://localhost:8080/#/run/qwen3-vl-8b/P07_01_01/agent_interactive"); await pg.wait_for_timeout(2500)
        await pg.evaluate("const v=document.querySelector('#v'); v.muted=true; v.currentTime=18; v.play()"); await pg.wait_for_timeout(5000)
        print("interactive, played from 18s:", await state(pg))
        await pg.evaluate("const v=document.querySelector('#v'); v.currentTime=60"); await pg.wait_for_timeout(1500)
        print("interactive, dragged to 60s:", await state(pg))
        await pg.evaluate("document.querySelector('#v').play()"); await pg.wait_for_timeout(1500)
        print("interactive, pressed play:", await state(pg))
        await pg.click(".bub.b-q.open .opts button >> nth=0"); await pg.wait_for_timeout(15000)
        print("interactive, after answering:", await state(pg))
        await pg.screenshot(path=f"{OUT}/gate1.png")
        # --- replay
        await pg.goto("http://localhost:8080/#/run/qwen3-vl-8b/P03_04_02/agent_ask"); await pg.wait_for_timeout(2500)
        await pg.evaluate("const v=document.querySelector('#v'); v.muted=true; v.currentTime=5; v.play()"); await pg.wait_for_timeout(5000)
        print("replay, played from 5s:", await state(pg))
        await pg.click(".ackq"); await pg.wait_for_timeout(1500)
        print("replay, after Continue:", await state(pg))
        await pg.evaluate("document.querySelector('#v').currentTime=100"); await pg.wait_for_timeout(1500)
        print("replay, dragged to 100s:", await state(pg))
        await pg.screenshot(path=f"{OUT}/gate2.png")
        print("errors",errs); await b.close()
asyncio.run(main())
