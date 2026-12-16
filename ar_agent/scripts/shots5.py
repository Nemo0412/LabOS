import asyncio
from playwright.async_api import async_playwright
OUT="/tmp/claude-1000/s/820837424405/scratchpad"
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={"width":1440,"height":900})
        errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
        await pg.goto("http://localhost:8080/#/run/qwen3-vl-8b/P07_01_01/agent_interactive"); await pg.wait_for_timeout(2500)
        await pg.evaluate("const v=document.querySelector('#v'); v.muted=true; v.currentTime=12"); await pg.wait_for_timeout(1200)
        await pg.screenshot(path=f"{OUT}/now1.png")
        await pg.evaluate("const v=document.querySelector('#v'); v.currentTime=40"); await pg.wait_for_timeout(1500)
        await pg.screenshot(path=f"{OUT}/now2.png")
        print("errors",errs); await b.close()
asyncio.run(main())
