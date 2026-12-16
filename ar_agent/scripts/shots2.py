import asyncio
from playwright.async_api import async_playwright
OUT="/tmp/claude-1000/s/820837424405/scratchpad"
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={"width":1440,"height":950})
        errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
        await pg.goto("http://localhost:8080/#/run/qwen3-vl-8b/P03_04_02/agent_ask"); await pg.wait_for_timeout(2500)
        await pg.evaluate("document.querySelector('#v').currentTime=35"); await pg.wait_for_timeout(1500)
        await pg.screenshot(path=f"{OUT}/run2.png"); print("errors",errs); await b.close()
asyncio.run(main())
