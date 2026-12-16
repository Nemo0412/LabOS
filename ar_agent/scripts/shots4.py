import asyncio
from playwright.async_api import async_playwright
OUT="/tmp/claude-1000/s/820837424405/scratchpad"
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={"width":1440,"height":1000})
        errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
        await pg.goto("http://localhost:8080/#/run/qwen3-vl-8b/P03_04_02/agent_ask"); await pg.wait_for_timeout(2500)
        await pg.evaluate("document.querySelector('#autopause').checked=false; document.querySelector('#v').currentTime=40"); await pg.wait_for_timeout(1500)
        await pg.evaluate("window.scrollTo(0, 820)"); await pg.wait_for_timeout(500)
        await pg.screenshot(path=f"{OUT}/mem.png")
        await pg.goto("http://localhost:8080/#/pipeline"); await pg.wait_for_timeout(2000)
        await pg.screenshot(path=f"{OUT}/pipe1.png")
        await pg.evaluate("document.querySelector('#mod-perception').scrollIntoView()"); await pg.wait_for_timeout(400)
        await pg.screenshot(path=f"{OUT}/pipe2.png")
        print("errors",errs); await b.close()
asyncio.run(main())
