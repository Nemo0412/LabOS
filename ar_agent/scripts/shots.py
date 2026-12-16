import asyncio, sys
from playwright.async_api import async_playwright
OUT = "/tmp/claude-1000/s/820837424405/scratchpad"
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1440, "height": 1000})
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type=="error" and errs.append(m.text))
        await pg.goto("http://localhost:8080/#/"); await pg.wait_for_timeout(1500); await pg.screenshot(path=f"{OUT}/home.png", full_page=True)
        await pg.goto(f"http://localhost:8080/#/run/{sys.argv[1]}/P03_04_02/agent_ask"); await pg.wait_for_timeout(2500)
        await pg.evaluate("document.querySelector('#v').currentTime=30"); await pg.wait_for_timeout(1500)
        await pg.screenshot(path=f"{OUT}/run.png")
        await pg.goto("http://localhost:8080/#/questions"); await pg.wait_for_timeout(2500); await pg.screenshot(path=f"{OUT}/questions.png")
        print("errors:", errs)
        await b.close()
asyncio.run(main())
