import asyncio, sys
from playwright.async_api import async_playwright
SRC = "file:///home/ubuntu/labos_agent/docs/architecture.html"
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1800, "height": 1080}, device_scale_factor=2)
        await pg.goto(SRC); await pg.wait_for_timeout(500)
        await pg.screenshot(path="docs/architecture.png")
        await pg.pdf(path="docs/architecture.pdf", width="1800px", height="1080px", print_background=True)
        await b.close()
asyncio.run(main())
