"""Thin async client for the local vLLM OpenAI-compatible server."""
from __future__ import annotations

import asyncio
import json
import os
import re

from openai import AsyncOpenAI

BASE_URL = os.environ.get("LABAGENT_VLM_URL", "http://127.0.0.1:8001/v1")
MODEL = os.environ.get("LABAGENT_VLM_MODEL", "qwen3-vl-8b")

_clients: dict[int, AsyncOpenAI] = {}


def client() -> AsyncOpenAI:
    """One client per event loop (pipeline calls asyncio.run several times)."""
    loop = id(asyncio.get_running_loop())
    if loop not in _clients:
        _clients.clear()
        _clients[loop] = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=600)
    return _clients[loop]


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {"_parse_error": text[:500]}


async def chat_json(system: str, content: list[dict], schema: dict | None = None,
                    max_tokens: int = 400, temperature: float = 0.0) -> dict:
    extra = {}
    if schema is not None:
        extra["structured_outputs"] = {"json": schema}
    r = await client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=temperature,
        extra_body=extra,
    )
    return parse_json(r.choices[0].message.content or "")


async def gather_limited(coros, limit: int = 32):
    sem = asyncio.Semaphore(limit)

    async def run(c):
        async with sem:
            return await c

    return await asyncio.gather(*(run(c) for c in coros))
