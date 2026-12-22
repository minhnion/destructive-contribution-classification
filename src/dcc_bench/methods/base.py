"""What every method looks like to the runner."""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass, field
from typing import Any

from ..data import MODELS, model_revisions
from ..prompts import PROMPT_VERSION
from ..render import RENDER_VERSION


@dataclass
class Ctx:
    url: str = "http://127.0.0.1:8100"        # vLLM server
    shim_url: str = "http://127.0.0.1:8101"   # OpenJev shim
    models: Any = MODELS
    concurrency: int = 64
    extra: dict = field(default_factory=dict)


def failed(exc: BaseException) -> dict:
    return {"score": math.nan, "raw": None, "error": f"{type(exc).__name__}: {exc}"[:500]}


class Method:
    """score() gets a list of records and returns one {"score", "raw", "error"} per record, in order.
    An exception from score() means the whole chunk failed (for example the server is down)."""

    name = ""
    family = ""
    model: str | None = None     # directory under models/
    server: str | None = None    # served model this method needs, None = runs in-process or on CPU
    chunk_size = 256
    params: dict = {}

    def config(self) -> dict:
        cfg = {"method": self.name, "family": self.family, "render": RENDER_VERSION, "prompt": PROMPT_VERSION,
               "params": self.params}
        if self.model:
            cfg["model"] = self.model
            cfg["revision"] = model_revisions().get(self.model)
        return cfg

    def setup(self, ctx: Ctx) -> None:
        self.ctx = ctx

    def score(self, recs: list[dict]) -> list[dict]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class AsyncMethod(Method):
    """Per-record coroutine, run concurrently over a chunk on one long-lived event loop."""

    concurrency = 64

    def setup(self, ctx: Ctx) -> None:
        super().setup(ctx)
        self.loop = asyncio.new_event_loop()
        self.loop.run_until_complete(self.asetup())

    async def asetup(self) -> None:
        pass

    async def score_one(self, rec: dict) -> dict:
        raise NotImplementedError

    async def _guarded(self, sem: asyncio.Semaphore, rec: dict) -> dict:
        async with sem:
            try:
                out = await self.score_one(rec)
                out.setdefault("error", None)
                return out
            except Exception as exc:  # one bad record must not sink the chunk
                return failed(exc)

    async def _all(self, recs: list[dict]) -> list[dict]:
        sem = asyncio.Semaphore(self.concurrency)
        return await asyncio.gather(*(self._guarded(sem, r) for r in recs))

    def score(self, recs: list[dict]) -> list[dict]:
        out = self.loop.run_until_complete(self._all(recs))
        errors = [o for o in out if o.get("error")]
        if recs and len(errors) == len(recs) and len(recs) >= 8:
            raise RuntimeError(f"every record of the chunk failed, first error: {errors[0]['error']}")
        return out

    def close(self) -> None:
        try:
            self.loop.run_until_complete(self.aclose())
        finally:
            self.loop.close()

    async def aclose(self) -> None:
        pass


RETRY_DELAY = 2.0  # seconds before the first retry; doubles after each failure


async def with_retries(fn, attempts: int = 4, base_delay: float | None = None, retry_on=(Exception,)):
    base_delay = RETRY_DELAY if base_delay is None else base_delay
    for k in range(attempts):
        try:
            return await fn()
        except retry_on:
            if k == attempts - 1:
                raise
            await asyncio.sleep(base_delay * (2 ** k) * (0.75 + 0.5 * random.random()))
