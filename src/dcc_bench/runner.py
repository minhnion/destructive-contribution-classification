"""Score every (dataset, split) record with one method, in chunks, resuming from what is on disk."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Sequence

from .data import RESULTS, load_split, subsample
from .methods.base import Ctx, Method
from .store import ScoreStore


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(method: Method, datasets: Sequence[str], splits: Sequence[str], *, data_dir: Path | None = None,
        results_dir: Path | None = None, limit: int | None = None, fresh: bool = False, ctx: Ctx | None = None,
        log: Callable[[str], None] = _log, chunk_retry_wait: float = 30.0) -> dict:
    results_dir = Path(results_dir or RESULTS)
    store = ScoreStore(results_dir / "scores" / method.name, method.config(), fresh=fresh)
    plan = {}
    for ds in datasets:
        for sp in splits:
            recs = subsample(load_split(ds, sp, data_dir), limit)
            done = store.done_ids(ds, sp)
            plan[(ds, sp)] = [r for r in recs if r["id"] not in done], len(recs)
    todo_total = sum(len(t) for t, _ in plan.values())
    summary: dict = {}
    if todo_total == 0:
        log(f"{method.name}: nothing to do")
        return {ds: {sp: {"total": n, "scored": 0, "errors": 0} for (d, sp), (_, n) in plan.items() if d == ds}
                for ds in datasets}
    t_setup = time.time()
    method.setup(ctx or Ctx())
    log(f"{method.name}: ready in {time.time() - t_setup:.0f}s, {todo_total} records to score")
    try:
        for (ds, sp), (todo, total) in plan.items():
            t0, scored, errors = time.time(), 0, 0
            for i in range(0, len(todo), method.chunk_size):
                chunk = todo[i:i + method.chunk_size]
                try:
                    outs = method.score(chunk)
                except Exception as exc:
                    log(f"{method.name} {ds}/{sp}: chunk failed ({type(exc).__name__}: {exc}); retrying once")
                    time.sleep(chunk_retry_wait)
                    outs = method.score(chunk)
                if len(outs) != len(chunk):
                    raise RuntimeError(f"{method.name} returned {len(outs)} results for {len(chunk)} records")
                rows = []
                for rec, o in zip(chunk, outs):
                    score = o.get("score")
                    err = o.get("error")
                    if err is None and (score is None or math.isnan(float(score))):
                        err = "no score"
                    rows.append({"id": rec["id"], "label": rec["label"], "score": score, "raw": o.get("raw"),
                                 "error": err})
                    errors += err is not None
                store.append(ds, sp, rows)
                scored += len(chunk)
                rate = scored / max(time.time() - t0, 1e-9)
                eta = (len(todo) - scored) / rate if rate else math.inf
                log(f"{method.name} {ds}/{sp}: {total - len(todo) + scored}/{total} "
                    f"({rate:.1f}/s, eta {eta / 60:.1f} min, errors {errors})")
            secs = time.time() - t0
            summary.setdefault(ds, {})[sp] = {"total": total, "scored": scored, "errors": errors,
                                              "seconds": round(secs, 1),
                                              "per_second": round(scored / secs, 3) if secs and scored else None}
            store.log_run({"dataset": ds, "split": sp, **summary[ds][sp]})
    finally:
        method.close()
    return summary
