"""Registry of benchmark methods, by name."""

from __future__ import annotations

from .base import AsyncMethod, Ctx, Method
from .baselines import AllPositive, DeletedShare, HasDeletion
from .local import DebertaContradiction, DebertaZeroShot, Laya, Nemotron, ToxicBert
from .served import (AnyJevL0, OpenJev, QwenJudge, QwenSplit, QwenThink, SafeguardDirect, SafeguardReason,
                     TDecision9B, TDecision9BSplit, TDecision27B)

METHODS: dict[str, type[Method]] = {m.name: m for m in (
    AllPositive, HasDeletion, DeletedShare,
    ToxicBert, DebertaZeroShot, DebertaContradiction,
    Laya, Nemotron,
    SafeguardDirect, SafeguardReason,
    TDecision9B, TDecision27B, OpenJev,
    QwenJudge, AnyJevL0, QwenThink,
    QwenSplit, TDecision9BSplit,
)}


def get(name: str) -> Method:
    try:
        return METHODS[name]()
    except KeyError:
        raise SystemExit(f"unknown method {name!r}; known: {', '.join(METHODS)}") from None


__all__ = ["METHODS", "get", "Method", "AsyncMethod", "Ctx"]
