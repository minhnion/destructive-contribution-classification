"""Deterministic, group-aware train/dev/test assignment."""

from __future__ import annotations

import hashlib

SPLIT_NAMES = ("train", "dev", "test")


def assign_split(group_key: str, salt: str, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> str:
    """Map a group key (e.g. article title) to a split; same key -> same split."""
    if abs(sum(ratios) - 1.0) > 1e-9 or any(r < 0 for r in ratios):
        raise ValueError(f"ratios must be non-negative and sum to 1, got {ratios}")
    digest = hashlib.sha256(f"{salt}\x00{group_key}".encode("utf-8")).hexdigest()
    u = int(digest[:15], 16) / 16**15
    cumulative = 0.0
    for name, ratio in zip(SPLIT_NAMES, ratios):
        cumulative += ratio
        if u < cumulative:
            return name
    return next(name for name, ratio in reversed(list(zip(SPLIT_NAMES, ratios))) if ratio > 0)
