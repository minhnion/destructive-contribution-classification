"""Turn next-token log-probabilities into P(destructive)."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

YES_VARIANTS = ("Yes", " Yes", "yes", " yes", "YES")
NO_VARIANTS = ("No", " No", "no", " no", "NO")

H_ANALYSIS = "<|channel|>analysis<|message|>"
H_FINAL = "<|channel|>final<|message|>"
H_END = "<|end|>"
H_RETURN = "<|return|>"
H_ASSISTANT = "<|start|>assistant"


def _top_by_id(top: Mapping[str, float]) -> dict[int, float]:
    out = {}
    for key, lp in (top or {}).items():
        if isinstance(key, str) and key.startswith("token_id:"):
            out[int(key.split(":", 1)[1])] = float(lp)
    return out


def binary_prob_from_top(top: Mapping[str, float], pos_ids: Iterable[int], neg_ids: Iterable[int]):
    """P(pos) renormalised over the two labels, from a top-k dict keyed "token_id:<id>".

    Returns (p, mass, missing): `mass` is the probability the two labels hold in the full vocabulary,
    `missing` how many labels had none of their ids in the top-k. A missing label is given half the
    smallest listed probability (it is known to be below that), so the result stays finite."""
    by_id = _top_by_id(top)
    if not by_id:
        return math.nan, 0.0, 2
    floor = math.exp(min(by_id.values())) / 2
    probs, missing, mass = [], 0, 0.0
    for ids in (list(pos_ids), list(neg_ids)):
        present = [math.exp(by_id[i]) for i in ids if i in by_id]
        if present:
            probs.append(sum(present))
            mass += sum(present)
        else:
            probs.append(floor)
            missing += 1
    return probs[0] / (probs[0] + probs[1]), mass, missing


def yes_no_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """Ids of the single-token spellings of Yes and No for this tokenizer."""
    def ids(variants):
        out = []
        for v in variants:
            enc = tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in out:
                out.append(enc[0])
        return out
    pos, neg = ids(YES_VARIANTS), ids(NO_VARIANTS)
    if not pos or not neg:
        raise ValueError("tokenizer has no single-token Yes/No")
    return pos, neg


def split_harmony(text: str) -> tuple[str | None, str | None]:
    """(analysis, final) message bodies of a gpt-oss completion; None where a channel is absent."""
    analysis = final = None
    if H_ANALYSIS in text:
        body = text.split(H_ANALYSIS, 1)[1]
        analysis = body.split(H_END, 1)[0]
    if H_FINAL in text:
        body = text.split(H_FINAL, 1)[1]
        final = body.split(H_RETURN, 1)[0].split(H_END, 1)[0]
    return analysis, final


def harmony_readout_prompt(prompt: str, analysis: str | None) -> str:
    """The prompt whose next token is the first token of the final answer.
    `prompt` ends with the assistant header; `analysis` is the model's own reasoning, or None."""
    if analysis is None:
        return prompt + H_FINAL
    return prompt + H_ANALYSIS + analysis + H_END + H_ASSISTANT + H_FINAL
