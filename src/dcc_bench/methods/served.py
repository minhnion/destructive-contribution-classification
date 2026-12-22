"""Methods that talk to a running vLLM server (and, for OpenJev, the model's own shim in front of it)."""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import importlib.util
import math
import re
import time

import httpx
import numpy as np

from ..prompts import (JUDGE_SYSTEM, QUESTION, SPLIT_QUESTIONS, decision_request, judge_user, safeguard_messages,
                       split_request)
from ..readout import _top_by_id, binary_prob_from_top, harmony_readout_prompt, split_harmony, yes_no_token_ids
from ..render import render_state
from .base import AsyncMethod, Method, failed, with_retries

PINNED_DATE = "2026-12-21"  # gpt-oss templates print today's date; pin it so prompts do not change by day


class Retryable(RuntimeError):
    pass


def split_score(q: dict[str, float]) -> float:
    """Untrained combination: the strongest damage question. scripts/combine_scores.py fits a better one on dev."""
    return max(p for k, p in q.items() if k != "harmless")


def served_model(url: str) -> str:
    r = httpx.get(url.rstrip("/") + "/v1/models", timeout=30)
    r.raise_for_status()
    return r.json()["data"][0]["id"]


class Completions:
    """/v1/completions with token-id prompts. Retries connection errors, 5xx and 429; other 4xx raise."""

    def __init__(self, url: str, model: str, timeout: float = 900):
        self.model = model
        self.http = httpx.AsyncClient(base_url=url.rstrip("/"), timeout=timeout,
                                      limits=httpx.Limits(max_connections=256, max_keepalive_connections=256))

    async def __call__(self, prompt_ids: list[int], **params) -> dict:
        async def go():
            r = await self.http.post("/v1/completions", json={"model": self.model, "prompt": prompt_ids, **params})
            if r.status_code >= 500 or r.status_code == 429:
                raise Retryable(f"HTTP {r.status_code}: {r.text[:200]}")
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()["choices"][0]
        return await with_retries(go, retry_on=(httpx.TransportError, Retryable))

    async def readout(self, prompt_ids: list[int], pos_ids, neg_ids, k: int = 20) -> tuple[float, float, int]:
        choice = await self(prompt_ids, max_tokens=1, temperature=0.0, logprobs=k, return_tokens_as_token_ids=True)
        top = choice["logprobs"]["top_logprobs"][0]
        return binary_prob_from_top(top, pos_ids, neg_ids)

    async def aclose(self):
        await self.http.aclose()


class _ServedLM(AsyncMethod):
    chunk_size = 512

    async def asetup(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(self.ctx.models / self.model))
        self.lm = Completions(self.ctx.url, served_model(self.ctx.url))

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    async def aclose(self):
        await self.lm.aclose()


# ---------------------------------------------------------------- gpt-oss-safeguard

class _Safeguard(_ServedLM):
    family, model, server = "llm-judge", "gpt-oss-safeguard-20b", "gpt-oss-safeguard-20b"
    effort = "low"

    async def asetup(self):
        await super().asetup()
        self.one, self.zero = self.ids("1"), self.ids("0")
        assert len(self.one) == 1 and len(self.zero) == 1

    def prompt(self, rec: dict) -> str:
        text = self.tok.apply_chat_template(safeguard_messages(rec), tokenize=False, add_generation_prompt=True,
                                            reasoning_effort=self.effort)
        return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {PINNED_DATE}", text)


class SafeguardDirect(_Safeguard):
    """No reasoning: the final channel is opened right away and P(1) read from its first token."""
    name = "gpt-oss-safeguard-20b-direct"
    params = {"readout": "final channel, first token, P(1)/(P(0)+P(1))", "reasoning": "none"}

    async def score_one(self, rec):
        p, mass, missing = await self.lm.readout(self.ids(harmony_readout_prompt(self.prompt(rec), None)),
                                                 self.one, self.zero)
        return {"score": p, "raw": {"mass": mass, "missing": missing}}


class SafeguardReason(_Safeguard):
    """Reasoning (effort low, greedy) first, then P(1) read at the first token of the final answer."""
    name = "gpt-oss-safeguard-20b-reason"
    max_tokens = 1536
    params = {"readout": "after own analysis, first final token", "reasoning_effort": "low",
              "max_tokens": 1536, "temperature": 0.0}

    async def score_one(self, rec):
        prompt = self.prompt(rec)
        gen = await self.lm(self.ids(prompt), max_tokens=self.max_tokens, temperature=0.0, skip_special_tokens=False)
        text = gen["text"]
        analysis, final = split_harmony(text)
        if analysis is None and final is None:
            analysis = text
        p, mass, missing = await self.lm.readout(self.ids(harmony_readout_prompt(prompt, analysis)), self.one, self.zero)
        hard = final.strip()[:1] if final else None
        return {"score": p, "raw": {"mass": mass, "missing": missing, "final": (final or "")[:50],
                                    "hard": int(hard) if hard in ("0", "1") else None,
                                    "finish": gen.get("finish_reason"), "analysis": (analysis or "")[:1500]}}


# ---------------------------------------------------------------- Qwen3.8-27B as a zero-shot judge

class QwenJudge(_ServedLM):
    """Chat prompt, thinking off, P(Yes) from the first answer token; the two answer orders
    ("Answer Yes or No" / "Answer No or Yes") are averaged to cancel order bias."""
    name, family, model, server = "qwen3.8-27b-judge", "llm-judge", "qwen3.8-27b", "qwen3.8-27b"
    params = {"thinking": False, "orders": ["Yes/No", "No/Yes"], "combine": "mean prob"}

    async def asetup(self):
        await super().asetup()
        self.pos, self.neg = yes_no_token_ids(self.tok)

    def prompt(self, rec, order, thinking=False, question=QUESTION):
        msgs = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": judge_user(rec, order, question)}]
        kw = {"reasoning_effort": "low"} if thinking else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
                                            **kw)

    async def score_one(self, rec):
        reads = await asyncio.gather(*(self.lm.readout(self.ids(self.prompt(rec, o)), self.pos, self.neg)
                                       for o in (("Yes", "No"), ("No", "Yes"))))
        ps = [r[0] for r in reads if not math.isnan(r[0])]
        if not ps:
            raise RuntimeError("no Yes/No in the top logprobs")
        return {"score": sum(ps) / len(ps), "raw": {"p": [r[0] for r in reads], "mass": [r[1] for r in reads],
                                                    "missing": [r[2] for r in reads]}}


class QwenSplit(QwenJudge):
    """One question per type of damage, one answer order each. raw.q keeps every answer."""
    name = "qwen3.8-27b-split"
    params = {"thinking": False, "orders": ["Yes/No"], "questions": SPLIT_QUESTIONS, "combine": "max of the damage questions"}

    async def score_one(self, rec):
        reads = await asyncio.gather(*(self.lm.readout(self.ids(self.prompt(rec, ("Yes", "No"), question=q)), self.pos, self.neg)
                                       for q in SPLIT_QUESTIONS.values()))
        q = {k: r[0] for k, r in zip(SPLIT_QUESTIONS, reads)}
        if any(math.isnan(p) for p in q.values()):
            raise RuntimeError("no Yes/No in the top logprobs")
        return {"score": split_score(q), "raw": {"q": q}}


class QwenThink(QwenJudge):
    """Thinking on (effort low, budget 1024 tokens, Qwen's recommended sampling with a fixed seed per edit),
    then P(Yes) read at the first token after </think>. One answer order."""
    name = "qwen3.8-27b-think"
    budget = 1024
    concurrency = 96  # decode-bound: as many sequences as the server runs (--max-num-seqs 96)
    params = {"thinking": True, "reasoning_effort": "low", "budget": 1024, "temperature": 0.6, "top_p": 0.95,
              "top_k": 20, "seed": "crc32(id)"}

    async def score_one(self, rec):
        import zlib
        prompt = self.prompt(rec, ("Yes", "No"), thinking=True)
        gen = await self.lm(self.ids(prompt), max_tokens=self.budget, temperature=0.6, top_p=0.95, top_k=20,
                            seed=zlib.crc32(rec["id"].encode()), stop=["</think>"], include_stop_str_in_output=True,
                            skip_special_tokens=False)
        thought = gen["text"]
        closed = thought.rstrip().endswith("</think>")
        if not closed:
            thought = thought.rstrip() + "\n</think>"
        p, mass, missing = await self.lm.readout(self.ids(prompt + thought + "\n\n"), self.pos, self.neg)
        return {"score": p, "raw": {"mass": mass, "missing": missing, "closed": closed,
                                    "thought_tokens": len(self.ids(gen["text"])), "thought": thought[-1200:]}}


class _TopKBackend:
    """AnyJev backend over vLLM /v1/completions. vLLM 0.35 reports raw (unrestricted) logprobs, so the labels
    are looked up by id in the top-k instead of relying on allowed_token_ids (which the stock backend does)."""

    def __init__(self, url, model, tokenizer, workers=64, k=20):
        self.tokenizer, self.name, self.k = tokenizer, model, k
        self.url = url.rstrip("/") + "/v1/completions"
        self.http = httpx.Client(timeout=900, limits=httpx.Limits(max_connections=workers))
        self.pool = cf.ThreadPoolExecutor(workers)
        self.missing = 0

    def _one(self, prompt, ids):
        body = {"model": self.name, "prompt": self.tokenizer.encode(prompt, add_special_tokens=False), "max_tokens": 1,
                "temperature": 0.0, "logprobs": self.k, "return_tokens_as_token_ids": True}
        for attempt in range(4):
            try:
                r = self.http.post(self.url, json=body)
                if r.status_code < 500 and r.status_code != 429:
                    break
            except httpx.TransportError:
                if attempt == 3:
                    raise
            time.sleep(2 * 2 ** attempt)
        r.raise_for_status()
        by_id = _top_by_id(r.json()["choices"][0]["logprobs"]["top_logprobs"][0])
        floor = min(by_id.values()) - math.log(2)
        self.missing += sum(t not in by_id for t in ids)
        return np.array([by_id.get(t, floor) for t in ids], dtype=np.float64)

    def next_token_logprobs(self, prompts, token_ids):
        return list(self.pool.map(self._one, prompts, token_ids))


class AnyJevL0(Method):
    """AnyJev Decider at level L0 (both answer orders, content-free prior) with Qwen3.8-27B as the LM."""
    name, family, model, server = "anyjev-l0-qwen3.8-27b", "decision", "qwen3.8-27b", "qwen3.8-27b"
    chunk_size = 512
    params = {"level": "L0", "prior": "content_free", "anyjev": "0.3.0"}

    def setup(self, ctx):
        super().setup(ctx)
        from anyjev.decider import Decider
        from anyjev.question import Question
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ctx.models / self.model))
        self.backend = _TopKBackend(ctx.url, served_model(ctx.url), tok)
        self.decider = Decider(self.backend, level="L0", prior="content_free")
        self.question = Question.noul(QUESTION)

    def score(self, recs):
        decs = self.decider.decide_batch([render_state(r) for r in recs], self.question)
        return [{"score": float(d.p_true), "raw": {"probs": [float(x) for x in d.probs]}, "error": None} for d in decs]

    def close(self):
        self.backend.pool.shutdown()
        self.backend.http.close()


# ---------------------------------------------------------------- decision models behind their own adapters

class _TDecision(AsyncMethod):
    family = "decision"
    chunk_size = 512

    async def asetup(self):
        path = self.ctx.models / self.model / "src" / "tdecision_adapter.py"
        spec = importlib.util.spec_from_file_location(f"tdecision_adapter_{self.model}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.client = mod.TDecisionClient(url=self.ctx.url, backend="vllm", model_path=str(self.ctx.models / self.model),
                                          concurrency=self.concurrency, timeout=900)

    async def score_one(self, rec):
        async def go():
            return await self.client.adecide(decision_request(rec))
        res = await with_retries(go, attempts=3, retry_on=(httpx.TransportError,))
        ans = res["answers"]["destructive"]
        return {"score": float(ans["noul"] if isinstance(ans, dict) else ans), "raw": ans if isinstance(ans, dict) else None}

    async def aclose(self):
        await self.client.aclose()


class TDecision9B(_TDecision):
    name = model = server = "t-decision-1-9b"
    params = {"question": "noul", "adapter": "src/tdecision_adapter.py"}


class TDecision27B(_TDecision):
    name = model = server = "t-decision-1-27b"
    params = {"question": "noul", "adapter": "src/tdecision_adapter.py"}


class _TDecisionSplit(_TDecision):
    """One question per type of damage in a single request."""

    async def score_one(self, rec):
        async def go():
            return await self.client.adecide(split_request(rec))
        ans = (await with_retries(go, attempts=3, retry_on=(httpx.TransportError,)))["answers"]
        q = {k: float(ans[k]["noul"] if isinstance(ans[k], dict) else ans[k]) for k in SPLIT_QUESTIONS}
        return {"score": split_score(q), "raw": {"q": q}}


class TDecision9BSplit(_TDecisionSplit):
    name, model, server = "t-decision-1-9b-split", "t-decision-1-9b", "t-decision-1-9b"
    params = {"questions": SPLIT_QUESTIONS, "combine": "max of the damage questions"}


class OpenJev(AsyncMethod):
    """OpenJev-FP8 through its helper shim (/v1/systemone) in front of vLLM, settings from the model card."""
    name, family, model, server = "openjev-fp8", "decision", "openjev-fp8", "openjev-fp8"
    chunk_size = 256
    concurrency = 16
    params = {"question": "noul", "READOUT_T": 0.85, "READOUT_NOUL_T": 1.829074, "READOUT_NOUL_BIAS": 0,
              "READOUT_TARGETED": 1, "READOUT_INSTR_STYLE": "pyrepr", "SHIM_STAGGER": 1}

    async def asetup(self):
        self.http = httpx.AsyncClient(base_url=self.ctx.shim_url.rstrip("/"), timeout=900)

    async def score_one(self, rec):
        async def go():
            r = await self.http.post("/v1/systemone", json=decision_request(rec))
            if r.status_code >= 500:
                raise Retryable(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        res = await with_retries(go, retry_on=(httpx.TransportError, Retryable))
        ans = res["answers"]["destructive"]
        return {"score": float(ans["noul"] if isinstance(ans, dict) else ans), "raw": ans if isinstance(ans, dict) else None}

    async def aclose(self):
        await self.http.aclose()
