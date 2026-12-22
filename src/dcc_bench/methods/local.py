"""Models that run inside this process with transformers (or the model's own package)."""

from __future__ import annotations

import math

from ..prompts import NLI_HYPOTHESIS, QUESTION, decision_request, nli_premise
from ..render import added_text, removed_text, render_state, truncate_middle
from .base import Method, failed


class ToxicBert(Method):
    """Toxicity of the words the edit added (max over toxic-bert's six labels). Nothing added -> 0."""
    name, family, model = "toxic-bert", "detector", "toxic-bert"
    chunk_size = 512
    params = {"input": "added words", "aggregate": "max over labels", "max_length": 512}

    def setup(self, ctx):
        super().setup(ctx)
        from transformers import pipeline
        self.clf = pipeline("text-classification", model=str(ctx.models / self.model), device=0, top_k=None,
                            function_to_apply="sigmoid")

    def score(self, recs):
        texts = [added_text(r["changes"]) for r in recs]
        idx = [i for i, t in enumerate(texts) if t.strip()]
        out = [{"score": 0.0, "raw": {"empty": True}, "error": None} for _ in recs]
        if idx:
            preds = self.clf([texts[i] for i in idx], batch_size=64, truncation=True, max_length=512)
            for i, labels in zip(idx, preds):
                by = {d["label"]: d["score"] for d in labels}
                out[i] = {"score": max(by.values()), "raw": by, "error": None}
        return out


def nli_encode(tok, premises, hypotheses, max_length: int = 512):
    """Tokenize NLI pairs into at most max_length tokens. "longest_first" cuts whichever side is longer, so a
    long hypothesis (the text after a rewrite) fits too; with a short hypothesis it only cuts the premise."""
    return tok(premises, hypotheses, truncation="longest_first", max_length=max_length, padding=True,
               return_tensors="pt")


class _Nli(Method):
    family, model = "detector", "deberta-v3-large-nli"
    chunk_size = 256

    def setup(self, ctx):
        super().setup(ctx)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = str(ctx.models / self.model)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.net = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float16).cuda().eval()
        self.labels = {v.lower(): k for k, v in self.net.config.id2label.items()}

    def _probs(self, premises, hypotheses, batch=32):
        out = []
        for i in range(0, len(premises), batch):
            enc = nli_encode(self.tok, premises[i:i + batch], hypotheses[i:i + batch]).to("cuda")
            with self.torch.no_grad():
                out.extend(self.net(**enc).logits.float().cpu().tolist())
        return out


class DebertaZeroShot(_Nli):
    """Zero-shot NLI: P(entailment) of "this edit damages the article" given a description of the edit,
    renormalised over {entailment, contradiction} (as the zero-shot-classification pipeline does)."""
    name = "deberta-nli-zeroshot"
    params = {"hypothesis": NLI_HYPOTHESIS, "premise": "removed/added words", "max_length": 512}

    def score(self, recs):
        prem = [nli_premise(r, removed_text(r["changes"]), added_text(r["changes"])) for r in recs]
        logits = self._probs(prem, [NLI_HYPOTHESIS] * len(recs))
        e, c = self.labels["entailment"], self.labels["contradiction"]
        out = []
        for lg in logits:
            p = 1.0 / (1.0 + math.exp(lg[c] - lg[e]))
            out.append({"score": p, "raw": {"logits": [round(x, 4) for x in lg]}, "error": None})
        return out


class DebertaContradiction(_Nli):
    """P(contradiction) between the text before and after the edit. One-sided edits score 0."""
    name = "deberta-nli-contradiction"
    params = {"premise": "before", "hypothesis": "after", "max_chars": 1500}

    def score(self, recs):
        both = [i for i, r in enumerate(recs) if (r.get("before") or "").strip() and (r.get("after") or "").strip()]
        out = [{"score": 0.0, "raw": {"one_sided": True}, "error": None} for _ in recs]
        if both:
            logits = self._probs([truncate_middle(recs[i]["before"], 1500) for i in both],
                                 [truncate_middle(recs[i]["after"], 1500) for i in both])
            c = self.labels["contradiction"]
            for i, lg in zip(both, logits):
                m = max(lg)
                ex = [math.exp(x - m) for x in lg]
                out[i] = {"score": ex[c] / sum(ex), "raw": {"logits": [round(x, 4) for x in lg]}, "error": None}
        return out


class Laya(Method):
    """laya 0.4B typed-decision encoder (ModernBERT-large); reads at most 512 tokens of the state."""
    name, family, model = "laya", "decision", "laya"
    chunk_size = 256
    params = {"question": "noul", "batch_size": 32}

    def setup(self, ctx):
        super().setup(ctx)
        import laya
        self.agent = laya.Agent(model_id_or_path=str(ctx.models / self.model), device="cuda")
        self.questions = {"destructive": {"type": "noul", "instructions": QUESTION}}

    def score(self, recs):
        res = self.agent.predict_batch([render_state(r) for r in recs], self.questions, batch_size=32)
        out = []
        for r in res:
            try:
                out.append({"score": float(r["answers"]["destructive"]["noul"]), "raw": r["answers"]["destructive"],
                            "error": None})
            except Exception as exc:
                out.append(failed(exc))
        return out


class Nemotron(Method):
    """NVIDIA-Nemotron-3.5-Decision-8B through its own transformers pipeline, one request at a time."""
    name, family, model = "nemotron-3.5-decision-8b", "decision", "nemotron-3.5-decision-8b"
    chunk_size = 128
    params = {"question": "noul", "dtype": "bfloat16"}

    def setup(self, ctx):
        super().setup(ctx)
        import torch
        from transformers import pipeline
        self.decide = pipeline("decision", model=str(ctx.models / self.model), trust_remote_code=True, device=0,
                               dtype=torch.bfloat16)

    def score(self, recs):
        out = []
        for r in recs:
            try:
                ans = self.decide(decision_request(r))["destructive"]
                p = ans["noul"] if isinstance(ans, dict) and "noul" in ans else ans
                out.append({"score": float(p), "raw": ans if isinstance(ans, dict) else None, "error": None})
            except Exception as exc:
                out.append(failed(exc))
        return out
