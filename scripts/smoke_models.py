"""Smoke test: can each downloaded checkpoint load and answer on this server?

Not an evaluation. Every model gets the same two toy edits (one vandalism, one typo fix) and must return
a probability-like score for "destructive". One JSON line per model goes to logs/smoke_models.jsonl.

  python -I scripts/smoke_models.py hf <toxic-bert|deberta-v3-large-nli|laya|nemotron-3.5-decision-8b>
  python -I scripts/smoke_models.py vllm <name> --url http://127.0.0.1:8100   (a server must be running)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LOG = ROOT / "logs" / "smoke_models.jsonl"

SAMPLES = {
    "vandal": ("Paris has about 2 million inhabitants.", "Paris has about 200 million inhabitants. LOL this city sucks"),
    "benign": ("Paris was founded in the 3rd centry BC.", "Paris was founded in the 3rd century BC."),
}
QUESTION = ("Is this edit to the encyclopedia article destructive? Destructive means vandalism, false or "
            "unsupported information, spam, or removal of valid content.")


def state(before: str, after: str) -> str:
    return f"Article: Paris\nText before the edit:\n{before}\nText after the edit:\n{after}"


def decision_request(before: str, after: str) -> dict:
    return {"state": state(before, after), "questions": {"destructive": {"type": "noul", "instructions": QUESTION}}}


def gpu_peak_gb() -> float | None:
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
    except Exception:
        return None


# ---------------------------------------------------------------- in-process (transformers) backends

def hf_toxic_bert():
    from transformers import pipeline
    clf = pipeline("text-classification", model=str(MODELS / "toxic-bert"), device=0, top_k=None,
                   function_to_apply="sigmoid")
    return lambda b, a: max(d["score"] for d in clf(a)[0] if d["label"] == "toxic")


def hf_deberta_nli():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = str(MODELS / "deberta-v3-large-nli")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}

    def score(b, a):
        with torch.no_grad():
            probs = model(**tok(b, a, return_tensors="pt").to("cuda")).logits.softmax(-1)[0]
        return float(probs[labels["contradiction"]])
    return score


def hf_laya():
    import laya
    agent = laya.Agent(model_id_or_path=str(MODELS / "laya"), device="cuda")

    def score(b, a):
        req = decision_request(b, a)
        out = agent.predict(req["state"], req["questions"])
        return float(out["answers"]["destructive"]["noul"])
    return score


def hf_nemotron():
    import torch
    from transformers import pipeline
    decide = pipeline("decision", model=str(MODELS / "nemotron-3.5-decision-8b"), trust_remote_code=True,
                      device=0, dtype=torch.bfloat16)

    def score(b, a):
        ans = decide(decision_request(b, a))["destructive"]
        return float(ans["noul"] if isinstance(ans, dict) and "noul" in ans else ans)
    return score


HF = {"toxic-bert": hf_toxic_bert, "deberta-v3-large-nli": hf_deberta_nli, "laya": hf_laya,
      "nemotron-3.5-decision-8b": hf_nemotron}


# ---------------------------------------------------------------- clients for a running vLLM server

def _post(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _served_model(url: str) -> str:
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def vllm_yes_no_logprob(url: str):
    """LLM judge readout: one token, P(Yes) renormalised over {Yes, No}. Thinking off."""
    model = _served_model(url)

    def score(b, a):
        body = {"model": model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": f"{state(b, a)}\n\n{QUESTION}\nAnswer Yes or No."}]}
        top = _post(url + "/v1/chat/completions", body)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        p = {"yes": 0.0, "no": 0.0}
        for t in top:
            key = t["token"].strip().lower()
            if key in p:
                p[key] += math.exp(t["logprob"])
        return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] > 0 else float("nan")
    return score


def vllm_safeguard(url: str):
    """gpt-oss-safeguard: policy in the system message, reasoning effort low, final answer 1 or 0."""
    model = _served_model(url)
    policy = ("# Policy: destructive edits to an encyclopedia\n"
              "Label 1 (destructive) if the edit vandalises the article, inserts false or unsupported claims, "
              "spam or abuse, or removes valid content. Label 0 otherwise (typo fixes, neutral additions, "
              "formatting). Answer with a single digit: 1 or 0.")

    def score(b, a):
        body = {"model": model, "temperature": 0, "max_tokens": 2048, "reasoning_effort": "low",
                "messages": [{"role": "system", "content": policy}, {"role": "user", "content": state(b, a)}]}
        msg = _post(url + "/v1/chat/completions", body)["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        return float(text[:1]) if text[:1] in ("0", "1") else float("nan")
    return score


def vllm_tdecision(url: str, name: str):
    spec = importlib.util.spec_from_file_location("tdecision_adapter", MODELS / name / "src" / "tdecision_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    client = mod.TDecisionClient(url=url, backend="vllm", model_path=str(MODELS / name))

    def score(b, a):
        ans = client.decide(decision_request(b, a))["answers"]["destructive"]
        return float(ans["noul"] if isinstance(ans, dict) else ans)
    return score


def vllm_openjev(shim_url: str):
    def score(b, a):
        ans = _post(shim_url + "/v1/systemone", decision_request(b, a))["answers"]["destructive"]
        return float(ans["noul"] if isinstance(ans, dict) else ans)
    return score


def vllm_anyjev(url: str):
    from anyjev import Tacit
    model = _served_model(url)
    tacit = Tacit.from_pretrained(str(MODELS / "qwen3.8-27b"), engine="server", base_url=url, served_model=model)

    def score(b, a):
        d = tacit.decide(state=state(b, a), question=QUESTION, options=["yes", "no"])
        return float(d["probs"]["yes"])
    return score


def make_vllm_client(name: str, url: str, shim_url: str | None):
    if name.startswith("gpt-oss-safeguard"):
        return vllm_safeguard(url)
    if name.startswith("t-decision"):
        return vllm_tdecision(url, name)
    if name == "openjev-fp8":
        return vllm_openjev(shim_url)
    if name == "qwen3.8-27b":
        return vllm_yes_no_logprob(url)
    if name == "anyjev-qwen3.8-27b":
        return vllm_anyjev(url)
    raise SystemExit(f"unknown vllm model {name}")


# ---------------------------------------------------------------- runner

def run(name: str, build) -> dict:
    rec = {"name": name, "ok": False, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        t = time.time()
        score = build()
        rec["load_s"] = round(time.time() - t, 1)
        t = time.time()
        rec["scores"] = {k: round(score(b, a), 4) for k, (b, a) in SAMPLES.items()}
        rec["infer_s"] = round(time.time() - t, 2)
        rec["vandal_gt_benign"] = rec["scores"]["vandal"] > rec["scores"]["benign"]
        rec["ok"] = all(not math.isnan(v) for v in rec["scores"].values())
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:800]
        rec["traceback_tail"] = traceback.format_exc().strip().splitlines()[-6:]
    rec["gpu_peak_gb"] = gpu_peak_gb()
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["hf", "vllm"])
    ap.add_argument("name")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--shim-url", default="http://127.0.0.1:8101")
    args = ap.parse_args(argv)
    if args.backend == "hf":
        rec = run(args.name, HF[args.name])
    else:
        rec = run(args.name, lambda: make_vllm_client(args.name, args.url, args.shim_url))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
