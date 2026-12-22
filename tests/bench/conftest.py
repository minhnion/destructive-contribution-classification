"""A fake vLLM server (and OpenJev shim) for testing the HTTP methods against real tokenizers."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


class FakeVLLM:
    def __init__(self, tokenizer, pos_id, neg_id, gen_text="", fail_first=0):
        self.tok, self.pos_id, self.neg_id, self.gen_text = tokenizer, pos_id, neg_id, gen_text
        self.fail_first = fail_first
        self.requests = []
        self.lock = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"data": [{"id": "fake-model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.requests.append(body)
                    if fake.fail_first > 0:
                        fake.fail_first -= 1
                        return self._send(500, {"error": "overloaded"})
                if self.path == "/v1/systemone":
                    p = 0.95 if "sucks" in body["state"] else 0.05
                    return self._send(200, {"answers": {"destructive": {"noul": p}}})
                prompt = body["prompt"]
                text = fake.tok.decode(prompt) if isinstance(prompt, list) else prompt
                if "TOO LONG" in text:
                    return self._send(400, {"error": "prompt too long"})
                if body.get("max_tokens") == 1:
                    p = 0.9 if "sucks" in text else 0.2  # the policy text itself says LOL
                    if "Answer No or Yes" in text:
                        p -= 0.1
                    top = {f"token_id:{fake.pos_id}": math.log(p), f"token_id:{fake.neg_id}": math.log(1 - p)}
                    return self._send(200, {"choices": [{"index": 0, "text": "", "logprobs": {"top_logprobs": [top]}}]})
                return self._send(200, {"choices": [{"index": 0, "text": fake.gen_text, "finish_reason": "stop"}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def prompts(self):
        return [self.tok.decode(r["prompt"]) for r in self.requests if isinstance(r.get("prompt"), list)]

    def close(self):
        self.httpd.shutdown()


@pytest.fixture(scope="session")
def qwen_tok():
    if not (MODELS / "qwen3.8-27b" / "tokenizer.json").exists():
        pytest.skip("qwen3.8-27b tokenizer not downloaded")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODELS / "qwen3.8-27b"))


@pytest.fixture(scope="session")
def gptoss_tok():
    if not (MODELS / "gpt-oss-safeguard-20b" / "tokenizer.json").exists():
        pytest.skip("gpt-oss-safeguard-20b tokenizer not downloaded")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODELS / "gpt-oss-safeguard-20b"))


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    import dcc_bench.methods.base as base
    monkeypatch.setattr(base, "RETRY_DELAY", 0.01)


VANDAL = {"id": "t:1", "title": "Paris", "section": None, "label": 1, "context": "",
          "before": "Paris has about 2 million inhabitants.", "after": "Paris has about 200 million inhabitants. LOL this city sucks",
          "changes": [{"before": "Paris has about 2 million inhabitants.",
                       "after": "Paris has about 200 million inhabitants. LOL this city sucks"}]}
BENIGN = {"id": "t:2", "title": "Paris", "section": "History", "label": 0, "context": "",
          "before": "founded in the 3rd centry BC", "after": "founded in the 3rd century BC",
          "changes": [{"before": "founded in the 3rd centry BC", "after": "founded in the 3rd century BC"}]}
