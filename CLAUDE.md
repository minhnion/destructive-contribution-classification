# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A binary classifier layer, kept separate from an internal LLM-Wiki service, that decides whether a wiki edit is *destructive*. Destructive covers vandalism, false or unsupported claims, spam, and removal of valid content. Error fixes and plausible additions are not destructive.

- **Input:** the (before, after) text of one edit. Wiki content is English.
- **Scope:** classification only. There is no integration contract with the wiki service yet, so don't design one unasked.
- **Language:** the root `README.md` is in English. The other docs and reports (`reports/`, `research_notes/`, `data/`, `models/` and `results/` READMEs) are in Vietnamese. Code, comments and tests are in English.

## Two packages (both in `src/`, installed editable by `pyproject.toml`)

- `dcc_data`: normalizes raw datasets into one JSONL schema. Commands are `python -I -m dcc_data {pan,pan11,hellofresh,validate}`; `wiki-2026-12` is built by `scripts/fetch_wiki_recent.py` and `scripts/label_sheet.py` (rebuild it from the committed annotations with `fetch_wiki_recent.py rebuild`). The schema and per-dataset conventions are documented in `data/README.md`.
- `dcc_bench`: the zero-shot benchmark harness. Commands are `python -I -m dcc_bench {list,score,pending,report}`. The protocol is documented in `results/README.md`.

## Environments

There are three venvs, none committed.

| Venv | Python | Used for |
|---|---|---|
| `.venv` | 3.11 | `dcc_data`, the data tests, and the `hf` CLI used by `scripts/download_models.sh` |
| `.venv-infer` | uv-managed 3.12 | vLLM 0.35, transformers 5.24, laya, anyjev, sklearn. Runs everything in `dcc_bench` |
| `.venv-vllm034` | uv-managed 3.12 | vLLM 0.34, only to *serve* T-Decision-1. vLLM 0.35 rejects its attention config |

- `scripts/setup_infer_env.sh` rebuilds the two inference venvs. It also unpacks NVIDIA's CUDA 13.0 forward-compat libs into `.tools/`, because the host driver (570) is older than the CUDA runtime torch ships with.
- **Always** `. scripts/infer_env.sh` before running GPU code. It sets `LD_LIBRARY_PATH` to the compat libs, `VLLM_USE_FLASHINFER_SAMPLER=0` and `HF_HUB_OFFLINE=1`. Prefix with `DCC_VENV=.venv-vllm034` to pick the other venv.

## Commands

Always run Python with `-I`, because model repos and raw data are untrusted.

```bash
# tests
.venv/bin/python -I -m pytest -o addopts="" -q tests --ignore=tests/bench                    # data pipeline (122)
HF_HUB_OFFLINE=1 .venv-infer/bin/python -I -m pytest -o addopts="" -q -p no:cacheprovider tests --rootdir .   # everything (190)
HF_HUB_OFFLINE=1 .venv-infer/bin/python -I -m pytest -o addopts="" -q -p no:cacheprovider tests/bench/test_metrics.py::test_average_precision_hand_example --rootdir .

# data (deterministic: a rerun gives identical splits)
scripts/download_raw.sh && scripts/normalize_all.sh 16

# models: pinned revisions in scripts/models.tsv
scripts/download_models.sh [name]; .venv/bin/python -I scripts/verify_models.py

# benchmark
scripts/bench_all.sh                                   # full run, resumable, orchestrates GPU servers
LIMIT=40 RESULTS=results/trial scripts/bench_all.sh    # end-to-end trial on 40 records per split
. scripts/infer_env.sh && python -I -m dcc_bench score <method> --limit 20   # needs the method's server already up
python -I -m dcc_bench report && python -I scripts/analyze_bench.py
SPLITS=test DATASETS=wiki-2026-12,pan-wvc-11-en scripts/bench_server.sh SERVER UTIL METHOD...   # one server, chosen sets
python -I scripts/combine_scores.py; python -I scripts/analyze_wiki.py   # CPU only, read the score files
```

## Benchmark architecture (`src/dcc_bench`)

The flow is `data.load_split` → `render` + `prompts` → `Method.score(chunk)` → `store.ScoreStore` → `report`.

**Data and prompts**
- `data.load_split` reads `data/processed/<ds>/<split>.jsonl` and drops `empty_change` records (the "text track").
- `render.render_state` turns a record into the single text every method reads: title, section, word diff, before, after, context. Each field has its own character budget and is truncated in the middle.
- `prompts.py` holds the one shared definition of "destructive". It is phrased as a decision-model question, a judge prompt and a gpt-oss-safeguard policy.
- Changing either rendering or prompts requires bumping `RENDER_VERSION` or `PROMPT_VERSION`.

**Methods**
- Every method returns P(destructive) per record. The registry is `methods/__init__.py:METHODS`.
- `*-split` methods ask five narrow questions (`prompts.SPLIT_QUESTIONS`) and keep every answer in `raw.q`. `combine.py` turns answers or several methods' scores into one score with a logistic regression fitted on PAN-10 dev.
- `Method.server` names the vLLM model a method needs; `dcc_bench list --server X` lists the methods per server. `scripts/serve_lib.sh` maps a server name to `vllm serve` args and GPU utilisation. `bench_all.sh` names the methods for each server explicitly, and uses `pending` to skip servers that have no work left.
- In-process methods live in `methods/local.py` (toxic-bert, DeBERTa NLI, laya, Nemotron). `methods/baselines.py` holds the shortcut baselines.
- Served methods in `methods/served.py` talk to vLLM's OpenAI `/v1/completions` on `:8100`. OpenJev goes through its repo's shim on `:8101`.
- T-Decision's client adapter is imported at runtime from `models/<name>/src/tdecision_adapter.py`, which is third-party code.
- `AsyncMethod` runs requests concurrently with per-record error capture and retries.

**LLM readout** (`readout.py`)
- Scores come from the logprob of the answer token, never from parsed text. vLLM 0.35 reports `raw_logprobs` by default, so `allowed_token_ids` does **not** restrict the reported top-k.
- Readouts request the top 20 tokens with `return_tokens_as_token_ids` and look up label token ids (`binary_prob_from_top`). AnyJev uses a custom `_TopKBackend` for the same reason.
- gpt-oss uses harmony: open `<|channel|>final<|message|>` and read P("1"). The "Current date" line in the chat template is pinned, to keep prompts deterministic.

**Score store** (`store.py`)
- Writes one JSONL per method/dataset/split under `results/scores/<method>/`, plus a `config.json`. The hash in `config.json` covers model revision, prompt and render versions, and params.
- A different hash raises `ConfigMismatch` unless you pass `--fresh`.
- Resume skips ids that are already scored. Error rows are retried; NaN is stored as null.

**Report** (`report.py`)
- The threshold is chosen for best F1 on dev, then applied once to test. AP is the primary metric.
- Test-only sets (`pan-wvc-11-en`, `wiki-2026-12`) take their dev from PAN-10 (`data.DEV_FROM`). `load_split("pan-wvc-11-en", "test")` returns a fixed 4,000-edit subset unless `full=True`.
- Also reported: bootstrap CIs, subsets (HelloFresh `with_deletion`, PAN `high_agreement`) and throughput from `runs.jsonl`.
- A method whose ids don't cover the eval set is reported as incomplete.

## GPU rules (shared A100 80GB)

- About 12 GiB belongs to other users' services. Never stop GPU processes you didn't start. The user's Ollama is the one exception: it may be unloaded.
- Run one vLLM server at a time, and start none while another process is loading a model.
- gpt-oss-safeguard-20b runs at 45% so the in-process lane can share the GPU. The 27B models need about 80–83%.
- Anything that needs CPU offload counts as too heavy. gpt-oss-safeguard-120b was dropped and deleted for this reason.
- `bench_all.sh` starts `vllm` directly (not via a wrapper), so the PID it kills is the real server. If you launch servers by hand, kill the EngineCore child too.

## Data caveats that affect any new method

- **Do not draw conclusions from HelloFresh.** Its label leaks through the form of the edit: a model that reads no words (`dcc_bench.shape`) gets AP 0.814, above every LLM. Run `scripts/check_shape_leak.py` on any new dataset before trusting scores on it, and do not train on HelloFresh.
- **PAN is 8% positive.** Report AP and positive-class F1, not accuracy.
- **Report every dataset separately.** Their label definitions differ: PAN marks mostly crude vandalism, and pure removals are labelled destructive less often than other edits (2.5% against 8.8% overall in PAN-10 train); `wiki-2026-12` follows this project's broader definition. A combination fitted on PAN therefore learns to ignore removals.
- **`wiki-2026-12` is labelled by Claude** (500 edits, treated as trusted by the user). Whether unexplained removal of valid content counts as destructive is undecided, so report results with and without `removal`.
- **Thresholds do not transfer from PAN.** At the PAN threshold every method misses about half of the destructive edits in `wiki-2026-12`.
- `data/`, `models/`, per-edit score files and logs are not committed. Score files quote dataset text, including third-party personal data.
- Code is Apache-2.0 (`LICENSE`). Datasets and models keep their own licenses; OpenJev is non-commercial.
