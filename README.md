# Destructive contribution classification

A standalone control layer for an internal LLM-Wiki. It labels each wiki edit as one of two classes:

- **destructive (1):** vandalism, false or unsupported claims (including silently changed numbers, dates or names), spam or promotion, and removal of valid content.
- **not destructive (0):** error fixes and plausible additions.

The input is the **before** and **after** text of a single edit, in English. The repo covers the classification problem only; there is no integration contract with the wiki service yet.

## Current results (zero-shot, no fine-tuning)

16 methods were benchmarked on two datasets. Each method scored 10,095 edits on one shared A100 80GB. The decision threshold is chosen on dev and applied once to test.

| Method | PAN-WVC-10: AP / F1 | HelloFresh: AP / F1 (not reliable, see below) | Speed (edits/s) | License |
|---|---|---|---|---|
| **AnyJev L0 + Qwen3.8-27B** | **0.859 / 0.806** | 0.724 / 0.626 | 4.2 | Apache-2.0 |
| OpenJev-FP8 | 0.849 / 0.790 | 0.666 / 0.597 | 5.3 | CC-BY-NC-4.0 |
| Qwen3.8-27B judge (thinking off) | 0.834 / 0.746 | 0.682 / 0.597 | 4.4 | Apache-2.0 |
| T-Decision-1-27B | 0.807 / 0.729 | 0.638 / 0.589 | 7.9 | Apache-2.0 |
| T-Decision-1-9B | 0.775 / 0.692 | 0.627 / 0.560 | 26.8 | Apache-2.0 |
| Best baseline | 0.080 / 0.147 | 0.404 / 0.576 | – | – |

Main findings:
- Decision models and LLMs read through answer-token logprobs far outperform off-the-shelf detectors (toxicity, NLI).
- Letting a model reason before answering made results worse for both models tried: gpt-oss-safeguard-20b and Qwen3.8-27B with thinking on.
- Raw probabilities are miscalibrated for this task, so the threshold must be tuned on dev data.
- **Correction (2026-12-22): do not draw conclusions from the HelloFresh numbers.** The dataset leaks its label through the *form* of the edit: 37.1% of its kept edits are pure additions, against 0.1% of its reverted ones.
  - A small model that sees only edit length, number of changed regions and character-class shares, and no words, reaches AP 0.814 there. The best LLM reaches 0.724.
  - PAN-WVC-10 does not have this problem. Reproduce with `scripts/check_shape_leak.py`; numbers are in `results/shape_leak.json`.

The full report (in Vietnamese) covers confidence intervals, GPU cost, error analysis and label noise: [`reports/Benchmark zero-shot phân loại edit phá hoại.md`](reports/Benchmark%20zero-shot%20ph%C3%A2n%20lo%E1%BA%A1i%20edit%20ph%C3%A1%20ho%E1%BA%A1i.md). The full table for all 16 methods is in [`results/summary.md`](results/summary.md).

## Layout

```
src/dcc_data/      normalizes raw datasets into one JSONL schema with fixed splits, plus validation
src/dcc_bench/     benchmark harness: edit rendering, shared prompt, methods, score store, metrics
tests/             tests for the data pipeline (tests/) and the harness (tests/bench/)
scripts/           dataset and model download, environment setup, vLLM serving, full benchmark run
data/README.md     schema, split rules, quality flags, known shortcuts
models/README.md   checkpoints (pinned revisions), how they are served on this machine, environment fixes
results/           benchmark protocol, result tables, analysis
reports/           literature review (SOTA methods, dataset choice) and the benchmark report
research_notes/    background research notes
```

The docs under `data/`, `models/`, `results/`, `reports/` and `research_notes/` are written in Vietnamese. Code, comments and tests are in English.

The following are **not** committed, because they are too large or can be regenerated with the scripts:
- datasets (`data/raw`, `data/processed`, about 2.3 GB);
- model weights (about 194 GB);
- virtual environments;
- logs;
- per-edit score files (`results/scores/**/*.jsonl`). These also quote dataset text verbatim.

## Reproducing from scratch

You need Linux, an NVIDIA GPU (tested on an A100 80GB), [`uv`](https://docs.astral.sh/uv/), `curl`, and about 200 GB of disk space. Always run Python with `-I`, because downloaded data and the code shipped in model repos are untrusted.

```bash
# 1. Data: download, verify checksums (data/raw/MANIFEST.tsv), normalize, validate
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]' huggingface_hub
scripts/download_raw.sh
scripts/normalize_all.sh 16

# 2. Models: download at the revisions pinned in scripts/models.tsv, then verify sha256
scripts/download_models.sh            # or: scripts/download_models.sh <name>
.venv/bin/python -I scripts/verify_models.py

# 3. Inference environments: vLLM 0.35 and 0.34, plus NVIDIA CUDA forward-compat libraries
scripts/setup_infer_env.sh

# 4. Benchmark: orchestrates the vLLM servers on the GPU and resumes if interrupted
LIMIT=40 RESULTS=results/trial scripts/bench_all.sh   # end-to-end trial run
scripts/bench_all.sh                                  # full run (about 6 hours on an A100)
. scripts/infer_env.sh && python -I scripts/analyze_bench.py
```

`scripts/setup_infer_env.sh` and `scripts/infer_env.sh` work around a host driver (570) that is older than the CUDA runtime vLLM ships with. They do this through NVIDIA's CUDA forward-compatibility libraries, which only affect processes that source `infer_env.sh`. If your driver is 580 or newer, the compat libraries are not needed. The GPU memory fractions in `scripts/serve_lib.sh` (0.45–0.83 of an 80 GB card) assume other processes already hold about 12 GiB. Adjust them for your GPU.

Tests:

```bash
.venv/bin/python -I -m pytest -o addopts="" -q tests --ignore=tests/bench
HF_HUB_OFFLINE=1 .venv-infer/bin/python -I -m pytest -o addopts="" -q -p no:cacheprovider tests --rootdir .
```

The harness tests use a fake vLLM server, so they need no GPU. Some of them need tokenizers from `models/`, and they skip themselves when a tokenizer is missing.

## Data and licenses

- **PAN-WVC-10** (Potthast 2010) has human labels. The Zenodo page gives its license as CC BY 4.0, and the Wikipedia text inside it is CC BY-SA.
- **HelloFresh** (Franzmeyer et al., Findings ACL 2024) has proxy labels: whether the edit was reverted. The source repo has no LICENSE file, and the text is Wikipedia content.
- This repo does not redistribute either dataset. The scripts download them from their sources at pinned versions.
- **Models:** each model's license is listed in `models/README.md`.
  - **OpenJev is non-commercial only** (CC-BY-NC-4.0).
  - Nemotron uses OpenMDW-1.1.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). That license does not cover the datasets and models the scripts download; each of those keeps its own license, listed above.
