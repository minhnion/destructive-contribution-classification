# Destructive contribution classification

A standalone control layer for an internal LLM-Wiki. It labels each wiki edit as one of two classes:

- **destructive (1):** vandalism, false or unsupported claims (including silently changed numbers, dates or names), spam or promotion, and removal of valid content.
- **not destructive (0):** error fixes and plausible additions.

The input is the **before** and **after** text of a single edit, in English. The repo covers the classification problem only; there is no integration contract with the wiki service yet.

## Current results (no fine-tuning)

16 methods were first benchmarked on PAN-WVC-10. The strongest ones were then checked on two fresh test sets. The table shows average precision (AP), which is comparable within a column but not across columns, because the share of destructive edits differs.

| Method | PAN-WVC-10 (2009) | PAN-WVC-11 English (2010) | Wikipedia, Dec 2026 | Speed (edits/s) | License |
|---|---|---|---|---|---|
| **AnyJev L0 + Qwen3.8-27B** | **0.859** | 0.859 | **0.925** | 4.2 | Apache-2.0 |
| OpenJev-FP8 | 0.849 | 0.814 | 0.895 | 5.3 | CC-BY-NC-4.0 |
| Qwen3.8-27B judge (thinking off) | 0.834 | 0.829 | 0.899 | 4.4 | Apache-2.0 |
| T-Decision-1-27B | 0.807 | 0.812 | 0.868 | 7.9 | Apache-2.0 |
| T-Decision-1-9B, one question | 0.775 | 0.792 | 0.848 | 26.8 | Apache-2.0 |
| T-Decision-1-9B, five questions + small combiner | 0.902 | **0.894** | 0.887 | 6.5 | Apache-2.0 |
| gpt-oss-safeguard-20b | 0.688 | 0.735 | 0.819 | 28.1 | Apache-2.0 |

Main findings:
- **AnyJev on Qwen3.8-27B is the best single method on all three sets.** On both fresh sets its lead over the Qwen judge, OpenJev and both T-Decision models has a 95% confidence interval above zero.
- **Asking five narrow questions instead of one** adds 0.04–0.13 AP to the 9B model. The answers are combined by a logistic regression fitted on PAN-WVC-10 dev. This beats AnyJev on the PAN sets but not on the 2026 edits, partly because the regression learns PAN's narrower labels.
- **Thresholds do not transfer between datasets.** With the PAN threshold, AnyJev finds only 56% of the destructive 2026 edits (F1 0.71). Choosing the threshold on about 100 labelled edits from the target wiki raises F1 to about 0.85.
- **Subtle false claims remain hard.** With a tuned threshold, AnyJev finds 98% of crude vandalism but 60% of false claims. Many of those cannot be judged from the edit text alone.
- Off-the-shelf detectors (toxicity, NLI) are far behind. Letting a model reason before answering made results worse for both models tried.

About the test sets:
- **Wikipedia, Dec 2026** has 500 edits labelled by Claude, without human review. Reverted and kept edits were matched on the form of the edit. The 29.8% share of destructive edits comes from the sampling.
- **HelloFresh is excluded from conclusions.** It leaks its label through the *form* of the edit: a model that sees no words reaches AP 0.814 there, while the best LLM reaches 0.724. Check any new dataset with `scripts/check_shape_leak.py`.

Reports (in Vietnamese):
- [`Kiểm chứng trên dữ liệu mới và tách câu hỏi`](reports/Ki%E1%BB%83m%20ch%E1%BB%A9ng%20tr%C3%AAn%20d%E1%BB%AF%20li%E1%BB%87u%20m%E1%BB%9Bi%20v%C3%A0%20t%C3%A1ch%20c%C3%A2u%20h%E1%BB%8Fi.md): fresh test sets, split questions, score combination, thresholds and recommendations.
- [`Benchmark zero-shot phân loại edit phá hoại`](reports/Benchmark%20zero-shot%20ph%C3%A2n%20lo%E1%BA%A1i%20edit%20ph%C3%A1%20ho%E1%BA%A1i.md): the first benchmark of all 16 methods, GPU cost and label noise.

All tables are in [`results/summary.md`](results/summary.md).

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

# 5. Fresh test sets: one call per served model (see scripts/serve_lib.sh), then the CPU-only analysis
.venv/bin/python -I scripts/fetch_wiki_recent.py rebuild && .venv/bin/python -I scripts/label_sheet.py build   # refetch the edit texts, attach the committed labels
SPLITS=test DATASETS=wiki-2026-12,pan-wvc-11-en scripts/bench_server.sh qwen3.8-27b 0.80 anyjev-l0-qwen3.8-27b
python -I -m dcc_bench report && python -I scripts/combine_scores.py && python -I scripts/analyze_wiki.py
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
- **PAN-WVC-11** (Potthast and Holfeld 2011), English part only, has human labels. Edits already in PAN-WVC-10 are removed.
- **wiki-2026-12** is built by this repo from the public Wikipedia API. Only revision ids, labels and revert status are committed (`data/annotations/`); the edit text is CC BY-SA 4.0 and is fetched again by the script.
- **HelloFresh** (Franzmeyer et al., Findings ACL 2024) has proxy labels: whether the edit was reverted. The source repo has no LICENSE file, and the text is Wikipedia content.
- This repo does not redistribute the text of any dataset. The scripts download it from the sources.
- **Models:** each model's license is listed in `models/README.md`.
  - **OpenJev is non-commercial only** (CC-BY-NC-4.0).
  - Nemotron uses OpenMDW-1.1.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). That license does not cover the datasets and models the scripts download; each of those keeps its own license, listed above.
