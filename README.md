# Phân loại đóng góp phá hoại (destructive contribution classification)

Repo này là một lớp kiểm soát chạy riêng, đứng cạnh một LLM-Wiki nội bộ. Việc của nó là phân loại mỗi edit vào một trong hai nhãn:

- **destructive (1):** edit phá hoại. Bao gồm vandalism, thông tin sai hoặc không có cơ sở (kể cả lặng lẽ đổi số liệu, ngày tháng, tên riêng), spam hoặc quảng cáo, và xoá nội dung hợp lệ.
- **không phá hoại (0):** gồm sửa lỗi và bổ sung hợp lý.

Input là văn bản **trước** và **sau** của một edit, bằng tiếng Anh. Hiện repo chỉ giải bài toán phân loại, chưa có contract tích hợp với service wiki.

## Kết quả hiện tại (zero-shot, chưa fine-tune)

Đã benchmark 16 method trên hai bộ dữ liệu. Mỗi method chấm 10,095 edit, dùng một A100 80GB dùng chung. Ngưỡng được chọn trên dev, rồi áp một lần lên test.

| Method | PAN-WVC-10: AP / F1 | HelloFresh: AP / F1 | Tốc độ (edit/s) | License |
|---|---|---|---|---|
| **AnyJev L0 + Qwen3.8-27B** | **0.859 / 0.806** | **0.724 / 0.626** | 4.2 | Apache-2.0 |
| OpenJev-FP8 | 0.849 / 0.790 | 0.666 / 0.597 | 5.3 | CC-BY-NC-4.0 |
| Qwen3.8-27B judge (tắt thinking) | 0.834 / 0.746 | 0.682 / 0.597 | 4.4 | Apache-2.0 |
| T-Decision-1-27B | 0.807 / 0.729 | 0.638 / 0.589 | 7.9 | Apache-2.0 |
| T-Decision-1-9B | 0.775 / 0.692 | 0.627 / 0.560 | 26.8 | Apache-2.0 |
| Baseline tốt nhất | 0.080 / 0.147 | 0.404 / 0.576 | – | – |

Báo cáo đầy đủ, gồm khoảng tin cậy, chi phí GPU, phân tích lỗi và nhiễu nhãn: [`reports/Benchmark zero-shot phân loại edit phá hoại.md`](reports/Benchmark%20zero-shot%20ph%C3%A2n%20lo%E1%BA%A1i%20edit%20ph%C3%A1%20ho%E1%BA%A1i.md). Bảng đầy đủ của cả 16 method nằm ở [`results/summary.md`](results/summary.md).

## Cấu trúc

```
src/dcc_data/      chuẩn hoá dữ liệu thô về một schema JSONL, chia split cố định, validate
src/dcc_bench/     harness benchmark: render edit, prompt chung, các method, lưu điểm, tính metric
tests/             test cho pipeline dữ liệu (tests/) và cho harness (tests/bench/)
scripts/           tải dữ liệu và model, dựng môi trường, serve vLLM, chạy toàn bộ benchmark
data/README.md     schema, cách chia split, quality flag, các đường tắt cần biết
models/README.md   các checkpoint (ghim revision), cách serve trên máy này, các vấn đề môi trường đã xử lý
results/           giao thức benchmark, bảng kết quả, phân tích
reports/           tổng quan tài liệu (SOTA, chọn dataset) và báo cáo benchmark
research_notes/    ghi chú nghiên cứu nền
```

Những thứ **không** được commit, vì quá lớn hoặc có thể tạo lại bằng script:
- dữ liệu (`data/raw`, `data/processed`, khoảng 2.3 GB);
- model (khoảng 194 GB);
- các venv;
- log;
- file điểm của từng edit (`results/scores/**/*.jsonl`). Các file này còn trích nguyên văn text của dataset.

## Chạy lại từ đầu

Cần Linux, GPU NVIDIA (đã chạy trên A100 80GB), `uv`, `curl` và khoảng 200 GB ổ đĩa. Luôn chạy Python với `-I`, vì dữ liệu và code trong repo model là nguồn không tin cậy.

```bash
# 1. Dữ liệu: tải, kiểm checksum (data/raw/MANIFEST.tsv), chuẩn hoá, validate
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]' huggingface_hub
scripts/download_raw.sh
scripts/normalize_all.sh 16

# 2. Model: tải theo revision đã ghim trong scripts/models.tsv, rồi kiểm sha256
scripts/download_models.sh            # hoặc: scripts/download_models.sh <name>
.venv/bin/python -I scripts/verify_models.py

# 3. Môi trường inference: vLLM 0.35 và 0.34, thư viện CUDA forward-compat
scripts/setup_infer_env.sh

# 4. Benchmark: tự điều phối server vLLM trên GPU, chạy tiếp được nếu bị ngắt
LIMIT=40 RESULTS=results/trial scripts/bench_all.sh   # chạy thử end-to-end
scripts/bench_all.sh                                  # chạy full (khoảng 6 giờ trên A100)
. scripts/infer_env.sh && python -I scripts/analyze_bench.py
```

Test:

```bash
.venv/bin/python -I -m pytest -o addopts="" -q tests --ignore=tests/bench
HF_HUB_OFFLINE=1 .venv-infer/bin/python -I -m pytest -o addopts="" -q -p no:cacheprovider tests --rootdir .
```

Các test của harness dùng một server vLLM giả, nên không cần GPU. Nhưng chúng cần tokenizer trong `models/`: test nào không tìm thấy tokenizer sẽ tự skip.

## Dữ liệu và license

- **PAN-WVC-10** (Potthast 2010): nhãn do người gán. Trang Zenodo ghi license CC BY 4.0, phần văn bản Wikipedia theo CC BY-SA.
- **HelloFresh** (Franzmeyer et al., Findings ACL 2024): nhãn proxy, tức edit có bị revert hay không. Repo gốc không có file LICENSE, văn bản là nội dung Wikipedia. Repo này không phát hành lại dữ liệu; script tải trực tiếp từ nguồn tại commit đã ghim.
- **Model:** license của từng model được ghi trong `models/README.md`. **OpenJev chỉ dùng được cho mục đích phi thương mại** (CC-BY-NC-4.0). Nemotron dùng OpenMDW-1.1.
