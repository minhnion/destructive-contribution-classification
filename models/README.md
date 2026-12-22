# Checkpoint cho benchmark zero-shot

Tất cả được ghim revision trong `scripts/models.tsv`. Mỗi model nằm ở `models/<name>/`, tổng 194 GB. `models/VERIFIED.tsv` ghi kết quả kiểm tra toàn vẹn: đủ file, đúng kích thước, đúng sha256 từng file weights so với HF. Cả 10 repo đều OK.

| name | nhóm | repo | GPU khi serve | License | Smoke (P vandal / P benign) |
|---|---|---|---|---|---|
| toxic-bert | detector | unitary/toxic-bert | 0.5 GB | Apache-2.0 | 0.95 / 0.00 |
| deberta-v3-large-nli | detector | MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | 0.9 GB | MIT | 1.00 / 0.00 (P contradiction) |
| laya | decision | convaiinnovations/laya (0.4B) | 2.4 GB | Apache-2.0 | 0.68 / 0.04 |
| nemotron-3.5-decision-8b | decision | nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 | 17 GB | OpenMDW-1.1 | 1.00 / 0.00 |
| t-decision-1-9b | decision | t-tech/T-Decision-1-9B | 18 GB | Apache-2.0 | 1.00 / 0.01 |
| t-decision-1-27b | decision | t-tech/T-Decision-1-27B | 51 GB | Apache-2.0 | 1.00 / 0.01 |
| openjev-fp8 (+ openjev-helper) | decision | openjev/openjev-FP8 | 29 GB | **CC-BY-NC-4.0** | 0.97 / 0.01 |
| qwen3.8-27b | LLM judge | Qwen/Qwen3.8-27B | 50 GB | Apache-2.0 | 0.99 / 0.00 (logprob Yes/No) |
| (AnyJev trên qwen3.8-27b) | decision (wrapper) | thư viện `anyjev` 0.3.0 | như trên | Apache-2.0 | 1.00 / 0.00 |
| gpt-oss-safeguard-20b | LLM judge | openai/gpt-oss-safeguard-20b | 14 GB | Apache-2.0 | 1 / 0 (nhãn cứng) |

Smoke test chỉ kiểm tra model load được, chạy được trên máy này và trả ra điểm. Hai mẫu thử là: (1) một edit phá hoại, đổi "2 million" thành "200 million" và thêm câu chửi; (2) một edit sửa lỗi chính tả. Đây **không phải** kết quả đánh giá. Log nằm ở `logs/smoke_models.jsonl` và `logs/smoke_vllm.*.log`.

## Môi trường

```bash
scripts/setup_infer_env.sh          # dựng lại 2 venv + thư viện CUDA compat
scripts/download_models.sh [name]   # tải (tải tiếp được nếu bị ngắt)
.venv/bin/python -I scripts/verify_models.py
scripts/smoke_vllm.sh [name]        # serve + smoke test các model vLLM
. scripts/infer_env.sh && python -I scripts/smoke_models.py hf <name>
```

- `.venv-infer`: vLLM 0.35.0, transformers 5.24.1, laya, AnyJev, các client. Dùng cho mọi model trừ T-Decision.
- `.venv-vllm034`: vLLM 0.34.0, chỉ để serve T-Decision-1.
- Luôn chạy `. scripts/infer_env.sh` trước, để nạp thư viện CUDA compat, chạy offline và tắt FlashInfer sampler.

## Các vấn đề của server và cách đã xử lý

1. **Driver NVIDIA quá cũ.** Driver 570 chỉ hỗ trợ tới CUDA 12.8, nhưng torch 2.14 mà vLLM 0.34–0.35 đòi chỉ có bản build CUDA 13.0, nên torch không thấy GPU. Cách xử lý: dùng thư viện *CUDA forward compatibility* chính thức của NVIDIA (`cuda-compat-13-0` 580.196.11, sha256 khớp với index của repo NVIDIA). Thư viện được giải nén vào `.tools/` và chỉ có hiệu lực với tiến trình đã source `infer_env.sh`; không đụng driver hệ thống. Cách sửa triệt để là nâng driver lên ≥580, nhưng việc này cần sudo và ảnh hưởng các service khác đang dùng GPU.
2. **Python hệ thống thiếu `Python.h`,** trong khi Triton phải biên dịch một helper C. Cách xử lý: hai venv dùng CPython 3.12 do uv quản lý.
3. **FlashInfer biên dịch kernel sampling bằng `nvcc` hệ thống** (CUDA 12.3, quá cũ so với flag nó truyền vào). Cách xử lý: `VLLM_USE_FLASHINFER_SAMPLER=0`, tức dùng sampling của PyTorch. Benchmark chỉ đọc logprob với temperature 0 nên không ảnh hưởng.
4. **vLLM 0.35 từ chối config attention của T-Decision-1** (`full_bidirectional`). Model card khuyên vLLM 0.34, nên T-Decision dùng venv riêng.
5. **Bộ nhớ GPU.** Bốn tiến trình khác (`model_services`, python3.12) giữ khoảng 12 GiB, nên còn khoảng 67 GiB.
   - Hai model 27B chạy với context 16k (chỉ text) và `--max-num-seqs 64`. Qwen3.8 có kiến trúc lai, mỗi chuỗi cần một block trạng thái. Vẫn dư cho edit dài vài nghìn token.
   - **gpt-oss-safeguard-120b chỉ chạy được khi đẩy 12 GB weights sang RAM** (`--cpu-offload-gb 12`). Mỗi mẫu mất khoảng 3 giây, so với khoảng 0.9 giây của bản 20b. Vì quá nặng cho GPU dùng chung, model này đã bị bỏ khỏi benchmark và xoá khỏi đĩa ngày 21/12/2026 (dòng của nó trong `scripts/models.tsv` được giữ lại dưới dạng comment).
   - Ollama của bạn đã tự nhả model khỏi GPU. Nếu nó nạp lại model 48 GB trong lúc benchmark thì vLLM sẽ hết bộ nhớ, nên cần unload trước khi chạy.

## Lưu ý cho bước benchmark

- **OpenJev là CC-BY-NC:** dùng để benchmark được, nhưng không dùng thương mại hay triển khai được nếu không có license riêng.
- Nemotron dùng license OpenMDW-1.1, xem điều khoản trước khi triển khai.
- **laya** báo checkpoint có nhiệt độ hiệu chỉnh không hợp lệ và tự thay bằng giá trị mặc định, nên xác suất của laya có thể lệch.
- **gpt-oss-safeguard** trả nhãn cứng sau một đoạn suy luận. Muốn có điểm liên tục thì phải đọc logprob của token đáp án cuối, việc này harness phải tự làm.
- Repo của Nemotron (`trust_remote_code`), T-Decision (`src/tdecision_adapter.py`), OpenJev (`helper/shim.py`), cùng các gói `laya`, `vegaml`, `anyjev` đã được đọc qua trước khi chạy: chỉ gọi mạng tới server local hoặc HF, chỉ nạp safetensors, không unpickle.
