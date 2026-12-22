# Benchmark zero-shot: phân loại edit phá hoại

Mọi method đều chạy **inference trực tiếp**, không training, không fine-tune, không tune prompt theo dữ liệu. Code nằm ở `src/dcc_bench/`, test ở `tests/bench/`.

## Giao thức

- **Dữ liệu:** split `dev` và `test` của `pan-wvc-10` và `hellofresh-wiki` (`data/processed/`).
  - Chỉ dùng *text track*: bỏ các edit có cờ `empty_change`, tức chỉ đổi markup và không còn plain text nào để đọc.
  - Kết quả: PAN dev 2,614 / test 2,640; HelloFresh dev 801 / test 4,040.
- **Input chung:** mọi method đọc cùng một cách hiển thị edit (`render.py`).
  - Gồm tên bài, mục, word diff (`[-bỏ-] {+thêm+}`), text trước, text sau, và ngữ cảnh (chỉ PAN có).
  - Mỗi trường có ngân sách độ dài riêng, giữ phần đầu và phần cuối. Cả khối tối đa khoảng 7,000 ký tự.
- **Câu hỏi chung** nằm ở `prompts.py`: một định nghĩa duy nhất của "destructive", dùng cho decision model, LLM judge và policy của gpt-oss-safeguard.
- **Đầu ra:** mỗi method trả xác suất P(destructive).
  - Model sinh text được đọc bằng logprob của token trả lời, không parse chữ.
- **Ngưỡng:** chọn ngưỡng cho F1 cao nhất trên dev, rồi áp dụng một lần lên test.
  - Có báo thêm F1 tại ngưỡng 0.5 và "oracle F1", tức ngưỡng tốt nhất trên chính test. Oracle F1 chỉ để tham khảo, không dùng để xếp hạng.
- **Metric:**
  - AP (PR-AUC) là metric chính, vì PAN chỉ có 7% positive.
  - ROC-AUC.
  - F1, P, R tại ngưỡng dev.
  - Brier, ECE.
  - Khoảng tin cậy 95% bằng bootstrap 1,000 lần trên test.
- **Tập con:**
  - HelloFresh `with_deletion` (`before` khác rỗng). Tập này loại bỏ đường tắt "edit thuần thêm thì gần như không bị revert".
  - PAN `high_agreement` (bỏ các edit có cờ `low_agreement`).
- **Dòng lỗi:** dòng nào không lấy được điểm sẽ được tính là 0.5 và đếm ở cột `failed`.

## Các method

| method | nhóm | model | cách lấy điểm |
|---|---|---|---|
| all-positive, has-deletion, deleted-share | baseline | – | luôn 1; 1 nếu có xoá text; tỉ lệ từ bị xoá |
| toxic-bert | detector | unitary/toxic-bert | max của 6 nhãn toxicity trên các từ được thêm |
| deberta-nli-zeroshot | detector | DeBERTa-v3-large NLI | P(entailment) của câu "edit này phá bài" |
| deberta-nli-contradiction | detector | như trên | P(contradiction) giữa text trước và sau |
| laya | decision | laya 0.4B | câu hỏi `noul`, đọc tối đa 512 token |
| nemotron-3.5-decision-8b | decision | NVIDIA Nemotron-3.5-Decision-8B | câu hỏi `noul`, pipeline transformers |
| t-decision-1-9b, t-decision-1-27b | decision | T-Decision-1 | câu hỏi `noul`, adapter của repo trên vLLM 0.34 |
| openjev-fp8 | decision | OpenJev-FP8 (27B) | câu hỏi `noul`, qua shim của repo, cấu hình theo model card |
| anyjev-l0-qwen3.8-27b | decision | AnyJev L0 trên Qwen3.8-27B | cả hai thứ tự Yes/No, cộng content-free prior |
| qwen3.8-27b-judge | LLM judge | Qwen3.8-27B, tắt thinking | P(Yes) ở token đầu, trung bình hai thứ tự Yes/No và No/Yes |
| qwen3.8-27b-think | LLM judge | Qwen3.8-27B, bật thinking (effort low, tối đa 1,024 token) | P(Yes) ở token đầu tiên sau `</think>` |
| gpt-oss-safeguard-20b-direct | LLM judge | gpt-oss-safeguard-20b | policy; mở luôn final channel, đọc P(1) |
| gpt-oss-safeguard-20b-reason | LLM judge | như trên | suy luận (effort low), sau đó đọc P(1) ở token đầu của câu trả lời cuối |

## Chạy lại

```bash
scripts/bench_all.sh                                   # chạy toàn bộ; tự resume, server nào không còn việc thì không khởi động
LIMIT=40 RESULTS=results/trial scripts/bench_all.sh    # chạy thử end-to-end, 40 edit mỗi split
. scripts/infer_env.sh
python -I -m dcc_bench list                            # danh sách method
python -I -m dcc_bench pending <method...>             # số dòng còn phải chấm
python -I -m dcc_bench score <method...> [--limit N]   # cần server đang chạy nếu method dùng vLLM
python -I -m dcc_bench report                          # ra results/summary.{json,md}
```

**Lịch GPU** (A100 80GB dùng chung, khoảng 12 GiB thuộc các service khác):
1. gpt-oss-safeguard-20b chiếm 45% GPU. Song song với nó là lane in-process: baseline, toxic-bert, DeBERTa, laya, Nemotron.
2. Sau đó lần lượt t-decision-1-9b, openjev-fp8, t-decision-1-27b và qwen3.8-27b, mỗi model chiếm 80–83% GPU.

Mỗi lúc chỉ có một server vLLM. Không có server nào khởi động trong lúc một process khác đang nạp model.

Lần chạy full ngày 21/12/2026 mất 355 phút, cho 161,520 dòng điểm (16 method × 10,095 edit) và 0 dòng lỗi. Riêng `qwen3.8-27b-think` chiếm khoảng 2.8 giờ. Kết quả và nhận xét nằm trong `reports/Benchmark zero-shot phân loại edit phá hoại.md`.

## File

```
results/scores/<method>/config.json                    model, revision, version của prompt và render
results/scores/<method>/<dataset>.<split>.jsonl        {"id","label","score","raw","error"} cho từng edit
results/scores/<method>/runs.jsonl                     thời gian và tốc độ của mỗi lần chạy
results/summary.json, results/summary.md               bảng kết quả
logs/bench/                                            log của driver, server và scoring
```

Đổi prompt hoặc cách render thì phải tăng `PROMPT_VERSION` hoặc `RENDER_VERSION`. Khi đó config hash thay đổi, và harness sẽ từ chối trộn điểm cũ với điểm mới, trừ khi chạy với `--fresh`.
