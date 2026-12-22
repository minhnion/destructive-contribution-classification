# Benchmark zero-shot: phân loại edit phá hoại (before, after)

*Ngày 21/12/2026. Mọi method chạy inference trực tiếp trên một A100 80GB dùng chung. Không có training, không fine-tune, không tune prompt.*

> **Đính chính ngày 22/12/2026: không dùng số HelloFresh trong báo cáo này để kết luận.**
> - Bộ HelloFresh gốc để lộ nhãn qua *hình dạng* của edit. Trong file CSV gốc, 37.1% edit được giữ là thuần thêm, còn ở edit bị revert chỉ có 0.1%.
> - Một mô hình nhỏ chỉ nhìn độ dài, số vùng sửa và tỉ lệ chữ hoa/số/dấu câu, không đọc từ nào, đạt AP 0.814 (AUC 0.902). Con số này cao hơn mọi LLM trong bảng (tốt nhất 0.724).
> - Khi chỉ so các edit có hình dạng tương tự nhau, AUC của AnyJev giảm từ 0.814 xuống 0.723, gần bằng Qwen judge (0.716). Vì vậy kết luận "AnyJev thắng rõ trên HelloFresh" không còn vững.
> - PAN không bị như vậy: AUC của các method mạnh gần như giữ nguyên (AnyJev 0.967 và 0.965). Các kết luận dựa trên PAN vẫn đúng.
> - Đo lại bằng `scripts/check_shape_leak.py`, kết quả ở `results/shape_leak.json`.
> - Kết quả trên hai bộ kiểm tra mới thay cho HelloFresh nằm ở báo cáo `Kiểm chứng trên dữ liệu mới và tách câu hỏi.md`.

## Tóm tắt

1. **Tốt nhất trên PAN: AnyJev L0 chạy trên Qwen3.8-27B** (AP 0.859, F1 0.806).
   - Bám sát ngay sau là OpenJev-FP8 và Qwen3.8-27B ở vai judge. Trên PAN, khoảng tin cậy của ba method này chồng lên nhau.
2. **Nhóm decision model và LLM đọc logprob vượt xa nhóm detector có sẵn.** toxic-bert chỉ bắt được phá hoại thô trên PAN (AP 0.55). DeBERTa NLI và laya gần như ngang baseline.
3. **HelloFresh: số liệu dưới đây không phản ánh khả năng phát hiện phá hoại (xem đính chính).**
   - Xét theo F1, method tốt nhất chỉ hơn đường tắt "có xoá text" khoảng 5 điểm (0.626 so với 0.576).
   - Xét theo AP thì khoảng cách rõ hơn nhiều (0.724 so với 0.404).
   - Tập con có xoá text (`with_deletion`) chỉ gỡ được một phần đường tắt, nên AP 0.746 ở đây cũng không dùng để kết luận.
4. **Cho model suy luận trước khi trả lời làm kết quả kém đi, ở cả hai model.**
   - Qwen3.8-27B bật thinking: AP PAN 0.682 so với 0.834 khi tắt, AP HelloFresh 0.589 so với 0.682. Đổi lại nó chậm hơn 4 lần.
   - gpt-oss-safeguard-20b có reasoning: AP PAN 0.342 so với 0.688 khi đọc thẳng. Khi suy luận, model gắn cờ 42% edit của PAN là phá hoại (precision 0.19 nếu lấy nhãn cứng), và điểm bị dồn về 0 hoặc 1.
5. **Xác suất của các decision model chưa được hiệu chỉnh cho bài này. Luôn phải chọn ngưỡng trên dev.** Ví dụ trên PAN, F1 tại ngưỡng 0.5 của AnyJev chỉ là 0.24, trong khi tại ngưỡng chọn trên dev là 0.81. Ngưỡng chọn trên dev chuyển sang test tốt: F1 trên test chỉ kém "oracle F1" 0.01–0.02.
6. **Nhiễu nhãn ở cả hai bộ.** Nhiều false positive có điểm cao nhất thực chất là phá hoại nhưng mang nhãn sạch (ví dụ ở dưới). Vì vậy con số tuyệt đối có thể thấp hơn chất lượng thật; chưa đo được nhiễu này lớn đến đâu.

## Thiết lập

Chi tiết giao thức nằm ở `results/README.md`. Tóm tắt:

- **Dữ liệu:** split dev và test, *text track*, tức bỏ các edit chỉ đổi markup.
  - PAN-WVC-10: test 2,640 edit, trong đó 210 phá hoại (8.0%); dev 2,614 edit.
  - HelloFresh: test 4,040 edit, trong đó 1,241 bị revert (30.7%), toàn bộ là edit tháng 5/2024; dev 801 edit.
- **Input chung:** mọi method đọc cùng một cách hiển thị edit (tên bài, mục, word diff, text trước, text sau) và cùng một định nghĩa "destructive".
- **Cách lấy điểm:** mỗi method trả xác suất. LLM được đọc bằng logprob của token trả lời, không parse text.
- **Ngưỡng và metric:** ngưỡng chọn cho F1 cao nhất trên dev, áp một lần lên test.
  - Metric chính là AP (PR-AUC).
  - Khoảng tin cậy 95% bằng bootstrap 1,000 lần.
- **Chất lượng chạy:** 0 dòng lỗi trên toàn bộ 16 method × 10,095 edit.

## Kết quả trên test

### PAN-WVC-10 (nhãn người gán, chủ yếu phá hoại thô năm 2009)

| method | nhóm | AP [95% CI] | ROC-AUC | F1 @ngưỡng dev | P | R | F1 @0.5 |
|---|---|---|---|---|---|---|---|
| **anyjev-l0-qwen3.8-27b** | decision | **0.859** [0.818, 0.896] | 0.967 | **0.806** | 0.784 | 0.829 | 0.243 |
| openjev-fp8 | decision | 0.849 [0.809, 0.885] | 0.963 | 0.790 | 0.800 | 0.781 | 0.375 |
| qwen3.8-27b-judge | LLM judge | 0.834 [0.791, 0.876] | 0.965 | 0.746 | 0.713 | 0.781 | 0.711 |
| t-decision-1-27b | decision | 0.807 [0.757, 0.850] | 0.962 | 0.729 | 0.710 | 0.748 | 0.427 |
| t-decision-1-9b | decision | 0.775 [0.724, 0.822] | 0.948 | 0.692 | 0.651 | 0.738 | 0.397 |
| gpt-oss-safeguard-20b-direct | LLM judge | 0.688 [0.622, 0.747] | 0.939 | 0.641 | 0.606 | 0.681 | 0.314 |
| qwen3.8-27b-think | LLM judge | 0.682 [0.623, 0.737] | 0.924 | 0.616 | 0.633 | 0.600 | 0.520 |
| toxic-bert | detector | 0.546 [0.480, 0.610] | 0.837 | 0.500 | 0.642 | 0.409 | 0.377 |
| nemotron-3.5-decision-8b | decision | 0.488 [0.419, 0.563] | 0.887 | 0.527 | 0.511 | 0.543 | 0.333 |
| gpt-oss-safeguard-20b-reason | LLM judge | 0.342 [0.298, 0.400] | 0.909 | 0.469 | 0.319 | 0.890 | 0.316 |
| laya | decision | 0.115 | 0.578 | 0.164 | 0.096 | 0.552 | 0.183 |
| deberta-nli-zeroshot | detector | 0.112 | 0.596 | 0.189 | 0.131 | 0.338 | 0.159 |
| deberta-nli-contradiction | detector | 0.103 | 0.522 | 0.149 | 0.092 | 0.386 | 0.144 |
| all-positive | baseline | 0.080 | 0.500 | 0.147 | 0.080 | 1.000 | 0.147 |

### HelloFresh (nhãn proxy: bị revert, năm 2024) — chỉ để tham khảo, xem đính chính ở đầu báo cáo

| method | nhóm | AP [95% CI] | ROC-AUC | F1 @ngưỡng dev | P | R | AP tập con `with_deletion` |
|---|---|---|---|---|---|---|---|
| **anyjev-l0-qwen3.8-27b** | decision | **0.724** [0.700, 0.750] | 0.814 | **0.626** | 0.518 | 0.790 | **0.746** |
| qwen3.8-27b-judge | LLM judge | 0.682 [0.657, 0.709] | 0.796 | 0.597 | 0.649 | 0.554 | 0.728 |
| openjev-fp8 | decision | 0.666 [0.641, 0.691] | 0.775 | 0.597 | 0.529 | 0.686 | 0.704 |
| t-decision-1-27b | decision | 0.638 [0.612, 0.666] | 0.765 | 0.589 | 0.523 | 0.674 | 0.672 |
| gpt-oss-safeguard-20b-direct | LLM judge | 0.632 [0.604, 0.659] | 0.737 | 0.579 | 0.498 | 0.691 | 0.682 |
| t-decision-1-9b | decision | 0.627 [0.601, 0.653] | 0.741 | 0.560 | 0.556 | 0.564 | 0.669 |
| qwen3.8-27b-think | LLM judge | 0.589 [0.562, 0.616] | 0.729 | 0.605 | 0.569 | 0.645 | 0.658 |
| nemotron-3.5-decision-8b | decision | 0.588 [0.559, 0.618] | 0.742 | 0.568 | 0.560 | 0.576 | 0.610 |
| gpt-oss-safeguard-20b-reason | LLM judge | 0.534 [0.503, 0.566] | 0.730 | 0.576 | 0.486 | 0.707 | 0.600 |
| deberta-nli-zeroshot | detector | 0.452 | 0.632 | 0.491 | 0.346 | 0.843 | 0.509 |
| toxic-bert | detector | 0.445 | 0.557 | 0.470 | 0.307 | 1.000 | 0.520 |
| deleted-share | baseline | 0.410 | 0.633 | 0.555 | 0.406 | 0.874 | 0.421 |
| has-deletion | baseline | 0.404 | 0.673 | **0.576** | 0.404 | 0.998 | 0.404 |
| laya | decision | 0.371 | 0.582 | 0.470 | 0.308 | 0.998 | 0.417 |
| all-positive | baseline | 0.307 | 0.500 | 0.470 | 0.307 | 1.000 | 0.404 |

Bảng đầy đủ, gồm cả CI của F1 và ROC-AUC, ECE, Brier và kết quả trên dev, nằm ở `results/summary.md`; dạng máy đọc ở `results/summary.json`.

## Nhận xét

**Thứ hạng gần như giống nhau trên hai bộ.**
- Ba method đầu đều dựa trên Qwen3.8-27B hoặc một model cùng họ.
  - OpenJev có cùng kiến trúc và kích thước với Qwen3.8-27B, và shim của nó mặc định nạp tokenizer của Qwen3.8-27B.
  - Model card của OpenJev không ghi rõ base model, nên đây chỉ là suy luận.
- Đó là ba cách khác nhau để hỏi gần như cùng một model:
  - AnyJev L0: đọc cả hai thứ tự Yes/No, cộng content-free prior.
  - OpenJev: shim và nhiệt độ hiệu chỉnh riêng của repo.
  - Prompt judge của harness.
- Trên PAN, AnyJev nhỉnh hơn nhưng khoảng tin cậy chồng lên OpenJev và Qwen judge. Trên HelloFresh, phần hơn của AnyJev chủ yếu đến từ đường tắt hình dạng.

**Kích thước model có tác dụng, nhưng không tuyến tính.** T-Decision-27B hơn T-Decision-9B khoảng 1–3 điểm AP, đổi lại chậm hơn 3.4 lần. Nemotron-8B thua T-Decision-9B rõ rệt trên PAN (0.49 so với 0.78), dù ROC-AUC vẫn ở mức 0.89.

**Detector có sẵn không thay được LLM.**
- toxic-bert chỉ nhận ra chửi bậy và spam. Nó bỏ qua phá hoại kiểu đổi số liệu, nên đạt AP 0.55 trên PAN và gần ngang baseline trên HelloFresh.
- NLI của DeBERTa gần như không có tín hiệu.
- laya (0.4B, chỉ đọc 512 token) không dùng được cho bài này. Checkpoint của nó cũng báo nhiệt độ hiệu chỉnh hỏng.

**Suy luận làm model khắt khe quá mức và làm mất độ phân giải của điểm.**
- gpt-oss-safeguard, khi tự suy luận (effort low), coi mọi thông tin "không có nguồn" là đáng ngờ.
  - Trên PAN, nó gắn nhãn phá hoại cho 42% edit, trong khi tỉ lệ thật là 8%.
  - Điểm chỉ còn 8 giá trị khác nhau, nên AP rơi xuống 0.34. ROC-AUC vẫn ở mức 0.91.
  - Bản đọc thẳng final channel, không suy luận, tốt hơn ở mọi metric và nhanh gấp đôi.
- Qwen3.8-27B bật thinking (effort low):
  - Mỗi edit nghĩ trung bình 350 token với PAN và 470 token với HelloFresh. Khoảng 3–7% edit chạm giới hạn 1,024 token.
  - Sau khi nghĩ xong, 80–87% điểm nằm ở dưới 0.01 hoặc trên 0.99, trong khi bản tắt thinking chỉ có 12–20%. Thứ hạng vì vậy thô hơn hẳn, nên AP và ROC-AUC đều giảm.
  - Ngoại lệ duy nhất: F1 tại ngưỡng dev trên HelloFresh nhỉnh hơn một chút (0.605 so với 0.597), nhưng nằm trong khoảng tin cậy.
- Kết luận: với bài này, đọc thẳng xác suất của câu trả lời vừa tốt hơn vừa rẻ hơn.

**Hiệu chỉnh xác suất.**
- Điểm của các decision model bị lệch lên cao: AnyJev chọn ngưỡng 0.994 trên PAN, T-Decision chọn ngưỡng 0.92.
- Qwen judge được hiệu chỉnh tốt nhất: ECE 0.12 trên PAN và 0.06 trên HelloFresh. Đây cũng là method duy nhất có F1 tại ngưỡng 0.5 gần với F1 tại ngưỡng dev.
- Nếu đưa vào dùng, cần chọn ngưỡng (hoặc calibrate) trên dữ liệu của chính wiki.

**HelloFresh là bài khó, và nhãn của nó là proxy.**
- Nhãn chỉ nói edit có bị revert hay không.
- AP trên dev (tháng 2–4) luôn cao hơn trên test (tháng 5), khoảng 0.80–0.83 so với 0.67–0.72. Nguyên nhân: tỉ lệ positive của dev cao hơn (39.6% so với 30.7%), cộng với độ lệch theo thời gian.

**Ví dụ về nhiễu nhãn.** Sau đây là các false positive có điểm cao nhất của OpenJev:
- PAN: "Author = J. K. Rowling" bị đổi thành "Author = Salma Almidani rules".
- PAN: năm sinh của Serj Tankian bị đổi từ 1967 thành 1953.
- PAN: "George Michael" bị đổi thành "George Michaels" ở mọi chỗ.
- HelloFresh: câu "maybe McDonald's can be better if the served breakfast all day" thay cho một đoạn trong bài *Common krait*.

Cả bốn đều mang nhãn "không phá hoại". Danh sách FP/FN đầy đủ nằm ở `results/analysis.json`.

## Chi phí trên GPU này

| method | GPU (weights + KV) | tốc độ (edit/s) | thời gian cho 10k edit | license |
|---|---|---|---|---|
| anyjev-l0-qwen3.8-27b | 50 GB + 12.6 GB | 4.2 | khoảng 40 phút | Apache-2.0 (model và thư viện) |
| qwen3.8-27b-judge | 50 GB + 12.6 GB | 4.4 | khoảng 39 phút | Apache-2.0 |
| qwen3.8-27b-think | 50 GB + 12.6 GB | 1.0 | khoảng 2.8 giờ | Apache-2.0 |
| openjev-fp8 | 29 GB + 33 GB | 5.3 | khoảng 32 phút | **CC-BY-NC-4.0**, không dùng thương mại được |
| t-decision-1-27b | 51 GB + 12 GB | 7.9 | khoảng 21 phút | Apache-2.0 |
| t-decision-1-9b | 18 GB + 40 GB | 26.8 | khoảng 6 phút | Apache-2.0 |
| gpt-oss-safeguard-20b-direct | 14 GB + 20 GB | 28.1* | khoảng 6 phút | Apache-2.0 |
| nemotron-3.5-decision-8b | 17 GB | 13.6* | khoảng 12 phút | OpenMDW-1.1 |
| toxic-bert, DeBERTa, laya | dưới 3 GB | 65–170* | dưới 3 phút | Apache-2.0 / MIT |

\* Đo khi chạy song song với một model khác trên cùng GPU, nên tốc độ khi chạy riêng sẽ cao hơn.

Các model 27B đều bị giới hạn bởi khả năng tính toán prefill của A100, khoảng 4k token/s, nên không thể tăng thêm tốc độ bằng cách gửi nhiều request đồng thời hơn.

**Kết hợp miễn phí.** Lấy trung bình thứ hạng (rank average) của ba method có dev AP cao nhất: AnyJev, Qwen judge và OpenJev. Cách này không cần training.
- PAN: AP tăng lên 0.880 (AnyJev một mình là 0.859).
- HelloFresh: AP 0.713, thấp hơn AnyJev một mình (0.724).
- Vì không có lợi ở cả hai bộ, tôi không đưa nó vào bảng chính.

**Lựa chọn thực tế.**
- Nếu ưu tiên chất lượng: AnyJev L0 trên Qwen3.8-27B, license dùng được.
- Nếu cần nhanh và nhẹ: T-Decision-1-9B. Nó đạt khoảng 90% AP của method tốt nhất trên PAN, nhanh hơn 6 lần, và weights chỉ 18 GB.

## Giới hạn

- **Mỗi method chỉ dùng một prompt và một định nghĩa.** Kết quả có thể thay đổi nếu đổi cách diễn đạt; benchmark này chưa đo độ nhạy đó.
- **Phạm vi đánh giá:**
  - Chỉ đánh giá phần text; các edit chỉ đổi markup (17% của PAN) đã bị bỏ ra ngoài.
  - Edit dài bị cắt bớt phần giữa, tối đa khoảng 7,000 ký tự.
  - laya chỉ đọc 512 token đầu.
- **PAN là dữ liệu năm 2009 và chủ yếu là phá hoại thô.** Wiki nội bộ do LLM viết có thể có kiểu phá hoại khác: nội dung nghe hợp lý nhưng sai. Chưa có bộ dữ liệu nào ở đây đo đúng kiểu đó.
- **Dữ liệu và license của model:**
  - Văn bản trong hai bộ dữ liệu là nội dung Wikipedia công khai, nên có khả năng đã nằm trong dữ liệu pretrain của các LLM.
  - OpenJev chỉ dùng được cho mục đích phi thương mại.
