# Kiểm chứng trên dữ liệu mới và tách câu hỏi

*Ngày 22/12/2026. Tiếp nối báo cáo `Benchmark zero-shot phân loại edit phá hoại.md`. Model chạy inference trực tiếp, không fine-tune. Phần duy nhất có học là một hồi quy logistic nhỏ để kết hợp điểm.*

## Kết luận

1. **AnyJev L0 trên Qwen3.8-27B vẫn là method đơn tốt nhất.** Nó đứng đầu trên cả hai bộ kiểm tra mới, và mức hơn so với từng method hỏi một câu đều có khoảng tin cậy nằm trên 0 (đã so với Qwen judge, OpenJev, T-Decision-27B và T-Decision-9B).
2. **Hỏi 5 câu hẹp thay vì 1 câu chung giúp T-Decision-9B tăng 0.04–0.13 AP trên cả ba bộ.** Model chỉ nặng 18 GB này khi đó vượt AnyJev trên PAN, nhưng vẫn kém AnyJev trên Wikipedia 2026.
3. **Ngưỡng không chuyển được từ PAN sang dữ liệu mới.** Với ngưỡng của PAN, AnyJev chỉ bắt được 56% edit phá hoại trên Wikipedia 2026. Chọn lại ngưỡng bằng khoảng 100 edit có nhãn của chính bộ đó đưa F1 từ 0.71 lên khoảng 0.85.
4. **Điểm yếu còn lại là thông tin sai và quảng cáo viết kín đáo.** AnyJev bắt được 98% phá hoại thô, nhưng chỉ 60% thông tin sai. Nhiều edit loại này không thể phân xử nếu chỉ đọc (before, after).

## Vì sao cần dữ liệu mới

Bộ HelloFresh bị loại vì nhãn lộ qua hình dạng của edit: một mô hình không đọc từ nào đạt AP 0.814, cao hơn mọi LLM. PAN-WVC-10 thì đã được xem nhiều lần. Vì vậy tôi thêm hai bộ chỉ dùng để kiểm tra:

| bộ | nội dung | số edit chấm | phá hoại | AUC khi chỉ nhìn hình dạng |
|---|---|---|---|---|
| PAN-WVC-11, phần tiếng Anh | nhãn người gán, đã bỏ 102 edit trùng PAN-10 | 4,000 (tập con cố định của 8,252) | 13.3% | 0.836 |
| wiki-2026-12 | Wikipedia ngày 2, 5, 8 và 11/12/2026, nhãn do Claude gán | 500 | 29.8% (do cách lấy mẫu) | 0.587 |
| *để so sánh: PAN-WVC-10* | | 2,640 | 8.0% | 0.834 |
| *để so sánh: HelloFresh* | | 4,040 | 30.7% | 0.902 |

- **PAN-11** có mức lộ nhãn ngang PAN-10. AUC của các method hỏi một câu chỉ giảm 0.003–0.019 khi so riêng các cặp edit có hình dạng giống nhau, nên điểm cao không đến từ hình dạng.
- **wiki-2026-12** gồm 250 edit bị hoàn tác và 250 edit được giữ, ghép sao cho phân bố hình dạng giống hệt nhau.
  - Tôi đọc cả 500 edit mà không xem trạng thái hoàn tác hay điểm của model. Sau đó tôi đối chiếu các ca chưa chắc hoặc mâu thuẫn với lý do hoàn tác và bài hiện tại; bước này đổi nhãn 11 edit.
  - Kết quả: 149 edit phá hoại, gồm 94 phá hoại thô, 30 thông tin sai, 13 quảng cáo và 12 xoá nội dung.
  - **"Bị hoàn tác" không đồng nghĩa với "phá hoại":** 117 trên 250 edit bị hoàn tác là thiện chí. Ngược lại, 16 trên 250 edit được giữ lại là phá hoại.

Ngưỡng và mô hình kết hợp luôn lấy từ PAN-10 dev, trừ chỗ ghi rõ là chọn trên chính bộ mới.

## Kết quả

### Từng method (AP, khoảng tin cậy 95%)

| method | PAN-10 test | PAN-11 | wiki-2026-12 |
|---|---|---|---|
| **AnyJev L0 + Qwen3.8-27B** | **0.859** | **0.859** [0.834, 0.881] | **0.925** [0.893, 0.953] |
| Qwen3.8-27B judge | 0.834 | 0.829 [0.801, 0.856] | 0.899 [0.860, 0.933] |
| OpenJev-FP8 | 0.849 | 0.814 [0.781, 0.844] | 0.895 [0.855, 0.930] |
| T-Decision-1-27B | 0.807 | 0.812 [0.779, 0.840] | 0.868 [0.824, 0.910] |
| T-Decision-1-9B | 0.775 | 0.792 [0.759, 0.823] | 0.848 [0.798, 0.891] |
| gpt-oss-safeguard-20b | 0.688 | 0.735 [0.700, 0.771] | 0.819 [0.767, 0.864] |

AP giữa các bộ không so trực tiếp được, vì tỉ lệ phá hoại khác nhau. So theo cặp với method đứng thứ hai (Qwen judge), AnyJev hơn 0.029 [0.016, 0.043] trên PAN-11 và 0.026 [0.011, 0.044] trên wiki-2026-12.

### Tách câu hỏi

Thay vì hỏi "edit này có phá hoại không", model trả lời 5 câu: phá hoại thô, thông tin sai, quảng cáo, xoá nội dung có giá trị, và vô hại. Một hồi quy logistic học trên PAN-10 dev gộp 5 xác suất này thành một điểm.

| AP | PAN-10 test | PAN-11 | wiki-2026-12 |
|---|---|---|---|
| T-Decision-9B, 1 câu | 0.775 | 0.792 | 0.848 |
| T-Decision-9B, 5 câu | 0.902 | 0.894 | 0.887 |
| mức tăng | +0.126 [0.097, 0.158] | +0.102 [0.083, 0.122] | +0.039 [0.003, 0.078] |
| so với AnyJev | +0.043 [0.016, 0.072] | +0.036 [0.021, 0.053] | **−0.038 [−0.069, −0.009]** |
| Qwen3.8-27B, 5 câu, so với AnyJev | +0.036 [0.012, 0.062] | +0.033 [0.017, 0.050] | **−0.041 [−0.069, −0.014]** |

**Vì sao thắng trên PAN mà thua trên Wikipedia 2026?** Một phần lợi ích trên PAN có khả năng đến từ việc học đúng định nghĩa nhãn của PAN:
- PAN ít coi xoá nội dung là phá hoại: trong PAN-10 train, chỉ 2.5% edit thuần xoá mang nhãn phá hoại, so với 8.8% của toàn bộ. Trọng số học được cho câu hỏi "xoá nội dung" vì vậy hơi âm (−0.22).
- Trên wiki-2026-12, hai method gần ngang nhau ở phá hoại thô (AP 0.962 so với 0.975 của AnyJev). Khoảng cách nằm ở các loại còn lại (0.500 so với 0.659).
- Khi học lại phần kết hợp bằng nhãn của chính wiki-2026-12 (cross-validation), AP vẫn là 0.887. Như vậy với cỡ 500 nhãn, đổi nhãn huấn luyện chưa đủ để đuổi kịp AnyJev.

Nếu không học phần kết hợp mà chỉ lấy điểm cao nhất trong 4 câu về phá hoại, cách này không ổn định: T-Decision-9B tăng trên PAN nhưng giảm trên wiki-2026-12 (0.814), còn Qwen-27B kém xa AnyJev trên cả ba bộ.

### Kết hợp nhiều model

| tổ hợp (mức tăng AP so với AnyJev) | PAN-10 test | PAN-11 | wiki-2026-12 |
|---|---|---|---|
| 5 model + tách câu hỏi của 2 model | +0.063 [0.041, 0.087] | +0.057 [0.044, 0.073] | −0.010 [−0.030, 0.012] |
| AnyJev + tách câu hỏi, cùng Qwen-27B | +0.044 [0.023, 0.067] | +0.044 [0.032, 0.057] | −0.019 [−0.040, 0.001] |
| 5 model | +0.017 [0.001, 0.035] | +0.014 [0.002, 0.026] | −0.004 [−0.018, 0.010] |
| AnyJev + hình dạng edit | +0.027 [−0.016, 0.066] | +0.041 [0.021, 0.059] | **−0.028 [−0.050, −0.007]** |

- **Không tổ hợp nào hơn AnyJev trên dữ liệu 2026.** Danh sách tổ hợp được chốt trước khi xem điểm trên hai bộ mới. Bảng đủ 17 tổ hợp nằm ở `results/combinations.json`.
- **Không nên thêm đặc trưng hình dạng.** Nó giúp trên PAN nhưng làm kém đi trên wiki-2026-12, nơi hình dạng đã được cân bằng.

### Ngưỡng

| wiki-2026-12 | F1 với ngưỡng PAN | recall với ngưỡng PAN | F1 với ngưỡng chọn trên chính bộ này |
|---|---|---|---|
| AnyJev L0 | 0.709 | 0.557 | **0.875** |
| OpenJev-FP8 | 0.687 | 0.530 | 0.821 |
| Qwen judge | 0.649 | 0.483 | 0.793 |
| T-Decision-9B, 5 câu | 0.681 | 0.517 | 0.775 |
| T-Decision-27B | 0.664 | 0.510 | 0.740 |

Cột cuối dùng cross-validation: ngưỡng luôn chọn trên các edit khác với edit đang chấm. Riêng dòng "5 câu", phần kết hợp cũng được học lại theo cách đó. Số nhãn cần để chọn ngưỡng cho AnyJev:

| số edit có nhãn | F1 trung bình trên phần còn lại | 80% số lần thử nằm trong |
|---|---|---|
| 25 | 0.795 | 0.688–0.864 |
| 50 | 0.838 | 0.785–0.871 |
| 100 | 0.853 | 0.825–0.877 |
| 200 | 0.862 | 0.830–0.891 |

Tỉ lệ phá hoại ở bộ này là 30%. Nếu wiki thật có ít phá hoại hơn thì cần nhiều edit hơn để có đủ ví dụ phá hoại.

### Sai ở đâu

Tỉ lệ bắt được theo loại, AnyJev trên wiki-2026-12, ngưỡng chọn trên chính bộ này:

| loại | số edit | bắt được |
|---|---|---|
| phá hoại thô | 94 | 98% |
| xoá nội dung có giá trị | 12 | 92% |
| thông tin sai | 30 | 60% |
| quảng cáo | 13 | 38% |

- **Bỏ sót (23 edit):** 12 thông tin sai, 8 quảng cáo, 2 phá hoại thô, 1 xoá nội dung.
  - Điển hình là sửa một chi tiết nhỏ: thêm một tên gọi khác cho *Santiago Peak*, hay đổi "fifteen years" thành "25 years" trong bài *Murder of the Notorious B.I.G.* Muốn biết đúng sai phải đối chiếu nguồn hoặc phần còn lại của bài.
- **Báo nhầm (13 edit):** chủ yếu là xoá hàng trong bảng hoặc xoá mục, sửa vụng làm hỏng định dạng, và sự kiện mới năm 2026 mà model chưa biết.
- **Edit thiện chí nhưng bị hoàn tác ít khi bị báo nhầm:** 5.1%, so với 3.0% ở edit được giữ.

**Có tính xoá nội dung là phá hoại hay không cũng không đổi thứ hạng của hai method đầu.** Khi bỏ 12 edit loại này ra, AP của AnyJev là 0.919 và của Qwen judge là 0.895.

## Đề xuất

1. **Dùng AnyJev L0 trên Qwen3.8-27B làm bộ phân loại chính.** Model và thư viện đều có license Apache-2.0. Tốc độ khoảng 4.2 edit/s trên A100 này.
2. **Gán nhãn 100–200 edit thật của wiki nội bộ để chọn ngưỡng.** Đây là việc có lợi nhất so với công bỏ ra, và không có bộ công khai nào thay được.
3. **Chia ba luồng thay vì một ngưỡng.** Ví dụ với AnyJev, nhận tự động khi điểm dưới 0.80 và gắn cờ khi điểm từ 0.99. Hai mốc này chọn sau khi xem kết quả nên chỉ để minh hoạ:

   | | wiki-2026-12 | PAN-11 |
   |---|---|---|
   | edit tốt được nhận tự động | 70% | 66% |
   | edit phá hoại lọt qua luồng nhận tự động | 5.4% | 3.4% |
   | edit phá hoại bị gắn cờ | 67% | 75% |
   | precision của luồng gắn cờ | 0.97 | 0.78 |

   Phần ở giữa chuyển cho người duyệt.
4. **Nếu GPU hạn chế, dùng T-Decision-9B với 5 câu hỏi.** Weights 18 GB, khoảng 6.5 edit/s. Phần kết hợp cần học lại bằng nhãn của wiki nội bộ trước khi dùng.
5. **Với thông tin sai, cần thêm bước đối chiếu nguồn.** Đổi sang model phân loại lớn hơn khó giải quyết được, vì thông tin cần thiết không nằm trong edit. Fine-tune cũng gặp giới hạn này, nên tôi đề xuất thử đối chiếu nguồn trước.

## Giới hạn

- **Nhãn của wiki-2026-12 do Claude gán, chưa có người duyệt,** và tôi chưa đo độ nhất quán khi gán lại. Nhãn này có thể thiên về các method dùng LLM.
  - Một phép thử độc lập với nhãn của tôi: tách các edit bị người dùng Wikipedia hoàn tác với lý do phá hoại khỏi các edit được giữ. AnyJev đạt AUC 0.962. Phép thử này chỉ có 31 edit bị hoàn tác, và ở đây hai bản tách câu hỏi học trên PAN nhỉnh hơn một chút (0.969 và 0.978).
- **Bộ này nhỏ.** Số liệu cho quảng cáo (13 edit) và xoá nội dung (12 edit) chỉ mang tính gợi ý.
- **Hai bước cross-validation và chọn ngưỡng trên wiki-2026-12** cho biết có thể đạt được gì khi có nhãn đúng loại. Chúng không phải kết quả zero-shot.
- **PAN-10 test đã được xem nhiều lần.** Hai bộ mới mới là căn cứ chính.
- **Chưa có dữ liệu của wiki nội bộ.** Edit do LLM viết có thể sai theo kiểu khác với Wikipedia.

## Chạy lại

```bash
SPLITS=test DATASETS=wiki-2026-12,pan-wvc-11-en scripts/bench_server.sh qwen3.8-27b 0.80 anyjev-l0-qwen3.8-27b qwen3.8-27b-judge qwen3.8-27b-split
. scripts/infer_env.sh
python -I -m dcc_bench report && python -I scripts/combine_scores.py && python -I scripts/analyze_wiki.py
```

Số liệu: `results/summary.md`, `results/combinations.json`, `results/wiki_analysis.json`, `results/shape_leak.json`. Cách dựng hai bộ mới: `data/README.md`.
