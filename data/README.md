# Dữ liệu benchmark: phân loại đóng góp phá hoại (before, after)

Hai bộ dữ liệu tiếng Anh đã được chuẩn hoá về cùng một schema JSONL, với nhãn nhị phân `label ∈ {0, 1}` (1 = destructive).

| Bộ | Nguồn nhãn | Số bản ghi | destructive | Test |
|---|---|---|---|---|
| `pan-wvc-10` | Người gán (crowd majority, Mechanical Turk) | 32,439 | 2,394 (7.4%) | 3,195, tách theo article |
| `hellofresh-wiki` | Proxy: edit bị revert | 12,444 | 4,431 (35.6%) | 4,045, toàn bộ tháng 5/2024 (temporal hold-out) |

## Cấu trúc thư mục

```
data/raw/                      # dữ liệu gốc, không sửa tay
  MANIFEST.tsv                 # sha256, URL nguồn, license, thời điểm tải
  pan-wvc-10/                  # zip Zenodo (đã kiểm MD5) + bản giải nén
  hellofresh/wiki_input_data/  # 6 CSV, pin tại commit 40418623 của github.com/fratim/HelloFresh
data/processed/<dataset>/
  all.jsonl  train.jsonl  dev.jsonl  test.jsonl
  dropped.jsonl                # các dòng bị loại kèm lý do
  stats.json
logs/                          # log tải, log chạy pipeline, stats, báo cáo validate
```

Chạy lại từ đầu:

```bash
scripts/download_raw.sh             # tải và kiểm checksum
scripts/normalize_all.sh 16         # unit test -> normalize 2 bộ -> validate (16 worker cho PAN)
# chạy riêng từng bước:
.venv/bin/python -I -m dcc_data pan --raw <dir> --out <dir> --workers 16
.venv/bin/python -I -m dcc_data hellofresh --raw <dir> --out <dir>
.venv/bin/python -I -m dcc_data validate <out_dir> --group-field meta.article_id
```

Pipeline là deterministic: chạy lại sẽ cho cùng split và cùng output.

## Schema (mỗi dòng JSONL là một edit)

| Trường | Ý nghĩa |
|---|---|
| `id` | `<source>:<edit id>` |
| `title`, `section` | Tên bài và tiêu đề mục chứa thay đổi đầu tiên (`null` nếu thay đổi nằm ở phần mở đầu bài, trước heading đầu tiên) |
| `changes` | Danh sách cặp `{before, after}` dạng **plain text**, mỗi phần tử ứng với một vùng thay đổi. Một phía rỗng nghĩa là thuần thêm hoặc thuần xoá |
| `before`, `after` | Nối các phía của `changes` bằng `\n`. Đây là input mặc định cho classifier |
| `context` | Dòng văn bản gần nhất phía trên và phía dưới vùng thay đổi, chỉ PAN có (HelloFresh để `""`) |
| `label`, `label_raw`, `label_source`, `label_confidence` | Nhãn 0/1; nhãn gốc; `human_majority` hoặc `revert_proxy`; tỉ lệ đồng thuận (PAN) hoặc `null` |
| `timestamp`, `split` | Thời điểm edit; `train`, `dev` hoặc `test` |
| `quality_flags` | Cờ chất lượng. Không bản ghi nào bị lọc theo cờ, người dùng tự lọc (xem bảng dưới) |
| `n_chars_before`, `n_chars_after` | Độ dài của `before` và `after` |
| `meta` | Thông tin riêng của từng nguồn. `meta.changes_markup` giữ **wikitext gốc** của từng vùng thay đổi |

Pipeline không giữ tên hoặc IP người sửa và không giữ edit comment, vì đó là PII và cũng tạo đường tắt cho mô hình.

## Quy ước theo từng bộ

**PAN-WVC-10** (Potthast 2010; 32,439 edit từ ngày 18/11 đến 6/12/2009)
- Nhãn: `vandalism` → 1, `regular` → 0. `label_confidence` = số annotator đồng ý chia cho tổng số annotator.
- Wikitext của bản cũ và bản mới được diff theo dòng. Mỗi hunk sau đó được chuyển thành plain text bằng `mwparserfromhell`, bỏ ref, template, comment, gallery, math…
- Split 80/10/10 băm theo `meta.article_id`, nên không article nào xuất hiện ở hai split (validate: 0 group bị leak).
- `low_agreement` (91 edit): đồng thuận ≤ 50%. Tác giả corpus đã tự phân xử nhãn cho các edit này (`meta.manual_adjudication`).

**HelloFresh** (Franzmeyer et al., Findings ACL 2024; các edit từ tháng 2 đến tháng 5/2024)
- Nhãn: edit bị revert → 1, edit được giữ → 0. Đây là **proxy**: có edit bị revert vì lý do chính sách hoặc vì tranh chấp mà nội dung không hề phá hoại.
- Thay đổi ở mức đoạn văn (`all_deleted` và `all_added` của bộ gốc), được chuyển sang plain text giống PAN.
- Split: tháng 5 → test. Tháng 2–4 → train/dev theo tỉ lệ 90/10, băm theo `title`. Có 198/3,459 article của test từng xuất hiện ở train/dev, đây là chủ ý vì test chia theo thời gian.
- Các dòng bị loại (`dropped.jsonl`, tổng 1,859):
  - 1,660 dòng thuộc namespace không phải bài viết (Special, Draft, Talk…);
  - 135 bản trùng revid;
  - 64 dòng của các revid vừa có nhãn kept vừa có nhãn reverted (`label_conflict`, loại mọi bản).
- `meta.section_text` là đoạn văn gốc. Bộ gốc không cho biết đoạn này là phiên bản trước hay sau khi sửa, nên đừng dùng nó làm input.

## Quality flags

| Cờ | PAN | HelloFresh | Ý nghĩa và cách dùng gợi ý |
|---|---|---|---|
| `markup_only` | 5,692 | 22 | Chỉ đổi markup: ref, template, link, ảnh… Plain text giống hệt nhau nên `changes` rỗng. Trong PAN chỉ 0.7% các edit này là vandalism (toàn bộ PAN là 7.4%). Nên loại khỏi track text, hoặc phân loại dựa trên `meta.changes_markup` |
| `empty_change` | 5,693 | 22 | Không còn cặp plain text nào (gần như trùng với `markup_only`) |
| `trivial_change` | 2,133 | 511 | Chỉ khác nhau về hoa/thường, dấu câu hoặc khoảng trắng. Rất ít khi là phá hoại (PAN: 15/2,133) |
| `low_agreement` | 91 | — | Nhãn không chắc chắn, nên báo kết quả riêng cho nhóm này |
| `identical_revisions` | 1 | — | Hai revision giống hệt nhau |

## Điểm cần lưu ý khi benchmark

1. **Không dùng HelloFresh để kết luận hay để train: nhãn bị lộ qua hình dạng của diff.** Một mô hình không đọc từ nào đạt AP 0.814 trên test, cao hơn mọi LLM (`scripts/check_shape_leak.py`).
   - Thuần thêm (`before == ""`): 35.4% các edit kept, nhưng chỉ 0.1% các edit reverted.
   - Riêng luật "có xoá text → destructive" đã đạt F1(pos) = 0.575 trên test, trong khi đoán tất cả là positive cho 0.470.
   - Cần luôn so sánh với baseline này, và báo thêm kết quả trên tập con có `before != ""`.
2. **PAN mất cân bằng mạnh (7.4% positive).** Nên dùng PR-AUC và F1 của lớp positive. Trên test, đoán tất cả là positive chỉ cho F1 = 0.126.
3. **Vẫn còn sót markup**, khoảng 2–3% bản ghi còn `{{`, `[[` hoặc thẻ HTML. Lý do: hunk diff đôi khi cắt ngang một template nhiều dòng nên parser không nhận ra.
4. **Các đường tắt khác ở PAN** không thể hiện trong text, ví dụ editor ẩn danh hay edit comment. Các trường này đã bị bỏ có chủ ý.
5. **Chênh lệch thời gian:** dữ liệu PAN từ năm 2009, chủ yếu là vandalism thô (chửi bậy, spam). HelloFresh là năm 2024. Nên báo kết quả của từng bộ riêng, không gộp chung.

## License

- PAN-WVC-10: CC BY 4.0 theo trang Zenodo (record 3341488), còn readme của corpus ghi CC BY-SA. Văn bản Wikipedia trong corpus theo CC BY-SA.
- HelloFresh: repo không có file LICENSE. Văn bản là nội dung Wikipedia (CC BY-SA). Khi dùng cần trích dẫn bài báo, và nên hỏi tác giả trước khi phát hành lại dữ liệu.
