# Dữ liệu benchmark: phân loại đóng góp phá hoại (before, after)

Bốn bộ dữ liệu tiếng Anh đã được chuẩn hoá về cùng một schema JSONL, với nhãn nhị phân `label ∈ {0, 1}` (1 = destructive).

| Bộ | Nguồn nhãn | Số bản ghi | destructive | Test |
|---|---|---|---|---|
| `pan-wvc-10` | Người gán (crowd majority, Mechanical Turk) | 32,439 | 2,394 (7.4%) | 3,195, tách theo article |
| `pan-wvc-11-en` | Người gán (cùng quy trình với PAN-WVC-10) | 9,883 | 1,142 (11.6%) | Toàn bộ là test. Khi benchmark dùng 4,000 edit cố định |
| `wiki-2026-12` | Claude đọc và gán từng edit, không có người duyệt lại | 500 | 149 (29.8%) | Toàn bộ là test |
| `hellofresh-wiki` | Proxy: edit bị revert. **Không dùng để kết luận** (mục "Điểm cần lưu ý") | 12,444 | 4,431 (35.6%) | 4,045, toàn bộ tháng 5/2024 (temporal hold-out) |

Hai bộ chỉ có test (`pan-wvc-11-en`, `wiki-2026-12`) lấy ngưỡng và cách kết hợp điểm từ dev của `pan-wvc-10`.

## Cấu trúc thư mục

```
data/raw/                      # dữ liệu gốc, không sửa tay
  MANIFEST.tsv                 # sha256, URL nguồn, license, thời điểm tải
  pan-wvc-10/                  # zip Zenodo (đã kiểm MD5) + bản giải nén
  pan-wvc-11/                  # zip Zenodo (đã kiểm MD5), chỉ giải nén phần tiếng Anh
  hellofresh/wiki_input_data/  # 6 CSV, pin tại commit 40418623 của github.com/fratim/HelloFresh
  wiki-2026-12/                # candidates.jsonl, pool.jsonl (3,192 edit chưa nhãn), sheet.json (500 edit được chọn)
data/annotations/              # nhãn của wiki-2026-12, có commit: revid, nhãn, edit có bị hoàn tác không; không có văn bản
data/processed/<dataset>/
  all.jsonl  train.jsonl  dev.jsonl  test.jsonl
  dropped.jsonl                # các dòng bị loại kèm lý do
  stats.json
logs/                          # log tải, log chạy pipeline, stats, báo cáo validate
```

Chạy lại từ đầu:

```bash
scripts/download_raw.sh             # tải và kiểm checksum
scripts/normalize_all.sh 16         # unit test -> normalize PAN-10, PAN-11, HelloFresh -> validate (16 worker cho PAN)
# chạy riêng từng bước:
.venv/bin/python -I -m dcc_data pan --raw <dir> --out <dir> --workers 16
.venv/bin/python -I -m dcc_data hellofresh --raw <dir> --out <dir>
.venv/bin/python -I -m dcc_data validate <out_dir> --group-field meta.article_id
# wiki-2026-12: tải lại đúng 500 edit đã gán nhãn theo revid trong data/annotations/ (khoảng 2 phút) rồi dựng bộ dữ liệu
.venv/bin/python -I scripts/fetch_wiki_recent.py rebuild
.venv/bin/python -I scripts/label_sheet.py build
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
| `label`, `label_raw`, `label_source`, `label_confidence` | Nhãn 0/1; nhãn gốc; `human_majority`, `revert_proxy` hoặc `llm_annotator`; tỉ lệ đồng thuận (PAN), độ chắc chắn của người gán (wiki-2026-12) hoặc `null` |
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

**PAN-WVC-11, phần tiếng Anh** (Potthast & Holfeld 2011)
- Cùng tác giả và cùng cách gán nhãn với PAN-WVC-10. Đã loại 102 edit trùng với PAN-WVC-10, còn 9,883 edit, trong đó 8,252 edit có thay đổi về text.
- Chỉ dùng làm test. `FIXED_SUBSET` trong `dcc_bench.data` cố định 4,000 edit để giới hạn thời gian GPU.

**wiki-2026-12** (edit thật trên Wikipedia tiếng Anh, các ngày 2, 5, 8 và 11/12/2026)
- **Cách lấy:** `scripts/fetch_wiki_recent.py` dùng API công khai và chỉ đọc.
  - Nhóm bị hoàn tác: edit bị một người khác hoàn tác riêng lẻ, trả bài về đúng phiên bản trước đó (cùng sha1).
  - Nhóm được giữ: edit không bị hoàn tác sau ít nhất 11 ngày, không do bot thực hiện, bản thân không phải là một lần hoàn tác.
- **Ghép theo hình dạng:** 250 edit bị hoàn tác và 250 edit được giữ có phân bố giống hệt nhau về số vùng sửa, độ dài hai phía và mức tăng giảm. Nhờ vậy nhãn không lộ qua hình dạng: mô hình chỉ nhìn hình dạng đạt AUC 0.59 (0.5 là đoán bừa; HelloFresh là 0.90).
- **Gán nhãn:** Claude đọc từng edit qua `scripts/label_sheet.py show`. Bước này không hiện edit có bị hoàn tác hay không, lý do hoàn tác và điểm của model.
  - Sau đó các ca chưa chắc hoặc lệch mới được đối chứng với lý do hoàn tác và nội dung hiện tại của bài. Bước này đổi nhãn nhị phân của 11/500 edit. Nhãn trước và sau đối chứng đều nằm trong file annotation.
  - `meta.damage_type`: `vandalism` (94), `false_claim` (30), `promotion` (13), `removal` (12), `none` (351). Bốn loại đầu có `label = 1`. Subset `without_removal` bỏ các edit `removal` ra khỏi phép đo.
  - Thêm thông tin hợp lý nhưng thiếu nguồn **không** tính là phá hoại.
- **Kiểm tra chéo:** trong 31 edit bị hoàn tác với lý do phá hoại, 30 edit được gắn nhãn phá hoại ngay từ bước đọc mù. Ngược lại 117/250 edit bị hoàn tác không phải phá hoại, nên "bị hoàn tác" là nhãn rất nhiễu.
- **Hạn chế:** nhãn do một LLM gán, không có người duyệt lại và chưa đo độ nhất quán giữa hai lần gán. Các method dùng LLM có thể được lợi vì dễ đồng ý với một LLM khác. Tỉ lệ phá hoại 29.8% là do cách lấy mẫu, không phải tỉ lệ thực tế.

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
- PAN-WVC-11: CC BY 4.0 theo trang Zenodo (record 3342157).
- wiki-2026-12: văn bản Wikipedia, CC BY-SA 4.0. Repo chỉ commit revid, nhãn và trạng thái hoàn tác, không commit văn bản hay tên người sửa.
- HelloFresh: repo không có file LICENSE. Văn bản là nội dung Wikipedia (CC BY-SA). Khi dùng cần trích dẫn bài báo, và nên hỏi tác giả trước khi phát hành lại dữ liệu.
