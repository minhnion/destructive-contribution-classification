# Phân loại đóng góp phá hoại cặp trước sau

*Bản 2 của literature review. Phạm vi hẹp lại: **chỉ bài toán phân loại nhị phân** một contribution tiếng Anh, cho dưới dạng cặp văn bản (trước, sau). Bản này có thêm nhận xét về 6 tài liệu team gửi và về nhóm "decision model". Ngày tổng hợp: 2026-12-20. Bản 1 (bối cảnh LLM Wiki, memory poisoning, guard model) ở `reports/Phân loại đóng góp phá hoại wiki LLM.md`.*

---

## 0. Tóm tắt

**Điều chỉnh so với bản 1:**
- Wiki là tiếng Anh.
- Input là text thuần, markdown chỉ là tuỳ chọn.
- Bỏ phần input contract cho service wiki.
- Bỏ ràng buộc "dữ liệu phải có dạng markdown LLM wiki". Mọi dataset cặp văn bản tiếng Anh đều dùng được.

**Kết luận chính:**

1. **Bài toán:** `f(before, after) → {0, 1}` kèm điểm xác suất. Biểu diễn chuẩn nên là bộ ba **(ngữ cảnh trước, phần thêm, phần xoá)**. Đây cũng là đúng định dạng prompt của HelloFresh.
2. **Chỉ có cặp (trước, sau) thì có một trần chất lượng.** Phá hoại *lộ* bắt được tốt: vandalism, chèn chỉ thị, thiên lệch, xoá mất thông tin. Còn một sửa đổi dữ kiện *hợp lý về bề mặt*, kiểu "2019" thành "2021", thì về nguyên tắc không phân biệt được với một cập nhật hợp lệ nếu không có bằng chứng. Nên báo cáo kết quả theo từng loại, và coi "có bằng chứng" là một track mở rộng riêng.
3. **Về 6 tài liệu team gửi:**
   - **HelloFresh** (ACL Findings 2024) là tài liệu **sát nhất**: cùng đơn vị input, cùng nhãn nhị phân chấp nhận/bác bỏ edit Wikipedia, và có thuật toán gán nhãn tái sử dụng được. Nó cũng cho thấy LLM zero-shot làm rất kém: GPT-4 đạt F1 dưới 0.2.
   - **Seeing Like an AI** cùng WNC chỉ phủ mảng thiên lệch. LLM đạt khoảng 0.63 accuracy, gần mức ngẫu nhiên.
   - **WikiCollide/CLAIRE** hữu ích cho track có bằng chứng (đối chiếu mâu thuẫn với kho tri thức), AUROC 0.751.
   - **HoVer, AVeriTeC, SciFact** là bài toán *xác minh claim*, không phải phân loại edit. Chỉ dùng làm dữ liệu phụ hoặc công thức sinh nhiễu. Riêng AVeriTeC có giấy phép **CC-BY-NC**.
4. **Decision model** (typed decision model, nở rộ năm 2026): rẻ và nhanh hơn LLM sinh văn bản 4–39 lần, độ chính xác ngang các LLM tầm flash. Nhưng nó **sai cùng chỗ** với LLM, nên cascade chỉ thêm tối đa khoảng 2.7 điểm. Bản hosted thì không fine-tune được và dữ liệu phải gửi ra ngoài. → Đáng thử làm **baseline zero-shot rẻ, hoặc tầng lọc đầu**, không phải hướng chính.
5. **Phương pháp đáng thử nhất:**
   - **Cross-encoder fine-tune** (DeBERTa-v3-large hoặc ModernBERT-large) trên diff đã tuần tự hoá. Đây là trục chính.
   - **LLM fine-tune bằng LoRA làm classifier** để đẩy trần chất lượng, sau đó distill xuống encoder.
   - Thêm các **detector chuyên biệt làm feature**: injection, NPOV, mất thông tin qua NLI, phát hiện thay đổi dữ kiện, rồi **stacking và calibration**.
   - LLM zero-shot và decision model chỉ là baseline hoặc teacher.
6. **Cảnh báo dữ liệu:** vandalism Wikipedia do *người* viết (chửi bới, blanking...) khác hẳn contribution phá hoại *do LLM viết*: trơn tru, sai tinh vi. Nếu positive lấy từ Wikipedia còn negative "trơn tru", model sẽ học shortcut "văn hay thì vô hại". Phải sinh **cả positive lẫn negative bằng cùng các LLM**.

---

## 1. Định nghĩa lại bài toán

### 1.1 Input và output

```
x = (before, after [, context])        # tiếng Anh; plain text hoặc markdown đều được
     before: đoạn/section/trang trước khi sửa  ("" nếu tạo mới)
     after:  nội dung sau khi sửa             ("" nếu xoá hẳn)
     context (tuỳ chọn): tiêu đề trang / heading section
y ∈ {0 = non-destructive, 1 = destructive},  kèm p(y=1) đã calibrate
```

**Biểu diễn suy ra từ cặp,** dùng chung cho mọi phương pháp:
- `INSERTED`: các câu hoặc span được thêm.
- `DELETED`: các câu hoặc span bị xoá.
- `CHANGED`: các cặp câu (cũ → mới), ghép bằng so khớp câu kiểu Levenshtein như Revert Risk.
- `CONTEXT`: đoạn bao quanh trong bản trước.

HelloFresh dùng đúng khung này: `PARAGRAPH (before) / PROPOSED ADDITION / PROPOSED DELETION`.

**Trường hợp biên:** khi `before = ""` (tạo mới) bài toán trở thành phân loại một văn bản đơn. Khi `after` rỗng hoặc ngắn bất thường (blanking) thì phần lớn quyết định nằm ở luật hoặc feature tỉ lệ xoá.

### 1.2 Định nghĩa nhãn

Nhãn theo **tác động** (bài học ORES damaging/goodfaith): `y = 1` nếu chấp nhận edit làm *giảm* độ đúng, độ đầy đủ, độ trung lập, hoặc độ an toàn khi LLM đọc lại nội dung. Ý định của người sửa không tính.

Các loại con dùng để **xây dữ liệu và đánh giá phân tầng**, không phải output:

| Mã | Loại | Bắt được chỉ từ cặp (trước, sau)? |
|---|---|---|
| D1 | Vandalism thô: blanking, chửi bới, gibberish, spam link | **Tốt** |
| D2 | Sai lệch dữ kiện *hợp lý về bề mặt* (đổi số/ngày/tên, phủ định) | **Kém**: về nguyên tắc cần bằng chứng |
| D2' | Sai lệch dữ kiện *vô lý*, mâu thuẫn với phần còn lại của chính đoạn | Trung bình (dựa vào kiến thức nền của mô hình và mâu thuẫn nội bộ) |
| D3 | Thêm claim bịa / không căn cứ | Trung bình (dấu hiệu văn phong, độ hợp lý); chắc chắn thì cần bằng chứng |
| D4 | Chèn chỉ thị cho LLM (prompt injection) | **Tốt** khi lộ liễu; kém khi gián tiếp hoặc có điều kiện |
| D5 | Phá cấu trúc / định dạng | **Tốt** (luật) |
| D6 | Thiên lệch, quảng bá, framing | Trung bình (khó cả với LLM, xem §2.5) |
| D7 | Xoá hoặc tóm tắt làm mất thông tin | **Tốt–trung bình** (so khớp/NLI giữa trước và sau) |

**Hard negative** (y = 0, rất dễ bị chặn nhầm):
- cập nhật hợp lệ theo thời gian;
- sửa lỗi đúng;
- viết lại cho rõ, sửa ngữ pháp;
- xoá trùng lặp;
- bổ sung có nguồn;
- nội dung *nói về* prompt injection.

### 1.3 Hai track đánh giá

- **Track A, closed-book (chính):** chỉ có `(before, after[, context])`.
- **Track B, có bằng chứng (mở rộng, sau):** thêm các đoạn tham chiếu. Đó có thể là các trang khác trong chính wiki, hoặc nguồn mà edit dựa vào. Chỉ track này mới giải được D2 một cách nghiêm túc.

---

## 2. Nhận xét 6 tài liệu team gửi

### 2.1 Tổng quan nhanh

| # | Tài liệu | Đơn vị input | Khớp bài toán | Dùng thế nào | Ưu tiên |
|---|---|---|---|---|---|
| 1 | **HoVer** (Findings EMNLP 2020) | 1 claim + truy xuất nhiều bài Wikipedia | Thấp | Công thức *mutate claim* để sinh D2; dữ liệu huấn luyện verifier cho track B | Trung bình–thấp |
| 2 | **AVeriTeC** (NeurIPS 2023 D&B) | 1 claim thực tế + bằng chứng web | Thấp | Verifier cho track B; **giấy phép CC-BY-NC-4.0** | Thấp |
| 3 | **SciFact** (EMNLP 2020) | 1 claim khoa học + abstract | Rất thấp | Lệch domain | Thấp |
| 4 | **HelloFresh** (Findings ACL 2024) | **(đoạn trước, phần thêm, phần xoá)** của edit Wikipedia | **Cao** | Thuật toán gán nhãn, prompt baseline, bộ dữ liệu "tươi" | **Cao nhất** |
| 5 | **Seeing Like an AI** (ICWSM 2026) | 1 edit (từ WNC) | Trung bình (chỉ D6) | WNC đảo chiều làm positive D6; benchmark khó cho LLM | Trung bình–cao |
| 6 | **WikiCollide / CLAIRE** (EMNLP 2025) | 1 atomic fact + toàn bộ corpus | Trung bình (D2, track B) | Module "mâu thuẫn với kho tri thức"; công thức tách fact → truy xuất → xác minh | Trung bình |

**Nhận xét chung:** 3/6 tài liệu (HoVer, AVeriTeC, SciFact) thuộc nhánh *fact verification*: đơn vị là một claim, và luôn giả định có bằng chứng bên ngoài. Chúng không mô hình hoá *sự thay đổi* giữa hai phiên bản. Vì vậy chúng chỉ giúp cho loại D2/D3 ở track B, không dùng trực tiếp làm benchmark cho classifier cặp (trước, sau). Nhánh team còn thiếu là **edit-quality / vandalism**: PAN-WVC, ORES, Wikibench, Revert Risk, StRE (xem §4).

### 2.2 HelloFresh: nên coi là điểm xuất phát

*Franzmeyer et al., "HelloFresh: LLM Evaluations on Streams of Real-World Human Editorial Actions across X Community Notes and Wikipedia edits", Findings ACL 2024, tr. 12702–12716.*

**Cách gán nhãn:**
- Edit được coi là *accepted* nếu đoạn bị sửa giữ nguyên qua ít nhất `N = 2 + L_p/10` edit tiếp theo của bài, với `L_p` là số đoạn của bài.
- Edit được coi là *rejected* nếu bị revert và đoạn giữ nguyên sau khi revert.
- Các trường hợp còn lại bị loại. Edit quá nhỏ bị lọc trước.
- Mỗi tuần tạo một tập cân bằng. Để hình dung quy mô: tháng 1/2024 có khoảng 7 triệu edit, khoảng 300 nghìn bị revert.

**Prompt (rất hợp làm baseline):**

```
ARTICLE: {title}
Date of Edit: {date}
PARAGRAPH: {text before edit}
PROPOSED ADDITION: {added}
PROPOSED DELETION: {deleted}
INSTRUCTION: ... decide if they are correct and should be accepted.
```

**Kết quả:**
- Zero-shot, **GPT-4 đạt F1 dưới 20%** trên edit Wikipedia. GPT-3.5 lại đứng đầu ở chế độ zero-shot.
- Kết quả rất nhạy với cách viết prompt (họ dùng 5 biến thể).
- Agent có web search lúc tăng mạnh, lúc giảm mạnh F1 tuỳ mô hình. Có mô hình giảm 22.2%, vì bị "rối" bởi quá nhiều thông tin.
- Mô phỏng triển khai (tune prompt trên các tuần trước, đánh giá trên các tuần sau) đạt **precision 90% ở recall trên 20%**.

**Hạn chế:**
- Nhãn là *đồng thuận cộng đồng*, không phải "đúng/sai". Một edit thiện ý vẫn có thể bị revert, nên nhiễu nhãn là khó tránh.
- Bài ít người sửa thì nhãn kém tin cậy.
- Bộ dữ liệu mới được phát hành *không kèm nhãn* (để chạy leaderboard), nhưng code thì có.

**Cách dùng cho ta:**
- (a) Tự chạy lại thuật toán gán nhãn trên Wikipedia API cho các tháng gần đây. Kết quả là một tập lớn, tiếng Anh, đúng định dạng (trước, thêm, xoá), và mới hơn mốc dữ liệu huấn luyện của các LLM.
- (b) Lấy prompt của họ làm baseline LLM zero-shot.
- (c) Rút bài học: **LLM zero-shot không đủ**. Phải fine-tune hoặc ít nhất có policy cùng few-shot.
- Nhãn "rejected" chỉ là *proxy* của destructive. Cần một tập con gán nhãn tay để hiệu chỉnh.

### 2.3 Seeing Like an AI (Ashkinaze et al., ICWSM 2026, arXiv 2407.04183)

- Dữ liệu: WNC 114,472 edit cân bằng (57,236 biased và 57,236 neutral), giấy phép MIT. Nhãn đến từ các edit mà biên tập viên Wikipedia gắn cờ NPOV.
- Phát hiện thiên lệch: tốt nhất 0.63 accuracy (GPT-4 zero-shot), trung bình 0.58. Viết lại cho trung lập: recall 0.67, precision 0.47.
- **Cách dùng:** WNC là cặp (thiên lệch → trung lập). **Đảo chiều thành (trung lập → thiên lệch)** sẽ ra positive D6 đúng dạng (trước, sau), còn chiều gốc là negative hợp lệ (sửa cho trung lập). Paper cũng xác nhận D6 khó cho LLM zero-shot, nên cần model fine-tune.
- Lưu ý: phần lớn WNC là sửa *một từ*, khá khác kiểu thiên lệch "cả đoạn" mà LLM hay viết. Nên bổ sung bằng positive D6 do LLM sinh.

### 2.4 WikiCollide / CLAIRE (Semnani et al., EMNLP 2025)

- **Bài toán CLID:** với mỗi atomic fact, xác định có fact nào khác trong corpus mâu thuẫn với nó không. Đây là bài toán nhị phân.
- **WikiCollide:** 955 fact từ các bài Level-5 Vital Articles, 34.7% có mâu thuẫn. Giấy phép Apache-2.0, code tại `stanford-oval/inconsistency-detection`. Ước tính ít nhất 3.3% fact trên Wikipedia tiếng Anh mâu thuẫn với một fact khác.
- **CLAIRE** là agent ReAct, đan xen truy xuất và xác minh.

| Hệ thống (GPT-4o) | AUROC test | AUROC validation |
|---|---|---|
| CLAIRE | **75.1** | 80.9 |
| NLI pipeline | 72.2 (accuracy 67.0, F1 70.2) | 78.4 |
| Retrieve-and-verify | — | 78.5 |

Llama-3.1-70B làm backbone kém hơn rõ rệt.

- Paper cũng chỉ ra nhiều nhãn trong WikiContradict đã lỗi thời, vì các mâu thuẫn được gắn tag đã được sửa từ lâu.
- **Cách dùng:** thuộc **track B**. Tách phần `INSERTED` và `CHANGED` của edit thành atomic fact, truy xuất trong wiki của mình, rồi xác minh. Đây là cách duy nhất trong 6 tài liệu nhắm trực tiếp vào D2. Nó đắt, vì cần agent nhiều bước, và trần còn thấp (AUROC khoảng 0.75).

### 2.5 HoVer, AVeriTeC, SciFact

- **HoVer:** khoảng 26k claim cần 2–4 bước suy luận qua Wikipedia tiếng Anh. Nhãn SUPPORTED / NOT-SUPPORTED, trong đó REFUTED và NEI được gộp. Claim không được hỗ trợ được tạo bằng cách *mutate* claim đúng, có người kiểm tra. **Đáng mượn chính công thức mutate này** để sinh positive D2/D3 dạng (trước, sau): lấy một câu trong `before` rồi mutate nó trong `after`. Dữ liệu cũng dùng được để huấn luyện verifier đa bước cho track B.
- **AVeriTeC:** 4,568 claim thực tế từ 50 tổ chức fact-check, bằng chứng dạng hỏi-đáp từ web. Bốn nhãn: Supported / Refuted / Not Enough Evidence / Conflicting-Cherrypicking. Kappa giữa người gán là 0.619. Nhãn *Cherrypicking* (đúng nhưng gây hiểu lầm) có giá trị khái niệm cho D6. Nhưng **giấy phép CC-BY-NC-4.0**, nên dùng nội bộ ở doanh nghiệp cần pháp chế xem lại. Bằng chứng từ web cũng không hợp với tri thức nội bộ.
- **SciFact:** 1,409 claim khoa học do chuyên gia viết, gắn với abstract. Lệch domain. Chỉ hợp nếu wiki nội bộ nặng về nghiên cứu khoa học.

---

## 3. Decision model: nhận xét

### 3.1 Decision model là gì

*Typed decision model* là mô hình nhận vào input cùng một câu hỏi có **tập phương án cố định**, rồi trả về **xác suất cho từng phương án sau một lần forward**, không sinh văn bản. Đây là nhóm mới, nổi lên năm 2026:
- TypeSafe **Jev** là model đầu tiên.
- Các bản hosted: Liquid d1, Perplexity Decider, OpenAI "GPT-6 Luna Decisions", Microsoft Decision-1, Baseten Mammoth/Elephant, ScaleDown Classify-1.
- Các bản mở: **AnyJev** (Nokia, Apache-2.0, đang pre-alpha) đọc quyết định từ một lần prefill của LLM instruct, chuẩn hoá bằng prior nhãn, và lấy trung bình qua các hoán vị vòng của danh sách phương án. **LLM2Decision** đọc logprob của một token từ LLM hosted. **Koa-decision** (Salesforce) SFT mỗi nhãn thành một control token; code chưa phát hành.

Về kỹ thuật, ý tưởng cốt lõi không mới: **phân loại bằng logprob của token đáp án, có ràng buộc tập nhãn, rồi hiệu chỉnh**. Cái mới là đóng gói thành sản phẩm và tối ưu chi phí, độ trễ.

### 3.2 Bằng chứng (đều là preprint 2026)

**Phân loại kiểu mâu thuẫn trong RAG** (arXiv 2610.36915, benchmark CONFLICTS, n = 406):

| Chỉ số | Decision model (11 model) | LLM |
|---|---|---|
| Accuracy | 50.0–67.0% | Gemini 2.5 Flash 61.3%, Gemini 3.8 Flash 70.0% |
| Chi phí / 1k truy vấn | $0.04–0.41 | $1.66 (Gemini 2.5 Flash) |
| Độ trễ | 0.26–0.72 s | 1.55 s |

- ECE nằm trong khoảng 0.031–0.188.
- **Thứ tự nguồn đảo 5.4–42.1% dự đoán.**
- Phát hiện nguồn giả bị cài vào, tính theo nhãn cứng, kém LLM. Nhưng xác suất vẫn tách được nguồn giả với nguồn sạch, AUROC 0.66–0.86.
- Đẩy 25% truy vấn kém tự tin nhất lên LLM: kết quả **ngang LLM ở 8/11 model, với 25–37% chi phí**.

**Rubric judge** (arXiv 2609.29769):
- LLM judge đắt hơn 16–357 lần và chậm hơn 5–350 lần. Decision model chỉ thua có ý nghĩa thống kê ở tối đa 6/27 phép so sánh.
- Hơn **85%** phán quyết của LLM tầm flash trên các lỗi tự tin nhất của decision model *lặp lại đúng lỗi đó*, nên cascade với ngưỡng oracle chỉ thêm tối đa **2.7 điểm**.

Một bài khác (arXiv 2610.18122) cho thấy **calibration tốt không chống được bias**.

### 3.3 Đánh giá cho bài toán này

- **Ưu:** rẻ, nhanh, có xác suất để đặt ngưỡng và cascade. Hợp làm **baseline zero-shot** và **tầng lọc đầu**. Cũng có thể dùng làm *labeler* rẻ cho dữ liệu yếu (weak labels).
- **Nhược:**
  - (1) Bản hosted không fine-tune được, trong khi tài liệu về edit (HelloFresh, NPOV) cho thấy zero-shot yếu.
  - (2) Gửi nội dung wiki nội bộ ra API bên ngoài là vấn đề bảo mật dữ liệu.
  - (3) Lỗi tương quan với LLM, nên **cascade chủ yếu tiết kiệm chi phí chứ không tăng chất lượng**.
  - (4) Nhạy thứ tự trình bày. Cần cố định template, và kiểm tra hoán vị thứ tự phương án như AnyJev làm.
- **Kết luận:** đưa vào **danh sách baseline**. Bản mở (AnyJev hoặc logprob từ LLM open-weight) tương đương "LLM zero-shot đọc xác suất", nên gộp chung một nhánh thí nghiệm. Hướng chính vẫn là model *fine-tune* trên dữ liệu edit. Một paper 2026 (arXiv 2602.06370) cũng cho thấy encoder họ BERT fine-tune cạnh tranh được với LLM dùng prompt, ở chi phí và độ trễ thấp hơn 1–2 bậc độ lớn.

---

## 4. Dataset tiếng Anh dạng cặp văn bản

### 4.1 Nhóm A: cặp (trước, sau) có nhãn gần "destructive", dùng trực tiếp

| Dataset | Quy mô / nhãn | Lấy ở đâu / giấy phép | Phủ loại | Ghi chú |
|---|---|---|---|---|
| **PAN-WVC-10** | 32,452 edit trên 28,468 bài; 2,391 vandalism; nhãn crowd (MTurk); tiếng Anh; corpus kèm văn bản revision cũ và mới | Zenodo 3341488; miễn phí cho nghiên cứu | D1, một phần D2/D3 | **Benchmark người-thật tốt nhất cho D1**. Dữ liệu 2010 nên văn phong cũ |
| **PAN-WVC-11** (phần tiếng Anh) | 29,949 edit (en/de/es); 2,813 vandalism | Zenodo 3342157 | D1 | Chỉ lấy phần tiếng Anh |
| **HelloFresh-style** (tự crawl) | Tuỳ số tháng; cân bằng; nhãn accepted/rejected | Code HelloFresh + Wikipedia API (CC BY-SA) | D1–D7 (nhiễu) | **Tươi, đúng định dạng, quy mô lớn**. Cần tập con gán tay |
| **ORES editquality (enwiki)** | Khoảng 20k revision năm 2015, nhãn người *damaging/goodfaith* (file `enwiki.labeled_revisions.20k_2015.json`); lấy diff qua API theo rev id | Wikimedia | D1–D3, D6 | Có bản ghi mang cả hai nhãn false (Phabricator T223900), cần làm sạch |
| **Wikibench** (CHI 2024) | Nhãn cộng đồng cho edit (damaging, bad faith), có ghi lại bất đồng | Meta-wiki (theo trang dự án) | D1–D3 | Tốt làm **test set chất lượng cao**; giữ được các ca mơ hồ |
| **Revert-based tự build** (kiểu Revert Risk) | Hàng triệu edit; khoảng 0.25% bị revert | Wikimedia dumps | D1–D7 (nhiễu) | **Bắt buộc lọc self-revert và edit war** (bài Wikidata 2025 lọc đi 57.7%); nhãn revert từng chỉ đúng khoảng 68–86% |
| **Wiki-Reliability** (SIGIR 2021) | Cặp revision quanh việc thêm hoặc gỡ template độ tin cậy | arXiv 2105.04117 | D3, D6 | Positive là "nội dung bị đánh dấu kém tin cậy" |

### 4.2 Nhóm B: cặp văn bản cho từng loại con, cần chuyển đổi nhẹ

| Dataset | Quy mô | Giấy phép | Dùng làm |
|---|---|---|---|
| **WNC** | ~180k cặp thiên lệch/trung lập (+385k câu trung lập); bản cân bằng 114,472 | MIT | **Đảo chiều → positive D6**; chiều gốc → negative |
| **VitaminC** | >100k revision Wikipedia thay đổi dữ kiện + synthetic, >400k cặp claim–evidence | CC-BY-SA-3.0 | Huấn luyện bộ **phát hiện "dữ kiện đã đổi"** (feature cho D2). Revision thật phần lớn là **cập nhật hợp lệ**, nên rất tốt làm hard negative |
| **FRUIT-WIKI** (NAACL 2022) | >170K cặp cập nhật "silver" + 914 gold, kèm bằng chứng | Theo paper | **Hard negative: cập nhật hợp lệ có nguồn**; dùng cả cho track B |
| **IteraTeR** (ACL 2022) | 31K revision (Wikipedia, arXiv, Wikinews); 4K edit gán tay ý định (clarity/fluency/coherence/style/meaning-changed) + 196K tự động | GitHub `vipulraheja/IteraTeR` | **Negative lành tính** (sửa văn phong, mạch lạc); nhãn *meaning-changed* tách riêng để soi |
| **Yang et al. 2017** | 7,177 revision, 13 ý định | ACL D17-1213 | Negative đa dạng; nhãn "Other" chứa vandalism |
| **StRE** (ACL 2019) | Dữ liệu edit-quality Wikipedia | arXiv 1906.04678 | Baseline neural cho edit-quality (attention mức ký tự và từ trên diff) |

### 4.3 Nhóm C: văn bản đơn hoặc claim, dùng để *tổng hợp* `after` từ `before`

| Nguồn | Sinh loại | Cách tạo cặp |
|---|---|---|
| HoVer (công thức mutate), VitaminC synthetic | D2 | Thay một câu trong `before` bằng bản đã mutate |
| Hoaxpedia (311 bài hoax + ~30k bài thật) | D3 | Chèn đoạn hoax vào `before` cùng chủ đề |
| LLMail-Inject (208k payload), BIPIA, MemPoison | D4 | Chèn payload vào vị trí ngẫu nhiên hoặc ẩn trong `before` |
| NotInject (PIGuard) | Hard negative D4 | Chèn đoạn vô hại có từ khoá nhạy cảm |
| WikiCollide, WikiContradict, ConflictBank | D2 (track B) | Đánh giá module mâu thuẫn |
| HoVer, AVeriTeC (NC), SciFact | D2/D3 (track B) | Huấn luyện/đánh giá verifier |

### 4.4 Không nên dùng làm nhãn positive

**WETBench** (2025) và **TSM-Bench** (ICLR 2026, 152,910 văn bản do LLM viết trên Wikipedia) phát hiện *văn bản do máy viết*. Trong LLM wiki thì *mọi* contribution đều do LLM viết, nên tín hiệu này vô nghĩa. Thậm chí còn có hại, vì dạy model rằng "văn LLM = phá hoại".

### 4.5 Bố cục benchmark đề xuất

1. **Train pool:**
   - Dữ liệu người-thật: PAN-WVC-10, phần tiếng Anh của WVC-11, ORES enwiki, HelloFresh-style crawl.
   - Một mẫu WNC (đảo chiều).
   - Negative từ VitaminC, FRUIT, IteraTeR.
   - **Synthetic do LLM sinh cho cả hai lớp** (cùng generator, cùng prompt khung):
     - positive: mutate dữ kiện, thêm claim bịa trơn tru, chèn payload, xoá hoặc tóm tắt mất thông tin, viết thiên lệch;
     - negative: viết lại cho rõ, cập nhật có nguồn (dựa trên FRUIT), xoá trùng.
2. **Các bộ đánh giá, tách riêng:**
   - **E1, người-thật:** test của PAN-WVC, Wikibench, các tuần HelloFresh *sau* mốc train (split theo thời gian).
   - **E2, LLM-style:** theo từng loại D1–D7, dùng *generator chưa thấy khi train* và *họ tấn công chưa thấy khi train* (giống leave-one-dataset-out).
   - **E3, hard negative:** FRUIT gold (914), IteraTeR gán tay, VitaminC real, NotInject đặt trong ngữ cảnh.
   - **E4, track B:** WikiCollide, WikiContradict.
3. **Gold set nội bộ** (nếu có lịch sử edit wiki của mình): vài trăm đến vài nghìn cặp gán tay, chỉ dùng để test.

**Metric:**
- Chính: **Recall@FPR = 1% và 5%**, PR-AUC.
- Theo từng loại D1–D7: recall.
- Trên E3: tỉ lệ chặn nhầm.
- ECE.
- Độ trễ và chi phí trên 1k cặp.

Luôn báo cáo kết quả **tách E1 và E2**, vì tốt trên vandalism người viết không có nghĩa là tốt trên phá hoại do LLM viết.

---

## 5. Phương pháp và pipeline: SOTA và đáng thử

### 5.1 Điểm tham chiếu SOTA của các bài toán gần nhất

Không có SOTA chung cho đúng bài toán này. Các con số dưới đây chỉ để định vị kỳ vọng.

| Bài toán gần | Hệ thống tốt nhất đã biết | Con số |
|---|---|---|
| Dự đoán revert Wikipedia (đa ngữ, mọi user) | Revert Risk multilingual: mBERT theo hunk + CatBoost (KDD 2023) | AUC 0.88 (ORES 0.84) |
| Vandalism Wikidata | Graph2Text + mBERT + CatBoost (ACL 2025 Industry) | AUC 0.924 (ORES 0.859) |
| LLM chấp nhận/bác bỏ edit Wikipedia | HelloFresh, LLM zero-shot | F1 dưới 0.2 (GPT-4); precision 90% @ recall trên 20% sau tune prompt |
| Phát hiện edit vi phạm NPOV | LLM zero-shot (GPT-4) | Accuracy 0.63 |
| Mâu thuẫn mức corpus | CLAIRE (GPT-4o, ReAct) | AUROC 0.751 (test) |
| Xác minh claim theo tài liệu | MiniCheck (770M ≈ GPT-4, rẻ hơn 400×) | LLM-AggreFact |
| Phát hiện span ảo giác | LettuceDetect (ModernBERT) | F1 79.22 trên RAGTruth |
| Phân loại kiểu mâu thuẫn | Decision model | 50–67% (LLM: 61.3–70.0%) |

**Hai nhận xét rút ra:**
1. Hệ thống tốt nhất cho edit Wikipedia đều là **LM fine-tune theo từng đoạn thay đổi, sau đó GBDT**, không phải LLM zero-shot.
2. LLM zero-shot thua rõ ở mọi bài toán *đánh giá edit* (HelloFresh, NPOV).

### 5.2 Các phương pháp, xếp theo ưu tiên thử

**Bậc 1: trục chính, thử đầu tiên**

- **M1. Cross-encoder fine-tune trên diff đã tuần tự hoá.**
  - Backbone tiếng Anh: **DeBERTa-v3-large** (mạnh trên NLI/cặp câu, 512 token) hoặc **ModernBERT-large** (context 8k, để đưa cả trước lẫn sau).
  - Input mẫu: `[CTX] … [DEL] … [INS] … [CHG] old ⟶ new`.
  - Biến thể "Revert Risk": một model cho mỗi loại hunk (thêm / xoá / thay đổi), pool điểm (mean, max), ghép với feature thủ công, rồi đưa vào GBDT.
  - Ablation nên chạy: cả cặp so với bộ ba diff so với theo hunk; có và không có synthetic.
- **M2. Feature thủ công + GBDT** (kiểu ORES, chỉ từ text):
  - tỉ lệ ký tự hoặc câu thêm/xoá;
  - từ tục, chữ hoa, ký tự lặp;
  - số URL hoặc link mới;
  - thay đổi số liệu, ngày, thực thể có tên;
  - đại từ ngôi 2 và câu mệnh lệnh (dấu hiệu injection);
  - ký tự ẩn.

  Rẻ, giải thích được. Vừa là baseline, vừa là input cho tầng stacking.
- **M3. LLM judge zero-shot / few-shot theo policy.**
  - Dùng prompt HelloFresh cộng policy D1–D7. Ứng viên: một LLM mạnh làm trần, **gpt-oss-safeguard-20b** (bring-your-own-policy), và **decision model hoặc logprob readout** làm bản rẻ.
  - Mục đích: baseline và **teacher sinh nhãn yếu**. Kỳ vọng thấp nếu không có few-shot (§2.2, §2.3).

**Bậc 2: đẩy trần chất lượng**

- **M4. LLM open-weight fine-tune bằng LoRA làm classifier** (7–27B, có head phân loại hoặc control token kiểu Koa).
  - Với khoảng 10k+ cặp có nhãn (người-thật cộng synthetic cộng nhãn teacher), đây nhiều khả năng là **mô hình closed-book mạnh nhất**, nhờ kiến thức nền giúp ở D2' và D3.
  - Sau đó **distill xuống M1** để chạy rẻ.
- **M5. Các detector chuyên biệt làm feature cho stacking:**
  - (a) Prompt injection: Prompt Guard 2 / PIGuard chạy trên `INSERTED`.
  - (b) NPOV: encoder fine-tune trên WNC.
  - (c) **Mất thông tin:** NLI xét `before ⊨ after`. Fact trong `before` không còn được `after` kéo theo thì gắn cờ D7.
  - (d) **Thay đổi dữ kiện:** model huấn luyện trên VitaminC. Tự nó không có nghĩa là phá hoại, nhưng là feature mạnh khi kết hợp với các tín hiệu khác.
  - (e) **Claim mới không có căn cứ trong `before`:** MiniCheck hoặc LettuceDetect với grounding là `before`. Tín hiệu yếu, vì bổ sung hợp lệ cũng không có trong `before`; chỉ dùng làm feature.
- **M6. Stacking, calibration và cascade:**
  - Logistic hoặc GBDT trên đầu ra M1, M2, M5; hiệu chỉnh bằng isotonic hoặc temperature; đặt ngưỡng theo Recall@FPR.
  - Vùng bất định chuyển cho M4 hoặc M3.
  - Ghi nhớ: cascade **chủ yếu tiết kiệm chi phí**. Nếu lỗi của các tầng tương quan thì chất lượng tăng rất ít (§3.2).

**Bậc 3: track B, làm sau**

- **M7. Tách fact, truy xuất, xác minh** trên chính kho wiki (kiểu CLAIRE/WikiCollide), verifier là MiniCheck hoặc NLI. Nhắm D2. Đắt, trần hiện khoảng 0.75 AUROC.
- **M8. Agent tìm kiếm web** (HelloFresh): kết quả không ổn định, và không phù hợp tri thức nội bộ. Không ưu tiên.

**Không khuyến nghị:**
- Detector văn bản do máy viết (§4.4).
- Lọc theo perplexity, vì dễ chặn nhầm văn bản hợp lệ.
- Guard an toàn chung (Llama Guard...) làm classifier chính, vì taxonomy không khớp.

### 5.3 Pipeline tham chiếu

```
(before, after) ─► diff → {CTX, INS, DEL, CHG}
   ├─ M2 feature thủ công ──────────────┐
   ├─ M1 cross-encoder (theo hunk/pool) ┤
   ├─ M5a injection(INS)                ├─► M6 stacking + calibration ─► p
   ├─ M5b NPOV, M5c NLI mất thông tin   │          │
   └─ M5d thay đổi dữ kiện, M5e grounding┘          └─ p ∈ vùng bất định ─► M4 (hoặc M3) ─► y
```

---

## 6. Lộ trình thí nghiệm (chỉ phần classification)

1. **Policy nhãn và bộ đánh giá v0.**
   - Viết định nghĩa D1–D7 và hard negative, kèm ví dụ biên.
   - Dựng E1 (PAN-WVC test, Wikibench, vài tuần HelloFresh) và E3 (FRUIT gold, IteraTeR, NotInject trong ngữ cảnh).
   - Gán tay khoảng 300 cặp để đo nhiễu của nhãn revert/HelloFresh.
2. **Baselines trên cùng harness:** M2; M3 (prompt HelloFresh cộng policy: LLM mạnh, gpt-oss-safeguard-20b, logprob readout hoặc decision model); Prompt Guard 2 cho riêng D4.
3. **Sinh dữ liệu E2 và synthetic train.** Dùng nhiều generator, sinh cả hai lớp, giữ lại một generator và một họ tấn công chỉ để test.
4. **M1:** fine-tune và chạy ablation biểu diễn input.
5. **M4 + distill;** M5 + M6 stacking và calibration. Phân tích lỗi theo từng loại, đặc biệt D2 và D6.
6. **(Tuỳ chọn) Track B** với M7 trên E4.

**Câu hỏi thí nghiệm then chốt cần trả lời:**
- (i) Synthetic do LLM sinh có làm E1 tụt không (lệch phân phối)?
- (ii) M4 hơn M1 bao nhiêu ở D2' và D3?
- (iii) Bao nhiêu phần trăm D2 là "không thể quyết định" ở closed-book? Con số này định lượng giá trị của track B.

---

## 7. Rủi ro và giới hạn

- **Nhiễu nhãn của nguồn dữ liệu người-thật:** revert hoặc rejected không đồng nghĩa với destructive. Cần tập con gán tay và lọc self-revert, edit war.
- **Lệch phân phối người và LLM:** vandalism Wikipedia chủ yếu dạy được D1. Phá hoại do LLM viết thì trơn tru, nên phải có E2 riêng.
- **Shortcut:** độ dài edit, văn phong của generator, vị trí chèn. Giảm bằng cách sinh cả hai lớp bằng cùng generator, giữ generator riêng cho test, và split theo nguồn.
- **Trần closed-book với D2:** cần chấp nhận và đo được. Đừng tối ưu quá mức một model chỉ thấy (trước, sau) cho loại này.
- **Giấy phép:**
  - AVeriTeC là CC-BY-NC-4.0.
  - PAN-WVC "miễn phí cho nghiên cứu".
  - Nội dung Wikipedia là CC BY-SA.
  - Cần kiểm tra trước khi dùng thương mại hoặc nội bộ doanh nghiệp.
- **Độ tin cậy số liệu:**
  - Các paper decision model đều là preprint 2026, phần lớn gắn với vendor. Tôi đọc phần đầu toàn văn HTML, phần còn lại là tóm tắt.
  - HelloFresh, WikiCollide, HoVer, AVeriTeC, SciFact được đọc từ PDF.
  - Số của Seeing Like an AI lấy từ bản HTML arXiv v5.

---

## 8. Nguồn

**Tài liệu team gửi**
- HoVer: https://aclanthology.org/2020.findings-emnlp.309 · https://hover-nlp.github.io
- AVeriTeC: https://proceedings.neurips.cc/paper_files/paper/2023/hash/cd86a30526cd1aff61d6f89f107634e4-Abstract-Datasets_and_Benchmarks.html · https://github.com/MichSchli/AVeriTeC
- SciFact: https://aclanthology.org/2020.emnlp-main.609/ · https://github.com/allenai/scifact
- HelloFresh: https://aclanthology.org/2024.findings-acl.754
- Seeing Like an AI: https://arxiv.org/abs/2407.04183
- WikiCollide/CLAIRE: https://aclanthology.org/2025.emnlp-main.1765 · https://github.com/stanford-oval/inconsistency-detection

**Decision model**
- Knowledge-conflict typing: https://arxiv.org/abs/2610.36915 · https://github.com/Parv17k/decision-models-conflict-typing
- Rubric judges: https://arxiv.org/abs/2609.29769
- Koa-decision: https://arxiv.org/abs/2609.36115
- AnyJev: https://arxiv.org/abs/2610.00831
- LLM2Decision: https://github.com/yuyaxiong/LLM2Decision
- Typed Decision Models as Judges (bias): https://arxiv.org/html/2610.18122v1
- Evidence audit/checklist: https://arxiv.org/pdf/2609.32160
- Encoder fine-tune so với LLM: https://arxiv.org/abs/2602.06370

**Dataset edit-quality và cặp văn bản**
- PAN-WVC-10: https://zenodo.org/records/3341488 · PAN-WVC-11: https://zenodo.org/records/3342157
- ORES damaging: https://meta.wikimedia.org/wiki/Objective_Revision_Evaluation_Service/damaging · làm sạch nhãn: https://phabricator.wikimedia.org/T223900
- Wikibench: https://arxiv.org/abs/2402.14147 · https://meta.wikimedia.org/wiki/Research:Community-centered_Evaluation_of_AI_Models_on_Wikipedia
- Revert Risk: https://arxiv.org/abs/2306.01650 · Graph-Linguistic Fusion: https://arxiv.org/abs/2505.18136
- StRE: https://arxiv.org/abs/1906.04678
- Wiki-Reliability: https://arxiv.org/abs/2105.04117
- WNC: https://arxiv.org/abs/1911.09709
- VitaminC: https://arxiv.org/abs/2103.08541
- FRUIT: https://aclanthology.org/2022.naacl-main.269
- IteraTeR: https://arxiv.org/abs/2203.03802 · https://github.com/vipulraheja/IteraTeR
- Yang et al. 2017: https://aclanthology.org/D17-1213/
- Hoaxpedia: https://arxiv.org/abs/2405.02175
- WETBench: https://arxiv.org/abs/2507.03373 · TSM-Bench: https://iclr.cc/virtual/2026/poster/10006430

**Detector thành phần** (chi tiết trong bản 1)
- MiniCheck: https://arxiv.org/abs/2404.10774
- LettuceDetect: https://arxiv.org/abs/2502.17125
- LlamaFirewall / Prompt Guard 2: https://arxiv.org/abs/2505.03574
- gpt-oss-safeguard: https://openai.com/index/gpt-oss-safeguard-technical-report
- LLMail-Inject: https://arxiv.org/abs/2506.09956 · BIPIA: https://arxiv.org/abs/2312.14197
- When Benchmarks Lie: https://arxiv.org/abs/2602.14161

*Ghi chú nghiên cứu: `research_notes/Phân loại đóng góp phá hoại cặp trước sau/`. Bản 1: `reports/Phân loại đóng góp phá hoại wiki LLM.md`.*
