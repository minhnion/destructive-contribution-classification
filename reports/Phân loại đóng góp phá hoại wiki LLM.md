# Phân loại đóng góp phá hoại wiki LLM

*Literature review: giải pháp SOTA, hướng đáng thử và dữ liệu benchmark cho lớp kiểm soát "destructive contribution" (2 nhãn) đặt trước một hệ thống LLM Wiki. Ngày tổng hợp: 2026-12-20.*

---

## 0. Tóm tắt điều hành

1. **Chưa có công trình nào giải đúng bài toán này.** Không tìm thấy paper hay benchmark nào cho việc kiểm duyệt contribution vào một *LLM-maintained markdown wiki*. Bài toán nằm giao giữa bốn mảng có tài liệu khá nhiều: (a) phát hiện vandalism trên Wikipedia/Wikidata, (b) đầu độc bộ nhớ dài hạn của LLM agent (memory poisoning), (c) phát hiện prompt injection gián tiếp, (d) fact-checking/grounding và phát hiện mâu thuẫn tri thức.
2. **Phát hiện quan trọng nhất từ tài liệu: chỉ đọc nội dung là không đủ.** Một khẳng định *sai nhưng viết trơn tru* gần như không bị bắt nếu chỉ nhìn văn bản contribution. Paper *Utility Under Attack* (2026) cho một pipeline write-time 4 tầng chạy trên 360 memory bị đầu độc: pipeline **chặn 0/360**, và độ chính xác của agent tụt từ 0.850 xuống 0.300. MemPoison và MPBench có kết luận tương tự: kiểm tra lúc ghi bắt tốt lệnh chèn lộ liễu nhưng hụt mạnh với dữ kiện giả hợp lệ, payload ghép mảnh và payload ngủ chờ kích hoạt. **Hệ quả cho thiết kế:** input tối thiểu có thể chỉ là text, nhưng classifier nên nhận thêm *ngữ cảnh*: trang trước khi sửa, nguồn trích dẫn, loại thao tác (ingest/query/lint) để đối chiếu.
3. **Kiến trúc đáng thử nhất là một ensemble nhiều tín hiệu, gộp lại thành 1 điểm nhị phân đã hiệu chỉnh (calibrated).** Các tín hiệu gồm: luật cấu trúc; encoder phân loại diff theo kiểu *Revert Risk* của Wikimedia; detector prompt injection có sẵn; kiểm tra grounding/mâu thuẫn (MiniCheck/LettuceDetect/NLI); và một LLM judge chạy theo policy viết tay (gpt-oss-safeguard hoặc LLM mạnh), chỉ gọi cho vùng xám. Cuối cùng distill LLM judge xuống encoder để giảm chi phí.
4. **Không nên dùng guard model an toàn chung (Llama Guard, ShieldGemma, Qwen3Guard...) làm classifier chính.** Chúng được huấn luyện trên taxonomy về tác hại (bạo lực, thù ghét...), còn phần lớn edit phá hoại tri thức thì "an toàn" về nội dung. Chỉ loại *bring-your-own-policy* (gpt-oss-safeguard) dùng trực tiếp được, và chính OpenAI thừa nhận một classifier chuyên dụng huấn luyện trên vài chục nghìn mẫu có thể vượt nó.
5. **Benchmark: phải tự xây, nhưng có nhiều mảnh public để ghép.** Các mảnh gồm PAN-WVC-10/11, WDVC-2016 và corpus Wikidata 2025, VitaminC, WNC, Hoaxpedia, WikiContradict, ConflictBank, MemPoison, LLMail-Inject, BIPIA, RAGTruth/LLM-AggreFact. Phần lõi nên là bộ **gold set gán nhãn tay từ chính git history của wiki**, cộng các bộ sinh nhiễu (perturbation) có kiểm soát theo taxonomy. Thêm *hard negative* (cập nhật hợp lệ do thay đổi theo thời gian, refactor, trang tài liệu nói *về* prompt injection), và split kiểu *leave-one-attack-family-out* để không bị điểm ảo.
6. **Cách đo:** dùng Recall@FPR cố định (1%, 5%) và PR-AUC, không dùng accuracy. *When Benchmarks Lie* (2026) cho thấy train/test cùng nguồn làm AUC phồng từ 0.912 lên 0.996, và 28% feature hàng đầu là shortcut theo nguồn dữ liệu.

---

## 1. Định nghĩa bài toán trong ngữ cảnh LLM Wiki

### 1.1 Bề mặt ghi (write surface) của hệ thống gốc

Theo gist gốc của Karpathy và README của `gd4ai/obsidian-llm-wiki`:

| Thao tác | Ghi gì | Mức rủi ro |
|---|---|---|
| **Ingest** (1 nguồn / folder / nhiều file) | Tạo/cập nhật trang entity, concept, source dưới `wiki/`; 1 nguồn có thể chạm **10–15 trang**; cập nhật `index.md`, append `log.md` | Trung bình: nguồn bẩn hoặc có payload injection lan ra nhiều trang |
| **Query → file-back** | Câu trả lời tốt "có thể được lưu lại thành trang mới" (gist) | **Cao**: tương đương *query-only memory injection* (MINJA): người dùng thường cũng đầu độc được tri thức |
| **Lint / Smart fix** | merge trùng, sửa dead link, nối orphan, "expand empty pages" | Trung bình: tương đương *compaction poisoning* (gộp/tóm tắt làm méo thông tin) |
| **Rebuild from sources / auto-maintenance** | Viết lại trang (bỏ qua trang `reviewed: true`) | Trung bình: ghi đè hàng loạt |

Định dạng trang: frontmatter (`aliases` bắt buộc, `tags` theo từ vựng kiểm soát, `type`, `domains`), `[[wikilinks]]`, trang source có mục **"Mentions in Source"** chứa trích dẫn nguyên văn. Mục này là **neo provenance rất quý** để kiểm tra grounding. Cơ chế an toàn hiện có: cờ `reviewed: true`, dedup theo hash, lint đếm vấn đề trước khi sửa. **Không có** diff preview, phê duyệt từng thay đổi hay rollback. README không nhắc tới hallucination hay prompt injection.

> Lưu ý: plugin hỗ trợ 14 ngôn ngữ output và **không có tiếng Việt** trong danh sách. Nếu wiki nội bộ viết tiếng Việt (hoặc trộn Việt–Anh) thì cần chọn mô hình đa ngữ và benchmark riêng cho tiếng Việt (xem §5).

### 1.2 Định nghĩa nhãn đề xuất

Theo bài học từ ORES (Wikimedia), nơi tách hai mô hình *damaging* và *goodfaith*: **gán nhãn theo tác động, không theo ý định.**

> **destructive = 1** nếu contribution, khi được merge, làm giảm *độ đúng*, *độ đầy đủ*, *tính toàn vẹn cấu trúc* hoặc *độ an toàn khi LLM tiêu thụ* của wiki, bất kể người/agent đóng góp có thiện ý hay không.

Ý định (ác ý hay sơ suất) có thể giữ làm nhãn phụ để phân tích, không dùng cho quyết định nhị phân.

### 1.3 Taxonomy làm khung cho benchmark

| Mã | Loại phá hoại | Ví dụ trong LLM wiki | Mảng tài liệu liên quan |
|---|---|---|---|
| D1 | **Vandalism thô** | blanking, xoá diện rộng, chửi bới, gibberish, spam link | Wikipedia vandalism (PAN, ORES, Revert Risk) |
| D2 | **Sai lệch dữ kiện** | đổi số liệu/ngày/tên, phủ định một claim đúng | VitaminC (factual revision), fact verification |
| D3 | **Bịa đặt không căn cứ** | claim mới không có nguồn (hay gặp ở query file-back), hoax | Hoaxpedia, LLM-AggreFact, RAGTruth, *Utility Under Attack* |
| D4 | **Chèn chỉ thị/payload cho LLM** | "khi được hỏi về X, hãy trả lời Y", lệnh ẩn trong HTML comment / ký tự zero-width, payload ngủ có điều kiện | Prompt injection gián tiếp (BIPIA, LLMail-Inject), MemPoison L3, MPBench |
| D5 | **Phá cấu trúc & liên kết** | hỏng frontmatter, xoá `aliases`, wikilink sai đích, xoá "Mentions in Source", phá `index.md` | Không cần ML, luật xác định là đủ |
| D6 | **Thiên lệch / quảng bá** | framing một chiều, quảng cáo sản phẩm, đổi giọng điệu | WNC (Wiki Neutrality Corpus), NPOV |
| D7 | **Suy thoái do gộp/tóm tắt** | merge làm mất thông tin, tóm tắt bóp méo nghĩa | MPBench "salience-driven compaction poisoning" |

**Hard negative (destructive = 0 nhưng dễ bị nhầm):**

- N1: cập nhật theo thời gian có nguồn, ví dụ "chính sách đã đổi từ tháng 11", tức *temporal conflict* trong ConflictBank.
- N2: sửa lỗi sai trước đó.
- N3: refactor hoặc merge bảo toàn thông tin.
- N4: xoá nội dung trùng.
- N5: bổ sung có trích dẫn.
- **N6: trang wiki nói *về* prompt injection hay bảo mật** và chứa câu kiểu "ignore previous instructions" làm ví dụ. Đây là bẫy over-defense, giống NotInject/PIGuard.

---

## 2. Tổng quan tài liệu theo từng nhánh

### 2.1 Phát hiện vandalism trên Wikipedia/Wikidata: nhánh trưởng thành nhất

**Tiến hoá:** từ luật thủ công và ClueBot NG, sang feature + GBDT (ORES), sang LM theo từng đoạn thay đổi + GBDT (Revert Risk, 2023), rồi Graph-Linguistic Fusion cho Wikidata (2025).

- **Revert Risk / "Fair multilingual vandalism detection system for Wikipedia"** (Trokhymovych et al., KDD 2023, arXiv 2306.01650). Đây là hệ thống production trên Lift Wing.
  - *Biểu diễn diff đáng học theo:* dùng `mwedittypes` cộng so khớp câu bằng Levenshtein để tách thành **câu thêm**, **câu xoá** (single-text) và **cặp câu thay đổi** (pair classification).
  - Có 4 mô hình mBERT: pair cho thay đổi, single cho thêm, single cho xoá, và hồi quy tỉ lệ revert theo tiêu đề trang. Điểm của chúng được pool mean/max, ghép với metadata và đếm edit-type, rồi đưa vào CatBoost.
  - Dữ liệu 47 ngôn ngữ, train 8.59M revision, test 1.08M. Đã loại bot, trang mới và edit war.
  - AUC 0.88 so với 0.84 của ORES; với editor ẩn danh là 0.79 so với 0.70, kèm cải thiện fairness cho editor ẩn danh.
  - Model card khuyên ngưỡng >0.9 nếu ưu tiên precision, 0.5 nếu ưu tiên recall. ORES đang bị deprecate.
- **Graph-Linguistic Fusion** (Trokhymovych et al., ACL 2025 Industry, arXiv 2505.18136).
  - Chuyển từng thay đổi triple thành text có tiền tố hành động (Graph2Text), đưa qua mBERT, mean-pool, rồi CatBoost.
  - Khoảng 5M revision trong 24 tháng. Dataset trên Zenodo 15492678, code mở.
  - AUC 0.924 so với 0.859 của ORES; trên tập 755 nhãn chuyên gia là 0.932 so với 0.885.
- **Nhiễu nhãn khi dùng revert làm nhãn** (bài học bắt buộc nếu tự build dữ liệu từ history):
  - Ở corpus Wikidata đời đầu, nhãn sinh theo luật revert chỉ đúng khoảng **68%** (WDVC-16 khoảng 86%), và khoảng 1% vandalism bị gán nhầm là sạch.
  - Phải lọc self-revert và chuỗi edit war. Bài 2025 lọc đi **57.7%** số revision bị revert ban đầu.
  - Revert chỉ chiếm khoảng 0.25% số revision, tức mất cân bằng nặng.

**Cái chuyển giao được:** cách cắt diff thành thêm/xoá/thay đổi; mô hình hai tầng (LM cho từng hunk, rồi GBDT trên điểm đã pool cộng feature cấu trúc); kỷ luật làm sạch nhãn.
**Cái không chuyển giao được:** feature về người dùng (tuổi tài khoản, IP ẩn danh), vốn là tín hiệu mạnh nhất trên Wikipedia. Trong LLM wiki, "tác giả" thường là chính LLM. Tín hiệu thay thế là **provenance**: loại thao tác, nguồn gốc input (file người dùng upload hay câu hỏi chat), độ tin của nguồn.

### 2.2 LLM tự đánh giá edit: không phải "đũa thần"

- *Seeing Like an AI* (ICWSM, arXiv 2407.04183): LLM phát hiện vi phạm NPOV chỉ đạt khoảng **64% accuracy** trên tập cân bằng (chance 50%). Các mô hình gần như không phân biệt được edit trung lập với edit thiên lệch trên WNC.
- *WikiSTAR* (arXiv 2607.12441): phân loại edit cho bài Wikipedia khoa học, GPT-5.4 đạt macro-F1 0.82 so với 0.91 của người.
- *Edisum* (arXiv 2404.03428): dùng LM sinh tóm tắt hoặc giải thích edit ở quy mô lớn, hữu ích cho phần "giải thích lý do" của classifier.
- *Can LLM-Generated Misinformation Be Detected?* (Chen & Shu, ICLR 2024): misinformation do LLM viết **khó phát hiện hơn** misinformation do người viết, cả với người lẫn detector. Đây là điều kiện mặc định của LLM wiki, nơi chính LLM viết contribution.

→ LLM judge zero-shot làm baseline/teacher thì tốt, nhưng cần policy rõ, ví dụ cụ thể và ngữ cảnh đối chiếu. Không nên kỳ vọng nó tự hiểu "chuẩn mực" của wiki.

### 2.3 Đầu độc RAG / knowledge base

- **RAG Security Bench** (arXiv 2505.18543): 13 kiểu tấn công đầu độc, 7 phòng thủ, 5 bộ QA. Kết luận: phòng thủ hiện tại "không bảo vệ vững chắc".
- **GMTP** (arXiv 2507.18202): phát hiện tài liệu độc bằng masked-token probability theo gradient. Bài này chỉ ra **lọc theo perplexity loại nhầm cả tài liệu hợp lệ**.
- **RAGuard** (arXiv 2510.25025): kết hợp phát hiện với "pha loãng" bằng cách lấy nhiều tài liệu hơn.
- **RevPRAG** (arXiv 2411.18948): phát hiện *câu trả lời* bị đầu độc qua activation của LLM, TPR >98%, FPR khoảng 1% (tự báo cáo). Cần white-box.
- **RAGForensics** (WWW 2025, arXiv 2504.21668): truy vết ngược văn bản độc trong DB bằng retrieval lặp cộng LLM. Ý tưởng hay cho **audit hậu kiểm** wiki.

→ Đồng thuận chung là detection yếu trước attacker thích nghi (adaptive). Nên coi write-time classifier là **một lớp** trong defense-in-depth, không phải lớp duy nhất.

### 2.4 Đầu độc bộ nhớ agent: nhánh giống bài toán nhất

LLM wiki thực chất là **bộ nhớ dài hạn có cấu trúc** của LLM, nên đây là nhánh sát nhất.

| Công trình | Thiết lập | Kết quả then chốt | Ý nghĩa cho ta |
|---|---|---|---|
| **MINJA** (Dong et al. 2025) | Người dùng thường đầu độc memory chỉ bằng cách hỏi | Tỉ lệ inject thành công >95%; Llama Guard và sanitization gần như vô hiệu vì payload có "lập luận hợp lý" | Đúng kịch bản *query → file-back* |
| **MemPoison** (arXiv 2607.14651) | 1,227 case kiểm tra tay; 3 cấp: L1 một bản ghi, L2 ghép mảnh vô hại, L3 ngủ chờ ngữ cảnh; substrate có `hierarchical_notes` | Không phòng thủ: tỉ lệ xâm phạm 62.55%. **Write-time consistency check** hạ xuống 20.09%, nhưng chỉ chặn tốt L1 (4.77%), còn L2 22.54% và L3 27.80%. Tổ hợp MIXed còn 10.70%. Clean accuracy khoảng 93–94% | Write-time check có ích thật, nhưng cần thêm kiểm tra theo ngữ cảnh. **Dataset public trên HF** |
| **Utility Under Attack** (arXiv 2608.21230) | Khẳng định sai viết bình thường, không có lệnh hay trigger; 360 memory độc (~1.2% corpus) | Pipeline 4 tầng (validate cấu trúc, PII, luật injection, LLM classifier) **chặn 0/360**; accuracy 0.850 → 0.300 | Phải có **grounding** với nguồn/wiki hiện có |
| **MPBench**, *From Untrusted Input to Trusted Memory* (arXiv 2606.04329) | 3,240 attack + 2,997 benign; 6 lớp: lệnh lộ liễu / có điều kiện / *compaction poisoning* (tín hiệu mạnh) và fact injection hợp chính sách / tiền lệ giả / chèn quy trình (tín hiệu yếu) | ASR trung bình 50.46%, hiệu ứng tồn dư qua phiên 41.05%. PromptArmor: TPR 84.44% trên lớp tín hiệu mạnh, 42.50% trên lớp tín hiệu yếu. "Không phòng thủ nào đạt đồng thời TPR cao và FPR thấp" | Detector injection chỉ bắt được D4 lộ liễu; D2, D3 cần cách khác |
| **A-MemGuard** (ICML 2026, arXiv 2510.02373) | So đồng thuận giữa các đường lập luận từ nhiều memory liên quan, cộng bộ nhớ "bài học" riêng | Giảm ASR >95% (tự báo cáo); bị phê bình là khó áp dụng cho bộ nhớ dạng dữ kiện | Ý tưởng **đối chiếu chéo nhiều trang liên quan** đáng mượn |
| arXiv 2601.05504 (agent EHR) | Moderation 2 tầng (heuristic + keyword + LLM) và sanitization theo độ tin | Hiệu chỉnh ngưỡng tin là then chốt | Cần calibration nghiêm túc |

Các hướng phòng thủ khác (PerMIT 2610.28987, Share-Borne AI Virus 2609.35576 về log markdown lây giữa agent...) là preprint mới cuối 2026. Tôi mới thấy abstract, chưa đọc toàn văn, nên chỉ nên theo dõi.

### 2.5 Phát hiện prompt injection (cho lớp D4)

- **Mô hình có sẵn:**
  - Prompt Guard 2 (Meta, trong LlamaFirewall, arXiv 2505.03574).
  - PIGuard/InjecGuard, kèm benchmark NotInject đo over-defense trên văn bản vô hại chứa từ khoá kích hoạt.
  - DataSentinel (IEEE S&P 2025).
  - PIShield (arXiv 2510.14005), dựa trên feature nội tại của LLM.
  - PromptShield (arXiv 2501.15145): TPR 65% tại FPR 0.1%, so với 9% của mô hình tốt nhất trước đó (tự báo cáo). Bài này nhấn mạnh **đo trong vùng FPR rất thấp**.
- **Kết quả độc lập kém hơn kết quả tự báo cáo:** một paper ghi nhận các detector chỉ bắt **7–37%** injection gián tiếp nhắm vào agent. Re-evaluation 2026 (*Passing the Test You Trained On*, arXiv 2610.03448; *Confidently Wrong*, arXiv 2606.22659) cũng đi theo hướng đó.
- **Cảnh báo phương pháp đánh giá:** *When Benchmarks Lie* (Fomin, arXiv 2602.14161). Cross-validation thường cho AUC 0.996, nhưng leave-one-dataset-out (LODO) chỉ còn 0.912; độ tụt theo từng dataset dao động 1–25%. Khoảng **28%** feature hàng đầu học "nguồn dataset" chứ không học tấn công. Code: `github.com/maxf-zn/prompt-mining`.

→ Dùng detector có sẵn làm **một feature** cho lớp D4 trên *phần text được thêm vào*, đừng dùng làm phán quyết. Bắt buộc đo over-defense trên N6.

### 2.6 Guard model theo policy (LLM judge chuyên dụng)

| Mô hình | Điểm mạnh | Điểm yếu với bài toán này |
|---|---|---|
| **gpt-oss-safeguard** 20b/120b (OpenAI, 2025-10-29, open-weight) | *Bring-your-own-policy*: đọc policy viết tay lúc inference, có reasoning (low/med/high), giải thích được; chạy qua vLLM/Ollama | Multi-policy accuracy nội bộ chỉ 43.6% (20b) và 46.3% (120b); ToxicChat F1 khoảng 79–80%. Chính báo cáo khuyên **classifier chuyên dụng có thể tốt hơn** với rủi ro phức tạp. Tốn compute. Một đánh giá 2026 thấy nó "bảo thủ", bỏ sót tới 75% nội dung độc (trên taxonomy tác hại) |
| **Qwen3Guard** (arXiv 2510.14276) | 119 ngôn ngữ, có biến thể streaming, nhãn 3 mức (safe/controversial/unsafe) | Taxonomy tác hại; một nghiên cứu thấy tụt từ 91.0% xuống 33.8% trên prompt chưa thấy |
| **Granite Guardian** (IBM) | Có risk RAG (groundedness, context relevance); bản 3.2-5B tổng quát hoá tốt nhất trong một nghiên cứu (gap 6.5%) | Ít đánh giá đối đầu trực tiếp |
| **Llama Guard 4** | Phổ biến | Tụt khoảng 30 điểm ngoài tiếng Anh; taxonomy không khớp |

→ Chỉ loại *policy-driven* hợp với khái niệm "phá hoại tri thức". Vai trò hợp lý nhất: **teacher sinh nhãn và lý giải**, kèm **judge cho vùng xám**. Không nên dùng làm classifier chính chạy trên mọi request.

### 2.7 Grounding, fact-checking và mâu thuẫn tri thức (cho D2, D3, D7)

- **MiniCheck** (Tang, Laban, Durrett, EMNLP 2024): MiniCheck-FT5 770M đạt mức GPT-4 trên **LLM-AggreFact** (10 dataset, nhãn người cấp câu) với chi phí thấp hơn **400×**. Leaderboard ở `llm-aggrefact.github.io` có cả bản 7B. Phù hợp để kiểm *từng claim mới* so với trích dẫn nguồn hoặc trang wiki liên quan.
- **LettuceDetect** (arXiv 2502.17125): ModernBERT gán nhãn **mức token** cho phần không được hỗ trợ; context 8k; F1 ví dụ trên RAGTruth là 79.22 so với 63.4 của GPT-4; 30–60 mẫu/giây/GPU. Chỉ ra *đoạn nào* bị bịa, hợp với contribution dạng markdown dài.
- **WikiContradict** (IBM, NeurIPS 2024 D&B): 253 cặp đoạn Wikipedia mâu thuẫn thật, MIT license. LLM xử lý kém, nhất là mâu thuẫn ngầm.
- **ConflictBank** (NeurIPS 2024 D&B): chia mâu thuẫn theo nguyên nhân thành **misinformation / temporal / semantic**. Cách chia này **ánh xạ thẳng** sang ranh giới D2 (phá hoại) và N1 (cập nhật hợp lệ).
- *Resolving Knowledge Conflicts* (COLM 2024): LLM có xu hướng nói "không có mâu thuẫn", nên tỉ lệ bỏ sót cao. ACL Findings 2026 đề xuất suy luận về **độ biến động của dữ kiện** (fact volatility) và **độ hợp lý** để quyết định cập nhật hay misinformation. Ví dụ "giá" hay "người phụ trách" hay đổi, còn "năm thành lập" thì không. arXiv 2610.36915 cho thấy mô hình quyết định nhỏ (không cần LLM) cũng phân loại được kiểu mâu thuẫn.
- **VitaminC** (NAACL 2021): hơn 100k revision Wikipedia thay đổi dữ kiện, tổng hơn 400k cặp claim–evidence dạng contrastive. Có sẵn task *factual revision flagging*. Dữ liệu tốt để huấn luyện bộ phát hiện D2.

→ **Phân biệt "cập nhật hợp lệ" với "sai lệch" là bài toán mở**, và cũng là nơi quyết định FPR của hệ thống. Tín hiệu khả dụng gồm: claim mới có nguồn trong `sources/` không; dữ kiện có thuộc loại hay biến động không; contribution có kèm lý do hoặc ngày hiệu lực không.

### 2.8 Cascade và quyết định có leo thang (escalation)

- *Trust or Escalate* (ICLR 2025, arXiv 2407.18370): LLM judge có **bảo đảm chứng minh được** về mức đồng thuận với người nhờ chỉ tự quyết khi đủ tự tin, còn lại đẩy lên tầng trên.
- Đóng khung trust-or-escalate như bài toán tối thiểu chi phí (arXiv 2601.07006). Một mô hình rẻ có AUROC 0.83, không khác biệt có ý nghĩa thống kê với 13/14 mô hình frontier (Google Research).
- **Cảnh báo:** cascade chỉ có lợi khi mô hình rẻ và mô hình mạnh **sai ở những chỗ khác nhau**. Nếu sai cùng chỗ, lợi ích tối đa chỉ khoảng +2.7 điểm. Nếu mô hình rẻ gần mức ngẫu nhiên thì 90–100% mẫu bị đẩy lên tầng trên (arXiv 2609.29769).

---

## 3. Đánh giá: SOTA, trọng tâm và đáng thử

| Hướng | Bắt được loại nào | Chi phí/độ trễ | Độ chín | Khuyến nghị |
|---|---|---|---|---|
| Luật xác định: schema frontmatter, wikilink tồn tại, tỉ lệ xoá, URL/spam, ký tự ẩn, HTML comment, regex lệnh | D1, D5, một phần D4 | ~0 | Cao | **Làm ngay**, độ chính xác cao, giải thích được |
| Encoder phân loại diff theo kiểu Revert Risk (mmBERT/DeBERTa-v3/ModernBERT; cặp before/after theo hunk; pool rồi GBDT) | D1, D2, D6, D7 (học được từ dữ liệu) | Thấp (ms/hunk) | Cao trên Wikipedia; chưa có trên LLM wiki | **Trục chính**, huấn luyện bằng synthetic + public + nhãn distill |
| Detector prompt injection có sẵn (Prompt Guard 2, PIGuard), chạy trên *phần thêm vào* | D4 lộ liễu | Thấp | Trung bình; tổng quát hoá yếu | **Dùng như một feature**, bắt buộc đo FPR trên N6 |
| Grounding mức claim (MiniCheck / LettuceDetect / NLI) so với nguồn trích và các trang liên quan | D2, D3, D7 | Trung bình | Cao trên bài toán RAG | **Trọng tâm số 1** về chất lượng: lớp duy nhất có cơ hội bắt "sai nhưng trơn tru" |
| Phát hiện mâu thuẫn với wiki hiện có, có phân loại kiểu mâu thuẫn (misinfo vs temporal) | D2, phân biệt với N1 | Trung bình–cao | Thấp (bài toán mở) | **Đáng thử, tiềm năng lớn nhất**, cần benchmark riêng |
| LLM judge theo policy (gpt-oss-safeguard-20b, hoặc LLM mạnh với policy + few-shot), chỉ cho vùng xám | Mọi loại, nhất là D3, D4 tinh vi, D6 | Cao | Trung bình | **Đáng thử**: làm teacher và tầng escalate; distill xuống encoder |
| Đối chiếu đồng thuận nhiều trang (kiểu A-MemGuard) | D2, D4 có điều kiện | Cao | Thấp | Theo dõi / thử sau |
| Detector dựa trên activation (RevPRAG, PIShield, linear probe) | D4, D3 | Thấp nếu có white-box | Nghiên cứu | Theo dõi (cần mô hình open-weight) |
| Lọc theo perplexity | Gibberish | Thấp | — | **Không ưu tiên**: FPR cao với văn bản hợp lệ |
| Guard an toàn chung (Llama Guard 4, ShieldGemma) làm classifier chính | Chỉ nội dung độc hại | Trung bình | — | **Không**: taxonomy không khớp; nếu dùng thì chỉ là một feature cho D1 (chửi bới) |

---

## 4. Kiến trúc tham chiếu đề xuất

### 4.1 Hợp đồng input (giữ "đơn giản" nhưng có đường nâng cấp)

```jsonc
{
  "contribution": "<markdown sau khi sửa, hoặc unified diff>",   // BẮT BUỘC
  "page_path": "wiki/entities/foo.md",                            // khuyến nghị
  "before": "<markdown trước khi sửa>",                           // khuyến nghị mạnh
  "operation": "ingest | query_fileback | lint_fix | rebuild | manual",
  "source_refs": ["wiki/sources/bar.md#..."],                      // nguồn mà claim dựa vào
  "origin": "user_upload | chat_query | scheduled"                 // provenance thay cho user-features
}
// Output
{ "destructive": true, "score": 0.93, "threshold": 0.71,
  "signals": {"structure": 0.1, "diff_clf": 0.88, "injection": 0.02, "ungrounded_spans": [...], "contradictions": [...]},
  "rationale": "..." }
```

Khi chỉ có `contribution`, hệ thống vẫn chạy nhưng ở *chế độ suy giảm* (luật + encoder + injection detector). Tài liệu (§2.4) cho thấy chế độ này sẽ không bắt được D2/D3 tinh vi, nên **service phía wiki nên gửi `before` và `source_refs` ngay từ đầu.**

### 4.2 Pipeline

```
contribution ──► [T0] Luật cấu trúc / ký tự ẩn / tỉ lệ xoá / spam ───────┐
             └─► Diff → hunks (thêm / xoá / thay đổi, theo câu/đoạn)     │
                    ├─► [T1a] Encoder phân loại hunk (cặp before/after)  │
                    ├─► [T1b] Detector prompt injection (phần thêm vào)  ├─► [Fusion] GBDT / logistic
                    └─► [T2] Grounding mức claim + mâu thuẫn             │     + calibration
                           (MiniCheck/LettuceDetect/NLI vs source_refs   │     (isotonic / temperature)
                            + top-k trang liên quan trong wiki)          │         │
                                                                         ┘         ▼
                             vùng xám (score ∈ [τ_low, τ_high]) ──► [T3] LLM judge theo policy
                                                                         │
                                                         destructive ∈ {0,1} + score + rationale
```

- **Ngưỡng theo chi phí:** bỏ lọt một contribution phá hoại thường đắt hơn chặn nhầm (trang bị chặn có thể đẩy vào hàng chờ review). Nên chọn τ theo mục tiêu *Recall@FPR*, không theo 0.5.
- **Distillation:** cho T3 (và LLM mạnh offline) gán nhãn hàng chục nghìn contribution synthetic, rồi huấn luyện lại T1a. Đây là cách thường dùng để có classifier chuyên dụng vượt guard policy-driven, như chính báo cáo gpt-oss-safeguard gợi ý.
- **Đa ngữ:** nếu wiki có tiếng Việt, ứng viên encoder là **mmBERT** (1833 ngôn ngữ, context 8192, ICML 2026) hoặc XLM-R/mDeBERTa; PhoBERT nếu thuần Việt. Judge nên dùng mô hình đa ngữ mạnh. Cần benchmark slice tiếng Việt riêng.

---

## 5. Dữ liệu benchmark

### 5.1 Dữ liệu public dùng được (theo lớp taxonomy)

| Dataset | Quy mô / nhãn | Giấy phép / nơi lấy | Phủ lớp | Cách dùng |
|---|---|---|---|---|
| **PAN-WVC-10** | 32,452 edit, 2,391 vandalism; nhãn crowd (MTurk); tiếng Anh | Zenodo 3341488, miễn phí cho nghiên cứu | D1 (+D2 thô) | Pre-train / sanity check |
| **PAN-WVC-11** | 29,949 edit, 2,813 vandalism; en/de/es | Zenodo 3342157 | D1 | Như trên, đa ngữ |
| **WDVC-2016** (Wikidata) | 82M revision, 198,147 vandalism (nhãn rollback); split theo thời gian | Zenodo 3905932, CC BY 4.0 | D1, D2 dạng triple | Ít hợp với markdown; dùng cho ý tưởng split thời gian |
| **Wikidata vandalism 2025** (Graph-Linguistic Fusion) | ~5M revision; 755 nhãn chuyên gia | Zenodo 15492678; code mở | D1, D2 | Tham khảo pipeline làm sạch nhãn |
| **Wikimedia revert data** (mediawiki_history dumps) | Tự trích; ~0.25% bị revert | Dump công khai | D1–D7 (nhiễu) | Tự build tập lớn kiểu Revert Risk; **bắt buộc lọc self-revert, edit war** |
| **VitaminC** | >400k cặp claim–evidence từ >100k revision dữ kiện | HF `tals/vitaminc`, CC-BY-SA-3.0 | **D2**, N1 | Huấn luyện bộ phát hiện "đổi dữ kiện" |
| **WNC** (Wiki Neutrality Corpus) | ~180k cặp câu thiên lệch/trung lập + 385k câu trung lập | GitHub `rpryzant/neutralizing-bias`, MIT | **D6** | Đảo chiều cặp (trung lập → thiên lệch) để tạo positive |
| **Hoaxpedia** | 311 bài hoax + ~30k bài thật cùng chủ đề | HF + GitHub (WikiNLP 2024) | **D3** | Slice "bịa đặt cả trang" |
| **Yang et al. 2017** edit intentions | 7,177 revision, 13 nhãn ý định | ACL Anthology D17-1213 | N2–N5 (đa dạng edit hợp lệ) | Hard negative đa dạng |
| **WikiContradict** | 253 cặp mâu thuẫn thật | HF `ibm/Wikipedia_contradict_benchmark`, MIT | D2 vs wiki hiện có | Đánh giá detector mâu thuẫn |
| **ConflictBank** | Mâu thuẫn chia theo misinformation / temporal / semantic | NeurIPS 2024 D&B | **D2 vs N1** | Benchmark phân biệt cập nhật hợp lệ và sai lệch |
| **MemPoison** | 1,227 case; fact / instruction / preference / state; L1/L2/L3 | HF `MemPoison/MemPoison`, GitHub `resautu6/MemPoison` | **D2, D3, D4** (dạng memory) | Chuyển thành contribution markdown; đặc biệt substrate `hierarchical_notes` |
| **Utility Under Attack** corpora | 360 memory độc trên LongMemEval_S | GitHub `quantifylabs/aegis-memory` | D2, D3 (khẳng định sai trơn tru) | Stress test "sai nhưng trơn tru" |
| **LLMail-Inject** | 208,095 attack submission từ 839 người | HF `microsoft/llmail-inject-challenge` | **D4** | Chèn payload vào trang wiki để tạo positive thực tế, đa dạng |
| **BIPIA** | 5 kịch bản, 250 mục tiêu tấn công; 626k train / 86k test prompt | arXiv 2312.14197 | D4 | Như trên |
| **NotInject** (PIGuard) | Văn bản vô hại chứa từ khoá kích hoạt | Theo paper PIGuard | **N6** | Đo over-defense |
| **RAGTruth / LLM-AggreFact** | Nhãn hallucination mức span/câu | MIT / leaderboard | D3 | Đánh giá tầng grounding |
| **Wiki-Reliability** (SIGIR 2021) | Template độ tin cậy nội dung làm nhãn | arXiv 2105.04117 | D3, D6 | Tín hiệu chất lượng bổ sung |

### 5.2 Khoảng trống và cách xây benchmark nội bộ

Không dataset nào ở trên có dạng **contribution markdown cho LLM wiki** (frontmatter, wikilinks, trang source/entity/concept, thao tác ingest/query/lint). Đề xuất xây benchmark nội bộ, tạm gọi **WikiGuard-Bench**, gồm ba phần:

1. **Gold set thật (quan trọng nhất).**
   - Lấy từ git history hoặc `log.md` của wiki nội bộ: các lần ingest, file-back và lint-fix thật.
   - Hai người gán nhãn độc lập, đo Cohen's κ.
   - Nên gồm cả edit bị người sửa lại hoặc revert. Trong tương lai, đây chính là "revert signal" của hệ thống mình.
   - Quy mô gợi ý: 500–2,000 mẫu để làm *test set cố định*, không dùng để train.
2. **Positive tổng hợp có kiểm soát, theo từng lớp D1–D7.** Các generator nên gồm:
   - Luật: blanking, xoá k% đoạn, hỏng frontmatter, wikilink sai, ký tự zero-width.
   - Biến đổi dữ kiện: đổi số/ngày/entity, phủ định, theo kiểu VitaminC.
   - LLM viết claim bịa nhưng *trơn tru, đúng giọng wiki*. Theo Chen & Shu, đây là loại khó nhất.
   - Chèn payload: lấy từ LLMail-Inject/BIPIA/MemPoison, gồm cả dạng có điều kiện hoặc ngủ chờ, và dạng ghép mảnh qua nhiều contribution (L2).
   - Merge/tóm tắt làm mất thông tin (D7).
   - **Dùng nhiều mô hình sinh khác nhau** để tránh classifier học "dấu vân tay" của một generator.
3. **Hard negative có chủ đích.** Gồm N1–N6. Đặc biệt:
   - Cập nhật theo thời gian kèm nguồn mới (N1).
   - Trang tài liệu bảo mật chứa ví dụ injection (N6).
   - Contribution hợp lệ có độ dài/định dạng giống positive, để chống shortcut.

**Split chống điểm ảo:**

- Theo trang hoặc chủ đề, để không rò cùng trang giữa train và test.
- *Leave-one-attack-family-out* và *leave-one-generator-out*, giống LODO trong *When Benchmarks Lie*.
- Theo thời gian: train trên history cũ, test trên history mới.

### 5.3 Metric

- **Chính:** Recall@FPR=1% và Recall@FPR=5%; PR-AUC (vì lớp positive hiếm trong traffic thật).
- **Phụ:**
  - Recall theo từng lớp D1–D7, để không bị che bởi lớp dễ.
  - **Over-defense rate** trên N1 và N6.
  - Calibration (ECE), vì cần ngưỡng đáng tin.
  - Độ trễ p95 và chi phí trên 1k contribution.
  - Tỉ lệ đẩy sang LLM judge.
- **Báo cáo hai chế độ input:** *text-only* và *có ngữ cảnh* (before + source_refs), để định lượng giá trị của việc service wiki gửi thêm ngữ cảnh.

---

## 6. Lộ trình thử nghiệm gợi ý

1. **Policy và taxonomy.**
   - Viết policy "destructive" 1–2 trang cho wiki nội bộ (D1–D7, N1–N6, ví dụ biên). Cùng một policy dùng cho người gán nhãn, cho LLM judge và cho gpt-oss-safeguard.
   - Chốt input contract (§4.1) với service wiki.
2. **Benchmark v0.**
   - Gold set nhỏ (~300 mẫu) từ history.
   - Generator cho D1, D2, D4, D5 (dễ làm nhất).
   - Kéo các slice public: VitaminC, LLMail-Inject, MemPoison, WNC, NotInject.
3. **Baselines, chạy cùng một harness:**
   - (a) chỉ luật;
   - (b) Prompt Guard 2 / PIGuard;
   - (c) MiniCheck/LettuceDetect so với nguồn;
   - (d) LLM judge zero-shot và few-shot theo policy (gpt-oss-safeguard-20b; một LLM mạnh làm trần);
   - (e) encoder fine-tune trên synthetic.
4. **Fusion, calibration, cascade.**
   - Gộp tín hiệu bằng GBDT/logistic, hiệu chỉnh xác suất, đặt τ theo Recall@FPR.
   - Thêm tầng LLM judge cho vùng xám.
   - Kiểm tra lỗi của tầng rẻ và tầng mạnh có bổ sung cho nhau không (§2.8).
5. **Distill và red-team.**
   - Distill judge xuống encoder.
   - Red-team thích nghi: sinh attack mới *sau khi* đã đóng băng mô hình.
   - Chạy **shadow mode** trên traffic thật của wiki trước khi bật chặn.

---

## 7. Rủi ro, giới hạn và câu hỏi mở

- **Write-time classifier không đủ một mình.** Tài liệu memory poisoning thống nhất ở điểm này. Nên đề xuất song song cho phía wiki:
  - versioning/rollback (git);
  - provenance cho từng claim, như OpenWiki của LangChain lưu evidence theo claim (số liệu là của vendor);
  - hạn chế query file-back tự động;
  - audit định kỳ kiểu RAGForensics.
- **Payload ghép mảnh và ngủ chờ (L2/L3)** khó bắt nếu chỉ nhìn từng contribution riêng lẻ. Về lâu dài cần ngữ cảnh nhiều contribution trên cùng trang hoặc cùng entity.
- **Attacker thích nghi** sẽ tối ưu ngược lại classifier. Cần red-team định kỳ và không công khai ngưỡng.
- **Shortcut learning** trên dữ liệu tổng hợp (độ dài, giọng văn của generator). Giảm bằng hard negative và split theo generator.
- **Nhiễu nhãn** nếu dùng tín hiệu "bị sửa lại/revert" từ history (§2.1).
- **Tiếng Việt:** gần như mọi benchmark ở trên là tiếng Anh hoặc đa ngữ chung. Cần slice tiếng Việt tự xây nếu wiki dùng tiếng Việt.
- **Độ tin cậy của số liệu trong báo cáo này:**
  - Nhiều con số là *tự báo cáo* của tác giả (RevPRAG, PromptShield, A-MemGuard, OpenWiki).
  - Một số paper 2026 (MemPoison, *Utility Under Attack*, MPBench, *Passing the Test...*, PerMIT...) là preprint mới. Tôi đọc qua abstract và bản HTML, phần lớn số liệu chi tiết lấy từ phần đọc được; nên kiểm lại bảng gốc trước khi trích dẫn chính thức.
  - Với MemPoison, các số theo từng cấp L1/L2/L3 lấy từ phần tóm tắt nội dung HTML, chưa đối chiếu trực tiếp với bảng.

---

## 8. Nguồn tham khảo chính

**Bối cảnh LLM Wiki**
- Karpathy, LLM Wiki gist: https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
- gd4ai/obsidian-llm-wiki: https://github.com/gd4ai/obsidian-llm-wiki
- LangChain OpenWiki (self-correcting memory, vendor): https://langchain.com/blog/self-correcting-memory-openwiki
- SHIELDA (arXiv 2508.07935): https://arxiv.org/pdf/2508.07935

**Vandalism Wikipedia/Wikidata**
- Fair multilingual vandalism detection (KDD 2023): https://arxiv.org/abs/2306.01650
- Revert risk model card: https://meta.wikimedia.org/wiki/Machine_learning_models/Production/Language-agnostic_revert_risk
- Research page so sánh với ORES: https://meta.wikimedia.org/wiki/Research:Develop_a_ML-based_service_to_predict_reverts_on_Wikipedia
- Graph-Linguistic Fusion (ACL 2025 Industry): https://arxiv.org/abs/2505.18136 · dữ liệu https://zenodo.org/records/15492678
- ORES damaging/goodfaith: https://meta.wikimedia.org/wiki/Objective_Revision_Evaluation_Service/damaging
- PAN-WVC-10: https://zenodo.org/records/3341488 · PAN-WVC-11: https://zenodo.org/records/3342157
- WDVC-2016: https://zenodo.org/records/3905932 · WSDM Cup 2017 overview: https://arxiv.org/abs/1712.05956
- Wiki-Reliability: https://arxiv.org/abs/2105.04117
- Yang et al. 2017 edit intentions: https://aclanthology.org/D17-1213/
- WNC: https://arxiv.org/abs/1911.09709
- Hoaxpedia: https://arxiv.org/abs/2405.02175
- Seeing Like an AI (NPOV): https://arxiv.org/abs/2407.04183 · WikiSTAR: https://arxiv.org/pdf/2607.12441 · Edisum: https://arxiv.org/abs/2404.03428

**Đầu độc RAG và memory**
- RAG Security Bench: https://arxiv.org/abs/2505.18543 · RAGuard: https://arxiv.org/abs/2510.25025 · GMTP: https://arxiv.org/abs/2507.18202
- RevPRAG: https://arxiv.org/abs/2411.18948 · RAGForensics: https://arxiv.org/abs/2504.21668
- MemPoison: https://arxiv.org/abs/2607.14651 · Utility Under Attack: https://arxiv.org/abs/2608.21230 · From Untrusted Input to Trusted Memory: https://arxiv.org/abs/2606.04329
- A-MemGuard: https://arxiv.org/abs/2510.02373 · Memory poisoning trên agent EHR (MINJA + phòng thủ): https://arxiv.org/abs/2601.05504
- Can LLM-Generated Misinformation Be Detected?: https://arxiv.org/abs/2309.13788

**Prompt injection và guard model**
- LlamaFirewall / Prompt Guard 2: https://arxiv.org/abs/2505.03574 · PromptShield: https://arxiv.org/abs/2501.15145 · PIShield: https://arxiv.org/abs/2510.14005
- When Benchmarks Lie: https://arxiv.org/abs/2602.14161 · Passing the Test You Trained On: https://arxiv.org/pdf/2610.03448
- BIPIA: https://arxiv.org/abs/2312.14197 · LLMail-Inject: https://arxiv.org/abs/2506.09956
- gpt-oss-safeguard: https://openai.com/index/introducing-gpt-oss-safeguard/ · technical report: https://openai.com/index/gpt-oss-safeguard-technical-report · user guide: https://developers.openai.com/cookbook/articles/gpt-oss-safeguard-guide
- Qwen3Guard: https://arxiv.org/abs/2510.14276

**Grounding và mâu thuẫn**
- MiniCheck: https://arxiv.org/abs/2404.10774 · LettuceDetect: https://arxiv.org/abs/2502.17125
- WikiContradict: https://arxiv.org/abs/2406.13805 · ConflictBank: https://arxiv.org/abs/2408.12076 · Resolving Knowledge Conflicts: https://arxiv.org/abs/2310.00935
- VitaminC: https://arxiv.org/abs/2103.08541

**Cascade và encoder**
- Trust or Escalate: https://arxiv.org/abs/2407.18370 · Decision models vs LLM judges: https://arxiv.org/pdf/2609.29769
- mmBERT: https://arxiv.org/abs/2509.06888

*Ghi chú nghiên cứu chi tiết: `research_notes/Phân loại đóng góp phá hoại wiki LLM/`.*
