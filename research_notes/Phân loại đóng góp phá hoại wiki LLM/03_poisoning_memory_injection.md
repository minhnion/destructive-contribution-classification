# RAG/KB poisoning, agent memory poisoning, prompt injection detection

## RAG poisoning benchmarks & detectors
- RAG Security Bench RSB (arXiv 2505.18543): 13 poisoning attacks, 7 defenses, 5 QA datasets + 10 variants; current defenses fail to provide robust protection.
- RAGuard (arXiv 2510.25025): detection + dilution; claims baselines fail vs advanced attacks.
- GMTP (arXiv 2507.18202, ACL findings?): gradient-based masked token probability for poisoned doc detection; notes perplexity filtering removes legit docs.
- RevPRAG (arXiv 2411.18948): detects poisoned *responses* via LLM activations, TPR>98%, FPR~1% (self-reported) — white-box.
- RAGForensics (arXiv 2504.21668, WWW 2025): traceback of poisoned texts in DB via iterative retrieval + LLM prompt. -> analogous to auditing wiki.
- Consensus: detection defenses weak against adaptive attacks.

## Agent memory poisoning
- MINJA (Dong et al. 2025): query-only memory injection, >95% injection success; Llama Guard & sanitization largely ineffective because poisoned memory embeds plausible reasoning. <- DIRECTLY analogous to Q&A file-back into wiki.
- A-MemGuard (ICML 2026, arXiv 2510.02373): consensus validation across related memories + dual memory of "lessons"; >95% ASR reduction (self-reported); critique: not applicable to fact-based memory w/o reasoning paths.
- arXiv 2601.05504 (EHR agents): input/output moderation (heuristics+keywords+LLM semantic classifier) + memory sanitization with trust-aware retrieval; threshold calibration is crucial.
- arXiv 2607.06595 "When Agents Remember Too Much" — defenses emerging, limited.

## Prompt injection detectors
- Prompt Guard 2 (Meta, LlamaFirewall arXiv 2505.03574): good on AgentDojo per Meta; others report 7-37% detection on indirect agent attacks.
- PIGuard/InjecGuard (NotInject over-defense benchmark: benign text with trigger words).
- DataSentinel (IEEE S&P 2025): game-theoretic fine-tuned detector.
- PIShield (arXiv 2510.14005): intrinsic LLM features; compares vs PIGuard, InjecGuard, DataSentinel, AttentionTracker, TaskTracker.
- PromptShield (arXiv 2501.15145): deployable; 65% TPR @0.1% FPR vs 9% prior (self-reported); argues low-FPR regime metric.
- "Can Indirect Prompt Injection Attacks Be Detected and Removed?" (arXiv 2502.16580).
- "When Benchmarks Lie" (Fomin, arXiv 2602.14161, ICLR 2026 workshop?): LODO evaluation; CV AUC 0.996 vs LODO 0.912; 28% top features dataset shortcuts. Code github.com/maxf-zn/prompt-mining.
- "Passing the Test You Trained On" (arXiv 2610.03448) re-eval PI detectors for agents. "Confidently Wrong" (arXiv 2606.22659) calibration under attack shift.

## Policy-driven guard models
- gpt-oss-safeguard (OpenAI, 2025-10-29; 20b/120b, Apache-2.0): reads custom policy at inference, reasoning_effort low/med/high; OpenAI admits classifiers trained on tens of thousands of labeled samples can outperform it; compute heavy.
- Qwen3Guard (arXiv 2510.14276): 119 languages, Gen (3-way safe/controversial/unsafe) + Stream (token-level). But one paper reports drop 91.0% -> 33.8% on unseen prompts.
- Llama Guard 4: weak outside English (~30 pt drop). Granite Guardian 3.2-5B: best generalization (6.5% gap) in one jailbreak study; Granite Guardian also has RAG groundedness/context relevance risks.
- 14-guard eval (2026): LlamaGuard 12B and gpt-oss-safeguard 20B conservative, missing up to 75% unsafe content (on harm taxonomies, not our task).
- CourtGuard (arXiv 2602.22557): model-agnostic zero-shot policy adaptation.
NOTE: these are trained on harm taxonomies (violence, hate...) — destructive wiki edits are mostly NOT "unsafe content"; only gpt-oss-safeguard-style policy reasoning transfers; others useful only as sub-detectors (toxicity/injection).
