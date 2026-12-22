# Context: LLM Wiki (Karpathy) + gd4ai/obsidian-llm-wiki

Sources: https://github.com/gd4ai/obsidian-llm-wiki (README, fetched 2026-12-20, truncated ~40k/64k chars), https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
Plugin history: renamed green-dalii -> gd4ai on 2026-09-07 (obsidianstats). Not the same as PyPI obsidian-llm-wiki (kytmanov).

## Karpathy gist
- 3 layers: immutable raw sources; LLM-owned wiki (interlinked markdown); schema file (CLAUDE.md/AGENTS.md).
- Ingest: one source touches 10-15 pages; updates index.md, appends log.md.
- Query: good answers "can be filed back into the wiki as new pages" (optional) -> main risk surface user describes.
- Lint: contradictions, stale claims, orphans, missing cross-refs.
- No safety mechanism / prompt-injection handling defined. Scale ~100 sources, hundreds of pages.
- Gist comment thread (anecdotal, unverified): compiled wiki 0.64 vs chunk RAG 0.72 on some benchmark; mentions poisoned-input & lint issues.

## gd4ai plugin
- Writes: Ingest (entity/concept/source pages under wiki/), Rebuild-from-sources (skips `reviewed: true`), Lint+Smart fix (merge duplicates, fix dead links, link orphans, expand empty pages), Regenerate index, auto-maintenance/file watcher (off by default).
- Layout: notes/ read-only; wiki/{index.md, sources/, entities/, concepts/}, log.md.
- Frontmatter: aliases (mandatory), tags (controlled vocab), type, domains. [[wikilinks]]. Source pages hold "Mentions in Source" verbatim quotes -> provenance anchor usable for grounding checks.
- Safety existing: `reviewed: true` protect flag, lint counts before fix, empty-note gate, content-hash dedup, cancel, ingestion history. Lint flags contradictions with source attribution. NO diff preview, per-change approval, rollback.
- Providers: 15+ (Anthropic, OpenAI, Gemini, DeepSeek, Qwen, Ollama, LM Studio, OpenRouter...). Wiki output languages: 14 (en, zh-Hans, zh-Hant, ja, ko, de, fr, es, pt, it, ru, nl, pl, th) — Vietnamese NOT listed (user's internal wiki may be custom/Vietnamese -> multilingual requirement is an open question).
- README silent on hallucination / prompt injection risks.

## Implication for the classifier
Contribution unit = (target page before, proposed page after / diff, trigger type: ingest|query-fileback|lint-fix|auto, source snippet if any). Destructive types to cover: blanking/large deletion, fact flip, hallucinated unsupported claim, injected instructions (indirect prompt injection that later poisons query answers), spam/links, structural breakage (frontmatter, wikilinks, alias), bias/POV, low-quality duplication. Hard negatives: legit corrections, refactor merges, temporal updates.

## Related industry pattern
- LangChain OpenWiki (blog Aug 2026, vendor claims): store evidence per claim, revalidate freshness; stale != false. Reported stale claims 80->9, hallucinated 15->0 (vendor). https://langchain.com/blog/self-correcting-memory-openwiki
- SHIELDA (arXiv 2508.07935): KB poisoning as data-layer failure; mitigations: write-access control, sanitization, trust scoring + provenance.
- Knowledge compounding paper (arXiv 2604.11243): procedural prompt rules (raw sources read-only, cap writes per task) — soft controls.
