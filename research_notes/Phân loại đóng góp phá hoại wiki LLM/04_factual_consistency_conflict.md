# Factual consistency / grounding / knowledge conflicts

- MiniCheck (Tang, Laban, Durrett EMNLP 2024, arXiv 2404.10774): MiniCheck-FT5 770M ~ GPT-4 accuracy on LLM-AggreFact, 400x cheaper; synthetic GPT-4 training data for multi-sentence reasoning. Leaderboard llm-aggrefact.github.io (Bespoke-MiniCheck-7B etc.). Use: check each new claim in contribution against cited source / existing page.
- LLM-AggreFact: 10 datasets, human sentence-level labels.
- WikiContradict (IBM, NeurIPS 2024 D&B, arXiv 2406.13805): 253 human-annotated instances of real contradictory Wikipedia passages (from inconsistent/self-contradictory/contradict-other tags); LLMs struggle esp. implicit conflicts; HF ibm/Wikipedia_contradict_benchmark, MIT.
- ConflictBank (arXiv 2408.12076, NeurIPS 2024 D&B): conflict causes: misinformation, temporal, semantic -> maps to destructive (misinfo) vs legit (temporal update) distinction!
- Knowledge Conflict (COLM 2024, arXiv 2310.00935): LLMs tend to say "no conflict" -> high miss rate.
- ACL Findings 2026 (2026.findings-acl.103): reason about fact volatility & plausibility to decide update vs misinformation.
- arXiv 2610.36915: decision models (non-LLM) for knowledge-conflict typing in RAG.
- arXiv 2601.06842: transparent knowledge conflict handling in RAG.
- VitaminC: factual revision flagging task (see 02).
