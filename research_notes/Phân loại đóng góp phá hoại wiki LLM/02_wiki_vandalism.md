# Wikipedia/Wikidata vandalism & edit-quality detection

## Revert Risk (Wikimedia, KDD 2023) — arXiv 2306.01650
- Trokhymovych, Aslam, Chou, Baeza-Yates, Saez-Trumper. "Fair multilingual vandalism detection system for Wikipedia".
- Two models: Language-agnostic (edit types + metadata) and Multilingual (mBERT, MLM features on content changes); training data 47 languages.
- AUC (Meta research page): multilingual 0.8785, language-agnostic 0.8653, ORES 0.8409.
- Model card: threshold >0.9 for precision, 0.5 for recall; namespace 0 only. https://meta.wikimedia.org/wiki/Machine_learning_models/Production/Language-agnostic_revert_risk
- ORES being deprecated in favor of Lift Wing.

## Graph-Linguistic Fusion (Wikidata) — arXiv 2505.18136, ACL 2025 Industry pp.284-294
- Single multilingual LM evaluates all content changes + CatBoost on graph/metadata; releases code + large dataset (open license).

## ORES damaging / goodfaith
- Two labels: damaging vs goodfaith -> separates intentional vandalism vs good-faith damage. Labels via Wiki Labels campaigns (hand-labeled, several years old). Wikibench editquality campaign (community labels for evaluating ORES/LiftWing).
- Lesson for us: 2-label "destructive" should be defined by *effect* (damaging) not intent; intent could be an auxiliary label.

## Datasets
- PAN-WVC-10: 32,452 edits / 28,468 articles, 2,391 vandalism, MTurk labels, English. Zenodo 3341488 (~459MB).
- PAN-WVC-11: 29,949 edits / 24,351 articles, 2,813 vandalism; en/de/es. Zenodo 3342157.
- WDVC-2016 (Wikidata): 82M revisions Oct 2012-Jun 2016, 198,147 vandalism (rollback-labeled), time split train<=Feb 2016, val Mar-Apr, test May-Jun 2016. CC BY 4.0. Zenodo 3905932. WSDM Cup 2017 (arXiv 1712.05956). WDVC-2015 Zenodo 3250651.
- Yang et al. EMNLP 2017 edit intentions: 7,177 revisions, 13 categories, micro-F1 0.621; vandalism in "Other". https://aclanthology.org/D17-1213/
- VitaminC (NAACL 2021): >100k factual Wikipedia revisions + synthetic -> >400k claim-evidence pairs; contrastive; task "factual revision flagging". HF tals/vitaminc, CC-BY-SA-3.0.

## LLM on Wikipedia edits
- "Seeing Like an AI" (arXiv 2407.04183, ICWSM): LLMs detecting NPOV violations ~64% acc on balanced set -> LLM zero-shot weak on norm-based edit judgments.
- WikiSTAR (arXiv 2607.12441): scientific Wikipedia edit classification; GPT-5.4 macro-F1 0.82 vs human 0.91.
- Edisum (arXiv 2404.03428): edit summary generation at scale (useful: LLM explain diff).
- Wikimedia research page on multilingual LLMs for revert prediction (meta.wikimedia.org Research:Develop_a_ML-based_service_to_predict_reverts_on_Wikipedia).
