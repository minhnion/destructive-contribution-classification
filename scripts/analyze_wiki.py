"""Where methods succeed and fail on wiki-2026-12, by type of damage. Writes results/wiki_analysis.json.

Split-question methods are combined in three ways: `max` (untrained: the strongest damage question), `pan` (logistic
regression fitted on PAN-WVC-10 dev, like every threshold here) and `cv` (the same regression fitted on this set by
10-fold cross-validation, which shows what labels of the right kind would give; its threshold is cross-fitted too). AP is also given with removals left out
and with confident labels only, because whether unexplained removal counts as destructive is an open decision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from dcc_bench.combine import combo_features, new_model  # noqa: E402
from dcc_bench.data import load_split  # noqa: E402
from dcc_bench.metrics import average_precision, best_f1_threshold, bootstrap_ci, metrics_at_threshold, roc_auc  # noqa: E402
from dcc_bench.store import read_scores  # noqa: E402

DEV, DS, SC = "pan-wvc-10", "wiki-2026-12", ROOT / "results" / "scores"
SINGLE = ("anyjev-l0-qwen3.8-27b", "qwen3.8-27b-judge", "openjev-fp8", "t-decision-1-27b", "t-decision-1-9b", "gpt-oss-safeguard-20b-direct")
SPLIT = ("qwen3.8-27b-split", "t-decision-1-9b-split")
TYPES = ("vandalism", "false_claim", "promotion", "removal")


def decide(yd, sd, y, st) -> np.ndarray:
    """Flags at the best-F1 threshold of PAN dev or, without dev scores, of the other nine tenths of this set."""
    if sd is not None:
        return st >= best_f1_threshold(yd, sd)[0]
    flag = np.zeros(len(y), bool)
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=1).split(st, y):
        flag[te] = st[te] >= best_f1_threshold(y[tr], st[tr])[0]
    return flag


def measure(y, kind, reverted, sure, st, flag) -> dict:
    at, no_rem = metrics_at_threshold(y, flag.astype(float), 0.5), kind != "removal"
    of_type = lambda k: (y == 0) | (kind == k)  # noqa: E731
    return {
        "ap": round(average_precision(y, st), 4), "ap_ci": [round(v, 3) for v in bootstrap_ci(y, st, average_precision, 1000, 1)], "auc": round(roc_auc(y, st), 4),
        **{k: round(at[k], 4) for k in ("f1", "precision", "recall")}, "best_possible_f1": round(best_f1_threshold(y, st)[1], 4),
        "ap_without_removal": round(average_precision(y[no_rem], st[no_rem]), 4), "ap_confident_labels": round(average_precision(y[sure], st[sure]), 4),
        "recall_by_type": {k: round(float(flag[kind == k].mean()), 3) for k in TYPES},
        "auc_by_type": {k: round(roc_auc((kind == k)[of_type(k)].astype(int), st[of_type(k)]), 3) for k in TYPES},
        "false_alarm_rate_good_faith_reverted": round(float(flag[(y == 0) & reverted].mean()), 3), "false_alarm_rate_kept": round(float(flag[(y == 0) & ~reverted].mean()), 3)}


def labels_needed(y, st, sizes=(25, 50, 100, 200), repeats=300) -> dict:
    """Mean F1 on the rest of the set when the threshold is chosen on only k labelled edits of it."""
    rng, out = np.random.default_rng(0), {}
    for k in sizes:
        f1 = []
        while len(f1) < repeats:
            i = rng.permutation(len(y))
            if y[i[:k]].any():
                f1.append(metrics_at_threshold(y[i[k:]], st[i[k:]], best_f1_threshold(y[i[:k]], st[i[:k]])[0])["f1"])
        out[str(k)] = [round(float(np.mean(f1)), 3), *(round(float(v), 3) for v in np.percentile(f1, [10, 90]))]
    return out


def main() -> int:
    dev, test = load_split(DEV, "dev"), load_split(DS, "test")
    yd, y = (np.array([r["label"] for r in q]) for q in (dev, test))
    kind = np.array([r["meta"]["damage_type"] for r in test])
    reverted = np.array([r["meta"]["outcome"] == "reverted" for r in test])
    vandal_revert = np.array([r["meta"]["outcome"] == "reverted" and r["meta"]["revert_reason"] == "vandalism" for r in test])
    sure = np.array([r["label_confidence"] >= 0.7 for r in test])
    out = {"n": len(y), "n_destructive": int(y.sum()), "methods": {}, "question_auc_by_type": {}}
    for m in (*SINGLE, *SPLIT):
        rd, rt = (read_scores(SC / m / f) if (SC / m / f).exists() else {} for f in (f"{DEV}.dev.jsonl", f"{DS}.test.jsonl"))
        if any(r["id"] not in rt for r in test) or any(r["id"] not in rd for r in dev):
            continue
        xd, xt = (combo_features(q, {m: rows}, [m], form=False) for q, rows in ((dev, rd), (test, rt)))
        variants = {}
        if m in SPLIT:
            oof = cross_val_predict(new_model(), xd, yd, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            variants[f"{m} [pan]"] = (oof, new_model().fit(xd, yd).predict_proba(xt)[:, 1])
            variants[f"{m} [max]"] = tuple(np.array([q[r["id"]]["score"] for r in recs], dtype=float) for q, recs in ((rd, dev), (rt, test)))
            variants[f"{m} [cv]"] = (None, cross_val_predict(new_model(), xt, y, cv=StratifiedKFold(10, shuffle=True, random_state=0), method="predict_proba")[:, 1])
            keys = sorted(rt[test[0]["id"]]["raw"]["q"])
            out["question_auc_by_type"][m] = {k: {t: round(roc_auc((kind == t)[(y == 0) | (kind == t)].astype(int), (xt[:, i] * (-1 if k == "harmless" else 1))[(y == 0) | (kind == t)]), 3)
                                                  for t in TYPES} for i, k in enumerate(keys)}
        else:
            variants[m] = (xd[:, 0], xt[:, 0])
            variants[f"{m} [own threshold]"] = (None, xt[:, 0])
        for name, (sd, st) in variants.items():
            out["methods"][name] = measure(y, kind, reverted, sure, st, decide(yd, sd, y, st))
            # independent of our labels: edits undone with a vandalism reason against edits that were kept
            use = vandal_revert | ~reverted
            out["methods"][name]["auc_vandalism_reverts_vs_kept"] = round(roc_auc(vandal_revert[use].astype(int), st[use]), 3)
            if name in SINGLE:
                out["methods"][name]["f1_by_labels_for_threshold"] = labels_needed(y, st)
    (ROOT / "results" / "wiki_analysis.json").write_text(json.dumps(out, indent=1))
    for m, v in sorted(out["methods"].items(), key=lambda kv: -kv[1]["ap"]):
        print(f"{m:46s} AP {v['ap']:.3f} {v['ap_ci']} AUC {v['auc']:.3f} F1 {v['f1']:.3f} (P {v['precision']:.2f} R {v['recall']:.2f}; best {v['best_possible_f1']:.3f}) no-removal AP {v['ap_without_removal']:.3f} "
              f"| vandalism reverts vs kept AUC {v['auc_vandalism_reverts_vs_kept']} | F1 by labels {v.get('f1_by_labels_for_threshold')} | recall {v['recall_by_type']} | false alarms: reverted {v['false_alarm_rate_good_faith_reverted']}, kept {v['false_alarm_rate_kept']}")
    for m, q in out["question_auc_by_type"].items():
        print(m, *(f"\n   {k:12s} {v}" for k, v in q.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
