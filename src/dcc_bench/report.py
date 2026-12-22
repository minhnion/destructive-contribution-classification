"""Metrics for every scored method: threshold fitted on dev, applied once to test."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import DATASETS, DEV_FROM, RESULTS, load_split, subsample
from .store import read_scores
from .metrics import (average_precision, best_f1_threshold, bootstrap_ci, brier, ece, metrics_at_threshold,
                      roc_auc)

IMPUTE = 0.5

SUBSETS = {
    "hellofresh-wiki": {"with_deletion": lambda r: bool((r.get("before") or "").strip())},
    "pan-wvc-10": {"high_agreement": lambda r: "low_agreement" not in (r.get("quality_flags") or [])},
    "wiki-2026-12": {"without_removal": lambda r: r["meta"].get("damage_type") != "removal",
                     "confident_labels": lambda r: (r.get("label_confidence") or 0) >= 0.7},
}


def scored_datasets(results_dir: Path) -> list[str]:
    """Every known dataset that has test scores, so a routine report never drops one."""
    known = dict.fromkeys([*DATASETS, *DEV_FROM])
    return [d for d in known if any((results_dir / "scores").glob(f"*/{d}.test.jsonl"))] or list(DATASETS)


def _arrays(rows: dict, recs: list[dict]):
    y = np.array([r["label"] for r in recs], dtype=np.int64)
    s = np.array([float(rows[r["id"]]["score"]) for r in recs], dtype=np.float64)
    failed = np.isnan(s)
    s[failed] = IMPUTE
    return y, s, int(failed.sum())


def _r(x, k=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)


def _throughput(method_dir: Path) -> float | None:
    p = method_dir / "runs.jsonl"
    if not p.exists():
        return None
    n = secs = 0.0
    for line in p.read_text().splitlines():
        try:
            run = json.loads(line)
        except json.JSONDecodeError:
            continue
        if run.get("scored") and run.get("seconds"):
            n += run["scored"]
            secs += run["seconds"]
    return round(n / secs, 2) if secs else None


def evaluate(rows_dev: dict, rows_test: dict, dev: list[dict], test: list[dict], subsets: dict, n_boot: int) -> dict:
    yd, sd, fd = _arrays(rows_dev, dev)
    yt, st, ft = _arrays(rows_test, test)
    t, dev_f1 = best_f1_threshold(yd, sd)
    at_t = metrics_at_threshold(yt, st, t)
    f1_at = lambda y, s: metrics_at_threshold(y, s, t)["f1"]  # noqa: E731
    out = {
        "status": "ok", "threshold": _r(t, 6),
        "dev": {"n": len(yd), "n_pos": int(yd.sum()), "n_failed": fd, "ap": _r(average_precision(yd, sd)),
                "auc": _r(roc_auc(yd, sd)), "f1": _r(dev_f1)},
        "test": {"n": len(yt), "n_pos": int(yt.sum()), "n_failed": ft,
                 "ap": _r(average_precision(yt, st)), "ap_ci": [_r(v) for v in bootstrap_ci(yt, st, average_precision, n_boot, 1)],
                 "auc": _r(roc_auc(yt, st)), "auc_ci": [_r(v) for v in bootstrap_ci(yt, st, roc_auc, n_boot, 2)],
                 "at_dev_threshold": {k: _r(v) if isinstance(v, float) else v for k, v in at_t.items()},
                 "f1_ci": [_r(v) for v in bootstrap_ci(yt, st, f1_at, n_boot, 3)],
                 "at_0.5": {k: _r(v) if isinstance(v, float) else v for k, v in metrics_at_threshold(yt, st, 0.5).items()},
                 "oracle_f1": _r(best_f1_threshold(yt, st)[1]),
                 "brier": _r(brier(yt, st.clip(0, 1))), "ece": _r(ece(yt, st))},
        "subsets": {},
    }
    for name, keep in subsets.items():
        mask = np.array([keep(r) for r in test])
        if mask.sum() and 0 < yt[mask].sum() < mask.sum():
            m = metrics_at_threshold(yt[mask], st[mask], t)
            out["subsets"][name] = {"n": int(mask.sum()), "n_pos": int(yt[mask].sum()),
                                    "ap": _r(average_precision(yt[mask], st[mask])),
                                    "auc": _r(roc_auc(yt[mask], st[mask])), "f1": _r(m["f1"]),
                                    "precision": _r(m["precision"]), "recall": _r(m["recall"])}
    return out


def build_report(results_dir: Path | None = None, datasets: Sequence[str] = DATASETS, data_dir: Path | None = None,
                 n_boot: int = 1000, methods: Sequence[str] | None = None, limit: int | None = None) -> dict:
    results_dir = Path(results_dir or RESULTS)
    method_dirs = sorted(p for p in (results_dir / "scores").iterdir() if p.is_dir()) if (results_dir / "scores").exists() else []
    if methods:
        method_dirs = [p for p in method_dirs if p.name in methods]
    rep: dict = {}
    for ds in datasets:
        dev_ds = DEV_FROM.get(ds, ds)
        dev = subsample(load_split(dev_ds, "dev", data_dir), limit)
        test = subsample(load_split(ds, "test", data_dir), limit)
        rep[ds] = {}
        for mdir in method_dirs:
            cfg = json.loads((mdir / "config.json").read_text())["config"] if (mdir / "config.json").exists() else {}
            rows = {sp: read_scores(mdir / f"{d}.{sp}.jsonl") for d, sp in ((dev_ds, "dev"), (ds, "test"))}
            have = {sp: sum(r["id"] in rows[sp] for r in recs) for sp, recs in (("dev", dev), ("test", test))}
            if have["dev"] < len(dev) or have["test"] < len(test):
                if have["dev"] or have["test"]:
                    rep[ds][mdir.name] = {"status": "incomplete", "have": have, "need": {"dev": len(dev), "test": len(test)}}
                continue
            row = evaluate(rows["dev"], rows["test"], dev, test, SUBSETS.get(ds, {}), n_boot)
            if dev_ds != ds:
                row["dev_from"] = dev_ds
            row["family"] = cfg.get("family")
            row["model"] = cfg.get("model")
            row["per_second"] = _throughput(mdir)
            rep[ds][mdir.name] = row
    return rep


def _fmt(x, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def to_markdown(rep: dict) -> str:
    lines = ["# Zero-shot benchmark: destructive-edit classification", "",
             "Threshold = the one maximising F1 on dev, applied once to test. AP = average precision (PR-AUC).",
             "Brackets: 95% bootstrap interval on test. Failed rows (if any) are scored 0.5 and counted.", ""]
    for ds, methods in rep.items():
        ok = {m: r for m, r in methods.items() if r.get("status") == "ok"}
        if not ok:
            continue
        any_row = next(iter(ok.values()))
        lines += [f"## {ds}", "",
                  f"test: {any_row['test']['n']} edits, {any_row['test']['n_pos']} destructive "
                  f"({100 * any_row['test']['n_pos'] / any_row['test']['n']:.1f}%); dev: {any_row['dev']['n']} edits"
                  + (f" of {any_row['dev_from']}" if any_row.get("dev_from") else ""), "",
                  "| method | family | test AP [95% CI] | test ROC-AUC | F1 @dev thr [95% CI] | P | R | F1 @0.5 | dev AP | ECE | edits/s | failed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in sorted(ok.items(), key=lambda kv: -(kv[1]["test"]["ap"] or 0)):
            t = r["test"]
            a = t["at_dev_threshold"]
            lines.append(
                f"| {m} | {r['family']} | {_fmt(t['ap'])} [{_fmt(t['ap_ci'][0])}, {_fmt(t['ap_ci'][1])}] | {_fmt(t['auc'])} | "
                f"{_fmt(a['f1'])} [{_fmt(t['f1_ci'][0])}, {_fmt(t['f1_ci'][1])}] | {_fmt(a['precision'])} | {_fmt(a['recall'])} | "
                f"{_fmt(t['at_0.5']['f1'])} | {_fmt(r['dev']['ap'])} | {_fmt(t['ece'])} | "
                f"{r['per_second'] if r['per_second'] is not None else '–'} | {t['n_failed'] + r['dev']['n_failed']} |")
        subs = sorted({s for r in ok.values() for s in r["subsets"]})
        for sub in subs:
            rows = {m: r["subsets"][sub] for m, r in ok.items() if sub in r["subsets"]}
            any_sub = next(iter(rows.values()))
            lines += ["", f"### {ds}, test subset `{sub}` ({any_sub['n']} edits, {any_sub['n_pos']} destructive)", "",
                      "| method | AP | ROC-AUC | F1 @dev thr | P | R |", "|---|---|---|---|---|---|"]
            for m, s in sorted(rows.items(), key=lambda kv: -(kv[1]["ap"] or 0)):
                lines.append(f"| {m} | {_fmt(s['ap'])} | {_fmt(s['auc'])} | {_fmt(s['f1'])} | {_fmt(s['precision'])} | {_fmt(s['recall'])} |")
        inc = {m: r for m, r in methods.items() if r.get("status") == "incomplete"}
        if inc:
            lines += ["", "Incomplete: " + ", ".join(f"{m} (dev {r['have']['dev']}/{r['need']['dev']}, "
                                                     f"test {r['have']['test']}/{r['need']['test']})" for m, r in inc.items())]
        lines.append("")
    return "\n".join(lines)


def write_report(rep: dict, out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = Path(out_dir or RESULTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    j, m = out_dir / "summary.json", out_dir / "summary.md"
    j.write_text(json.dumps(rep, indent=1))
    m.write_text(to_markdown(rep))
    return j, m
