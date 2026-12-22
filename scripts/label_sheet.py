"""Sample the edits to label and print them for blind reading.

  python -I scripts/label_sheet.py sample --pairs 250      # -> data/raw/wiki-2026-12/sheet.json (numbers -> revids)
  python -I scripts/label_sheet.py show 1 60                # edits 1..60, without outcome, revert reason or model scores
  python -I scripts/label_sheet.py build                    # data/annotations/wiki-2026-12.tsv -> data/processed/wiki-2026-12/
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dcc_data.io import write_outputs  # noqa: E402
from dcc_data.wiki_recent import SOURCE, build_gold, label_view, match_form  # noqa: E402

RAW = ROOT / "data" / "raw" / SOURCE
ANNOTATIONS = ROOT / "data" / "annotations" / f"{SOURCE}.tsv"


def pool() -> list[dict]:
    seen = {}
    for line in open(RAW / "pool.jsonl", encoding="utf-8"):
        r = json.loads(line)
        seen[r["id"]] = r
    return list(seen.values())


def main(argv: list[str]) -> int:
    cmd = argv[0]
    if cmd == "sample":
        n = int(argv[argv.index("--pairs") + 1])
        recs = pool()
        got = match_form(recs, n_per_group=n, seed=20261222)
        (RAW / "sheet.json").write_text(json.dumps([r["meta"]["revid"] for r in got]))
        print(f"pool {Counter(r['outcome'] for r in recs)}; sampled {len(got)} edits")
    elif cmd == "show":
        by_rev = {r["meta"]["revid"]: r for r in pool()}
        order = json.loads((RAW / "sheet.json").read_text())
        for i in range(int(argv[1]), min(int(argv[2]), len(order)) + 1):
            print(label_view(i, by_rev[order[i - 1]]))
    elif cmd == "build":
        rows = list(csv.DictReader(open(ANNOTATIONS, encoding="utf-8"), delimiter="\t"))
        ann = [{"revid": int(r["revid"]), "type": r["type"], "confidence": float(r["confidence"])} for r in rows]
        stats = write_outputs(build_gold(pool(), ann), [], ROOT / "data" / "processed" / SOURCE, extra={"source": SOURCE})
        print(json.dumps(stats, indent=1))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
