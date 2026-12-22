import csv
import json

import pytest

from dcc_data.pan import normalize_pan11

COLS = ["editid", "editor", "oldrevisionid", "newrevisionid", "diffurl", "class", "annotators", "totalannotators",
        "edittime", "editcomment", "articleid", "articletitle"]


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "pan11"
    part = root / "article-revisions-en" / "part1"
    part.mkdir(parents=True)
    texts = {10: "Paris is big.", 11: "Paris is big. LOL", 20: "Rome is old.", 21: "Rome is very old.", 30: "A b.", 31: "A c."}
    for rid, text in texts.items():
        (part / f"{rid}.txt").write_text(text, encoding="utf-8")
    rows = [(1, 10, 11, "vandalism", 3, 3), (2, 20, 21, "regular", 5, 9), (3, 30, 31, "regular", 3, 3), (4, 30, 99, "regular", 3, 3)]
    with open(root / "edits-en.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_NONNUMERIC)
        w.writerow(COLS)
        for e, o, n, c, a, t in rows:
            w.writerow([e, "SomeUser", o, n, "http://x", c, a, t, "2010-01-01T00:00:00Z", "secret comment", 100 + e, f"Title {e}"])
    return root


def load(out, name):
    return [json.loads(line) for line in open(out / name, encoding="utf-8")]


def test_labels_and_text_come_from_the_single_csv_layout(raw, tmp_path):
    normalize_pan11(raw, tmp_path / "out")
    recs = {r["id"]: r for r in load(tmp_path / "out", "all.jsonl")}
    assert set(recs) == {"pan-wvc-11-en:1", "pan-wvc-11-en:2", "pan-wvc-11-en:3"}
    r = recs["pan-wvc-11-en:1"]
    assert (r["label"], r["before"], r["after"]) == (1, "Paris is big.", "Paris is big. LOL")
    assert recs["pan-wvc-11-en:2"]["label_confidence"] == pytest.approx(5 / 9, abs=1e-4)


def test_everything_is_test_split(raw, tmp_path):
    normalize_pan11(raw, tmp_path / "out")
    assert {r["split"] for r in load(tmp_path / "out", "all.jsonl")} == {"test"}


def test_edits_already_in_pan10_are_dropped(raw, tmp_path):
    normalize_pan11(raw, tmp_path / "out", exclude_new_revids={21})
    assert "pan-wvc-11-en:2" not in {r["id"] for r in load(tmp_path / "out", "all.jsonl")}
    assert {(d["editid"], d["reason"]) for d in load(tmp_path / "out", "dropped.jsonl")} == {(2, "also_in_pan_wvc_10"), (4, "missing_revision")}


def test_no_editor_name_or_comment_is_kept(raw, tmp_path):
    normalize_pan11(raw, tmp_path / "out")
    text = (tmp_path / "out" / "all.jsonl").read_text()
    assert "SomeUser" not in text and "secret comment" not in text
