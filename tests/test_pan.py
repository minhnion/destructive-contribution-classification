import csv
import io
import json

import pytest

from dcc_data.pan import load_pan, normalize_pan
from dcc_data.schema import validate_record

EDIT_COLS = ["editid", "editor", "oldrevisionid", "newrevisionid", "diffurl", "edittime", "editcomment", "articleid", "articletitle"]
GOLD_COLS = ["editid", "class", "annotators", "totalannotators"]

BASE = """'''Paris''' is the [[capital city|capital]] of [[France]].{{citation needed|date=May 2009}}

== History ==
Paris was founded in the 3rd century BC.<ref>{{cite book|title=Old}}</ref>

== Demographics ==
It has 2 million people.

Its residents are called Parisians."""


class Corpus:
    """Minimal on-disk PAN-WVC-10 layout: edits.csv, gold-annotations.csv, article-revisions/partN/<revid>.txt."""

    def __init__(self, root):
        self.root = root
        self.edits, self.gold = [], []
        (root / "article-revisions" / "part1").mkdir(parents=True)
        self._next_rev = 1000

    def rev(self, text):
        self._next_rev += 1
        part = self.root / "article-revisions" / f"part{1 + self._next_rev % 2}"
        part.mkdir(exist_ok=True)
        (part / f"{self._next_rev}.txt").write_text(text, encoding="utf-8")
        return self._next_rev

    def edit(self, old, new, cls="regular", agree=3, total=3, article=1, title="Paris", editor="Vandal123", comment="secret comment"):
        editid = len(self.edits) + 1
        old_id, new_id = self.rev(old), self.rev(new)
        self.edits.append({
            "editid": editid, "editor": editor, "oldrevisionid": old_id, "newrevisionid": new_id,
            "diffurl": f"http://en.wikipedia.org/w/index.php?diff={new_id}&oldid={old_id}",
            "edittime": "2009-11-28T15:21:18Z", "editcomment": comment, "articleid": article, "articletitle": title,
        })
        self.gold.append({"editid": editid, "class": cls, "annotators": agree, "totalannotators": total})
        return editid

    def write(self):
        for name, cols, rows in (("edits.csv", EDIT_COLS, self.edits), ("gold-annotations.csv", GOLD_COLS, self.gold)):
            with open(self.root / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, quoting=csv.QUOTE_NONNUMERIC)
                w.writeheader()
                w.writerows(rows)
        return self.root


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path / "pan")


def load_one(corpus, **kw):
    editid = corpus.edit(**kw)
    records, dropped = load_pan(corpus.write())
    return {r["meta"]["editid"]: r for r in records}[editid]


def test_vandalism_is_destructive_with_annotator_agreement_as_confidence(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + " LOL", cls="vandalism", agree=3, total=4)
    assert (rec["label"], rec["label_raw"], rec["label_source"], rec["label_confidence"]) == (1, "vandalism", "human_majority", 0.75)


def test_regular_edit_is_non_destructive(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("2 million", "2.1 million"))
    assert (rec["label"], rec["label_raw"]) == (0, "regular")


def test_changed_line_becomes_plain_text_change_pair(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("It has 2 million people.", "It has 200 million people. LOL"))
    assert rec["changes"] == [{"before": "It has 2 million people.", "after": "It has 200 million people. LOL"}]
    assert (rec["before"], rec["after"]) == ("It has 2 million people.", "It has 200 million people. LOL")


def test_section_is_nearest_heading_above_the_change(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("It has 2 million people.", "It has 3 million people."))
    assert rec["section"] == "Demographics"


def test_change_in_lead_has_no_section(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("of [[France]]", "of [[Germany]]"))
    assert rec["section"] is None


def test_appended_line_is_attributed_to_last_section(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + "\nThey like bread.")
    assert rec["section"] == "Demographics"
    assert rec["changes"] == [{"before": "", "after": "They like bread."}]


def test_raw_wikitext_of_hunks_is_kept_in_meta(corpus):
    spam = "Buy now [http://spam.example.com cheap pills]"
    rec = load_one(corpus, old=BASE, new=BASE + "\n" + spam, cls="vandalism")
    assert "http://spam.example.com" in rec["meta"]["changes_markup"][0]["after"]
    assert "cheap pills" in rec["after"] and "http://spam.example.com" not in rec["after"]


def test_markup_only_edit_is_flagged(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("date=May 2009", "date=June 2009"))
    assert rec["changes"] == []
    assert "markup_only" in rec["quality_flags"]


def test_low_agreement_edit_is_flagged_as_manually_adjudicated(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + " x", cls="vandalism", agree=5, total=10)
    assert rec["meta"]["manual_adjudication"] is True
    assert "low_agreement" in rec["quality_flags"]


def test_majority_edit_is_not_flagged_low_agreement(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + " x", agree=6, total=10)
    assert "low_agreement" not in rec["quality_flags"]


def test_editor_and_edit_comment_are_not_carried_into_output(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + " x", editor="Vandal123", comment="secret comment")
    dumped = json.dumps(rec, ensure_ascii=False)
    assert "Vandal123" not in dumped and "secret comment" not in dumped


def test_blanking_has_empty_after(corpus):
    rec = load_one(corpus, old=BASE, new="", cls="vandalism")
    assert rec["after"] == "" and "It has 2 million people." in rec["before"]


def test_page_creation_has_empty_before(corpus):
    rec = load_one(corpus, old="", new="A new article about [[Lyon]].")
    assert (rec["before"], rec["after"]) == ("", "A new article about Lyon.")


def test_context_holds_nearest_unchanged_prose_around_the_change(corpus):
    rec = load_one(corpus, old=BASE, new=BASE.replace("It has 2 million people.", "It has 3 million people."))
    assert rec["context"] == "Demographics\nIts residents are called Parisians."


def test_id_title_timestamp_come_from_edits_csv(corpus):
    rec = load_one(corpus, old=BASE, new=BASE + " x", title="Paris, France")
    assert rec["id"] == f"pan-wvc-10:{rec['meta']['editid']}"
    assert (rec["title"], rec["timestamp"]) == ("Paris, France", "2009-11-28T15:21:18Z")


def test_missing_revision_file_is_dropped(corpus):
    editid = corpus.edit(old=BASE, new=BASE + " x")
    corpus.edits[-1]["newrevisionid"] = 999999
    records, dropped = load_pan(corpus.write())
    assert records == [] and [(d["editid"], d["reason"]) for d in dropped] == [(editid, "missing_revision")]


def test_edit_without_gold_label_is_dropped(corpus):
    corpus.edit(old=BASE, new=BASE + " x")
    corpus.gold.clear()
    records, dropped = load_pan(corpus.write())
    assert records == [] and [d["reason"] for d in dropped] == ["missing_label"]


def test_edits_of_same_article_share_a_split(corpus):
    for i in range(40):
        corpus.edit(old=BASE, new=BASE + f" v{i}", article=i % 8)
    records, _ = load_pan(corpus.write())
    splits_per_article = {}
    for r in records:
        splits_per_article.setdefault(r["meta"]["article_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_per_article.values())


def test_parallel_run_matches_sequential_run(corpus):
    for i in range(12):
        corpus.edit(old=BASE, new=BASE.replace("2 million", f"{i} million"), article=i)
    root = corpus.write()
    assert load_pan(root, workers=1)[0] == load_pan(root, workers=3)[0]


def test_progress_is_reported(corpus):
    corpus.edit(old=BASE, new=BASE + " a")
    corpus.edit(old=BASE, new=BASE + " b")
    log = io.StringIO()
    load_pan(corpus.write(), progress_every=1, log=log)
    assert "2/2" in log.getvalue()


def test_normalize_writes_valid_outputs_and_stats(corpus, tmp_path):
    corpus.edit(old=BASE, new=BASE + " LOL", cls="vandalism", article=1)
    corpus.edit(old=BASE, new=BASE.replace("2 million", "2.2 million"), article=2)
    corpus.edit(old=BASE, new=BASE + " y", article=3)
    corpus.edits[-1]["oldrevisionid"] = 123456789
    out = tmp_path / "out"
    stats = normalize_pan(corpus.write(), out, workers=1)
    rows = [json.loads(l) for l in open(out / "all.jsonl", encoding="utf-8")]
    for r in rows:
        validate_record(r)
    assert [r["meta"]["editid"] for r in rows] == [1, 2]
    assert stats["n_records"] == 2 and stats["n_dropped"] == 1
    assert stats["label_counts"] == {"0": 1, "1": 1}
    assert sum(1 for s in ("train", "dev", "test") for _ in open(out / f"{s}.jsonl", encoding="utf-8")) == 2
