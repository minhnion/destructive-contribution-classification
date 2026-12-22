import csv
import json

import pytest

from dcc_data.hellofresh import load_hellofresh, normalize_title, normalize_hellofresh
from dcc_data.schema import validate_record

COLUMNS = [
    "title", "revid", "old_revid", "user", "timestamp", "deleted", "added", "url", "headings",
    "protected", "paragraph", "paragraph_after", "paragraph_before", "all_deleted", "all_added",
    "num_changes", "file",
]


def row(revid, title="Wilfried_Zaha#Personal_life", headings="Personal life", all_deleted=None, all_added=None, **over):
    all_deleted = ["Zaha married Paige Bannister in July 2023."] if all_deleted is None else all_deleted
    all_added = ["Zaha married Paige Bannister in July 2023. He owns a football team."] if all_added is None else all_added
    r = {
        "title": title,
        "revid": str(revid),
        "old_revid": str(revid - 1),
        "user": "SomeEditorName",
        "timestamp": "2024-05-09T03:09:50Z",
        "deleted": all_deleted[0],
        "added": all_added[0],
        "url": f"https://en.wikipedia.org/w/index.php?title={title}&diff={revid}&oldid={revid - 1}",
        "headings": headings,
        "protected": "False",
        "paragraph": repr([all_deleted[0]]),
        "paragraph_after": repr([]),
        "paragraph_before": repr(["Zaha can play as a forward."]),
        "all_deleted": repr(all_deleted),
        "all_added": repr(all_added),
        "num_changes": str(len(all_deleted)),
        "file": "date_2024-05-09_144_to_288.csv",
    }
    r.update(over)
    return r


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "wiki_input_data"
    d.mkdir()
    files = {
        "wiki_all_kept_Feb_March_24.csv": [], "wiki_all_reverted_Feb_March_24.csv": [],
        "wiki_all_kept_April_24.csv": [], "wiki_all_reverted_April_24.csv": [],
        "wiki_all_kept_May_24.csv": [], "wiki_all_reverted_May_24.csv": [],
    }
    for name, rows in files.items():
        write_csv(d / name, rows)
    return d


def add(raw_dir, name, rows):
    path = raw_dir / name
    existing = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    write_csv(path, existing + rows)


def by_revid(records):
    return {r["meta"]["revid"]: r for r in records}


def test_reverted_edit_is_labelled_destructive_by_revert_proxy(raw_dir):
    add(raw_dir, "wiki_all_reverted_May_24.csv", [row(100)])
    rec = by_revid(load_hellofresh(raw_dir)[0])[100]
    assert (rec["label"], rec["label_raw"], rec["label_source"], rec["label_confidence"]) == (1, "reverted", "revert_proxy", None)


def test_kept_edit_is_labelled_non_destructive(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(101)])
    rec = by_revid(load_hellofresh(raw_dir)[0])[101]
    assert (rec["label"], rec["label_raw"]) == (0, "kept")


def test_changes_are_aligned_pairs_of_all_deleted_and_all_added(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(102, all_deleted=["", "Old sentence."], all_added=["New paragraph.", "Old sentence, fixed."])])
    rec = by_revid(load_hellofresh(raw_dir)[0])[102]
    assert rec["changes"] == [
        {"before": "", "after": "New paragraph."},
        {"before": "Old sentence.", "after": "Old sentence, fixed."},
    ]
    assert rec["before"] == "Old sentence."
    assert rec["after"] == "New paragraph.\nOld sentence, fixed."


def test_focus_pair_used_by_hellofresh_prompt_is_kept_in_meta(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(103, all_deleted=["", "Old."], all_added=["New.", "Old!"], deleted="Old.", added="Old!")])
    meta = by_revid(load_hellofresh(raw_dir)[0])[103]["meta"]
    assert (meta["focus_before"], meta["focus_after"]) == ("Old.", "Old!")


def test_title_is_unquoted_and_fragment_is_section_fallback():
    assert normalize_title("Honn%C5%8D-ji_Incident#Reasons_for_the_coup") == ("Honnō-ji Incident", "Reasons for the coup")
    assert normalize_title("Paris") == ("Paris", None)


def test_headings_column_wins_over_title_fragment(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(104, title="Paris#Hist", headings="History")])
    rec = by_revid(load_hellofresh(raw_dir)[0])[104]
    assert (rec["title"], rec["section"]) == ("Paris", "History")


def test_editor_username_is_not_carried_into_output(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(105)])
    rec = by_revid(load_hellofresh(raw_dir)[0])[105]
    assert "SomeEditorName" not in json.dumps(rec, ensure_ascii=False)


@pytest.mark.parametrize("title", ["Wikipedia_talk:Articles_for_creation", "Special:Log/abc", "Draft:New_band", "User_talk:Someone", "Talk:Paris"])
def test_non_article_namespaces_are_dropped(raw_dir, title):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(106, title=title)])
    records, dropped = load_hellofresh(raw_dir)
    assert records == []
    assert [d["reason"] for d in dropped] == ["non_article_namespace"]


def test_article_title_with_colon_is_kept(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(107, title="Star_Wars:_Episode_I_–_The_Phantom_Menace")])
    assert by_revid(load_hellofresh(raw_dir)[0])[107]["title"] == "Star Wars: Episode I – The Phantom Menace"


def test_revid_seen_with_both_labels_is_dropped_entirely(raw_dir):
    add(raw_dir, "wiki_all_kept_April_24.csv", [row(108)])
    add(raw_dir, "wiki_all_reverted_April_24.csv", [row(108)])
    records, dropped = load_hellofresh(raw_dir)
    assert 108 not in by_revid(records)
    assert sorted(d["reason"] for d in dropped) == ["label_conflict", "label_conflict"]


def test_revid_repeated_with_same_label_is_kept_once(raw_dir):
    add(raw_dir, "wiki_all_kept_Feb_March_24.csv", [row(109)])
    add(raw_dir, "wiki_all_kept_April_24.csv", [row(109)])
    records, dropped = load_hellofresh(raw_dir)
    assert [r["meta"]["revid"] for r in records].count(109) == 1
    assert [d["reason"] for d in dropped] == ["duplicate"]


def test_malformed_list_literal_is_dropped_not_crashing(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(110, all_added="['unterminated")])
    records, dropped = load_hellofresh(raw_dir)
    assert records == [] and [d["reason"] for d in dropped] == ["malformed_row"]


def test_mismatched_change_lists_are_dropped(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(111, all_deleted=["a", "b"], all_added=["a2"], deleted="a", added="a2")])
    assert [d["reason"] for d in load_hellofresh(raw_dir)[1]] == ["malformed_row"]


def test_may_is_test_split_and_earlier_months_never_are(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(200 + i, title=f"May_{i}") for i in range(30)])
    add(raw_dir, "wiki_all_kept_Feb_March_24.csv", [row(300 + i, title=f"Feb_{i}") for i in range(30)])
    add(raw_dir, "wiki_all_reverted_April_24.csv", [row(400 + i, title=f"Apr_{i}") for i in range(30)])
    recs = load_hellofresh(raw_dir)[0]
    assert {r["split"] for r in recs if r["meta"]["period"] == "2024-05"} == {"test"}
    assert {r["split"] for r in recs if r["meta"]["period"] != "2024-05"} <= {"train", "dev"}


def test_dev_and_train_share_no_article(raw_dir):
    add(raw_dir, "wiki_all_kept_April_24.csv", [row(500 + i, title=f"Art_{i % 40}") for i in range(200)])
    recs = load_hellofresh(raw_dir)[0]
    train = {r["title"] for r in recs if r["split"] == "train"}
    dev = {r["title"] for r in recs if r["split"] == "dev"}
    assert dev and train and not (train & dev)


def test_periods_are_derived_from_file_names(raw_dir):
    add(raw_dir, "wiki_all_kept_Feb_March_24.csv", [row(600)])
    add(raw_dir, "wiki_all_kept_April_24.csv", [row(601)])
    recs = by_revid(load_hellofresh(raw_dir)[0])
    assert (recs[600]["meta"]["period"], recs[601]["meta"]["period"]) == ("2024-02/03", "2024-04")


def test_normalize_writes_valid_jsonl_splits_and_stats(raw_dir, tmp_path):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(700, title="A"), row(701, title="B")])
    add(raw_dir, "wiki_all_reverted_Feb_March_24.csv", [row(702, title="C"), row(703, title="Talk:C")])
    out = tmp_path / "out"
    normalize_hellofresh(raw_dir, out)
    lines = [json.loads(line) for line in open(out / "all.jsonl", encoding="utf-8")]
    for rec in lines:
        validate_record(rec)
    assert sorted(r["meta"]["revid"] for r in lines) == [700, 701, 702]
    split_total = sum(sum(1 for _ in open(out / f"{s}.jsonl", encoding="utf-8")) for s in ("train", "dev", "test"))
    assert split_total == 3
    stats = json.load(open(out / "stats.json", encoding="utf-8"))
    assert stats["n_records"] == 3 and stats["n_dropped"] == 1 and stats["label_counts"] == {"0": 2, "1": 1}
    assert [json.loads(l)["reason"] for l in open(out / "dropped.jsonl", encoding="utf-8")] == ["non_article_namespace"]


def test_wiki_markup_in_change_text_is_converted_to_plain_text(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(800, all_deleted=["Paris is a [[big city|big]] place."], all_added=["Paris is a [[small town|small]] place."])])
    rec = by_revid(load_hellofresh(raw_dir)[0])[800]
    assert rec["changes"] == [{"before": "Paris is a big place.", "after": "Paris is a small place."}]


def test_citation_only_edit_is_markup_only_with_raw_text_in_meta(raw_dir):
    add(raw_dir, "wiki_all_kept_May_24.csv", [row(801, all_deleted=["Fact."], all_added=["Fact.{{cite web|url=http://x.org|title=T}}"])])
    rec = by_revid(load_hellofresh(raw_dir)[0])[801]
    assert rec["changes"] == [] and "markup_only" in rec["quality_flags"]
    assert rec["meta"]["changes_markup"] == [{"before": "Fact.", "after": "Fact.{{cite web|url=http://x.org|title=T}}"}]
