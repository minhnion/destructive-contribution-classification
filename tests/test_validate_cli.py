import json

from dcc_data.cli import main
from dcc_data.schema import build_record
from dcc_data.validate import validate_output_dir


def rec(edit_id, title, split, label=0, source="toy"):
    return build_record(
        source=source, edit_id=str(edit_id), title=title, section=None, changes=[("a", "b")], context="",
        label=label, label_raw="x", label_source="revert_proxy", label_confidence=None,
        timestamp="2024-01-01T00:00:00Z", split=split, meta={"article_id": title},
    )


def write_dir(path, records):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "all.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    for split in ("train", "dev", "test"):
        with open(path / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in records:
                if r["split"] == split:
                    fh.write(json.dumps(r) + "\n")
    return path


def test_clean_output_passes(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(2, "B", "test", label=1)])
    report = validate_output_dir(d, group_field="title")
    assert report["ok"] is True and report["errors"] == []
    assert report["n_records"] == 2


def test_duplicate_ids_are_reported(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(1, "B", "test")])
    report = validate_output_dir(d, group_field="title")
    assert report["ok"] is False and any("duplicate id" in e for e in report["errors"])


def test_group_in_two_splits_is_reported(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(2, "A", "dev")])
    report = validate_output_dir(d, group_field="title")
    assert report["ok"] is False and any("leak" in e for e in report["errors"])


def test_group_leak_check_can_be_limited_to_some_splits(tmp_path):
    # HelloFresh: the May test split is temporal, articles may recur; only train/dev must be disjoint.
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(2, "A", "test")])
    assert validate_output_dir(d, group_field="title", disjoint_splits=("train", "dev"))["ok"] is True


def test_schema_violation_is_reported(tmp_path):
    bad = rec(1, "A", "train")
    bad["label"] = 5
    d = write_dir(tmp_path / "o", [bad])
    report = validate_output_dir(d, group_field="title")
    assert report["ok"] is False and any("label" in e for e in report["errors"])


def test_split_files_must_partition_all_jsonl(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(2, "B", "dev")])
    (d / "dev.jsonl").write_text("", encoding="utf-8")
    report = validate_output_dir(d, group_field="title")
    assert report["ok"] is False and any("dev.jsonl" in e for e in report["errors"])


def test_cli_validate_returns_nonzero_on_bad_output(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train"), rec(1, "A", "train")])
    assert main(["validate", str(d), "--group-field", "title"]) == 1


def test_cli_validate_returns_zero_on_good_output(tmp_path):
    d = write_dir(tmp_path / "o", [rec(1, "A", "train")])
    assert main(["validate", str(d), "--group-field", "title"]) == 0


def test_cli_hellofresh_runs_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    header = "title,revid,old_revid,user,timestamp,deleted,added,url,headings,protected,paragraph,paragraph_after,paragraph_before,all_deleted,all_added,num_changes,file\n"
    line = "Paris,10,9,U,2024-05-01T00:00:00Z,Old.,New.,u,History,False,['Old.'],[],[],['Old.'],['New.'],1,f.csv\n"
    for p in ("Feb_March", "April", "May"):
        for kind in ("kept", "reverted"):
            (raw / f"wiki_all_{kind}_{p}_24.csv").write_text(header + (line if (p, kind) == ("May", "kept") else ""), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["hellofresh", "--raw", str(raw), "--out", str(out)]) == 0
    assert json.loads((out / "all.jsonl").read_text(encoding="utf-8").splitlines()[0])["after"] == "New."
