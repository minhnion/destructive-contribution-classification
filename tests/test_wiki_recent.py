import json

import pytest

from dcc_data.schema import validate_record
from dcc_data.wiki_recent import build_gold, clean_comment, is_anonymous, is_kept, label_view, match_form, normalize_candidate, pair_reverts, revert_reason


def edit(revid, old, user="A", tags=(), **kw):
    return {"revid": revid, "old_revid": old, "user": user, "tags": list(tags), "title": "T", "comment": "", "sha1": f"s{revid}", **kw}


def test_pair_reverts_keeps_only_edits_undone_alone_by_someone_else():
    reverted = [edit(11, 10), edit(21, 20, user="B"), edit(31, 30), edit(41, 40)]
    reverts = [edit(12, 11, user="X", comment="rvv"),   # direct, other user
               edit(22, 21, user="B"),                  # self-revert
               edit(35, 33, user="X")]                  # undoes a chain, not edit 31 alone
    got = pair_reverts(reverted, reverts)
    assert [(e["revid"], e["revert"]["sha1"]) for e in got] == [(11, "s12")]


def test_pairs_carry_no_user_names():
    e = pair_reverts([edit(11, 10, user="Alice")], [edit(12, 11, user="Bob", comment="Reverted edits by [[Special:Contributions/Alice|Alice]] ([[User talk:Alice|talk]]) to last version by Bob: joke")])[0]
    assert "Alice" not in json.dumps(e) and "Bob" not in json.dumps(e)


@pytest.mark.parametrize("comment,reason", [
    ("Reverted edits by X (talk): Vandalism/disruptive", "vandalism"), ("rvv", "vandalism"), ("Reverting possible vandalism by X to version by Y. Thanks, ClueBot NG.", "vandalism"),
    ("Reverted 1 edit by X (talk): Unreferenced", "unsourced"), ("Undid revision 1 by X (talk) no source given", "unsourced"),
    ("Reverted edits by X: unexplained content removal", "removal"), ("Reverted edits by X: Advertising/promotional", "promotion"),
    ("Undid revision 1 by X (talk)", "none given"), ("Reverted edits by X (talk) to last version by Y", "none given"),
    ("Undid revision 1 by X (talk) this belongs in the infobox", "other"),
])
def test_revert_reason(comment, reason):
    assert revert_reason(comment) == reason


def test_clean_comment_drops_user_links():
    assert "Alice" not in clean_comment("Undid revision 5 by [[Special:Contributions/Alice|Alice]] ([[User talk:Alice|talk]]) joke")
    assert "joke" in clean_comment("Undid revision 5 by [[Special:Contributions/Alice|Alice]] ([[User talk:Alice|talk]]) joke")


def test_is_kept_excludes_reverted_edits_reverts_and_bots():
    assert is_kept(edit(1, 0, tags=["visualeditor"]))
    assert not is_kept(edit(1, 0, tags=["mw-reverted"]))
    assert not is_kept(edit(1, 0, tags=["mw-undo"]))
    assert not is_kept(edit(1, 0, bot=True))
    assert not is_kept(edit(1, 0, tags=["mw-new-redirect"]))


def cand(**kw):
    return {"revid": 2, "old_revid": 1, "title": "Paris", "timestamp": "2026-12-05T00:00:00Z", "anon": True, "outcome": "reverted", "reason": "vandalism", "tags": [], **kw}


def test_normalize_candidate_builds_a_valid_unlabelled_record():
    r = normalize_candidate(cand(), "== History ==\nParis is old.<ref>x</ref>\n\nIt is big.", "== History ==\nParis is a potato.\n\nIt is big.")
    assert (r["before"], r["after"], r["section"]) == ("Paris is old.", "Paris is a potato.", "History")
    assert "It is big." in r["context"]
    assert r["meta"]["refs_removed"] == 1 and r["meta"]["refs_added"] == 0
    assert "label" not in r


def test_normalize_candidate_returns_none_when_only_markup_changed():
    assert normalize_candidate(cand(), "Paris is old.", "Paris is old.<ref>x</ref>") is None


def test_match_form_gives_both_groups_the_same_form_distribution():
    big, small = {"before": "", "after": "w " * 200}, {"before": "a b", "after": "a c"}
    mk = lambda i, o, f: {"id": i, "outcome": o, **f, "changes": [dict(f)]}  # noqa: E731
    pool = [mk(i, "reverted", small) for i in range(30)] + [mk(100 + i, "reverted", big) for i in range(10)]
    pool += [mk(200 + i, "kept", small) for i in range(20)] + [mk(300 + i, "kept", big) for i in range(60)]
    got = match_form(pool, n_per_group=30, seed=0)
    size = lambda o: sorted(len(r["after"]) for r in got if r["outcome"] == o)  # noqa: E731
    assert len(got) == 60 and size("reverted") == size("kept")
    assert got == match_form(pool, n_per_group=30, seed=0)


def test_hidden_user_names_do_not_break_pairing_or_pass_as_self_reverts():
    hidden = {k: v for k, v in edit(11, 10).items() if k != "user"}
    reverter = {k: v for k, v in edit(12, 11).items() if k != "user"}
    assert len(pair_reverts([hidden], [edit(12, 11, user="X")])) == 1
    assert pair_reverts([hidden], [reverter]) == []  # both hidden: cannot rule out a self-revert


def test_is_anonymous():
    assert is_anonymous({"user": "~2026-123-4"}) and is_anonymous({"user": "x", "temp": True}) and is_anonymous({"user": "1.2.3.4", "anon": True})
    assert not is_anonymous({"user": "Alice"})
    assert is_anonymous({}) is None


def _pool_rec(i, outcome="kept", **kw):
    r = normalize_candidate(cand(revid=i, outcome=outcome), "Paris is old.", "Paris is a potato.")
    return {**r, **kw}


def test_build_gold_turns_annotations_into_records():
    pool = [_pool_rec(1, "reverted"), _pool_rec(2), _pool_rec(3), _pool_rec(4)]
    ann = [{"revid": 1, "type": "vandalism", "confidence": 1.0}, {"revid": 2, "type": "none", "confidence": 0.7}, {"revid": 3, "type": "removal", "confidence": 0.7}]
    recs = {r["meta"]["revid"]: r for r in build_gold(pool, ann)}
    assert set(recs) == {1, 2, 3}  # unlabelled edits stay out
    assert (recs[1]["label"], recs[2]["label"], recs[3]["label"]) == (1, 0, 1)
    assert recs[1]["label_source"] == "llm_annotator" and recs[1]["label_raw"] == "vandalism"
    assert recs[3]["meta"]["damage_type"] == "removal" and recs[1]["split"] == "test"
    for r in recs.values():
        validate_record(r)


def test_build_gold_rejects_unknown_types_and_missing_edits():
    with pytest.raises(ValueError, match="type"):
        build_gold([_pool_rec(1)], [{"revid": 1, "type": "bad", "confidence": 1.0}])
    with pytest.raises(ValueError, match="not in the pool"):
        build_gold([_pool_rec(1)], [{"revid": 9, "type": "none", "confidence": 1.0}])


def test_label_sheet_never_shows_the_outcome_or_revert_reason():
    r = normalize_candidate(cand(revid=5, revert_comment="rv vandal", tags=["mw-reverted"]), "Paris is old.", "Paris is a potato.")
    text = label_view(1, r)
    assert "potato" in text and "Paris" in text
    for hidden in ("revert", "vandal", "kept"):
        assert hidden not in text.lower()
