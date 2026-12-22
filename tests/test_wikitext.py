from dcc_data.wikitext import heading_before, to_plain


def test_wikilinks_keep_visible_text():
    assert to_plain("See [[Paris|the capital]] and [[Lyon]].") == "See the capital and Lyon."


def test_references_templates_and_comments_are_removed():
    text = "Born 1990.<ref>{{cite web|url=http://x.org|title=Source}}</ref>{{Infobox person|name=A}}<!-- hidden -->"
    assert to_plain(text) == "Born 1990."


def test_named_self_closing_ref_is_removed():
    assert to_plain('Claim.<ref name="a" /> Next.') == "Claim. Next."


def test_bold_and_italic_quotes_are_removed():
    assert to_plain("'''Bold''' and ''italic''") == "Bold and italic"


def test_titled_external_link_keeps_its_label():
    assert to_plain("Visit [http://spam.example.com cheap pills] now") == "Visit cheap pills now"


def test_heading_line_becomes_its_title():
    assert to_plain("== Early life ==") == "Early life"


def test_whitespace_is_collapsed():
    assert to_plain("a   b\t c") == "a b c"


def test_plain_text_vandalism_survives_unchanged():
    assert to_plain("JOHN IS SO GAY LOL!!!") == "JOHN IS SO GAY LOL!!!"


def test_unbalanced_markup_does_not_raise():
    assert isinstance(to_plain("{{broken [[link <ref>x"), str)


def test_heading_before_returns_nearest_heading_at_or_above_line():
    lines = ["Lead text.", "== Early life ==", "Born in X.", "=== School ===", "Went to Y.", "More."]
    assert heading_before(lines, 5) == "School"
    assert heading_before(lines, 2) == "Early life"
    assert heading_before(lines, 1) == "Early life"
    assert heading_before(lines, 0) is None


def test_heading_before_strips_markup_inside_heading():
    assert heading_before(["== [[Career|Professional career]] ==", "text"], 1) == "Professional career"


def test_heading_before_clamps_out_of_range_index():
    assert heading_before(["== A ==", "x"], 99) == "A"
    assert heading_before([], 0) is None


def test_lone_markup_residue_lines_are_dropped():
    # Diff hunks can cut through multi-line templates/tables/galleries, leaving only
    # their closing or opening fragments; those carry no visible prose.
    assert to_plain("}}") == ""
    assert to_plain("</gallery>") == ""
    assert to_plain("|}\n|-\n{|") == ""


def test_text_next_to_residue_is_kept():
    assert to_plain("}}\nSubsidiaries\n</gallery>\nHHHIIIIII") == "Subsidiaries\nHHHIIIIII"


def test_infobox_parameter_lines_are_kept_as_text():
    assert to_plain("| birth_date = 1990") == "| birth_date = 1990"
