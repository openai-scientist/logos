"""A passage backs a rule of the column it speaks of; only the researcher confirms a time tier."""

import pytest
from logos_contract.handoff_dataset import Claim
from logos_engine.harness import bound_workspace

from logos_dataset import derived, documents
from logos_dataset.handoff import build_snapshot
from logos_dataset.tools.dictionary import SetRowArgs, SetRowsArgs, _describe_rows
from logos_dataset.workspace import put, row_of
from tests.support import call, mapped, one_check, one_row, prepared, with_row
from tests.support import confirmed as researcher_confirmed

AT_INTAKE = "RemoteWork was recorded at intake, before any exposure could act."
AFTER = "JobSat was asked in the closing survey, after the work setting."
NO_NAME = "Everything here was asked at intake, before any exposure could act."
SCALE = "JobSat: job satisfaction, 1 to 5"


def _top(ws):
    """A bound that only the largest pay fails, so a rule on it can cut and a model may state it."""
    pay = next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")
    return pay["summary"]["max"] - 1


def _about(column, top):
    return f"{column}: yearly money in USD, valid up to {top} in every wave."


def _other_first(top):
    return f"JobSat: valid up to {top}. Pay: valid up to 5."


def _own_first(top):
    return f"JobSat: valid up to 5. Pay: valid up to {top}."


def _two_columns(top):
    return f"Bonus, unlike Pay, ranges up to {top} in every wave."


def _with_guide(ws, kind="document"):
    top = _top(ws)
    lines = [_about("Pay", top), _about("Bonus", top), AT_INTAKE, AFTER, NO_NAME, SCALE]
    text = "\n".join([*lines, _other_first(top), _own_first(top), _two_columns(top)])
    records, _ = documents.stored([documents.Member("guide.txt", kind, text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_guide(ws)
    return ctx, ws


def _claim(ws, column) -> Claim:
    return derived.timeline_of(ws).columns[column]


def _researcher_answers(ws, *columns):
    """What the timing question of a later stage records: the researcher's answer on each column."""
    for column in columns:
        claim = row_of(ws, column).get("time_claim") or {}
        with_row(ws, column, time_claim={**claim, "source": "researcher"})


def _failing_rule(quote, top):
    return {
        "kind": "range",
        "columns": ["Pay"],
        "params": {"max": top},
        "id": "pay_range",
        "source_mark": "codebook",
        "quote": quote,
    }


def _cut(ctx, ws):
    return call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:pay_range",
        check_id="pay_range",
    )


def test_a_real_quote_about_another_column_cuts_nothing_and_is_a_finding(state):
    ctx, ws = state
    before = ws.get("cleaning_recipe")["hash"]
    top = _top(ws)
    outcome = one_check(ctx, ws, **_failing_rule(_about("Bonus", top), top))
    assert outcome["ok"] and "does not name Pay" in outcome["accepted"][0]["note"]
    stored = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "pay_range")
    assert stored["source_mark"] == "model" and "evidence" not in stored
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:pay_range")["kind"] == (
        "plausibility"
    )
    assert "check:pay_range" in [f["id"] for f in ws.get("findings")]
    assert "the values stay" in _cut(ctx, ws)["error"]
    assert ws.get("cleaning_recipe")["hash"] == before


def test_the_same_rule_on_a_quote_naming_its_column_cuts(state):
    """Positive control of the test above: only the column the passage names differs."""
    ctx, ws = state
    before = ws.get("cleaning_recipe")["hash"]
    top = _top(ws)
    outcome = one_check(ctx, ws, **_failing_rule(_about("Pay", top), top))
    assert outcome["ok"] and "note" not in outcome["accepted"][0]
    researcher_confirmed(ctx, ws, "pay_range")
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:pay_range")["kind"] == (
        "validity"
    )
    assert _cut(ctx, ws)["ok"]
    assert ws.get("cleaning_recipe")["hash"] != before


def test_a_dictionary_rule_on_a_quote_about_another_column_is_marked_model(state):
    ctx, ws = state
    top = _top(ws)
    result = one_row(
        ctx, ws, column="Pay", max=top, rule_source="codebook", quote=_about("Bonus", top)
    )
    assert result["ok"] and "does not name Pay" in result["accepted"][0]["note"]
    assert row_of(ws, "Pay")["source_mark"] == "model"
    assert "rule_evidence" not in row_of(ws, "Pay")


def test_a_dictionary_rule_on_a_quote_naming_its_column_stays_a_codebook_rule(state):
    ctx, ws = state
    top = _top(ws)
    quote = _about("Pay", top)
    assert one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=quote)["ok"]
    assert row_of(ws, "Pay")["source_mark"] == "codebook"
    assert row_of(ws, "Pay")["rule_evidence"]["locator"] == "guide.txt"


def test_a_check_on_two_columns_names_both(state):
    ctx, ws = state
    quote = _about("Pay", _top(ws))
    args = {"kind": "not_greater", "params": {}, "source_mark": "codebook", "quote": quote}
    outcome = one_check(ctx, ws, columns=["JobSat", "Pay"], id="pair", **args)
    assert "does not name JobSat, Pay" in outcome["accepted"][0]["note"]
    assert (
        next(c for c in ws.get("data_checks")["checks"] if c["id"] == "pair")["source_mark"]
        == "model"
    )


def test_a_label_the_file_gave_names_the_column_and_a_model_label_does_not(state):
    ctx, ws = state
    card = ws.get("data_card")
    label = "yearly money"
    for source, confirmed in (("file", True), ("llm", False)):
        variables = [
            {**v, "label": label, "label_source": source} if v["name"] == "Pay" else v
            for v in card["variables"]
        ]
        put(ws, "data_card", {**card, "variables": variables})
        assert documents.names_columns(ws, _about("Bonus", 1), ["Pay"]) is confirmed


@pytest.mark.parametrize("name", ["a", "id"])
def test_a_short_name_that_is_a_common_word_does_not_identify_a_column(state, name):
    _, ws = state
    assert documents.names_columns(ws, f"a passage on id and {name} of a table", [name]) is False


def test_a_short_name_with_a_digit_identifies_its_column(state):
    _, ws = state
    assert documents.names_columns(ws, "Q1 was asked of every respondent", ["Q1"]) is True


def test_a_time_axis_with_a_quote_naming_the_column_is_a_proposal_that_keeps_the_passage(state):
    ctx, ws = state
    result = one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    assert result["ok"] and "note" not in result["accepted"][0]
    claim = _claim(ws, "RemoteWork")
    assert (claim.value, claim.status, claim.source) == ("before", "proposed", "document")
    assert (claim.evidence.quote, claim.evidence.locator) == (AT_INTAKE, "guide.txt")
    assert row_of(ws, "RemoteWork")["source_marks"]["time_axis"] == "model"


def test_a_codebook_gives_the_source_codebook(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_guide(ws, kind="codebook")
    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    assert _claim(ws, "RemoteWork").source == "codebook"


def test_a_real_passage_that_names_no_column_leaves_the_time_axis_a_proposal(state):
    ctx, ws = state
    result = one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=NO_NAME)
    assert result["ok"] and "does not name RemoteWork" in result["accepted"][0]["note"]
    claim = _claim(ws, "RemoteWork")
    assert (claim.status, claim.source, claim.evidence) == ("proposed", "model", None)
    assert row_of(ws, "RemoteWork")["source_marks"]["time_axis"] == "model"


def test_a_passage_about_another_column_does_not_order_this_one(state):
    ctx, ws = state
    assert one_row(ctx, ws, column="Pay", time_axis="after", time_quote=AFTER)["ok"]
    assert _claim(ws, "Pay").status == "proposed"


def test_a_time_quote_that_is_not_in_the_documents_is_refused(state):
    ctx, ws = state
    invented = "RemoteWork was fixed long before every exposure could act."
    result = one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=invented)
    assert "not in the documentation" in result["error"]
    assert row_of(ws, "RemoteWork").get("time_axis") is None


@pytest.mark.parametrize("axis", ["unknown", None])
def test_a_time_quote_needs_a_time_axis_to_back(state, axis):
    ctx, ws = state
    fields = {"time_axis": axis} if axis else {"meaning": "where people work"}
    result = one_row(ctx, ws, column="RemoteWork", time_quote=AT_INTAKE, **fields)
    assert "time_quote backs" in result["error"]


def test_the_whole_label_the_file_gives_is_evidence_of_the_models_tier(state):
    ctx, ws = state
    label = "Work setting at intake"
    card = ws.get("data_card")
    put(
        ws,
        "data_card",
        {
            **card,
            "variables": [
                {**v, "label": label, "label_source": "file"} if v["name"] == "RemoteWork" else v
                for v in card["variables"]
            ],
        },
    )
    assert one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=label)["ok"]
    claim = _claim(ws, "RemoteWork")
    assert (claim.status, claim.source) == ("proposed", "model")
    assert claim.evidence.locator == "variable label of RemoteWork"


def test_a_time_axis_without_a_quote_is_a_proposal_and_unknown_is_unknown(state):
    ctx, ws = state
    one_row(ctx, ws, column="RemoteWork", time_axis="concurrent")
    one_row(ctx, ws, column="Pay", time_axis="unknown")
    assert (_claim(ws, "RemoteWork").status, _claim(ws, "RemoteWork").source) == (
        "proposed",
        "model",
    )
    assert (_claim(ws, "Pay").status, _claim(ws, "Pay").value) == ("unknown", None)


def test_a_later_reading_without_a_passage_drops_the_claim(state):
    ctx, ws = state
    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    assert _claim(ws, "RemoteWork").source == "document"
    one_row(ctx, ws, column="RemoteWork", time_axis="after")
    claim = _claim(ws, "RemoteWork")
    assert (claim.status, claim.source, claim.evidence) == ("proposed", "model", None)


def test_only_confirmed_claims_order_columns_and_the_snapshot_publishes_them(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_row(ws, "RemoteWork", time_axis="before")
    with_row(ws, "JobSat", time_axis="after")
    proposed = build_snapshot(ws)
    assert proposed.timeline.precedes("RemoteWork", "JobSat") is False
    assert proposed.pair_fitness[0].timing.status == "unknown"

    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="JobSat", time_axis="after", time_quote=AFTER)
    quoted = build_snapshot(ws)
    assert quoted.timeline.precedes("RemoteWork", "JobSat") is False
    assert quoted.pair_fitness[0].timing.status == "unknown"

    _researcher_answers(ws, "RemoteWork", "JobSat")
    snapshot = build_snapshot(ws)  # the order is asked after the hypotheses, in a later stage
    assert snapshot.timeline.precedes("RemoteWork", "JobSat") is False
    assert snapshot.pair_fitness[0].timing.status == "unknown"
    assert ctx.assumed == []  # the stage asks the researcher nothing about the order of the table


def test_a_passage_with_no_word_on_time_orders_nothing_in_this_stage(state):
    """Positive control: the same two tiers, confirmed, order the columns."""
    ctx, ws = state
    assert one_row(ctx, ws, column="JobSat", time_axis="after", time_quote=SCALE)["ok"]
    assert one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)["ok"]
    assert _claim(ws, "JobSat").evidence.quote == SCALE
    timeline = derived.timeline_of(ws)
    assert timeline.precedes("RemoteWork", "JobSat") is False
    _researcher_answers(ws, "RemoteWork", "JobSat")
    assert _claim(ws, "JobSat").status == "proposed"

    confirmed = {
        name: claim.model_copy(update={"status": "confirmed", "source": "researcher"})
        for name, claim in timeline.columns.items()
        if name in ("RemoteWork", "JobSat")
    }
    ordered = timeline.model_copy(update={"columns": {**timeline.columns, **confirmed}})
    assert ordered.precedes("RemoteWork", "JobSat") is True


def test_a_bound_stated_for_another_column_is_kept_marked_model(state):
    ctx, ws = state
    top = _top(ws)
    quote = _other_first(top)
    result = one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=quote)
    assert result["ok"] and "part about Pay" in result["accepted"][0]["note"]
    assert row_of(ws, "Pay")["source_mark"] == "model"
    assert "rule_evidence" not in row_of(ws, "Pay")


def test_the_same_bound_in_the_part_about_its_column_stays_a_codebook_rule(state):
    """Positive control of the test above: only the column the bound follows differs."""
    ctx, ws = state
    top = _top(ws)
    quote = _own_first(top)
    result = one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=quote)
    assert result["ok"] and "note" not in result["accepted"][0]
    assert row_of(ws, "Pay")["source_mark"] == "codebook"


def test_a_check_with_a_bound_of_another_column_cuts_nothing(state):
    ctx, ws = state
    before = ws.get("cleaning_recipe")["hash"]
    top = _top(ws)
    outcome = one_check(ctx, ws, **_failing_rule(_other_first(top), top))
    assert outcome["ok"] and "part about Pay" in outcome["accepted"][0]["note"]
    assert "the values stay" in _cut(ctx, ws)["error"]
    assert ws.get("cleaning_recipe")["hash"] == before


@pytest.mark.parametrize(
    ("quote", "rule", "backed"),
    [
        ("JobSat: 18-99. Pay: 5-50", {"high": 99}, False),
        ("JobSat: 18-99. Pay: 5-50", {"high": 50}, True),
        ("18-99 is the valid range of Pay", {"high": 99}, False),
        ("JobSat: Low, High. Pay: Few, Many", {"levels": ["Low"]}, False),
        ("JobSat: Low, High. Pay: Few, Many", {"levels": ["Many"]}, True),
        ("Pay: 1-5 in wave one. JobSat: 7. Pay: 8-9 in wave two", {"low": 1, "high": 9}, True),
    ],
)
def test_a_rule_stands_in_the_part_about_its_column(state, quote, rule, backed):
    _, ws = state
    assert (documents.rule_note(ws, quote, ["Pay"], "so", **rule) is None) is backed


@pytest.mark.parametrize(
    ("quote", "rule", "backed"),
    [
        # a sentence that names two columns does not say which of them its numbers belong to
        ("Bonus, unlike Pay, ranges from 5 to 50", {"low": 5, "high": 50}, False),
        ("Pay, unlike Bonus, ranges from 5 to 50", {"low": 5, "high": 50}, False),
        ("Bonus and Pay range from 5 to 50", {"low": 5, "high": 50}, False),
        ("Pay is capped at 50, while Bonus is not", {"high": 50}, False),
        # positive controls: the same numbers, each column in a sentence of its own
        ("Bonus ranges from 1 to 9. Pay ranges from 5 to 50", {"low": 5, "high": 50}, True),
        ("Pay ranges from 5 to 50. Bonus ranges from 1 to 9", {"low": 5, "high": 50}, True),
        ("Bonus: 1 to 9; Pay: 5 to 50", {"low": 5, "high": 50}, True),
        ("Pay ranges from 0.5 to 50.5", {"low": 0.5, "high": 50.5}, True),
    ],
)
def test_a_sentence_naming_another_column_is_no_authority_for_either(state, quote, rule, backed):
    _, ws = state
    note = documents.rule_note(ws, quote, ["Pay"], "so", **rule)
    assert (note is None) is backed
    assert backed or "Pay" in note


def test_a_bound_in_a_sentence_naming_two_columns_is_kept_marked_model(state):
    ctx, ws = state
    top = _top(ws)
    quote = _two_columns(top)
    result = one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=quote)
    assert result["ok"] and "Pay" in result["accepted"][0]["note"]
    assert row_of(ws, "Pay")["source_mark"] == "model"
    assert "rule_evidence" not in row_of(ws, "Pay")


def _labelled(ws, **labels):
    card = ws.get("data_card")
    variables = [
        {**v, "label": labels[v["name"]], "label_source": "file"} if v["name"] in labels else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})


def test_the_label_of_another_column_ends_the_part_of_a_column(state):
    _, ws = state
    _labelled(ws, JobSat="job satisfaction")
    quote = "Pay: 5-50. Job satisfaction: 1-7"
    assert documents.rule_note(ws, quote, ["Pay"], "so", high=7) is not None
    assert documents.rule_note(ws, quote, ["Pay"], "so", high=50) is None


def test_a_column_named_inside_the_label_of_this_one_does_not_end_its_part(state):
    _, ws = state
    _labelled(ws, Pay="Pay of each JobSat group")
    quote = "Pay of each JobSat group: valid up to 50"
    assert documents.rule_note(ws, quote, ["Pay"], "so", high=50) is None


def _described(ws, quote, top):
    entry = SetRowArgs(column="Pay", max=top, rule_source="codebook", quote=quote)
    with bound_workspace(ws):
        return _describe_rows(SetRowsArgs(rows=[entry]))


def test_the_question_shows_the_source_the_rule_will_have(state):
    _, ws = state
    top = _top(ws)
    lowered = _described(ws, _other_first(top), top)
    assert "the assistant's reading" in lowered and "the codebook" not in lowered
    assert "source: the codebook" in _described(ws, _own_first(top), top)


def test_no_dictionary_gives_no_timeline(state):
    _, ws = state
    put(ws, "dictionary", [])
    assert derived.timeline_of(ws) is None
