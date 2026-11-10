"""The first page of data_card.md: what a student pastes into a paper, in plain words."""

from __future__ import annotations

import re

from logos_contract.handoff_dataset import PairDimension

from logos_dataset import derived, handoff, record
from tests.support import call, mapped, prepared

#: Words the code uses for itself; a reader of the first page never meets them.
CODE_WORDS = (
    "fit_with_limits",
    "not_fit",
    "self_selected",
    "cross_section",
    "not_read",
    "no_covariates",
    "Rules:",
    "sample_strength",
)
PAGE_LINES = 60


def _attributes(ctx, ws) -> None:
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        source="model",
    )


def code_words_in(text: str) -> list[str]:
    return [w for w in CODE_WORDS if w in text]


def _first_page(text: str) -> str:
    return "\n".join(text.splitlines()[:PAGE_LINES])


def _card_text(tmp_path) -> tuple[str, object]:
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    return handoff.build_data_card_markdown(ws), ws


def test_the_matcher_of_code_words_finds_them_when_they_are_there():
    assert code_words_in("the verdict is fit_with_limits") == ["fit_with_limits"]
    assert code_words_in("the verdict is usable, with limits") == []


def test_why_a_check_could_not_judge_a_pair_is_in_plain_words():
    said = record.plain("check positivity could not judge this pair: many_levels")
    assert "many_levels" not in said and "too many levels to compare" in said


def test_plain_words_leave_the_name_of_a_column_alone():
    text = "self_selected sample; years_code and not_read_at move together"
    assert record.plain(text) == "self-selected sample; years_code and not_read_at move together"


def test_the_first_page_has_the_question_the_verdict_and_the_ceiling(tmp_path):
    text, ws = _card_text(tmp_path)
    page = _first_page(text)
    assert "How does the work setting relate to job satisfaction?" in page
    assert "Verdict: usable, with limits (not accepted)" in page
    assert "Strongest claim the data can carry" in page
    kind = derived.verdict(ws)[0]
    assert kind.value == "fit_with_limits"  # the stored word is the code's, the page is not


def test_the_first_page_has_no_word_of_the_code(tmp_path):
    text, _ = _card_text(tmp_path)
    page = text.split("## Appendix")[0]
    assert code_words_in(page) == []


def test_every_axis_that_is_not_ok_is_on_the_first_page(tmp_path):
    text, ws = _card_text(tmp_path)
    page = _first_page(text)
    pairs = handoff.build_snapshot(ws).pair_fitness
    assert pairs
    labels = record.AXIS_LABELS
    for pair in pairs:
        for axis, label in labels.items():
            dimension = getattr(pair, axis)
            if dimension.status != "ok":
                assert label in page
                assert record.plain(dimension.reason.split(";")[0])[:30] in text


def test_an_axis_turned_not_ok_shows_and_turned_ok_does_not(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    snapshot = handoff.build_snapshot(ws)
    card = handoff._card(ws)
    all_axes_ok = {a: PairDimension(status="ok") for a in record.AXIS_LABELS}
    clean = [
        p.model_copy(update={**all_axes_ok, "claim_ceiling": "association"})
        for p in snapshot.pair_fitness
    ]
    all_ok = record.pair_table(clean)
    assert "limited" not in all_ok and "not known" not in all_ok
    worse = [
        clean[0].model_copy(
            update={"positivity": PairDimension(status="limited", reason="one group has 2 rows")}
        ),
        *clean[1:],
    ]
    shown = "\n".join(record.pair_table(worse))
    assert "limited" in shown and "one group has 2 rows" in shown
    assert card.n_rows  # the pure function needs no run


def test_a_long_run_of_unplaced_columns_is_one_sentence(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    card = handoff._card(ws)
    gaps = [f"dictionary: C{i}: no place on the timeline" for i in range(94)]
    lines = record.open_items(card.model_copy(update={"gaps": [*gaps, "split: something"]}))
    assert len(lines) <= 4
    joined = "\n".join(lines)
    assert "94 columns" in joined and "split: something" in joined


def test_the_page_names_the_file_by_its_hash_and_says_how_to_cite_it(tmp_path):
    text, ws = _card_text(tmp_path)
    sha = handoff._card(ws).source.sha256
    assert re.search(rf"SHA-256: {sha}", text)
    assert "How to cite" in text
    cited = handoff._card(ws).model_copy(deep=True)
    cited.source.citation = "Stack Overflow (2025). Annual Developer Survey."
    cited.source.license = "ODbL"
    lines = "\n".join(record.source_lines(cited))
    assert "Stack Overflow (2025). Annual Developer Survey." in lines and "ODbL" in lines


def test_the_row_flow_gives_each_step_of_the_run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    snapshot = handoff.build_snapshot(ws)
    steps = record.row_flow(handoff._card(ws), snapshot)
    names = [s.name for s in steps]
    assert names[0] == "read" and "complete" in names
    assert steps[0].rows == handoff._card(ws).n_rows
    complete = next(s for s in steps if s.name == "complete")
    assert complete.rows == snapshot.split["n_complete"]
    # the split divides every row of the file, so a part may be larger than the step above it
    parts = [s for s in steps if s.name in snapshot.split["parts"]]
    assert parts and all(s.label.endswith(", of all rows") for s in parts)


def test_the_card_carries_the_methods_paragraph_the_code_wrote(tmp_path):
    text, ws = _card_text(tmp_path)
    section = text.split("## Methods (copy into the paper)")[1].split("\n## ")[0].strip()
    assert section.startswith("The data are Survey 2025")
    assert "self-selected" in section


def _shuffled_csv(rows_seed: int) -> bytes:
    import io

    import pandas as pd

    from tests.fixtures import pair

    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    return frame.sample(frac=1, random_state=rows_seed).to_csv(index=False).encode()


def _stable_part(text: str) -> str:
    """The sections that depend on the rows and the question, not on the file's hash: the split
    draws by the hash of the file, so its parts and its seed follow the file's bytes."""
    page = text.split("## Rows from the file")[0]
    flow = text.split("## Rows from the file to the analysis")[1].split("## Cleaning")[0]
    parts = {f"{p} part, of all rows" for p in ("Exploration", "Confirmation", "Reserve")}
    flow = "\n".join(x for x in flow.splitlines() if x.split(":")[0].lstrip("- ") not in parts)
    return page + flow


def test_the_card_is_the_same_for_the_same_input_and_for_shuffled_rows(tmp_path):
    folders = [tmp_path / name for name in "abc"]
    for folder in folders:
        folder.mkdir()
    first, _ = _card_text(folders[0])
    again, _ = _card_text(folders[1])
    assert first == again  # the same input gives the same text
    ctx, ws = prepared(folders[2], primary=_shuffled_csv(7))
    mapped(ctx, ws)
    _attributes(ctx, ws)
    shuffled = handoff.build_data_card_markdown(ws)
    assert _stable_part(shuffled) == _stable_part(first)
    assert shuffled != first  # control: the file's bytes changed, so its hash and split did


def test_the_appendix_lists_every_variable(tmp_path):
    text, ws = _card_text(tmp_path)
    appendix = text.split("## Appendix: variables")[1]
    for variable in handoff._card(ws).variables:
        assert f"| {variable.name} |" in appendix


def _flow_with(ws, population, filled):
    from logos_contract.handoff_dataset import Finding

    snapshot = handoff.build_snapshot(ws)
    rows = [dict(r) for r in snapshot.question_map]
    rows[0] = {**rows[0], **population}
    outcome = next(r["column"] for r in rows if r.get("kind") == "outcome")
    found = Finding(
        id="check:completers:x",
        check_id="completers",
        category="completeness",
        severity="minor",
        columns=[outcome, "Other"],
        counts={"n_filled": filled, "n_missing": 7},
        text="x",
    )
    return snapshot.model_copy(update={"question_map": rows, "findings": [found]})


def test_the_row_flow_counts_the_population_and_who_answered_the_outcome(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    card = handoff._card(ws)
    plain = {s.name for s in record.row_flow(card, handoff.build_snapshot(ws))}
    assert not plain & {"population", "population_complete", "completers"}  # control: none asked
    snapshot = _flow_with(ws, {"n_population": 80, "n_population_complete": 60}, 90)
    steps = {s.name: s.rows for s in record.row_flow(card, snapshot)}
    assert steps["population"] == 80 and steps["population_complete"] == 60
    assert steps["completers"] == 90
    names = list(steps)
    # a row with an answer on every column has answered the outcome, so that step comes first
    assert names.index("population") < names.index("completers") < names.index("complete")
    from logos_dataset import methods

    text = methods.paragraph(card, snapshot, None, None, None)
    assert "80 rows of the table" in text and "90 rows answered the outcome" in text


def _early_reads_of(ws, outcome, anomalies):
    from logos_dataset.workspace import put

    put(ws, "outcome", {"column": outcome, "question_id": None, "concerns": []})
    put(ws, "anomalies", anomalies)
    return [a for a in handoff._card(ws).access if "before the outcome was defined" in a.what]


_SHIFT = {
    "id": "scale:JobSat:by:Region",
    "kind": "scale_shift",
    "columns": ["JobSat", "Region"],
    "levels": ["West"],
    "power": 2,
    "text": "t",
}
_UNITS = {
    "id": "units:JobSat:by:Region",
    "kind": "mixed_unit",
    "columns": ["JobSat", "Region"],
    "ratio": 120.0,
    "text": "t",
}


def test_a_unit_finding_on_the_outcome_is_a_record_of_who_read_its_values(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    records = _early_reads_of(ws, "JobSat", [_SHIFT, _UNITS])
    assert [r.what.split()[1] for r in records] == ["scale_shift", "mixed_unit"]
    assert all(r.actor == "code" and r.rows == "all" for r in records)
    assert "levels West" in records[0].detail and "power of ten 2" in records[0].detail
    assert "ratio 120" in records[1].detail
    text = "\n".join(record_reads(handoff._card(ws)))
    assert "scale_shift read the values of JobSat" in text and "ratio 120" in text


def test_a_unit_finding_on_another_column_leaves_no_record(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    other = {**_SHIFT, "columns": ["Salary", "Region"]}
    assert _early_reads_of(ws, "JobSat", [other]) == []
    # positive control: the same finding is a record once its column is the outcome
    assert len(_early_reads_of(ws, "Salary", [other])) == 1


def record_reads(card):
    from logos_dataset import audit

    return audit.reads(card)
