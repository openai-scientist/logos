"""The participant-flow figure of the data card: plain SVG drawn from the counts of the run."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from logos_dataset import figure, handoff, record
from tests.support import call, mapped, prepared

SVG = "{http://www.w3.org/2000/svg}"


def _texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)
    return ["".join(t.itertext()) for t in root.iter(f"{SVG}text")]


def _steps(read=100, complete=80):
    return [
        record.FlowStep("read", "Rows in the file", read),
        record.FlowStep("cleaned", "Rows after cleaning", read),
        record.FlowStep(
            "complete", "Rows with an answer on every column of the question", complete
        ),
    ]


def test_the_figure_is_valid_svg_with_every_step_and_its_count():
    svg = figure.flow_svg(_steps(), [("JobSat", 20)], 5, "Survey")
    text = " ".join(_texts(svg))
    assert svg.startswith("<svg") and 'role="img"' in svg
    assert "Rows in the file" in text and "100" in text and "80" in text
    assert "Not complete: 20" in text  # the control: a count that is not small is shown
    assert "JobSat" in text


def test_a_small_count_is_withheld_in_the_figure():
    svg = figure.flow_svg(_steps(read=100, complete=97), [("JobSat", 3)], 5, "Survey")
    text = " ".join(_texts(svg))
    assert "Not complete: withheld" in text and "JobSat: withheld" in text
    assert not re.search(r"(?<!\d)3(?!\d)", text)  # nobody can read the small count back
    assert "97" not in text  # nor the rows that are left, which name it by subtraction


def test_a_name_with_markup_is_escaped():
    svg = figure.flow_svg(_steps(), [("a<b&c", 20)], 5, "T")
    assert any("a<b&c" in t for t in _texts(svg))  # parsed back, so it was escaped


def test_the_figure_of_a_run_holds_only_counts_of_the_run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        source="model",
    )
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    svg = handoff.build_flow_figure(ws)
    assert svg is not None
    text = " ".join(_texts(svg)).replace(card.title, "")
    allowed = {str(card.n_rows), str(snapshot.split["n_complete"])}
    allowed.add(str(card.n_rows - snapshot.split["n_complete"]))  # the rows left out
    allowed |= {str(n) for n in snapshot.split["parts"].values()}
    allowed |= {str(v.summary.n_missing) for v in card.variables}
    assert str(card.n_rows) in text  # the control: the matcher sees a count that is there
    numerals = {m.group() for m in re.finditer(r"\d+", text)}
    assert numerals <= allowed | {str(v.position) for v in card.variables}, numerals - allowed
    for column in record.question_columns(snapshot):
        assert column in text


def test_the_card_lists_the_missing_answers_of_each_question_variable(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        source="model",
    )
    text = handoff.build_data_card_markdown(ws)
    section = text.split("## Missing answers by variable of the question")[1].split("\n## ")[0]
    snapshot = handoff.build_snapshot(ws)
    for column in record.question_columns(snapshot):
        assert f"- {column}:" in section


def test_a_run_with_no_question_has_no_figure(tmp_path):
    _, ws = prepared(tmp_path)
    assert handoff.build_flow_figure(ws) is None
