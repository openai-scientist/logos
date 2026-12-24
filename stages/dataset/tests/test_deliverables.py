"""What a student takes away: a notebook that rebuilds the clean table to its hash, cards that say
what they do not know, a comparison in four answers that never reads the outcome, Methods
sentences that point to records, and the instructor's zip."""

import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from logos_dataset import cards, compare, notebook, review_pack
from logos_dataset.cleaning import Cleaning
from logos_dataset.intake import build_intake
from logos_dataset.rebuild import build_from_table, table_from_bytes
from logos_dataset.steps import apply_step
from tests.bank_like import bank_like, checked_bank

REF = {"kind": "recipe", "id": "r1", "version": 2}


def _step(step_id, kind, columns, params, **more):
    return {
        "id": step_id,
        "kind": kind,
        "step_class": "rows" if kind == "drop_duplicates" else "value",
        "columns": columns,
        "params": params,
        "reason": f"why {step_id}",
        "state": "approved",
        "proposed_by": "ana",
        "reviewer": "binh",
        "review_reason": "checked",
        "approved_at": "2026-12-08T10:00:00",
        "learns": None,
        **more,
    }


def _raw() -> bytes:
    out = io.StringIO()
    bank_like(300).to_csv(out, index=False)
    return out.getvalue().encode()


def _study(raw: bytes, steps: list[dict], folds=()) -> notebook.Study:
    table = build_intake(raw, "bank.csv").table_bytes()
    _, made = build_from_table(table, [notebook.recipe_entry(s) for s in steps], "y")
    study = notebook.Study(
        title="bank",
        origin=notebook.Origin(
            "uploaded",
            "bank.csv",
            "bank.csv",
            "raw v1",
            "Ana",
            hashlib.sha256(raw).hexdigest(),
            {},
            [{"kind": "dataset_version", "id": "d1"}],
        ),  # fmt: skip
        row=notebook.RowMeaning("One row is one phone call.", [REF]),
        outcome="y",
        stages=[notebook.Stage("revision 2", steps, made["output_sha256"], REF)],
        published=True,
        folds=list(folds),
    )
    notebook.replay(raw, study, min_cell=5)
    return study


def _run(made: dict) -> dict:
    names: dict = {}
    for cell in made["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)  # noqa: S102 - the notebook under test
    return names


STEPS = [
    _step("s1", "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"}),
    _step("s2", "drop_duplicates", ["age", "job", "duration", "campaign"], {}),
]
FOLDS = [
    {"columns": ["campaign"], "step": kind, "params": {}, "ref": REF}
    for kind in ("fill_mean", "standardize", "frequency_encode")
]


def test_the_notebook_rebuilds_the_table_from_the_raw_file(tmp_path, monkeypatch):
    raw = _raw()
    study = _study(raw, STEPS, FOLDS)
    made = notebook.build(study)
    json.dumps(made)
    text = "".join("".join(c["source"]) for c in made["cells"] if c["cell_type"] == "markdown")
    assert "Where the data came from" in text and study.origin.raw_sha256 in text
    assert "What one row is" in text and "One row is one phone call." in text
    assert "why s1" in text and "approved by binh" in text and "cells changed" in text
    (tmp_path / "bank.csv").write_bytes(raw)
    monkeypatch.chdir(tmp_path)
    names = _run(made)  # its own assert compares the hash with the published one
    assert names["result"] == study.stages[-1].output_sha256

    # fit/transform is code that runs, learns only from what it is fitted on, and was not applied
    clean = names["df"]
    for number, fold in enumerate(FOLDS, start=1):
        fitted = names[f"fold_{number}"].fit(clean).transform(clean)
        expected = apply_step(
            clean,
            {"kind": fold["step"], "step_class": "value", "columns": ["campaign"], "params": {}},
            "y",
        )
        pd.testing.assert_series_equal(fitted["campaign"], expected["campaign"], check_dtype=False)
        assert not clean["campaign"].equals(fitted["campaign"])


def test_a_notebook_over_another_file_stops(tmp_path, monkeypatch):
    made = notebook.build(_study(_raw(), STEPS))
    (tmp_path / "bank.csv").write_bytes(_raw() + b"\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError, match="not the same raw file"):
        _run(made)


def test_cards_carry_every_field_or_say_why_not(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    found = next(f for f in cleaning.findings() if f.kind == "end_code")
    card = cards.finding_card(found)
    assert card["status"] == "unknown" and len(card["readings"]) >= 2
    levels = card["explanation"]
    assert levels["short"] and levels["short"] in levels["paragraph"]
    assert levels["technical"]["sources"][0]["check"] == found.check

    first, second = STEPS[0], _step("s3", "flag_value", ["pdays"], {"value": 999, "flag": "never"})
    full = cards.proposal_card(
        {**first, "findings": [found.id]},
        source="study_record",
        outcome="y",
        findings=[found],
        others=[first, {**second, "state": "rejected"}],
        impact=cards.measured(
            cleaning.frame, apply_step(cleaning.frame, first, "y"), ["pdays"], "y", 5
        ),
    )
    seven = ("what", "tier", "why", "impact", "risk", "alternatives", "question_effect")
    assert all(full[k] is not None for k in seven) and not full["missing"]
    assert full["why"]["numbers"][found.id]["counts"] == found.counts
    assert full["impact"]["cells_changed"] > 0
    assert [a["step"] for a in full["alternatives"]] == ["s3"]

    bare = cards.proposal_card(first, source="working_revision", outcome=None)
    for key in ("impact", "alternatives", "question_effect"):
        assert bare[key] is None and bare["missing"][key]
    assert bare["why"]["numbers"] is None and bare["missing"]["numbers"]


def test_two_revisions_are_compared_in_four_answers_without_the_outcome(tmp_path):
    parent = table_from_bytes(build_intake(_raw(), "bank.csv").table_bytes())
    a = [_step("s1", "to_missing", ["campaign"], {"values": [1], "reason": "unknown"})]
    b = [_step("s4", "to_missing", ["campaign"], {"values": [1, 2], "reason": "unknown"}), STEPS[1]]
    made = compare.compare(parent, "y", a, b, min_cell=5)
    what = made["what"]
    assert [s["step"] for s in what["added"]] == ["s2"] and not what["removed"]
    assert what["changed"][0]["from"]["step"] == "s1" and what["changed"][0]["to"]["step"] == "s4"
    assert what["rows"]["a"] > what["rows"]["b"]
    assert made["impact"]["cells_to_missing"] == what["cells_by_column"]["campaign"] > 0
    assert made["impact"]["question_figure"] is None
    assert {w["reason"] for w in made["why"]} == {"why s1", "why s2", "why s4"}
    assert {w["reviewer"] for w in made["who"]} == {"binh"}
    assert "y" not in made["impact"]["columns"] and "y" not in what["cells_by_column"]
    other = parent.copy()
    other["y"] = parent["y"].iloc[::-1].to_numpy()
    assert compare.compare(other, "y", a, b, min_cell=5) == made


def test_methods_questions_and_the_instructors_zip():
    study = _study(_raw(), STEPS, FOLDS[:1])
    records = review_pack.Records(
        limitations=[{"code": "no_holdout", "text": "no held-out part", "ref": REF}],
        unknown_questions=[{"question": "What is pdays?", "ref": REF}],
        looks=[{"check": "c", "ref": REF}],
        fast_approvals=[{"elapsed_ms": 500, "ref": REF}],
    )
    sentences = review_pack.methods(study, records)
    assert all(s["text"] and s["refs"] for s in sentences)
    questions = {q["question"]: q for q in review_pack.defence_questions(study, records)}
    assert len(questions) == 7
    moved = questions["How much would the numbers change with another way of cleaning?"]
    assert moved["answer"] is None and moved["missing"]
    assert all(q["refs"] for q in questions.values() if q["answer"])

    with zipfile.ZipFile(io.BytesIO(review_pack.pack(study, records, {"schema": "x"}))) as z:
        assert set(z.namelist()) == {
            "notebook.ipynb",
            "handoff.json",
            "methods.md",
            "limitations.json",
            "questions_for_instructor.json",
            "fast_approvals.json",
            "looks.json",
        }
        assert "What is pdays?" in z.read("questions_for_instructor.json").decode()
        assert json.loads(z.read("handoff.json"))["handoff"] == {"schema": "x"}
        assert "why s1" in z.read("methods.md").decode()


WINE = (
    b"fixed acidity;alcohol;free sulfur;quality\n"
    b"7,4;9,4;11;5\n7,8;9,8;25;5\n11,2;9,8;48,5;6\n6,3;12,5;17;7\n7,1;10,2;13;6\n"
)


@pytest.mark.parametrize(
    ("decimal_comma", "int_decimal_comma"), [(False, False), (True, False), (True, True)]
)
def test_an_intake_is_built_again_as_it_was_recorded(
    tmp_path, monkeypatch, decimal_comma, int_decimal_comma
):
    """An Intake recorded before decimal commas were read as numbers kept them as text, and one
    recorded before they were read in a column of whole numbers kept them as text there: the
    notebook and the replay build it again the same way, to the same hash."""
    built = build_intake(WINE, "wine.csv", header=True, decimal_comma=decimal_comma,
                         int_decimal_comma=int_decimal_comma)  # fmt: skip
    if decimal_comma:  # the two rules read "free sulfur" differently
        other = build_intake(WINE, "wine.csv", header=True, int_decimal_comma=not int_decimal_comma)
        assert other.output_sha256 != built.output_sha256
    table = built.table_bytes()
    _, made = build_from_table(table, [], None)
    origin = notebook.Origin("uploaded", "wine.csv", "wine.csv", "raw v1", "Ana",
                             hashlib.sha256(WINE).hexdigest(), {}, [],
                             decimal_comma=decimal_comma,
                             int_decimal_comma=int_decimal_comma)  # fmt: skip
    study = notebook.Study(
        title="wine", origin=origin, row=notebook.RowMeaning("One wine.", [REF]), outcome=None,
        stages=[notebook.Stage("revision 1", [], made["output_sha256"], REF)], published=True,
    )  # fmt: skip
    notebook.replay(WINE, study, min_cell=5)
    (tmp_path / "wine.csv").write_bytes(WINE)
    monkeypatch.chdir(tmp_path)
    names = _run(notebook.build(study))
    assert names["result"] == made["output_sha256"]
    part = notebook.FilePart("stack", "w", None, "wine.csv", "wine.csv", "x", "intake", None,
                             decimal_comma=decimal_comma,
                             int_decimal_comma=int_decimal_comma)  # fmt: skip
    assert notebook.part_table(part, WINE).equals(table_from_bytes(table))
