import hashlib
import json

import pandas as pd
import pytest
from logos_analysis.program import golden
from logos_analysis.twin import draw_twin, twin_card
from logos_contract import AnalysisPlan, DatasetSnapshot
from logos_tables.ops import OPS

from logos_execution.data.rehearsal import cards, extend_card, rehearse
from tests.data.builders import program, survey

DICTIONARY = [
    {"column": "group", "measure": "nominal"},
    {"column": "age", "measure": "scale"},
    {"column": "y", "measure": "scale"},
    {"column": "site", "measure": "nominal"},
]
ARGS = {
    "columns": [
        {"name": "group", "kind": "categorical", "levels": [], "missing": []},
        {"name": "age", "kind": "numeric", "levels": [], "missing": []},
        {"name": "y", "kind": "numeric", "levels": [], "missing": []},
    ],
    "related": ["group", "age"],
    "population": [],
    "min_cell": 5,
    "max_levels": 10,
}
TWIN_N, TWIN_SEED = 400, 7


def _sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _snapshot() -> DatasetSnapshot:
    return DatasetSnapshot(id="snap", version=1, fitness="fit", dictionary=DICTIONARY)


def _plan(
    frame: pd.DataFrame,
    *,
    with_args: bool = True,
    min_cell: int | None = None,
    rows: dict | None = None,
) -> AnalysisPlan:
    """A plan whose release log and golden output were made from ``frame``."""
    args = {
        **ARGS,
        **({"min_cell": min_cell} if min_cell is not None else {}),
        **({"rows": rows} if rows is not None else {}),
    }
    answer = json.loads(json.dumps(OPS["relations"](frame, args)))
    card = twin_card(answer, DICTIONARY, args["min_cell"])
    this = program()
    twin = draw_twin(answer, card, TWIN_N, TWIN_SEED)
    release = {
        "id": "release-1",
        "answer_sha256": _sha(answer),
        **({"args": args} if with_args else {}),
    }
    return AnalysisPlan(
        id="plan",
        version=1,
        hypotheses=[{"id": "H1", "program": this.model_dump(mode="json")}],
        design_diagnosis={
            "releases": [release],
            "hypotheses": {
                "H1": {
                    "twin": {"releases": ["release-1"], "n": TWIN_N, "seed": TWIN_SEED},
                    "golden": golden(this, card, twin, TWIN_SEED),
                }
            },
        },
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return survey(n=600, effect=0.3)


def test_the_same_table_gives_the_same_answer_and_golden_output(frame):
    (entry,) = rehearse(_plan(frame), _snapshot(), frame, 5)
    assert entry["hypothesis_id"] == "H1"
    assert entry["release_id"] == "release-1"
    assert entry["answer_equal"] is True
    assert entry["golden_equal"] is True
    assert entry["problem"] is None
    assert len(entry["answer_sha256"]) == 64
    assert len(entry["golden_sha256"]) == 64


def test_one_changed_cell_of_a_related_column_flips_the_answer(frame):
    plan = _plan(frame)
    changed = frame.copy()
    changed.loc[0, "group"] = "b" if frame.loc[0, "group"] == "a" else "a"
    (entry,) = rehearse(plan, _snapshot(), changed, 5)
    assert entry["answer_equal"] is False
    assert "release-1" in entry["problem"]
    assert entry["answer_sha256"] != plan.design_diagnosis["releases"][0]["answer_sha256"]


def test_a_failed_release_keeps_the_type_of_the_error_and_never_its_message(frame, monkeypatch):
    def failing(_frame, _args):
        raise ValueError("could not convert 'secret-cell' to float")

    plan = _plan(frame)  # made before the table operation is replaced
    monkeypatch.setitem(OPS, "relations", failing)
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["problem"] == (
        "the data could not answer release-1 again: the release raised ValueError"
    )
    assert "secret-cell" not in json.dumps(entry)


TOKEN = "Zq7-cell-token-4417"


def _leaking_relations(monkeypatch) -> None:
    real = OPS["relations"]
    monkeypatch.setitem(OPS, "relations", lambda f, a: {**real(f, a), "first": TOKEN})


def test_a_release_answer_that_holds_a_cell_is_withheld_from_the_card_and_the_rehearsal(
    frame, monkeypatch
):
    plan = _plan(frame)  # made before the table operation is replaced
    _leaking_relations(monkeypatch)
    # positive control: the token is in the raw answer of the operation
    assert TOKEN in json.dumps(OPS["relations"](frame, ARGS))
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["answer_equal"] is False and entry["golden_equal"] is False
    assert entry["problem"] and "withheld" in entry["problem"]
    assert cards(plan, _snapshot(), frame, 5) == {}
    assert TOKEN not in json.dumps(entry)


@pytest.mark.parametrize(("measure", "described"), [("nominal", "nominal"), ("scale", "scale")])
def test_numbers_that_name_a_category_are_described_as_one(frame, measure, described):
    """Course codes are numbers whose mean means nothing: a numeric column the dictionary reads as
    nominal is released by its labels, so a model enters it as indicators; a scale stays one."""
    codes = frame.assign(code=[(33, 171, 9147, 9991)[i % 4] for i in range(len(frame))])
    row = {"column": "code", "type": "numeric", "measure": measure}
    snapshot = DatasetSnapshot(id="snap", version=1, fitness="fit", dictionary=[*DICTIONARY, row])
    plan = _plan(frame)
    (card,) = cards(plan, snapshot, frame, 5).values()
    wider, _ = extend_card(plan, "H1", card, snapshot, codes, "code", 5)
    assert wider.variable("code").measure == described
