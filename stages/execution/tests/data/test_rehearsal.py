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


def test_a_release_without_arguments_cannot_be_rehearsed(frame):
    (entry,) = rehearse(_plan(frame, with_args=False), _snapshot(), frame, 5)
    assert entry["answer_equal"] is False
    assert entry["golden_equal"] is False
    assert entry["problem"] == (
        "the release log of release-1 has no arguments; "
        "the plan was locked before arguments were logged"
    )
    assert cards(_plan(frame, with_args=False), _snapshot(), frame, 5) == {}


def test_the_card_of_a_hypothesis_lists_the_released_variables(frame):
    found = cards(_plan(frame), _snapshot(), frame, 5)
    assert [v.name for v in found["H1"].variables] == ["group", "age", "y"]
    assert sorted(v.value for v in found["H1"].variable("group").values) == ["a", "b"]


def test_a_column_the_card_lacks_is_described_by_one_more_release_over_it_alone(frame):
    plan = _plan(frame)
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    wider, release = extend_card(plan, "H1", base, _snapshot(), frame, "site", 5)
    assert [v.name for v in wider.variables] == ["group", "age", "y", "site"]
    assert wider.n_columns == 4 and wider.variable("site").position == 3
    assert sorted(v.value for v in wider.variable("site").values) == ["e", "n", "s"]
    assert [v.name for v in base.variables] == ["group", "age", "y"]  # the card in hand is intact
    assert wider.variable("group") == base.variable("group")
    assert release["kind"] == "release" and release["columns"] == ["site"]
    assert release["related"] == [] and release["population"] == []
    answer = json.loads(
        json.dumps(
            OPS["relations"](
                frame,
                {
                    **ARGS,
                    "columns": [
                        {"name": "site", "kind": "categorical", "levels": [], "missing": []}
                    ],
                    "related": [],
                },
            )
        )
    )
    assert release["answer_sha256"] == _sha(answer)


def test_the_release_keeps_the_population_of_the_hypotheses_release(frame):
    plan = _plan(frame)
    plan.design_diagnosis["releases"][0]["args"] = {
        **ARGS,
        "population": [{"variable": "group", "levels": ["a"], "min": None, "max": None}],
    }
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    wider, release = extend_card(plan, "H1", base, _snapshot(), frame, "site", 5)
    assert release["population"] == [
        {"variable": "group", "levels": ["a"], "min": None, "max": None}
    ]
    counts = {v.value: v.count for v in wider.variable("site").values}
    assert sum(counts.values()) == int((frame["group"] == "a").sum())


ROWS = {
    "seed_sha256": "ab" * 32,
    "fractions": {"confirmation": 0.8, "reserve": 0.2},
    "parts": ["reserve"],
}


def test_a_release_that_read_only_some_parts_is_answered_the_same_again(frame):
    plan = _plan(frame, rows=ROWS)
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["answer_equal"] is True and entry["golden_equal"] is True
    assert entry["problem"] is None
    # positive control: the logged answer is not the answer over every row
    (every,) = rehearse(_plan(frame), _snapshot(), frame, 5)
    assert entry["answer_sha256"] != every["answer_sha256"]
    logged = plan.design_diagnosis["releases"][0]["args"]
    answer = json.loads(json.dumps(OPS["relations"](frame, logged)))
    assert cards(plan, _snapshot(), frame, 5)["H1"] == twin_card(answer, DICTIONARY, 5)
    assert answer["n"] < len(frame) // 2


def test_the_release_for_another_column_reads_the_same_rows(frame):
    plan = _plan(frame, rows=ROWS)
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    wider, release = extend_card(plan, "H1", base, _snapshot(), frame, "site", 5)
    asked = {
        **ARGS,
        "columns": [{"name": "site", "kind": "categorical", "levels": [], "missing": []}],
        "related": [],
        "rows": ROWS,
    }
    answer = json.loads(json.dumps(OPS["relations"](frame, asked)))
    assert release["answer_sha256"] == _sha(answer)
    counts = {v.value: v.count for v in wider.variable("site").values}
    assert sum(counts.values()) == answer["n"] < len(frame) // 2


def test_a_column_the_card_describes_already_needs_no_release(frame):
    plan = _plan(frame)
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    same, release = extend_card(plan, "H1", base, _snapshot(), frame, "age", 5)
    assert same is base and release is None


def test_a_column_the_dictionary_lacks_is_refused_with_its_name(frame):
    plan = _plan(frame)
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    with pytest.raises(ValueError, match="nope"):
        extend_card(plan, "H1", base, _snapshot(), frame, "nope", 5)


def test_the_twin_card_is_rebuilt_with_the_min_cell_of_the_logged_release(frame):
    plan = _plan(frame, min_cell=10)
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["golden_equal"] is True and entry["problem"] is None
    assert entry["min_cell"] == 10 and entry["min_cell_from"] == "the release"
    assert cards(plan, _snapshot(), frame, 5)["H1"].min_cell == 10


def test_a_release_without_min_cell_falls_back_to_the_setting_and_says_so(frame):
    plan = _plan(frame)
    del plan.design_diagnosis["releases"][0]["args"]["min_cell"]
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["min_cell"] == 5
    assert entry["min_cell_from"] == "the setting (the release logged none)"


@pytest.mark.parametrize("damage", ["no_entry", "no_release_id", "no_logged_release"])
def test_a_hypothesis_without_a_logged_release_is_a_rehearsal_problem(frame, damage):
    plan = _plan(frame)
    diagnosis = plan.design_diagnosis
    if damage == "no_entry":
        diagnosis["hypotheses"] = {}
    elif damage == "no_release_id":
        diagnosis["hypotheses"]["H1"]["twin"]["releases"] = []
    else:
        diagnosis["releases"] = []
    (entry,) = rehearse(plan, _snapshot(), frame, 5)
    assert entry["problem"] == "the plan has no logged release for H1"
    assert entry["answer_equal"] is False and entry["golden_equal"] is False
    assert cards(plan, _snapshot(), frame, 5) == {}
    card = cards(_plan(frame), _snapshot(), frame, 5)["H1"]
    with pytest.raises(ValueError, match="no logged release for H1"):
        extend_card(plan, "H1", card, _snapshot(), frame, "site", 5)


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


def test_a_column_is_described_with_the_setting_when_the_release_logged_a_null_min_cell(frame):
    plan = _plan(frame)
    base = cards(plan, _snapshot(), frame, 7)["H1"]
    plan.design_diagnosis["releases"][0]["args"]["min_cell"] = None
    wider, _ = extend_card(plan, "H1", base, _snapshot(), frame, "site", 7)
    assert sorted(v.value for v in wider.variable("site").values) == ["e", "n", "s"]


def _rare_in_the_population() -> pd.DataFrame:
    """Level ``w`` of ``site`` is common over the table (62 rows), rare in group ``a`` (2)."""
    group = ["a"] * 120 + ["b"] * 60
    site = ["n"] * 70 + ["e"] * 46 + ["w"] * 2 + ["s"] * 2 + ["w"] * 60
    return pd.DataFrame({"group": group, "site": site, "y": [float(i % 7) for i in range(180)]})


def _site_release(plan: AnalysisPlan, population: list[dict]) -> None:
    plan.design_diagnosis["releases"][0]["args"] = {
        "columns": [
            {"name": "group", "kind": "categorical", "levels": [], "missing": []},
            {"name": "site", "kind": "categorical", "levels": [], "missing": []},
            {"name": "y", "kind": "numeric", "levels": [], "missing": []},
        ],
        "related": [],
        "population": population,
        "min_cell": 3,
        "max_levels": 10,
    }


def test_on_a_table_with_no_split_rare_levels_are_merged_over_the_population_rows(frame):
    from logos_analysis.frame import build_analysis
    from logos_contract.artifacts import RowFilter

    table = _rare_in_the_population()
    plan = _plan(frame)
    population = [{"variable": "group", "levels": ["a"], "min": None, "max": None}]
    _site_release(plan, population)
    card = cards(plan, _snapshot(), table, 3)["H1"]
    assert {v.value for v in card.variable("site").values if v.value in "nesw"} == {"n", "e"}
    row = program(exposure=["site"], reference_level="n", population=[RowFilter(**population[0])])
    keep = [True] * len(table)
    used = build_analysis(table, card, row, pd.Series(keep).to_numpy(), 1).frame
    assert len(used) == 120
    assert (used["site"] == "w").sum() == 0  # "w" is merged here: 2 of the 120 rows
    assert used["site"].str.startswith("<").sum() == 4

    # control: with no population the same level is common and stays its own level
    _site_release(plan, [])
    whole = cards(plan, _snapshot(), table, 3)["H1"]
    assert "w" in {v.value for v in whole.variable("site").values}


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


def test_a_withheld_answer_gives_no_card_extension(frame, monkeypatch):
    plan = _plan(frame)
    base = cards(plan, _snapshot(), frame, 5)["H1"]
    _leaking_relations(monkeypatch)
    with pytest.raises(ValueError, match="withheld") as raised:
        extend_card(plan, "H1", base, _snapshot(), frame, "site", 5)
    assert TOKEN not in str(raised.value)
