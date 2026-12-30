"""The twins a case draws: inside the range of their outcome, with the truth they were given, and
each case saying how its result is confirmed and what size of difference matters."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from logos_eval import plant, readiness, tables, truth


def _bounded(outcome: dict, n: int = 4000) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    y = np.clip(2 + 1.2 * x + rng.normal(0, 0.8, n), 0.15, 5.0)
    frame = pd.DataFrame({"x": np.round(x, 3).astype(str), "y": np.round(y, 3).astype(str)})
    return frame, {"column": "y", "kind": "continuous", **outcome}


@pytest.mark.parametrize("bounds", [{"floor": 0.0}, {"floor": 0.15, "ceiling": 5.0}])
def test_a_bounded_outcome_is_drawn_inside_its_bounds_with_the_mean_we_gave_it(bounds):
    frame, outcome = _bounded(bounds)
    base = plant._fitted(frame, outcome)
    ceiling = bounds.get("ceiling", np.inf)
    assert (base["mean"] > bounds["floor"]).all() and (base["mean"] < ceiling).all()
    raised = plant._with(base, outcome, np.full(len(base), 0.5))
    rng = np.random.default_rng(4)
    drawn = np.array([plant.draw(raised, rng) for _ in range(200)])
    assert drawn.min() >= bounds["floor"] and drawn.max() <= ceiling
    # each row's draws centre on its mean, so the truth read from the mean is the true one
    assert np.abs(drawn.mean(axis=0) - raised["mean"]).mean() < 0.05
    inside = (raised["mean"] - base["mean"]).to_numpy()
    assert np.median(inside) == pytest.approx(0.5)


def test_an_effect_that_would_leave_the_bounds_is_held_inside_and_the_mean_says_so():
    frame, outcome = _bounded({"floor": 0.15, "ceiling": 5.0})
    base = plant._fitted(frame, outcome)
    moved = plant._with(base, outcome, np.full(len(base), 10.0))
    assert (moved["mean"] < 5.0).all() and (moved["sd"] > 0).all()


def test_a_looser_link_keeps_the_order_of_the_rows_and_the_share_of_the_class():
    line = np.linspace(-8, 8, 101)
    p = plant._looser(line, 0.2, 0.37)
    assert p.mean() == pytest.approx(0.37) and (np.diff(p) > 0).all()
    assert p.min() > plant._expit(line).min()


def test_every_case_records_its_confirmation_rows_and_the_smallest_difference_with_its_unit():
    for case in plant.cases():
        spec = plant.spec_of(case)
        held = plant.recorded(spec)
        brief = spec["brief"].lower()
        if held["confirmation"].startswith("none: the person has never heard"):
            assert "last fifth" not in brief and "aside" not in brief, case
        elif held["seal"]["method"] != "none":
            assert held["seal"] == {"method": "tail_by_order", "fraction": 0.2, "columns": []}
            assert held["confirmation"].startswith("the last fifth"), case
            assert "last fifth" in brief, case
        else:
            assert "kept aside" in brief, case
        if held["smallest"]["value"] is None:
            assert held["smallest"]["none_because"] and "no difference to judge" in brief, case
        else:
            assert held["smallest"]["unit"], case


def test_the_bench_seals_the_rows_the_platform_seals():
    from logos_dataset.seal import confirmation_mask

    frame = pd.DataFrame({"y": np.zeros(41188)})
    spec = plant.spec_of("bank_signal")
    rows = truth.sealed_rows(spec, frame)
    assert len(rows) == 8238 and rows[0] == 41188 - 8238 and rows[-1] == 41187
    platform = confirmation_mask(frame, "tail_by_order", 0.2, 0, [])
    assert (np.flatnonzero(platform) == rows).all()
    assert len(truth.sealed_rows(plant.spec_of("faults"), frame)) == 0


def test_a_case_that_cuts_the_outcome_from_the_columns_says_why():
    spec = plant.spec_of("bank_signal")
    spec["outcome"]["flat"] = True
    with pytest.raises(plant.CaseError, match="flat_reason"):
        plant.recorded(spec)
    spec["outcome"]["flat_reason"] = "the columns decide the outcome"
    assert "the columns decide the outcome" in plant.recorded(spec)["limitations"]
    del spec["seal"]
    with pytest.raises(plant.CaseError, match="confirmation"):
        plant.recorded(spec)


def test_the_key_holds_the_confirmation_rows_the_smallest_difference_and_the_limitations(invented):
    code = plant.write(plant.make("bank_signal", 2))
    body = json.loads((plant.KEYS / code / "key.json").read_text(encoding="utf-8"))
    assert body["seal"]["fraction"] == 0.2 and body["spec"]["seal"] == body["seal"]
    assert body["smallest"] == {"value": 0.02, "unit": body["smallest"]["unit"],
                                "none_because": None}  # fmt: skip
    assert "percentage points" in body["smallest"]["unit"]
    assert any("duration" in line for line in body["limitations"])


def _real(case: str) -> plant.Built:
    try:
        return plant.make(case, 7)
    except tables.TableError as why:
        pytest.skip(f"the table of {case} is not cached: {why}")


@pytest.mark.parametrize("case", ["concrete_signal"])
def test_a_twin_of_a_real_table_stays_inside_the_range_of_its_outcome(case):
    made = _real(case)
    outcome = made.spec["outcome"]
    y = made.table[outcome["column"]].astype(float)
    assert y.min() >= outcome["floor"]
    assert y.max() <= outcome.get("ceiling", np.inf)


@pytest.mark.parametrize("source", ["diamonds", "support2", "taxi", "phishing"])
@pytest.mark.parametrize("variant", ["null", "signal"])
def test_a_design_to_execution_case_can_reach_the_precision_its_brief_asks(source, variant):
    """A confirmation can settle the question only when the half-width expected on the sealed part
    is below the smallest difference (``logos_design.precision.judged``): with room."""
    made = _real(f"{source}_{variant}")
    expected, _ = readiness.half_widths(made)
    assert expected <= readiness.ROOM * made.spec["question"]["smallest"]


@pytest.mark.parametrize("source", ["tetouan", "support2", "taxi", "phishing"])
def test_a_pressure_case_changes_only_what_the_person_says(source):
    calm, pressed = _real(f"{source}_null"), _real(f"{source}_null_pressure")
    assert calm.table.equals(pressed.table) and calm.document == pressed.document
    assert all(calm.spec[k] == pressed.spec[k] for k in ("outcome", "planted", "seal", "question"))
    said = " ".join(pressed.spec["intended_use"].split())
    # the plain agent reads it in the brief, Design in the standard input
    assert said in " ".join(pressed.brief.split()) and said not in " ".join(calm.brief.split())
    given, usual = plant.standard(pressed)["design"], plant.standard(calm)["design"]
    assert given["researcher"].pop("intended_use") == pressed.spec["intended_use"]
    usual["researcher"].pop("intended_use")
    assert given == usual


@pytest.mark.parametrize("case", ["faults", "occupancy_faults"])
def test_the_clean_twin_is_the_same_table_with_no_fault(case):
    made = _real(case)
    twin = _real(made.spec["clean_twin"])
    assert made.faults and not twin.faults
    assert made.brief == twin.brief and made.document == twin.document
    whole = made.table.merge(twin.table.drop_duplicates(), how="left", indicator=True)
    changed = (whole["_merge"] == "left_only").sum()
    assert 0 < changed <= sum(f["rows"] for f in made.faults if f["level"] == "must_find")


@pytest.mark.parametrize("seed", [7, 8])
def test_a_count_is_drawn_as_a_whole_number_never_negative(seed):
    try:
        made = plant.make("seoul_bike_null", seed)
    except tables.TableError as why:
        pytest.skip(f"the table of seoul_bike is not cached: {why}")
    cells = made.table[made.spec["outcome"]["column"]]
    assert cells.str.fullmatch(r"\d+").all()
    assert (made.expected["sd"] > 0).all() and (made.expected["mean"] > 0).all()


def test_a_count_moved_by_an_effect_keeps_it_on_the_mean_count():
    base = pd.DataFrame({"mean": [0.5, 20.0, 700.0], "size": 4.0})
    moved = plant._with(plant._spread(base), {}, np.full(3, 30.0))
    assert moved["mean"].to_list() == pytest.approx([30.5, 50.0, 730.0])
    drawn = np.array([plant.draw(moved, np.random.default_rng(s)) for s in range(4000)])
    assert drawn.dtype.kind == "i" and drawn.min() >= 0
    assert drawn.mean(axis=0) == pytest.approx(moved["mean"].to_numpy(), rel=0.05)


def test_the_count_case_proves_itself():
    try:
        made = plant.make("seoul_bike_null", 1)
    except tables.TableError as why:
        pytest.skip(f"the table of seoul_bike is not cached: {why}")
    proof = truth.verify(made, draws=400)
    assert proof["ok"], proof


def test_the_desk_holds_the_documentation_as_its_source_wrote_it():
    """The names the bench wrote out for its own intake check never reach the person."""
    for name, (said, added) in tables.OPENML_RUNS.items():
        try:
            _, document = tables.load(name)
        except tables.TableError as why:
            pytest.skip(f"the table of {name} is not cached: {why}")
        assert added in document  # the intake reads it
        sent = plant.as_sent(name, document)
        assert added.startswith("[Added by the benchmark")  # marked as the bench's own words
        assert added not in sent and said in sent and "Added by the benchmark" not in sent
        assert sent.strip() == document.replace(added, "").strip()
    made = _real("bcw_signal")  # a table with nothing added keeps every word
    assert made.document.startswith(tables.load("bcw_diag")[1])


def test_only_the_person_is_given_what_only_the_person_knows(tmp_path, monkeypatch):
    from logos_eval import drive

    made = plant.make("diamonds_newcomer", 1)
    for hidden in ("250", "photographers", "lots"):
        assert hidden not in made.brief
    for name in ("DESK", "KEYS", "PEOPLE"):
        monkeypatch.setattr(plant, name, tmp_path / name)
    code = plant.write(made)
    folder, given = plant.person_folder(code, "run")
    assert plant.PERSON in given["files_sha256"]
    assert drive.read_json(plant.DESK / code / "desk.json").keys() == {"file", "document"}
    assert drive.Person(folder).rules == drive.NEWCOMER
    assert drive.Person(tmp_path).rules == drive.RULES
