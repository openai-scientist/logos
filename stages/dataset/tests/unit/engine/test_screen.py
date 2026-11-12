"""The screening of the primary table: the prelude publishes it, knowing the outcome screens it
again without reading the outcome, and each older anomaly is a finding too."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_contract import JobResult
from logos_engine import StepError
from logos_engine.context import RunInterrupted
from logos_engine.harness import Actor, bound_workspace
from logos_tables import ops
from logos_tables.firewall import WITHHELD
from logos_tables.recipe import RecipeStep
from logos_tables.relations import UNKNOWN_COLUMN

from logos_dataset import derived, screen, tables
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import findings_of, put, put_anomalies
from tests.support import asks, call, confirmed, meanings, one_check, prepared, stated


def _table() -> pd.DataFrame:
    """``z`` is missing where the outcome ``y`` is high and ``w`` where the exposure ``x`` is."""
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({name: rng.normal(size=800) for name in "xyzw"})
    frame.loc[frame["y"] > 0.5, "z"] = np.nan
    frame.loc[frame["x"] > 0.5, "w"] = np.nan
    return frame


def _prepared(folder, frame: pd.DataFrame, fresh: bool = False):
    primary = frame.to_csv(index=False).encode()
    ctx, ws = prepared(folder, validation=False, primary=primary, fresh=fresh)
    asks(ws, _question_args()["question"])
    return ctx, ws


def _with_question(ws) -> None:
    rows = [
        {"kind": "exposure", "column": "x"},
        {"kind": "covariate", "column": "w"},
        {"kind": "covariate", "column": "made_by_the_recipe"},
        {"kind": "outcome", "column": "y"},
    ]
    put(ws, "question_map", rows)
    put(ws, "outcome", {"column": "y", "question_id": None, "concerns": []})


def _serving(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(tables, "read_table", lambda _ctx, _id, _kept=None: frame)


def _missing_models(ws) -> list[list[str]]:
    return [f["columns"] for f in findings_of(ws) if f["check_id"] == "missing_model"]


def _snapshot(ws) -> dict:
    with bound_workspace(ws):
        return build_snapshot(ws).model_dump(mode="json", by_alias=True)


def test_the_prelude_publishes_the_findings_of_the_screening(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    found = _snapshot(ws)["findings"]
    assert {"little_mcar", "missing_model"} <= {f["check_id"] for f in found}
    model = next(f for f in found if f["check_id"] == "missing_model" and f["columns"][0] == "w")
    assert model["id"] == screen.finding_id("missing_model", model["columns"], "missing_auc")
    assert model["category"] == "completeness" and model["severity"] == "major"
    assert model["statistic"]["name"] == "missing_auc"


def test_a_column_whose_missing_rows_others_tell_apart_is_also_an_anomaly(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    anomalies = {a["id"]: a for a in ws.get("anomalies")}
    note = next(a for a in anomalies.values() if a["id"].startswith("missing:w:by:"))
    assert note["kind"] == "structured_missingness" and note["columns"][0] == "w"
    assert note["text"].strip()
    assert note["id"] not in {f["id"] for f in findings_of(ws)}


def test_knowing_the_outcome_takes_its_values_out_of_the_checks_between_columns(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    assert any(c[0] == "z" and "y" in c for c in _missing_models(ws))  # it read y as a measurement
    assert any(a["id"] == "missing:z:by:y" for a in ws.get("anomalies"))
    _with_question(ws)
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    assert not [c for c in _missing_models(ws) if "y" in c[1:]]
    assert any(c[0] == "w" and "x" in c for c in _missing_models(ws))
    assert not any(a["id"] == "missing:z:by:y" for a in ws.get("anomalies"))


@pytest.mark.parametrize(("column", "changes"), [("y", False), ("x", True)])
def test_shuffling_the_outcome_changes_no_finding_and_shuffling_a_column_does(
    tmp_path, monkeypatch, column, changes
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    before = findings_of(ws)
    shuffled = frame.assign(**{column: np.random.default_rng(5).permutation(frame[column])})
    _serving(monkeypatch, shuffled)
    # a table with other cells has another hash: that is what makes a refresh read it again
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "hash": "the shuffled table"})
    screen.refresh(ctx, ws)
    assert (findings_of(ws) != before) is changes


def test_the_question_map_gives_the_outcomes_and_positivity_of_the_columns_the_table_has(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    _serving(monkeypatch, frame)
    asked = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(calls)
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    screen.refresh(ctx, ws)
    (call,) = asked
    assert call.args["outcomes"] == ["y"]
    assert call.args["positivity"] == [{"exposure": "x", "covariates": ["w"]}]


def test_a_refresh_declares_the_missing_codes_of_the_file_and_of_the_confirmed_recipe_steps(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    card = ws.get("data_card")
    variables = [
        {**v, "missing_values": ["-9"]} if v["name"] == "x" else v for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    step = {"kind": "set_missing_codes", "column": "x", "cites": "code:x:-8", "codes": ["-8"]}
    other = {"kind": "normalise_text", "column": "w", "cites": "text:w", "codes": []}
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "steps": [step, other]})
    _serving(monkeypatch, frame)
    asked = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(calls)
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    screen.refresh(ctx, ws)
    assert asked[0].args["missing_codes"] == {"x": ["-9", "-8"]}


def _screenings(monkeypatch) -> list:
    """The recipe of every screening asked from here on."""
    asked: list = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(recipe for c in calls if c.op == "screening")
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    return asked


def _code_step(code: str = "-8") -> RecipeStep:
    return RecipeStep(kind="set_missing_codes", column="x", cites="code:x", codes=[code])


def test_a_recipe_that_changes_the_table_screens_the_cleaned_table_again(tmp_path, monkeypatch):
    frame = _table()
    frame.loc[:99, "x"] = -8.0
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    asked = _screenings(monkeypatch)
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    assert len(asked) == 1 and [s["kind"] for s in asked[0].steps] == ["set_missing_codes"]


def test_a_recipe_that_changes_no_cell_screens_nothing_again(tmp_path, monkeypatch):
    frame = _table()
    frame.loc[:99, "x"] = -8.0
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    asked = _screenings(monkeypatch)
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    assert derived.store_recipe(ctx, ws, [_code_step(), _code_step()]) is None
    assert asked == []


def test_the_same_table_and_question_are_not_screened_twice(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table())
    _with_question(ws)
    screen.refresh(ctx, ws)
    kept = findings_of(ws)
    asked = _screenings(monkeypatch)
    screen.refresh(ctx, ws)
    assert asked == [] and findings_of(ws) == kept


def test_a_new_outcome_or_a_cleaned_table_is_screened_again(tmp_path, monkeypatch):
    frame = _table()
    frame.loc[:99, "x"] = -8.0
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    screen.refresh(ctx, ws)
    asked = _screenings(monkeypatch)
    put(ws, "outcome", {"column": "z", "question_id": None, "concerns": []})
    screen.refresh(ctx, ws)
    assert len(asked) == 1
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    assert len(asked) == 2


def test_a_screening_that_could_not_run_is_asked_again(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table())
    _with_question(ws)
    real = tables.answered
    monkeypatch.setattr(tables, "answered", lambda *_args: [{"error": WITHHELD}])
    screen.refresh(ctx, ws)
    assert not any(f["id"].startswith(screen.PREFIX) for f in findings_of(ws))
    monkeypatch.setattr(tables, "answered", real)
    asked = _screenings(monkeypatch)
    screen.refresh(ctx, ws)
    assert len(asked) == 1
    assert any(f["id"].startswith(screen.PREFIX) for f in findings_of(ws))


def _split_fails(monkeypatch) -> None:
    def failed(_ctx, _ws):
        raise StepError("RUNNER_OFFLINE", "the local runner is away")

    monkeypatch.setattr(derived, "refresh_split", failed)


_KEPT = ("cleaning_recipe", "pair_complete", "findings", "skipped_checks", "split")


def _coded_table_with_question(tmp_path):
    frame = _table()
    frame.loc[:99, "x"] = -8.0
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    return ctx, ws


def test_a_runner_failure_leaves_the_recipe_and_its_counts_as_they_were(tmp_path, monkeypatch):
    ctx, ws = _coded_table_with_question(tmp_path)
    before = {name: ws.get(name) for name in _KEPT}
    assert not before["cleaning_recipe"]["steps"]
    _split_fails(monkeypatch)
    with pytest.raises(StepError):
        derived.store_recipe(ctx, ws, [_code_step()])
    assert {name: ws.get(name) for name in _KEPT} == before
    monkeypatch.undo()
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    assert ws.get("cleaning_recipe")["steps"]  # positive control: the retry adds the step


def test_an_error_answer_of_the_counts_leaves_the_recipe_as_it_was(tmp_path, monkeypatch):
    ctx, ws = _coded_table_with_question(tmp_path)
    before = {name: ws.get(name) for name in _KEPT}
    failing = {"error": "the recipe cannot be applied (ValueError)"}
    monkeypatch.setitem(ops.OPS, "complete", lambda _frame, _args: failing)
    assert derived.store_recipe(ctx, ws, [_code_step()]) == failing["error"]
    assert {name: ws.get(name) for name in _KEPT} == before


def test_withdrawing_the_last_step_before_a_question_map_leaves_no_counts_of_it(tmp_path):
    frame = _table()
    frame.loc[:99, "x"] = -8.0
    ctx, ws = _prepared(tmp_path, frame)
    assert derived.store_recipe(ctx, ws, [_code_step()]) is None
    assert "x" in ws.get("pair_complete")["columns"]  # positive control: the step was counted
    assert derived.store_recipe(ctx, ws, []) is None
    assert ws.get("pair_complete") is None
    assert derived.cleaned_card(ws)["variables"] == ws.get("data_card")["variables"]


def test_a_failed_split_does_not_keep_the_findings_of_the_old_map(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table())
    meanings(ws)
    asked = _screenings(monkeypatch)
    _split_fails(monkeypatch)
    requirements = [
        {"label": "e", "kind": "exposure", "columns": ["x"], "coverage": "exact"},
        {"label": "o", "kind": "outcome", "columns": ["y"], "coverage": "exact"},
    ]
    asks(ws, "How does x relate to y?")
    with pytest.raises(StepError):
        call(
            ctx,
            ws,
            "map_question",
            question="How does x relate to y?",
            requirements=requirements,
        )
    with pytest.raises(StepError):
        call(ctx, ws, "define_outcome", column="y", question_id=None)
    screen.settle(ctx, ws)  # the first reader once the outcome is chosen
    assert len(asked) == 1


def test_a_failed_split_does_not_keep_the_findings_of_the_old_outcome(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table())
    meanings(ws)
    asked = _screenings(monkeypatch)
    _split_fails(monkeypatch)
    with pytest.raises(StepError):
        call(ctx, ws, "define_outcome", column="y", question_id=None)
    screen.settle(ctx, ws)  # the first reader after the failed call
    assert len(asked) == 1


def test_a_kept_word_is_a_value_for_the_screening(tmp_path):
    frame = pd.DataFrame(
        {
            "x": np.random.default_rng(2).normal(size=1000).round(4),
            "disorder": ["None"] * 600 + ["Insomnia"] * 250 + ["Apnea"] * 150,
        }
    )
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    put(ws, "question_map", [r for r in ws.get("question_map") if r["column"] == "x"])
    screen.refresh(ctx, ws)

    def about_the_word() -> list:
        return [
            f
            for f in findings_of(ws)
            if "disorder" in f["columns"] and f["check_id"] == "value_completeness"
        ]

    assert about_the_word()  # positive control: the word reads as empty cells
    step = RecipeStep(
        kind="keep_word_as_level",
        column="disorder",
        cites="token_as_missing:None",
        codes=["None"],
    )
    assert derived.store_recipe(ctx, ws, [step]) is None
    assert not about_the_word()


@pytest.mark.parametrize("edited", ["categorical", "date", "numeric"])
def test_a_type_the_agent_writes_in_the_dictionary_does_not_change_what_a_refresh_measures(
    tmp_path, monkeypatch, edited
):
    frame = _table().assign(group=np.resize(list("abcd"), 800))
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    changed = "group" if edited == "numeric" else "z"
    rows = [{**r, "type": edited} if r["column"] == changed else r for r in ws.get("dictionary")]
    put(ws, "dictionary", rows)
    _serving(monkeypatch, frame)
    asked = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(calls)
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    screen.refresh(ctx, ws)
    assert asked[0].args["numeric"] == ["x", "y", "z", "w"]
    assert asked[0].args["dates"] == []


def test_an_exposure_that_is_also_an_outcome_is_named_as_not_judged_by_positivity(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    put(ws, "question_map", [*ws.get("question_map"), {"kind": "exposure", "column": "y"}])
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    skipped = [s for s in ws.get(screen.SKIPPED_CHECKS) if s["check_id"] == "positivity"]
    assert {"check_id": "positivity", "columns": ["y"], "reason": "not_measured"} in skipped


def test_a_finding_id_is_the_same_each_time_and_no_column_name_can_forge_another():
    assert screen.finding_id("c", ["a", "b"]) == screen.finding_id("c", ["a", "b"])
    assert screen.finding_id("c", ['a", "b']) != screen.finding_id("c", ["a", "b"])
    assert screen.finding_id("c", ["a"], "floor_share") != screen.finding_id("c", ["a"], "ceiling")
    assert screen.finding_id("c", ["a"]) != screen.finding_id("c", ["a"], "floor_share")


def test_an_anomaly_becomes_a_finding_of_its_id_and_category(tmp_path):
    _, ws = prepared(tmp_path)
    put_anomalies(
        ws,
        [
            {"id": "code:a:1", "kind": "suspect_code", "columns": ["a"], "counts": {"n_rows": 2}},
            {"id": "near_copy:a+b", "kind": "near_copy", "columns": ["a", "b"]},
        ],
    )
    found = {f["id"]: f for f in findings_of(ws)}
    assert found["code:a:1"]["check_id"] == "suspect_code"
    assert found["code:a:1"]["category"] == "conformance"
    assert found["code:a:1"]["counts"] == {"n_rows": None}  # fewer rows than the smallest cell
    assert found["near_copy:a+b"]["category"] == "plausibility"


def test_a_rule_a_model_states_does_not_erase_the_finding_of_a_rule_with_a_source(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    pay = {"kind": "range", "columns": ["Pay"], "params": {"min": 1000, "max": 1_000_000}}
    assert one_check(ctx, ws, source_mark="codebook", quote=stated(ws, 1000, 1_000_000), **pay)[
        "ok"
    ]
    confirmed(ctx, ws, "range:Pay")
    levels = {"kind": "levels", "columns": ["Employment"], "params": {"allowed": ["Employed"]}}
    one_check(ctx, ws, source_mark="model", **levels)
    found = {f["id"]: f for f in findings_of(ws)}
    assert found["check:range:Pay"]["check_id"] == "validity"
    assert found["check:levels:Employment"]["check_id"] == "levels:Employment"


def test_a_check_that_could_not_judge_is_published_with_its_reason(tmp_path):
    frame = pd.DataFrame({name: range(100) for name in ("a", "b")})
    _, ws = _prepared(tmp_path, frame)
    skipped = ws.get(screen.SKIPPED_CHECKS)
    assert {s["check_id"] for s in skipped} >= {"little_mcar"}
    assert set(skipped[0]) == {"check_id", "columns", "reason"}


def test_a_screening_that_found_every_check_applicable_is_an_empty_list_not_none(tmp_path):
    _, ws = prepared(tmp_path)
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    assert ws.get(screen.SKIPPED_CHECKS) == []


def test_a_withheld_answer_leaves_no_finding_of_it(tmp_path, monkeypatch):
    real = tables.answered

    def withheld(run, held, source, calls, recipe=None):
        answers = real(run, held, source, calls, recipe)
        return [
            {"error": WITHHELD} if c.op == "screening" else a
            for c, a in zip(calls, answers, strict=True)
        ]

    monkeypatch.setattr(tables, "answered", withheld)
    _, ws = _prepared(tmp_path, _table())
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]


def _scale(low: float, at_low: int, at_high: int) -> pd.DataFrame:
    """A scale from ``low`` to 10: of 1000 rows ``at_low`` sit at ``low`` and ``at_high`` at 10."""
    rng = np.random.default_rng(3)
    middle = rng.integers(low + 1, 10, 1000 - at_low - at_high).astype(float)
    values = np.concatenate([np.full(at_low, float(low)), np.full(at_high, 10.0), middle])
    return pd.DataFrame({"score": rng.permutation(values), "other": rng.normal(size=1000)})


def _ends(ws) -> list[dict]:
    return [f for f in findings_of(ws) if f["check_id"] == "floor_ceiling"]


def test_a_column_piled_at_both_ends_of_its_scale_gives_one_finding_for_each_end(tmp_path):
    _, ws = _prepared(tmp_path, _scale(1, 200, 250))
    found = _ends(ws)
    assert sorted(f["statistic"]["name"] for f in found) == ["ceiling_share", "floor_share"]
    assert len({f["id"] for f in found}) == 2
    assert len(_snapshot(ws)["findings"]) == len(findings_of(ws))


def test_a_column_piled_at_one_end_of_its_scale_gives_that_end_only_with_a_stable_id(tmp_path):
    _, ws = _prepared(tmp_path, _scale(1, 20, 250))
    (only,) = _ends(ws)
    assert only["statistic"]["name"] == "ceiling_share"
    (tmp_path / "again").mkdir()
    _, again = _prepared(tmp_path / "again", _scale(1, 20, 250), fresh=True)
    assert [f["id"] for f in _ends(again)] == [only["id"]]


def test_a_zero_floor_is_zero_inflation_and_leaves_the_ceiling_alone(tmp_path):
    _, ws = _prepared(tmp_path, _scale(0, 200, 250))
    assert [f["statistic"]["name"] for f in _ends(ws)] == ["ceiling_share"]
    assert any(f["check_id"] == "zero_inflation" for f in findings_of(ws))


def _below_its_scale() -> pd.DataFrame:
    """A scale of 0 to 10 whose answers stop at 8: a quarter of the rows sit on the observed top."""
    rng = np.random.default_rng(3)
    values = np.concatenate([np.full(250, 8.0), rng.integers(1, 8, 750).astype(float)])
    return pd.DataFrame({"score": rng.permutation(values), "other": rng.normal(size=1000)})


@pytest.mark.parametrize(
    ("mark", "piled"), [("model", True), ("codebook", True), ("file", True), ("researcher", False)]
)
def test_only_a_bound_the_researcher_confirmed_sets_the_scale_screened(tmp_path, mark, piled):
    ctx, ws = _prepared(tmp_path, _below_its_scale())
    assert _ends(ws)  # positive control: the observed top holds the pile
    check = {
        "id": "scale",
        "kind": "range",
        "columns": ["score"],
        "params": {"min": 0, "max": 10},
        "source_mark": mark,
        "origin": "proposed",
    }
    put(ws, "data_checks", {"checks": [check], "runs": {}}, Actor.code)
    with bound_workspace(ws):
        screen.refresh(ctx, ws)
    assert bool(_ends(ws)) is piled


def test_a_bound_the_researcher_confirms_changes_the_screening_at_once(tmp_path):
    ctx, ws = _prepared(tmp_path, _below_its_scale())
    assert one_check(
        ctx,
        ws,
        id="scale",
        kind="range",
        columns=["score"],
        params={"min": 0, "max": 10},
        source_mark="model",
    )["ok"]
    assert _ends(ws)  # a bound the assistant named changes nothing
    confirmed(ctx, ws, "scale")
    assert not _ends(ws)


def _screening_skipped(reason: str) -> dict:
    return {"check_id": "screening", "columns": [], "reason": reason}


def _card_gaps(ws) -> list[str]:
    return list(ws.get("data_card")["gaps"])


@pytest.mark.parametrize("error", [WITHHELD, UNKNOWN_COLUMN])
def test_a_screening_that_could_not_run_is_published_as_one_skipped_screening(tmp_path, error):
    _, ws = prepared(tmp_path)
    drift = {
        "check_id": "drift",
        "category": "plausibility",
        "severity": "major",
        "columns": ["a"],
        "counts": {"n_rows": 100},
        "statistic": {"name": "ks_d", "value": 0.3, "p_value": 0.0},
    }
    screen.record(ws, {"screening": {"findings": [drift], "not_applicable": []}})
    assert [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    screen.record(ws, {"error": error})
    assert ws.get(screen.SKIPPED_CHECKS) == [_screening_skipped(error)]
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]


def test_a_screening_that_ran_is_no_skipped_screening_even_when_a_check_broke(tmp_path):
    _, ws = prepared(tmp_path)
    broke = {"check_id": "drift", "columns": [], "reason": "check_failed"}
    screen.record(ws, {"screening": {"findings": [], "not_applicable": [broke]}})
    assert ws.get(screen.SKIPPED_CHECKS) == [broke]


def _withholding(monkeypatch, times: int | None = None) -> None:
    """Withhold the answer of the screening, the first ``times`` times or always."""
    real, left = tables.answered, [times]

    def answered(run, held, source, calls, recipe=None):
        answers = real(run, held, source, calls, recipe)
        out = []
        for asked, answer in zip(calls, answers, strict=True):
            hold = asked.op == "screening" and (left[0] is None or left[0] > 0)
            out.append({"error": WITHHELD} if hold else answer)
        if left[0] is not None and any(c.op == "screening" for c in calls):
            left[0] = max(left[0] - 1, 0)
        return out

    monkeypatch.setattr(tables, "answered", answered)


def test_a_screening_the_prelude_could_not_run_is_skipped_and_gapped_once(tmp_path, monkeypatch):
    _withholding(monkeypatch)
    _, ws = _prepared(tmp_path, _table())
    assert ws.get(screen.SKIPPED_CHECKS) == [_screening_skipped(WITHHELD)]
    (gap,) = [g for g in _card_gaps(ws) if "creening" in g]
    assert gap.startswith("The screening could not run") and WITHHELD in gap


def test_a_screening_the_prelude_ran_leaves_no_gap_of_the_screening(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    assert not [g for g in _card_gaps(ws) if "could not run" in g]


def test_a_refresh_that_could_not_run_says_so_and_the_next_one_that_runs_clears_it(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    _serving(monkeypatch, frame)
    _withholding(monkeypatch, times=1)
    screen.refresh(ctx, ws)
    assert ws.get(screen.SKIPPED_CHECKS) == [_screening_skipped(WITHHELD)]
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    (gap,) = [g for g in _card_gaps(ws) if "could not run" in g]
    assert gap.startswith("The screening could not run")
    screen.refresh(ctx, ws)
    assert "screening" not in {s["check_id"] for s in ws.get(screen.SKIPPED_CHECKS)}
    assert not [g for g in _card_gaps(ws) if "could not run" in g]
    assert [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]


def _runner_answering_screening_with(ctx, result: JobResult) -> None:
    """The runner of ``ctx`` fails the jobs that ask for a screening and answers the others."""
    real = ctx.jobs

    def jobs(request):
        if request.kind == "table" and any(c.op == "screening" for c in request.table.calls):
            return result
        return real(request)

    ctx.jobs = jobs


def _local(folder):
    primary = _table().to_csv(index=False).encode()
    return prepared(folder, validation=False, primary=primary, local=True)


def _reads_outcome_as_predictor(ws) -> bool:
    return any(c[0] == "z" and "y" in c for c in _missing_models(ws))


def test_a_runner_the_firewall_stopped_leaves_no_finding_that_read_the_outcome(tmp_path):
    ctx, ws = _local(tmp_path)
    assert _reads_outcome_as_predictor(ws)  # the prelude did not know the outcome yet
    _with_question(ws)
    stopped = JobResult(
        status="failed_technical", error="FirewallError in firewall", runner_version="0-test"
    )
    _runner_answering_screening_with(ctx, stopped)
    screen.refresh(ctx, ws)  # no StepError: the stage goes on
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    assert not any(a["id"].startswith("missing:") for a in ws.get("anomalies"))
    (skipped,) = ws.get(screen.SKIPPED_CHECKS)
    assert skipped["check_id"] == "screening" and skipped["columns"] == []
    assert "could not compute" in skipped["reason"]
    assert any(g.startswith("The screening could not run") for g in _card_gaps(ws))


def test_a_runner_that_answers_again_gives_back_the_findings_and_takes_the_skip_away(tmp_path):
    ctx, ws = _local(tmp_path)
    _with_question(ws)
    real = ctx.jobs
    stopped = JobResult(
        status="failed_technical", error="FirewallError in firewall", runner_version="0-test"
    )
    _runner_answering_screening_with(ctx, stopped)
    screen.refresh(ctx, ws)
    ctx.jobs = real
    screen.refresh(ctx, ws)
    assert [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    assert "screening" not in {s["check_id"] for s in ws.get(screen.SKIPPED_CHECKS)}
    assert not _reads_outcome_as_predictor(ws)


@pytest.mark.parametrize(
    ("result", "code"),
    [
        (
            JobResult(status="failed_technical", error="timeout in poll", runner_version="0"),
            "RUNNER_OFFLINE",
        ),
        (JobResult(status="snapshot_changed", runner_version="0"), "DATASET_CHANGED"),
    ],
    ids=["offline", "file_changed"],
)
def test_a_runner_that_is_away_or_has_another_file_still_stops_the_step(tmp_path, result, code):
    ctx, ws = _local(tmp_path)
    assert _reads_outcome_as_predictor(ws)  # the prelude did not know the outcome yet
    _with_question(ws)
    _runner_answering_screening_with(ctx, result)
    with pytest.raises(StepError) as stopped:
        screen.refresh(ctx, ws)
    assert stopped.value.code == code
    # the question is stored, so no finding that read the outcome as a measurement stands
    assert not [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    (skipped,) = ws.get(screen.SKIPPED_CHECKS)
    assert skipped["check_id"] == "screening" and skipped["columns"] == []
    assert any(g.startswith("The screening could not run") for g in _card_gaps(ws))


def test_a_refresh_puts_the_gap_of_a_check_that_broke_and_takes_an_older_one_away(tmp_path):
    _, ws = prepared(tmp_path)
    broke = {"check_id": "positivity", "columns": ["x"], "reason": "check_failed"}
    screen.record(ws, {"screening": {"findings": [], "not_applicable": [broke]}})
    (gap,) = [g for g in _card_gaps(ws) if g.startswith("The screening check")]
    assert "positivity" in gap and "check_failed" in gap
    estimated = {"check_id": "little_mcar", "columns": ["a"], "reason": "not_estimable"}
    screen.record(ws, {"screening": {"findings": [], "not_applicable": [estimated]}})
    (gap,) = [g for g in _card_gaps(ws) if g.startswith("The screening check")]
    assert "little_mcar" in gap
    screen.record(ws, {"screening": {"findings": [], "not_applicable": []}})
    assert not [g for g in _card_gaps(ws) if g.startswith("The screening check")]


MEASUREMENT_ANOMALIES = {"near_copy", "scale_shift", "unit_break", "mixed_unit"}


def _uncompared(ws) -> list[dict]:
    return [s for s in ws.get(screen.SKIPPED_CHECKS) if s["check_id"] in MEASUREMENT_ANOMALIES]


def test_the_numeric_columns_past_the_compared_ones_are_named_and_a_refresh_keeps_them(
    tmp_path, monkeypatch
):
    frame = _table()
    ctx, ws = prepared(
        tmp_path,
        validation=False,
        primary=frame.to_csv(index=False).encode(),
        settings={"numeric_compare_max": 2},
    )
    found = _uncompared(ws)
    assert {s["check_id"] for s in found} == MEASUREMENT_ANOMALIES
    assert all(s["columns"] == ["z", "w"] for s in found)
    _with_question(ws)
    _serving(monkeypatch, frame)
    screen.refresh(ctx, ws)
    assert _uncompared(ws) == found


def test_a_table_too_short_for_the_anomalies_of_measurement_names_every_numeric_column(tmp_path):
    _, ws = _prepared(tmp_path, _table().iloc[:25])
    assert {tuple(s["columns"]) for s in _uncompared(ws)} == {("x", "y", "z", "w")}
    (tmp_path / "long").mkdir()
    _, long = _prepared(tmp_path / "long", _table(), fresh=True)
    assert _uncompared(long) == []  # positive control: a table long enough names none


def _money_by_currency() -> bytes:
    """An amount whose typical value is 50 in two currencies, 600 in one and 20000 in another."""
    rng = np.random.default_rng(3)
    typical = {"USD": 50, "EUR": 45, "INR": 600, "KRW": 20000}
    currency = rng.choice(list(typical), 600)
    amount = np.array([typical[c] for c in currency]) * rng.lognormal(0, 0.4, 600)
    return pd.DataFrame({"Amount": amount, "Currency": currency}).to_csv(index=False).encode()


def test_the_ratio_of_the_settings_decides_when_an_amount_may_be_in_many_units(tmp_path):
    primary = _money_by_currency()
    _, ws = prepared(tmp_path, validation=False, primary=primary)
    (found,) = [a for a in ws.get("anomalies") if a["kind"] == "mixed_unit"]
    assert found["columns"] == ["Amount", "Currency"] and found["ratio"] > 100
    (tmp_path / "strict").mkdir()
    _, strict = prepared(
        tmp_path / "strict",
        validation=False,
        primary=primary,
        settings={"mixed_unit_ratio": found["ratio"] * 2},
    )
    assert not [a for a in strict.get("anomalies") if a["kind"] == "mixed_unit"]


def test_a_small_count_of_changed_text_cells_is_hidden_in_the_anomaly(tmp_path):
    frame = _table().assign(label=["plain"] * 798 + ["curly’s", "odd space"])
    _, ws = _prepared(tmp_path, frame)
    (variant,) = [a for a in ws.get("anomalies") if a["kind"] == "text_variants"]
    assert variant["counts"] == {"n_changed": None}
    (tmp_path / "many").mkdir()
    many = _table().assign(label=["plain"] * 790 + ["curly’s"] * 10)
    _, shown = _prepared(tmp_path / "many", many, fresh=True)
    (variant,) = [a for a in shown.get("anomalies") if a["kind"] == "text_variants"]
    assert variant["counts"] == {"n_changed": 10}  # positive control: a count of min_cell shows


def test_the_card_records_only_a_check_that_broke():
    skipped = [
        {"check_id": "drift", "columns": [], "reason": "check_failed"},
        {"check_id": "little_mcar", "columns": ["a"], "reason": "no_missing_pattern"},
    ]
    (gap,) = screen.card_gaps({"screening": {"not_applicable": skipped}})
    assert "drift" in gap and "check_failed" in gap
    (gap,) = screen.card_gaps({"error": WITHHELD})  # a screening that could not run is no clean one
    assert gap.startswith("The screening could not run") and WITHHELD in gap


def _question_args() -> dict:
    return {
        "question": "Does x relate to y?",
        "requirements": [
            {"label": "exposure", "kind": "exposure", "columns": ["x"], "coverage": "exact"},
            {"label": "outcome", "kind": "outcome", "columns": ["y"], "coverage": "exact"},
        ],
    }


def test_mapping_the_question_and_defining_the_outcome_screen_the_table_once(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table(), fresh=True)
    meanings(ws)
    asked = _screenings(monkeypatch)
    call(ctx, ws, "map_question", **_question_args())
    call(ctx, ws, "define_outcome", column="y")
    assert asked == []  # nothing was read yet: the screening waits for a reader
    screen.settle(ctx, ws)
    screen.settle(ctx, ws)
    assert len(asked) == 1
    assert ws.get(screen.SCREENED_INPUTS) is not None and not screen.is_due(ws)


def test_a_reader_after_the_deferring_calls_finds_the_findings_of_the_final_question(
    tmp_path, monkeypatch
):
    (tmp_path / "eager").mkdir()
    (tmp_path / "lazy").mkdir()
    eager_ctx, eager = _prepared(tmp_path / "eager", _table(), fresh=True)
    meanings(eager)
    call(eager_ctx, eager, "map_question", **_question_args())
    call(eager_ctx, eager, "define_outcome", column="y")
    screen.settle(eager_ctx, eager)
    ctx, ws = _prepared(tmp_path / "lazy", _table(), fresh=True)
    meanings(ws)
    call(ctx, ws, "map_question", **_question_args())
    call(ctx, ws, "define_outcome", column="y")
    screen.settle(ctx, ws)  # what the first reader after the two calls does
    assert findings_of(ws) == findings_of(eager)
    assert ws.get(screen.SKIPPED_CHECKS) == eager.get(screen.SKIPPED_CHECKS)


def test_a_question_with_no_chosen_outcome_waits_for_it_before_the_screening(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table(), fresh=True)
    meanings(ws)
    asked = _screenings(monkeypatch)
    call(ctx, ws, "map_question", **_question_args())
    screen.settle(ctx, ws)  # what a tool or the check of the contract runs first
    assert asked == []
    assert screen.is_due(ws)
    call(ctx, ws, "define_outcome", column="y")
    screen.settle(ctx, ws)
    assert len(asked) == 1


def test_a_screening_left_due_by_a_stop_is_done_when_the_next_step_starts(tmp_path):
    ctx, ws = _prepared(tmp_path, _table(), fresh=True)
    meanings(ws)
    call(ctx, ws, "map_question", **_question_args())
    call(ctx, ws, "define_outcome", column="y")
    assert screen.is_due(ws)
    screen.settle(ctx, ws)  # what the check of the contract runs first
    assert not screen.is_due(ws)
    assert any(f["id"].startswith(screen.PREFIX) for f in findings_of(ws))


def _mapped(ctx, ws, exposure: str = "x", *more: dict) -> None:
    args = _question_args()
    args["requirements"][0]["columns"] = [exposure]
    args["requirements"] += list(more)
    assert "error" not in call(ctx, ws, "map_question", **args)


def test_a_screening_of_the_same_inputs_is_not_done_again(tmp_path, monkeypatch):
    ctx, ws = _prepared(tmp_path, _table(), fresh=True)
    meanings(ws)
    asked = _screenings(monkeypatch)
    _mapped(ctx, ws)
    call(ctx, ws, "define_outcome", column="y")
    screen.settle(ctx, ws)
    found = findings_of(ws)
    _mapped(ctx, ws)  # the same question again
    assert screen.is_due(ws)
    screen.settle(ctx, ws)
    assert len(asked) == 1 and not screen.is_due(ws) and findings_of(ws) == found
    # a column that only says who the question is about is a filter: it screens nothing
    _mapped(
        ctx, ws, "x", {"label": "who", "kind": "population", "columns": ["w"], "coverage": "proxy"}
    )
    assert [r["column"] for r in ws.get("question_map") if r["kind"] == "population"] == ["w"]
    screen.settle(ctx, ws)
    assert len(asked) == 1
    _mapped(ctx, ws, "z")  # control: another exposure is screened again
    screen.settle(ctx, ws)
    assert len(asked) == 2


def test_the_screening_of_a_question_reads_the_outcome_among_the_exploration_rows_only(
    tmp_path, monkeypatch
):
    frame = _table()
    _serving(monkeypatch, frame)
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    derived.refresh_split_and_findings(ctx, ws)
    stored = ws.get("split")
    call = screen.screening_call(ctx.settings, ["x", "y"], [], [], {}, ["y"], rows=None)
    assert call.args["rows"] is None
    held = screen.exploration_rows(ws)
    assert held is not None
    assert held["fractions"] == stored["fractions"]
    assert held["unit_column"] == stored.get("unit_column")
    assert held["outcomes"] == ["y"] and held["parts"] == ["exploration"]


def test_the_screening_has_no_split_to_read_while_none_is_stored(tmp_path):
    _, ws = _prepared(tmp_path, _table())
    assert screen.exploration_rows(ws) is None


def test_the_data_card_opens_with_the_findings_that_matter_most(tmp_path):
    from logos_dataset.handoff import build_data_card_markdown

    _, ws = _prepared(tmp_path, _table())
    with bound_workspace(ws):
        text = build_data_card_markdown(ws)
    found = _snapshot(ws)["findings"]
    assert found and "## What to know first" in text
    opening = text.split("## What to know first", 1)[1].split("\n## ", 1)[0]
    listed = [line for line in opening.splitlines() if line.startswith("- ")]
    assert 1 <= len(listed) <= 5  # the setting top_findings, 5 by default
    assert all(any(f["id"] in line for f in found) for line in listed)  # each traces to a finding


def test_the_exploration_rows_are_those_of_the_stored_split_whatever_the_outcomes_now_declared(
    tmp_path, monkeypatch
):
    from logos_tables.masks import as_missing
    from logos_tables.ops import stored as stored_table
    from logos_tables.split import mask_digest, split_labels

    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {name: rng.integers(0, 6, size=400) for name in ["x", "z", "w", *"abcdefghij"]}
    )
    twin = base.copy()
    frame = pd.concat(
        [base.assign(y=rng.integers(0, 6, size=400)), twin.assign(y=rng.integers(0, 6, size=400))]
    )
    frame = frame.reset_index(drop=True)  # every row has a copy that differs only in the outcome
    _serving(monkeypatch, frame)
    ctx, ws = _prepared(tmp_path, frame)
    _with_question(ws)
    put(ws, "repeated_units", [])  # no column holds a unit: the copies are told by their values
    derived.refresh_split_and_findings(ctx, ws)
    stored = ws.get("split")
    assert stored["outcomes"] == ["y"] and stored["unit_column"] is None

    drawn_over = as_missing(stored_table(frame))  # the table as the operations read it

    def digest(outcomes):
        rows = screen.exploration_rows(ws)
        labels = split_labels(
            len(frame),
            rows["seed_sha256"],
            rows["fractions"],
            None if rows["unit_column"] is None else drawn_over[rows["unit_column"]],
            drawn_over,
            outcomes,
        )
        return mask_digest(labels)

    held = screen.exploration_rows(ws)
    assert held["outcomes"] == stored["outcomes"]
    assert digest(held["outcomes"]) == stored["mask_digest"]
    # control: a list that is not the stored one draws other rows, so the test can tell
    assert digest([]) != stored["mask_digest"]
    put(ws, "question_map", [{"kind": "exposure", "column": "x"}])  # the question now declares none
    assert screen.exploration_rows(ws)["outcomes"] == ["y"]


def test_the_prelude_screening_runs_beside_the_description_and_is_recorded_after_it(tmp_path):
    import threading

    ctx, ws = _prepared(tmp_path, _table())
    answer = {"screening": {"findings": [], "not_applicable": []}}
    release, started = threading.Event(), threading.Event()

    def slow_screening() -> dict:
        started.set()
        assert release.wait(5)
        return answer

    screen.start_background(ws, slow_screening)
    assert started.wait(5)  # the screening is running ...
    recorded: list[str] = []
    real = screen.record
    screen.record = lambda w, a: recorded.append("recorded") or real(w, a)  # type: ignore[assignment]
    try:
        # ... while the description of the columns runs: settle leaves it alone
        screen.settle(ctx, ws, may_wait=True)
        assert recorded == [] and ws.get(screen.BACKGROUND_PENDING) is True
        release.set()
        screen._BACKGROUND[screen._slot(ws)].result(5)
        screen.settle(ctx, ws, may_wait=True)  # it is done: recorded without waiting
        assert recorded == ["recorded"] and ws.get(screen.BACKGROUND_PENDING) is False
    finally:
        screen.record = real  # type: ignore[assignment]


def test_a_settle_that_may_not_wait_joins_the_screening_and_a_restart_screens_again(tmp_path):
    ctx, ws = _prepared(tmp_path, _table())
    screen.start_background(ws, lambda: {"screening": {"findings": [], "not_applicable": []}})
    screen.settle(ctx, ws)  # no description is running: it waits for the screening and records it
    assert ws.get(screen.BACKGROUND_PENDING) is False and not findings_of(ws)
    # a process that restarted lost the thread but kept the object: screened again, not forgotten
    put(ws, screen.BACKGROUND_PENDING, True)
    screen._BACKGROUND.pop(screen._slot(ws), None)
    screen.settle(ctx, ws)
    assert ws.get(screen.BACKGROUND_PENDING) is False


def test_a_screening_thread_that_ended_in_an_error_is_screened_again_and_not_forgotten(
    tmp_path, monkeypatch
):
    ctx, ws = _prepared(tmp_path, _table())

    def paused() -> dict:
        raise RunInterrupted("the run was paused while the screening ran")

    screen.start_background(ws, paused)
    screen._BACKGROUND[screen._slot(ws)].exception(5)
    again: list[str] = []
    monkeypatch.setattr(screen, "refresh", lambda c, w: again.append("screened"))
    screen.settle(ctx, ws)
    assert again == ["screened"] and ws.get(screen.BACKGROUND_PENDING) is False

    # a screening that fails again keeps the mark, so the next settle tries once more
    def broken(c, w):
        raise RuntimeError("the runner failed")

    put(ws, screen.BACKGROUND_PENDING, True)
    monkeypatch.setattr(screen, "refresh", broken)
    with pytest.raises(RuntimeError):
        screen.settle(ctx, ws)
    assert ws.get(screen.BACKGROUND_PENDING) is True


def test_a_run_never_joins_the_screening_thread_of_another_run(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ctx, ws = _prepared(tmp_path / "a", _table())
    other_ctx, other = _prepared(tmp_path / "b", _table())
    assert screen._slot(ws) != screen._slot(other)
    screen.start_background(ws, lambda: {"screening": {"findings": [], "not_applicable": []}})
    screen._BACKGROUND[screen._slot(ws)].result(5)
    recorded: list[str] = []
    monkeypatch.setattr(screen, "record", lambda w, a: recorded.append("other run's answer"))
    monkeypatch.setattr(screen, "refresh", lambda c, w: recorded.append("own screening"))
    put(other, screen.BACKGROUND_PENDING, True)  # the other run restarted with the mark set
    screen.settle(other_ctx, other)
    assert recorded == ["own screening"]
    screen._BACKGROUND.pop(screen._slot(ws), None)


def test_the_settle_of_the_stage_leaves_the_screening_running_only_while_columns_are_undescribed(
    tmp_path, monkeypatch
):
    import threading

    from logos_dataset import mapping

    ctx, ws = _prepared(tmp_path, _table())
    release = threading.Event()
    screen.start_background(
        ws, lambda: release.wait(5) and {"screening": {"findings": [], "not_applicable": []}}
    )
    monkeypatch.setattr(mapping, "dictionary_call", lambda w: ("describe_columns", None))
    mapping.SCREENING.compute(
        ctx, ws
    )  # the first description is still due: the screening runs beside it
    assert ws.get(screen.BACKGROUND_PENDING) is True
    release.set()
    monkeypatch.setattr(mapping, "dictionary_call", lambda w: None)
    mapping.SCREENING.compute(ctx, ws)  # described: every later reader gets the findings
    assert ws.get(screen.BACKGROUND_PENDING) is False
