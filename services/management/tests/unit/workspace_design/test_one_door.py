"""One door for a column: what only a comparison beside the main one takes into account is named,
and how unlike the groups are is read only where no result can show in it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from logos_design import fill
from logos_design.brief import brief
from logos_design.fill import Aggregates
from logos_design.model import ColumnFact, DataFacts, Decisions, QuestionFacts, Sealed

from management.workspace.design import aggregates, toolkit

RUN = Path(__file__).parents[2] / "fixtures" / "real_runs" / "severity_only_beside.json"
COLUMNS = ("hospdead", "early_palliative", "age", "sex", "dzgroup", "sps", "meanbp", "name", "d30")


def _decisions(**changes) -> Decisions:
    """The plan of run 1227-111646-1bcd as the assistant left it."""
    (kept,) = json.loads(RUN.read_text(encoding="utf-8"))["records"]
    return Decisions.model_validate({**kept["payload"]["decisions"], **changes})


def _plan(decisions: Decisions, counted: Aggregates | None = None, **facts):
    data = DataFacts(
        handoff_schema_version="1.3", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=400, outcome="hospdead",
        outcome_kind="binary", positive_class="1", readiness="confirmation", published=True,
        columns=[ColumnFact(name=n, forbidden=n == "d30") for n in COLUMNS], **facts,
    )  # fmt: skip
    question = QuestionFacts(object_id="q", version=1, status="approved", text="Does it differ?",
                             question_type="compare_groups", looked="before")  # fmt: skip
    return fill(question, data, decisions, aggregates=counted).protocol


def _rows() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    early = np.arange(400) % 2 == 0
    return pd.DataFrame({
        "hospdead": rng.integers(0, 2, 400), "age": rng.normal(60, 10, 400),
        "early_palliative": np.where(early, "early", "usual"), "sex": rng.choice(["f", "m"], 400),
        "dzgroup": rng.choice(["a", "b", "c"], 400), "sps": rng.normal(25, 8, 400) + 8 * early,
        "meanbp": rng.normal(80, 20, 400) - 10 * early, "name": [f"p{i}" for i in range(400)],
        "d30": early.astype(int),
    })  # fmt: skip


def _counted(protocol, whole=None, explore=None, kept=(frozenset(), frozenset())) -> Aggregates:
    whole = _rows() if whole is None else whole
    found = aggregates._compute(whole, whole if explore is None else explore, protocol, kept)
    return Aggregates(balance=found["balance"], missing=found["missing"])


def test_the_severity_named_only_by_a_side_comparison_is_told_and_shown():
    p = _plan(_decisions())
    p = _plan(_decisions(), _counted(p))
    said = toolkit._adjustment(p)
    assert said["held_equal"] == ["age", "sex", "dzgroup"]
    assert toolkit._effect(p) == {"only_beside": ["sps"]}
    most = said["most_unlike"][0]
    assert (most["column"], most["held"], most["timing"]) == ("sps", "beside", "open")
    assert abs(most["standardized_difference"]) > 0.7
    # the person and the reviewer read it in the plan itself
    assert any("Only beside the main comparison: sps" in x for x in p.limits)
    page = {s["id"]: json.dumps(s) for s in brief(p)["sections"]}
    assert "Only beside the main comparison: sps" in page["does"] and "sps" in page["balance"]
    (side,) = [f for f in p.forks if f.source == "rival"]
    assert (side.id, side.name) == ("rival:4", "Also holding sps equal")


def test_a_plan_that_holds_nothing_says_so_by_the_same_rule():
    crude = _plan(_decisions(variables=[], rival_checks=[]))
    said = toolkit._adjustment(crude)
    assert not toolkit._effect(crude) and "holds no column equal" in said["what_that_means"]
    assert any("holds no column equal" in x for x in crude.limits)


def test_a_column_answered_after_the_groups_is_never_held_whatever_its_imbalance():
    answers = _decisions().model_dump(mode="json")["variables"]
    late = {"column": "sps", "before": "no", "changed_by_exposure": "unknown",
            "changed_by_outcome": "unknown"}  # fmt: skip
    p = _plan(_decisions(variables=[*answers, late]))
    p = _plan(p.decisions, _counted(p))
    assert p.balance.rows[0].column == "sps" and p.balance.rows[0].held == "out"
    said = toolkit._adjustment(p)
    assert "sps" not in said["held_equal"]
    # its check still holds it, against the answer: said, and not as a difference at the start
    assert p.only_beside == ["sps"] and "at the start" not in said["what_that_means"]


def test_the_balance_leaves_out_what_it_may_not_read():
    rows = _rows()
    sealed = Sealed(method="random", rows=200)
    p = _plan(_decisions(), sealed=sealed)
    assert p.strategy.part == "sealed_part"
    # the sealed rows differ wildly: nothing of it shows
    rows.loc[200:, "age"] += 1000 * (rows["early_palliative"][200:] == "early")
    kept = frozenset({"name"}), frozenset({"name", "sex"})
    found = _counted(p, rows, rows.iloc[:200], kept).balance
    assert set(found) == {"age", "sex", "dzgroup", "sps", "meanbp"}
    assert abs(found["age"]["smd"]) < 0.5
    assert found["sex"]["a"] == found["sex"]["b"] == ""  # nobody read its name: the size alone


def test_with_no_row_kept_unread_the_balance_reads_only_what_the_plan_names():
    rows = _rows()
    control = {"rival": "Sicker at entry", "kind": "negative_control_outcome", "column": "meanbp"}
    checks = _decisions().model_dump(mode="json")["rival_checks"]
    late = {"column": "name", "before": "unknown", "changed_by_exposure": "unknown"}
    answers = _decisions().model_dump(mode="json")["variables"]
    p = _plan(_decisions(rival_checks=[*checks, control], variables=[*answers, late]))
    assert p.strategy.part == "blind_all_rows"
    # `name` is the outcome of another plan of the family: left out though this one names it
    mine, other = (SimpleNamespace(family_key="f", input=None, decisions=None,
                                   data=SimpleNamespace(outcome=o))
                   for o in ("hospdead", "name"))  # fmt: skip
    results = aggregates._outcomes(mine, [mine, other])
    found = _counted(p, rows, rows, (results, frozenset())).balance
    assert set(found) == {"age", "sex", "dzgroup", "sps"}


def test_a_prediction_study_is_told_of_no_column_beside_its_main_number():
    data = DataFacts(
        handoff_schema_version="1.3", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=4000, outcome="hospdead",
        outcome_kind="binary", positive_class="1", readiness="exploration", published=True,
        columns=[ColumnFact(name=n) for n in ("hospdead", "age", "sps")],
    )  # fmt: skip
    question = QuestionFacts(object_id="q", version=1, status="approved", text="Who dies?",
                             question_type="predict")  # fmt: skip
    check = {"rival": "Older", "kind": "adjust_for", "column": "age"}
    p = fill(question, data, Decisions(
        level="exploration", outcome="hospdead", primary_metric="average_precision",
        rival_checks=[check],
    )).protocol  # fmt: skip
    assert "age" in p.features and p.only_beside == []


def test_a_column_that_is_the_group_reads_as_wholly_unlike():
    a, b = pd.Series([1.0] * 5), pd.Series([0.0] * 5)
    assert aggregates._standardized_mean_difference(a, b)[0] > 1.5
    assert abs(aggregates._standardized_mean_difference(a.map(str), b.map(str))[0]) > 1.5
