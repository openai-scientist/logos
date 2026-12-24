"""A cleaning step the agent writes as code, with a runner that stands in for the sandbox (the
sandbox itself is exercised by the Workspace's tests): its class comes from what it changes, a step
that learns from other rows is caught by the locality test run in the same call, verify builds it
again by running it again (never from the cache) and says it is only rebuildable. Numbers a pattern
or a feature writes must be numbers of what it rests on."""

import pandas as pd
import pytest

from logos_data.objects import Constraint, NumberWarning, Run, Step
from logos_dataset.cleaning import LEARNS, Cleaning
from logos_dataset.explore import Exploration
from logos_dataset.steps import ROW_KEY, UNAVAILABLE, StepRefused, code_runner
from logos_dataset.verify import CODE_LIMITATION_TEXT, verify
from tests.bank_like import checked_bank

NINES = "def step(df):\n    df['pdays'] = df['pdays'].mask(df['pdays'] == 999)\n    return df\n"
DROP = "def step(df):\n    return df[df['age'] < 80]\n"
FILL = "def step(df):\n    df['duration'] = df['duration'] - df['duration'].mean()\n    return df\n"
RESET = "def step(df):\n    return df.reset_index(drop=True)\n"


class FakeSandbox:
    """Runs ``step(df)`` in this process on the table and each part, as the sandbox does."""

    def __init__(self) -> None:
        self.runs: list[tuple[int, int]] = []  # rows of the table, parts, per run

    def __call__(self, table: pd.DataFrame, code: str, parts: list[list[int]]) -> list:
        assert table.index.name == ROW_KEY
        assert "y" not in table.columns  # the outcome never reaches the code
        self.runs.append((len(table), len(parts)))
        space: dict = {}
        exec(code, space)  # noqa: S102 - the test's own code
        step = space["step"]
        return [step(table.copy()), *(step(table.loc[p].copy()) for p in parts)]


@pytest.fixture
def bank(tmp_path):
    record, version = checked_bank(tmp_path)
    return record, Cleaning(record, version)


def test_a_value_step_is_local_rebuilds_in_the_sandbox_and_is_only_rebuildable(bank):
    record, cleaning = bank
    sandbox = FakeSandbox()
    with code_runner(sandbox):
        step = cleaning.propose_code(NINES, reason="999 is no number of days", by="agent:critic")
        assert (step.kind, step.step_class, step.columns) == ("code", "value", ["pdays"])
        assert step.proposed_by == "agent:critic"
        assert step.params["code_sha256"] and len(sandbox.runs) == 1
        assert sandbox.runs[0][1] == 5  # the table and the five halves in one run
        seen = cleaning.preview(step.id)
        assert seen["cells_changed"] > 0 and seen["locality"]["local"] is True
        review = cleaning.approve(step.id, "ana")
        assert review.step.state == "approved" and review.constraint is None
        assert len(sandbox.runs) == 1  # the approval and the new version read the kept run
        head = cleaning.head()
        result = verify(cleaning, head)
        rebuild = next(c for c in result.conditions if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_in"] == "sandbox"
    assert rebuild["rebuilt_sha256"] == head.tier2_sha256
    assert len(sandbox.runs) == 2  # verify ran the code again
    assert any(x.get("text") == CODE_LIMITATION_TEXT for x in result.limitations)
    assert "only rebuildable" in CODE_LIMITATION_TEXT


def test_rows_may_be_put_in_order_and_the_sealed_rows_stay_the_same(bank):
    """Bench run 1222-194038-a4d3: a person asked three times for a table in time order."""
    _, cleaning = bank
    by_age = "def step(df):\n    return df.sort_values('age', kind='stable')\n"
    kept = set(cleaning.exploration(cleaning.frame).index)
    with code_runner(FakeSandbox()):
        cleaning.approve(cleaning.propose_code(by_age, reason="order", by="agent").id, "ana")
        table = cleaning.tier2(cleaning.head())
        assert table["age"].is_monotonic_increasing and len(table) == len(cleaning.frame)
        assert set(cleaning.exploration(table).index) == kept
        assert next(c for c in verify(cleaning, cleaning.head()).conditions
                    if c["name"] == "rebuild")["holds"]  # fmt: skip
        with pytest.raises(StepRefused, match="already is as this code leaves it, after"):
            cleaning.propose_code("def step(df):\n    return df\n", reason="r", by="agent")


def test_a_column_that_marks_rows_treats_its_finding_and_makes_no_repeated_row_new(bank):
    """A Diamonds version was "not clean" on two false alarms: the marked conflict read as not
    checked again, and the repeats already explained read as new beside the added column."""
    from logos_data.objects import Finding
    from logos_dataset import verify as checks

    record, cleaning = bank
    conflict = record.append(
        Finding(check="agent:conflict", check_version="agent", kind="cross_rule",
                columns=["age"], status="error", part="all", reads_outcome=False, source="agent",
                reason="agent: sourced", based_on=[cleaning.version.id])
    )  # fmt: skip
    mark = "def step(df):\n    df['odd_age'] = (df['age'] > 60).astype(int)\n    return df\n"
    with code_runner(FakeSandbox()):
        step = cleaning.propose_code(mark, reason="mark", by="agent", findings=[conflict.id])
        assert step.columns == ["odd_age"]
        cleaning.approve(step.id, "ana")
        result = verify(cleaning, cleaning.head())
    found = next(c for c in result.conditions if c["name"] == "findings")
    assert conflict.id in found["treated_by_step"] and found["not_rechecked"] == []

    def repeats(n, *columns):
        return Finding(check="exact_duplicates", check_version="1", kind="exact_duplicates",
                       columns=list(columns), counts={"n_duplicates": n}, status="unknown",
                       part="all", reads_outcome=False, source="library", based_on=["v"])

    before = [repeats(171, "a", "b")]
    assert checks._same_rows(repeats(171, "a", "b", "odd"), before)
    assert not checks._same_rows(repeats(172, "a", "b", "odd"), before)  # more rows repeat now
    assert not checks._same_rows(repeats(171, "a"), before)


def test_a_step_that_drops_rows_is_of_class_rows(bank):
    _, cleaning = bank
    with code_runner(FakeSandbox()):
        step = cleaning.propose_code(DROP, reason="too old", by="agent:assistant")
        assert step.step_class == "rows" and step.locality["local"] is None
        assert cleaning.preview(step.id)["rows_dropped"] > 0


def test_a_step_that_learns_from_other_rows_is_labelled_and_hands_on_a_constraint(bank):
    record, cleaning = bank
    with code_runner(FakeSandbox()):
        step = cleaning.propose_code(FILL, reason="centre", by="agent:assistant")
        assert step.locality["local"] is False
    # it never enters layer 2: handed on to be fitted in each fold, binding
    assert step.state == "in_fold" and step.locality["label"] == LEARNS
    assert step.id not in [e["step"] for e in cleaning.head().recipe]
    (fold,) = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert fold.value["binding"] is True and step.id in fold.based_on


def test_without_a_sandbox_or_with_the_row_key_lost_the_step_is_refused(bank):
    record, cleaning = bank
    never_run = "# never run before, so no kept result\n" + NINES
    with pytest.raises(StepRefused) as none:
        cleaning.propose_code(never_run, reason="r", by="agent")
    assert none.value.reason == UNAVAILABLE
    with code_runner(FakeSandbox()), pytest.raises(StepRefused) as lost:
        cleaning.propose_code(RESET, reason="r", by="agent")
    assert lost.value.reason == "code_row_key"
    with pytest.raises(StepRefused) as no_step:
        cleaning.propose_code("print(1)", reason="r", by="agent")
    assert no_step.value.reason == "no_step_function"
    assert record.count(Step) == 0


def test_numbers_a_pattern_or_a_feature_writes_that_it_rests_on_nothing_are_warned_about(bank):
    record, cleaning = bank
    explore = Exploration(cleaning)
    run = record.append(
        Run(command="python3 x.py", image="logos-sandbox:test", status="ok",
            output={"cluster": {"n": 80, "mean": 61.5}}, sequence=record.count(Run),
            based_on=[cleaning.version.id])
    )  # fmt: skip
    strange = explore.add_pattern(description="a cluster of 95 older clients", run=run.id,
                                  columns=["age"], size=95, by="agent")  # fmt: skip
    kept = explore.add_pattern(description="a cluster of 80 clients, mean age 61.5", run=run.id,
                               columns=["age"], size=80, by="agent")  # fmt: skip
    assert kept.run == run.id
    feature = explore.propose_feature("ratio", "per_call", ["duration", "campaign"],
                                      reason="cuts error by 37%", by="agent")  # fmt: skip
    assert [(w.about, w.numbers) for w in record.items(NumberWarning)] == [
        (strange.id, ["95"]),
        (feature.id, ["37%"]),
    ]


def test_a_step_written_as_code_rests_on_the_evidence_it_cites(bank):
    record, cleaning = bank
    run = record.append(
        Run(command="count", image="i", status="ok", output={"codes": {"n": 9}},
            sequence=record.count(Run), based_on=[cleaning.version.id])
    )  # fmt: skip
    with code_runner(FakeSandbox()):
        bare = cleaning.propose_code(NINES, reason="999", by="agent")
        cited = cleaning.propose_code(NINES, reason="999", by="agent", evidence=[run.id])
    assert (bare.basis, cited.basis) == ("assumption", "evidence")
