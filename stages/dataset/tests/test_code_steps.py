"""A cleaning step the agent writes as code, with a runner that stands in for the sandbox (the
sandbox itself is exercised by the Workspace's tests): its class comes from what it changes, a step
that learns from other rows is caught by the locality test run in the same call, verify builds it
again by running it again (never from the cache) and says it is only rebuildable. Numbers a pattern
or a feature writes must be numbers of what it rests on."""

import pandas as pd
import pytest

from logos_data.objects import Constraint, Step
from logos_dataset.cleaning import LEARNS, Cleaning
from logos_dataset.steps import ROW_KEY, UNAVAILABLE, StepRefused, code_runner
from logos_dataset.verify import CODE_LIMITATION_TEXT, UNTESTED_LIMITATION_TEXT, verify
from tests.bank_like import checked_bank

NINES = "def step(df):\n    df['pdays'] = df['pdays'].mask(df['pdays'] == 999)\n    return df\n"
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


FILL_AND_DROP = """def step(df):
    df['duration'] = df['duration'] - df['duration'].mean()
    return df[df['pdays'] != 3]
"""
FAR_OUT = "def step(df):\n    return df[df['duration'] < df['duration'].quantile(0.95)]\n"
RECENT = "def step(df):\n    return df[df['pdays'] != 3]\n"
COPIES = "def step(df):\n    return df[['job', 'marital', 'campaign']].drop_duplicates()\n"
LAST_OF = "def step(df):\n    return df.drop_duplicates('euribor3m', keep='last')\n"


@pytest.mark.parametrize(
    ("code", "learns", "said"),
    [
        (FILL_AND_DROP, True, "learns_from_other_rows"),
        (FAR_OUT, True, "learns_from_other_rows"),
        (RECENT, False, None),
        (COPIES, False, "drops_copies"),
        (LAST_OF, False, "drops_copies"),
    ],
)
def test_a_code_step_that_drops_rows_is_tested_for_learning_too(bank, code, learns, said):
    """One dropped row let a mean of every row, the sealed ones too, into the table."""
    record, cleaning = bank
    with code_runner(FakeSandbox()):
        step = cleaning.propose_code(code, reason="r", by="agent")
        assert step.step_class == "rows" and step.locality.get("reason") == said
        if learns:
            assert step.state == "in_fold" and cleaning.head().recipe == []
            assert any(c.kind == "learn_in_fold" for c in record.items(Constraint))
            return
        assert cleaning.approve(step.id, "ana").step.state == "approved"
        result = verify(cleaning, cleaning.head())
    assert next(c for c in result.conditions if c["name"] == "steps")["holds"]
    assert not any(x.get("text") == UNTESTED_LIMITATION_TEXT for x in result.limitations)


def test_a_rows_step_approved_before_it_was_tested_is_told_as_a_limitation(bank, monkeypatch):
    _, cleaning = bank
    old = {"local": None, "reason": "rows_step_measured_by_impact"}
    with code_runner(FakeSandbox()):
        with monkeypatch.context() as before:
            real = cleaning._code_run
            before.setattr(cleaning, "_code_run", lambda *a: (real(*a)[0], old))
            cleaning.approve(cleaning.propose_code(FAR_OUT, reason="r", by="agent").id, "ana")
        result = verify(cleaning, cleaning.head())
    assert next(c for c in result.conditions if c["name"] == "steps")["holds"]
    assert any(x.get("text") == UNTESTED_LIMITATION_TEXT for x in result.limitations)
