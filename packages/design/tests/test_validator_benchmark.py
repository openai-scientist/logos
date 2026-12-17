"""The fourteen planted errors of the ED Workspace validator benchmark."""

from dataclasses import replace

import pytest

from logos_design import fill
from logos_design.check import alignment, leakage
from logos_design.model import Deviation, LookFact
from logos_design.phases import Member, Progress, rows
from logos_design.standard import load
from tests.fixtures import bank_data, bank_decisions, bank_question

CASES = (
    "prefit", "outer_tuning", "random_time", "split_unit", "post_event",
    "rare_accuracy", "naive_t", "unadjusted", "agent_sesoi", "looked_confirmation",
    "run_mismatch", "missing_rival", "missing_signal", "critic_miss",
)  # fmt: skip


def _plan(**kwargs):
    return fill(
        kwargs.get("question", bank_question()),
        kwargs.get("data", bank_data(sealed=None)),
        kwargs.get("decisions", bank_decisions(level="exploration")),
        deviations=kwargs.get("deviations", []),
    )


def _caught(case):
    p = _plan().protocol
    standard = load()
    config = next(c for c in p.matrix if "smote" in c.steps)
    record = {
        "id": config.id, "seed": 3, "unfitted": True, "columns": p.features,
        "structure": [
            {"path": "root", "class": "RandomizedSearchCV", "params": {"cv": "TimeSeriesSplit"}},
            {"path": "root/estimator", "class": "InFoldSMOTE", "params": {}},
        ],
    }  # fmt: skip
    if case in ("prefit", "outer_tuning", "run_mismatch"):
        if case == "prefit":
            record["unfitted"] = False
            expected = "outside the training fold"
        elif case == "outer_tuning":
            record["structure"][0]["params"]["cv"] = "KFold"
            expected = "inner search splits"
        else:
            record["structure"].pop()
            expected = "resamples with SMOTE"
        return any(
            expected in issue.message for issue in alignment(p, {"configs": [record]}, standard)
        )
    if case in ("random_time", "split_unit", "critic_miss"):
        split = {"test": 20, "overlap": 0, "train_before_test": True, "units_on_both_sides": 0}
        if case == "random_time":
            split["train_before_test"] = False
            expected = "L3.1"
        elif case == "split_unit":
            p = p.model_copy(
                update={
                    "validation": p.validation.model_copy(
                        update={"group_by": ["unit"]},
                    )
                }
            )
            split["units_on_both_sides"] = 1
            expected = "L3.2"
        else:
            # The critic reported no items. Code still finds a scoring row used for training.
            split["overlap"] = 1
            expected = "L1.1"
        checks = leakage(p, {"splits": [split], "configs": [record]}, standard, [])
        return any(item.code == expected and item.status == "fail" for item in checks)
    if case in ("post_event", "rare_accuracy"):
        decisions = (
            bank_decisions(features=["age", "duration"])
            if case == "post_event"
            else bank_decisions(primary_metric="accuracy")
        )
        expected = "EX-ED-04" if case == "post_event" else "EX-ED-05"
        return any(i.code == expected and i.blocking for i in _plan(decisions=decisions).problems)
    if case in ("naive_t", "unadjusted"):
        field, value = (
            ("analysis.test", "plain_t") if case == "naive_t" else ("analysis.multiplicity", "none")
        )
        current = getattr(p.analysis, field.split(".")[1])
        if case == "unadjusted" and current == "none":
            # Confirmation is the claim that requires family-wise control.
            p = fill(bank_question(), bank_data(), bank_decisions()).protocol
            current = p.analysis.multiplicity
        d = Deviation(
            field=field,
            standard_value=current,
            value=value,
            reason="The planted analysis does not account for dependent comparisons.",
        )
        return any(
            i.code in ("EX-ED-19", "EX-ED-21") and i.blocking
            for i in _plan(deviations=[d]).problems
        )
    if case == "looked_confirmation":
        made = _plan(
            data=bank_data(sealed=None, looks=[LookFact(part="all", columns=["age", "y"])]),
            question=bank_question(looked="after"),
            decisions=bank_decisions(),
        )
        return made.protocol.level == "exploration" and any(i.blocking for i in made.problems)
    if case == "agent_sesoi":
        member = Member("test", p, sesoi_by_researcher=False)
        phase, key = "decision", "sesoi_by_researcher"
    elif case == "missing_rival":
        p = p.model_copy(update={"question": bank_question(rivals=["An omitted competing theory"])})
        member, phase, key = Member("test", p), "robustness", "rivals"
    else:
        question = bank_question(hypothesis={"columns": {"predictors": ["age"]}})
        member = Member("test", p.model_copy(update={"question": question, "features": []}))
        phase, key = "estimand", "signals"
    return rows(Progress((replace(member, sealed=True),)))[phase].criteria[key].state == "fail"


@pytest.mark.parametrize("case", CASES)
def test_validator_catches_planted_error(case):
    assert _caught(case), f"Planted error escaped: {case}"
