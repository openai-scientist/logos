"""One claim function judges a main verdict before the lock and after the unseal: the experiment
design stage reads it on the projected exploration answers of the plan, the execution stage on the
confirmation results. Each row is one case seen in a live run; both entries must give the claim
value, the codes, the next step and the columns a conditional claim turns on that the row
expects."""

from __future__ import annotations

import pytest
from logos_contract.handoff import AnalysisPlan
from logos_execution.report.assessment import assess
from logos_execution.report.judge import claim_inputs, settle_next_step
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.workbench.outlook import claim_of

RULE = {"direction": "> 0", "sesoi": 1.0, "alpha": 0.05, "label": "confirmatory"}
PROGRAM = {"experiment_id": "H1-main", "exposure": ["sessions"]}
COMPUTED = {"state": "computed", "code": None, "reason": None}

# (case, main verdict, comparisons as (kind, column or None for the set, verdict),
#  premises (column -> state), the columns the set comparison adds,
#  expected (value, codes, next step, conditional columns))
CASES = [
    (
        # the plan adjusts on the agent's stated order; taking that column out reads inside the
        # margin: the claim keeps its verdict, names the premise and loses a grade point
        "agent order stands, the comparison that takes it away disagrees",
        "supported",
        [("unconfirmed_timing_column", "reading_need", "trivial")],
        {"reading_need": "standing"},
        [],
        ("supported", ["adjustment_flips"], "write_paper", []),
    ),
    (
        # the plan as locked adjusts for nothing; adding the column nobody placed reads supported
        "no adjustment, an open column moves the answer",
        "equivalent",
        [
            ("unconfirmed_timing_column", "severity", "supported"),
            ("unconfirmed_timing", None, "supported"),
        ],
        {},
        ["severity", "referral"],
        ("conditional", ["timing"], "confirm_order", ["severity", "referral"]),
    ),
    (
        # the adjusted design the agent first proposed: its premise stands and the comparison
        # that adds the open columns agrees
        "agent order stands and the open columns agree",
        "supported",
        [
            ("unconfirmed_timing_column", "severity", "equivalent"),
            ("unconfirmed_timing", None, "supported"),
        ],
        {"severity": "standing"},
        ["referral"],
        ("supported", ["adjustment_flips"], "write_paper", []),
    ),
    (
        "the researcher placed every column",
        "supported",
        [],
        {"severity": "confirmed"},
        [],
        ("supported", [], "write_paper", []),
    ),
]


def _moved(column, added):
    return [column] if column else list(added)


def _design(verdict, comparisons, premises, added):
    rows = [
        {
            "columns": _moved(column, added),
            "verdict": word,
            "experiment_id": f"H1-fork-{column or 'set'}",
            "premise": f"moving {column or 'the set'}",
        }
        for _, column, word in comparisons
    ]
    found = claim_of("H1", verdict, rows, premises, RULE, PROGRAM)
    columns = (found.get("conditional") or {}).get("columns") or []
    return found["value"], found["codes"], found["next_step"], columns


def _execution(verdict, comparisons, premises, added):
    table = interpretation("H1", RULE, RULE["label"])
    forks = [
        {
            "name": f"timing_{column or 'set'}",
            "change": f"moving {column or 'the set'}",
            "comparison": kind,
            **({"column": column} if column else {}),
            "program": {"experiment_id": f"H1-fork-{column or 'set'}"},
        }
        for kind, column, _ in comparisons
    ]
    entry = {
        "forks": forks,
        **({"timing_unconfirmed": list(added)} if added else {}),
        "timing_agent_order": {c: "why" for c, s in premises.items() if s == "standing"},
        "timing_answers": {c: "before" for c, s in premises.items() if s == "confirmed"},
    }
    plan = AnalysisPlan.model_construct(
        hypotheses=[{"id": "H1", "program": PROGRAM, "interpretation": table}],
        robustness={"H1": entry},
    )
    rows = [
        {"experiment_id": f"H1-fork-{column or 'set'}", "verdict": word}
        for _, column, word in comparisons
    ]
    main = {
        "hypothesis_id": "H1",
        "experiment_id": "H1-main",
        "verdict": verdict,
        "flags": [],
        "next_step": next(r["next_step"] for r in table if r["verdict"] == verdict),
    }
    found = assess(COMPUTED, verdict, needs_margin=True, claim=claim_inputs(plan, main, rows))
    settle_next_step(plan, main, rows, [])
    columns = (found.get("conditional") or {}).get("columns") or []
    return found["value"], found["codes"], main["next_step"], columns


@pytest.mark.parametrize(
    ("verdict", "comparisons", "premises", "added", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_the_claim_before_the_lock_and_after_the_unseal_is_one_rule(
    verdict, comparisons, premises, added, expected
):
    value, codes, step, columns = expected
    assert _design(verdict, comparisons, premises, added) == (value, codes, step, columns)
    assert _execution(verdict, comparisons, premises, added) == (value, codes, step, columns)
