"""One claim function judges a main verdict before the lock and after the unseal: the experiment
design stage reads it on the projected exploration answers of the plan, the execution stage on the
confirmation results. Each row is one case seen in a live run; both entries must give the claim
value, the codes, the next step and the columns a conditional claim turns on that the row
expects. The premises are decision records written by the engine's one writer, so a row reads the
status the writer gives an agent's order: standing on a passage of a file, proposed (open) on a
reason alone."""

from __future__ import annotations

import pytest
from logos_analysis.finding import build_findings, premise_states
from logos_analysis.finding import claim_inputs as finding_inputs
from logos_analysis.verdict import judge_claim
from logos_contract.handoff import AnalysisPlan
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    RoleParts,
    RoleReading,
    TimeReading,
    role_of,
    role_subject,
)
from logos_engine.context import Answer
from logos_engine.decisions import record
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.workbench.outlook import claim_of

from logos_execution.report.assessment import assess
from logos_execution.report.judge import claim_inputs, settle_next_step

RULE = {"direction": "> 0", "sesoi": 1.0, "alpha": 0.05, "label": "confirmatory"}
PROGRAM = {"experiment_id": "H1-main", "exposure": ["sessions"]}
COMPUTED = {"state": "computed", "code": None, "reason": None}
#: The passage of a codebook the dataset stage found, naming the column: a ground code checks.
PASSAGE = "passage:codebook:codebook.csv, page 2"

# (case, main verdict, comparisons as (kind, column or None for the set, verdict),
#  premises (column -> "grounded" an agent's order on a passage, "reason" an agent's order on its
#  reason alone, "confirmed" the researcher's), the columns the set comparison adds,
#  expected (value, codes, next step, conditional columns), and optionally the ceiling of the plan:
#  ``sesoi`` None for a rule that states no margin, ``no_diagram`` for a causal claim without one)
CASES = [
    (
        # the plan adjusts on the agent's order, which a codebook passage states; taking that
        # column out reads inside the margin: the claim keeps its verdict, names the premise and
        # loses a grade point
        "agent order on a passage stands, the comparison that takes it away disagrees",
        "supported",
        [("unconfirmed_timing_column", "reading_need", "trivial")],
        {"reading_need": "grounded"},
        [],
        ("supported", ["adjustment_flips"], "write_paper", []),
    ),
    (
        # the same plan, the agent's order on its reason alone ("plausibly assessed before"):
        # the order is open, so the claim turns on it
        "agent order on a reason alone is open",
        "supported",
        [("unconfirmed_timing_column", "reading_need", "trivial")],
        {"reading_need": "reason"},
        [],
        ("conditional", ["timing"], "confirm_order", ["reading_need"]),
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
        {"severity": "grounded"},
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
    (
        # nobody stated the smallest effect that matters: the supported direction stands and the
        # code says its practical size is not assessed
        "no margin was stated",
        "supported",
        [],
        {"severity": "confirmed"},
        [],
        ("supported", ["no_margin"], "write_paper", []),
        {"sesoi": None},
    ),
    (
        # a causal claim whose diagram code could not draw: an association at most
        "a causal claim without a diagram",
        "supported",
        [],
        {"severity": "confirmed"},
        [],
        ("supported", ["no_diagram"], "write_paper", []),
        {"no_diagram": True},
    ),
]


def _moved(column, added):
    return [column] if column else list(added)


def _records(premises):
    """The order of each column as the engine's writer records it."""
    held = []
    for column, how in premises.items():
        by = "researcher" if how == "confirmed" else "agent"
        held, _ = record(
            held,
            kind=COLUMN_TIME,
            subject=column,
            value="before",
            by=by,
            stage="experiment_design",
            reason="" if by == "researcher" else f"{column} is plausibly assessed before",
            answer_ref=f"gate:order-{column}" if by == "researcher" else None,
            answer=Answer(
                option_id="before",
                label="before",
                text="",
                by="researcher",
                gate_id=f"order-{column}",
            )
            if by == "researcher"
            else None,
            evidence_refs=[PASSAGE] if how == "grounded" else [],
            time_reading=(
                TimeReading(ref=PASSAGE, tier="before", agrees=True) if how == "grounded" else None
            ),
        )
    return held


def _rule(ceiling):
    return {**RULE, **({"sesoi": ceiling["sesoi"]} if "sesoi" in ceiling else {})}


def _design(verdict, comparisons, premises, added, ceiling=None):
    ceiling = ceiling or {}
    rows = [
        {
            "columns": _moved(column, added),
            "verdict": word,
            "experiment_id": f"H1-fork-{column or 'set'}",
            "premise": f"moving {column or 'the set'}",
        }
        for _, column, word in comparisons
    ]
    states = premise_states({}, _records(premises), list(premises))
    found = claim_of(
        "H1", verdict, rows, states, _rule(ceiling), PROGRAM, diagram=not ceiling.get("no_diagram")
    )
    columns = (found.get("conditional") or {}).get("columns") or []
    return found["value"], found["codes"], found["next_step"], columns


def _execution(verdict, comparisons, premises, added, ceiling=None):
    ceiling = ceiling or {}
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
    entry = {"forks": forks, **({"timing_unconfirmed": list(added)} if added else {})}
    plan = AnalysisPlan.model_construct(
        hypotheses=[
            {
                "id": "H1",
                "program": PROGRAM,
                "interpretation": table,
                **({"decision_rule": _rule(ceiling)} if "sesoi" in ceiling else {}),
                **({"claim_type": "causal", "dag": None} if ceiling.get("no_diagram") else {}),
            }
        ],
        robustness={"H1": entry},
        decisions=_records(premises),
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
    found = assess(COMPUTED, verdict, claim=claim_inputs(plan, main, rows))
    settle_next_step(plan, main, rows, [])
    columns = (found.get("conditional") or {}).get("columns") or []
    return found["value"], found["codes"], main["next_step"], columns


@pytest.mark.parametrize(
    ("verdict", "comparisons", "premises", "added", "expected", "ceiling"),
    [(*case[1:6], case[6] if len(case) > 6 else {}) for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_the_claim_before_the_lock_and_after_the_unseal_is_one_rule(
    verdict, comparisons, premises, added, expected, ceiling
):
    found = tuple(expected)
    assert _design(verdict, comparisons, premises, added, ceiling) == found
    assert _execution(verdict, comparisons, premises, added, ceiling) == found


# The finding of a conditional claim asks one question per open column, and every set of
# replies selects the answer locked for it.
# (case, main (verdict, estimate, low, high), comparisons as (id, kind, columns, verdict,
#  estimate, low, high), the role an agent proposed for each column,
#  expected: {order: selected program}, the order the agent's proposals expect)
FINDINGS = [
    (
        # a live run: injury_severity masks the effect, specialist_referral is a collider; the
        # agent called both common causes; the right answer was computed and could not be
        # selected by one question about both columns
        "two open columns, the agent expects both before, one is a collider",
        ("inconclusive", 0.092, -0.111, 0.295),
        [
            ("H1-fork-inj", "unconfirmed_timing_column", ["inj"], "supported", 2.757, 2.457, 3.057),
            ("H1-fork-ref", "unconfirmed_timing_column", ["ref"], "supported", 1.474, 1.265, 1.682),
            ("H1-fork-set", "unconfirmed_timing", ["inj", "ref"], "supported", 3.291, 3.012, 3.57),
        ],
        {"inj": "common_cause", "ref": "common_cause"},
        {
            (("inj", "before"), ("ref", "before")): "H1-fork-set",
            (("inj", "before"), ("ref", "after")): "H1-fork-inj",
            (("inj", "after"), ("ref", "before")): "H1-fork-ref",
            (("inj", "after"), ("ref", "after")): "H1-main",
        },
        (("inj", "before"), ("ref", "before")),
    ),
    (
        # the same run, where an independent reading of the parts calls the referral a collider:
        # the role is contested, so no order is expected and its question comes first
        "two open columns, the referral's role is contested",
        ("inconclusive", 0.092, -0.111, 0.295),
        [
            ("H1-fork-inj", "unconfirmed_timing_column", ["inj"], "supported", 2.757, 2.457, 3.057),
            ("H1-fork-ref", "unconfirmed_timing_column", ["ref"], "supported", 1.474, 1.265, 1.682),
            ("H1-fork-set", "unconfirmed_timing", ["inj", "ref"], "supported", 3.291, 3.012, 3.57),
        ],
        {"inj": "common_cause", "ref": "contested"},
        {
            (("inj", "before"), ("ref", "before")): "H1-fork-set",
            (("inj", "before"), ("ref", "after")): "H1-fork-inj",
            (("inj", "after"), ("ref", "before")): "H1-fork-ref",
            (("inj", "after"), ("ref", "after")): "H1-main",
        },
        None,
    ),
]
#: The reply each role in force expects; a contested role expects none.
REPLY = {"common_cause": "before", "contested": None}


def _parts(answers: str) -> RoleParts:
    """Parts from five letters: y, n or t (cannot tell) for the four, then b or a for the time."""
    word = {"y": "yes", "n": "no", "t": "cannot_tell", "b": "before", "a": "after"}
    keys = ("exposure_changes_it", "outcome_changes_it", "it_changes_exposure")
    keys += ("it_changes_outcome", "fixed")
    return RoleParts.model_validate(
        {k: {"answer": word[a], "sentence": "stated"} for k, a in zip(keys, answers, strict=True)}
    )


def _finding(main, comparisons, roles):
    held = []
    for column, role in roles.items():
        subject = role_subject("sessions", "mobility", column)
        proposal = _parts("nnyyb")
        held, written = record(
            held,
            kind=COVARIATE_ROLE,
            subject=subject,
            value=role_of(proposal),
            by="agent",
            stage="hypothesis",
            reason=f"{column} may affect both sessions and mobility",
            evidence_refs=["card:c1"],
            parts=proposal,
        )
        if role == "contested":
            challenge = _parts("yynna")
            held, _ = record(
                held,
                kind=COVARIATE_ROLE,
                subject=subject,
                value="contested",
                by="agent",
                stage="hypothesis",
                reason="two readings of the parts disagree",
                readings=[
                    RoleReading(by="proposal", role="common_cause", parts=proposal),
                    RoleReading(by="challenge", role=role_of(challenge), parts=challenge),
                ],
            )
    forks = [
        {
            "name": eid,
            "change": f"{', '.join(columns)} added to the planned set",
            "comparison": kind,
            **({"column": columns[0]} if kind.endswith("_column") else {}),
            "program": {"experiment_id": eid, "covariates": columns},
        }
        for eid, kind, columns, *_ in comparisons
    ]
    every = {c for _, _, columns, *_ in comparisons for c in columns}
    rule = {"direction": "> 0", "sesoi": None, "alpha": 0.05}
    program = {**PROGRAM, "outcome": ["mobility"], "covariates": []}
    plan = {
        "hypotheses": [{"id": "H1", "program": program, "decision_rule": rule}],
        "robustness": {"H1": {"forks": forks, "timing_unconfirmed": sorted(every)}},
        "decisions": [r.model_dump(mode="json") for r in held],
    }
    rows = [{"experiment_id": eid, "verdict": word} for eid, _, _, word, *_ in comparisons]
    inputs = finding_inputs(plan, "H1", "H1-main", rows, held)
    assessment = judge_claim(main[0], **inputs, planned_step="explore_signal")
    estimates = [("H1-main", *main[1:]), *((eid, *c[3:]) for eid, *c in comparisons)]
    results = [
        {"experiment_id": eid, "estimate": {"value": v, "ci_low": lo, "ci_high": hi}}
        for eid, v, lo, hi in estimates
    ]
    bundle = {
        "verdicts": [
            {
                "experiment_id": "H1-main",
                "hypothesis_id": "H1",
                "verdict": main[0],
                "assessment": {
                    k: assessment[k] for k in ("value", "codes", "reason", "conditional")
                },
                "next_step": assessment["next_step"],
            },
            *rows,
        ],
        "confirmatory_results": results[:1],
        "robustness": results[1:],
    }
    (finding,) = build_findings(plan, bundle, records=held)
    return finding


@pytest.mark.parametrize(
    ("main", "comparisons", "roles", "selects", "expected"),
    [case[1:] for case in FINDINGS],
    ids=[case[0] for case in FINDINGS],
)
def test_a_conditional_finding_asks_each_column_and_each_reply_selects_its_answer(
    main, comparisons, roles, selects, expected
):
    finding = _finding(main, comparisons, roles)
    assert finding.claim == "conditional"
    assert [(q.column, q.expected, q.proposal) for q in finding.questions] == [
        (c, REPLY[role], role) for c, role in roles.items()
    ]
    assert [(q.column, len(q.readings)) for q in finding.questions if q.matters_most] == [
        (c, 2) for c, role in roles.items() if role == "contested"
    ]
    assert {tuple(c.order.items()): c.selects for c in finding.combinations} == selects
    assert [tuple(c.order.items()) for c in finding.combinations if c.expected] == (
        [expected] if expected else []
    )
    # every answer a reply can select is one of the finding's answers, computed before the unseal
    answers = {a.experiment_id for a in finding.answers if a.estimate is not None}
    assert set(selects.values()) <= answers


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ("equal", ("unsupported", [])),
        ("unproven", ("inconclusive", ["not_computed"])),
        (None, ("inconclusive", ["not_computed"])),
    ],
)
def test_the_answer_that_leads_reads_its_second_computation_from_its_result(second, expected):
    # the researcher dated soil before the exposure; the planned set leaves it out, so the fork
    # that adds it leads, and its claim stands only on two computations that agree
    table = interpretation("H1", RULE, RULE["label"])
    fork = {
        "name": "timing_soil",
        "change": "moving soil",
        "comparison": "unconfirmed_timing_column",
        "column": "soil",
        "program": {"experiment_id": "H1-fork-soil", "covariates": ["soil"]},
    }
    plan = AnalysisPlan.model_construct(
        hypotheses=[{"id": "H1", "program": PROGRAM, "interpretation": table}],
        robustness={"H1": {"forks": [fork]}},
        decisions=_records({"soil": "confirmed"}),
    )
    rows = [{"experiment_id": "H1-fork-soil", "verdict": "equivalent"}]
    main = {"hypothesis_id": "H1", "experiment_id": "H1-main", "verdict": "supported", "flags": []}
    results = {"H1-fork-soil": {"second_path": {"status": second}} if second else {}}
    found = assess(COMPUTED, "supported", claim=claim_inputs(plan, main, rows, results))
    assert found.get("led_by") == "H1-fork-soil"
    assert (found["value"], [c for c in found["codes"] if c == "not_computed"]) == expected
