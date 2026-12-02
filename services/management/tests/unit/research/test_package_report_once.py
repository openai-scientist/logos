"""The report of a research package says each limit once, marks as a model's only the words a
model wrote, and reads the power the design stage measured when the result package holds none."""

from __future__ import annotations

from typing import Any

from logos_contract import PLATFORM_EXPERIMENT_RESULT

from management.research.package import BUNDLE, PLAN, SNAPSHOT, report_md
from management.research.package.report import _grouped, _statement, designed_power

SHARED = "one cross-section"
OWN = {"H1": "H1 reads a coarse code of its outcome", "H3": "H3 reads a coarse code of its outcome"}
POSITIVITY = "nothing shows whether every kind of row could have received each level of {}"


def _finding(hid: str) -> dict[str, Any]:
    return {
        "hypothesis_id": hid,
        "question": "Does the first semester add to what is known at enrolment?",
        "question_by": "researcher",
        "claim": "inconclusive",
        "answers": [{"premise": "the plan", "verdict": "supported", "claim": "inconclusive"}],
        "limits": [
            {"text": SHARED, "source": "table"},
            {"text": OWN[hid], "source": "claim"},
        ],
    }


def _objects(power_at_sesoi: float | None = None) -> dict[str, Any]:
    conditions = [SHARED, *(POSITIVITY.format(c) for c in ("Course", "Gender", "Age"))]
    return {
        PLAN: {
            "hypotheses": [
                {
                    "id": "H1",
                    "origin": "student",
                    "statement": "Stated by the student: more, less.",
                },
                {"id": "H3", "origin": "agent", "statement": "Higher grades go with less dropout."},
            ],
            "design_diagnosis": {"hypotheses": {"H1": {"power": {"value": 0.97, "reps": 200}}}},
        },
        BUNDLE: {"findings": [_finding("H1"), _finding("H3")]},
        SNAPSHOT: {
            "limit_records": [
                {
                    "kind": "covariates",
                    "rule": "positivity_no_covariate",
                    "subject": f"{c}/Target",
                    "text": POSITIVITY.format(c),
                }
                for c in ("Course", "Gender", "Age")
            ]
        },
        PLATFORM_EXPERIMENT_RESULT: {
            "quality": {
                "trust": {"H1": {"specifications": 4, "power_at_sesoi": power_at_sesoi}},
                "assurance": {"conditions": conditions},
            }
        },
    }


def _pkg(summary: bool = False) -> dict[str, Any]:
    row = {"hypothesis_id": "H1", "estimate": -0.5, "ci_low": -0.6, "ci_high": -0.4, "p": 0.01}
    return {
        "summary": [{**row, "rows_used": 100, "margin": 0.1}] if summary else [],
        "open_questions": [
            {
                "question": f"Can the data owner say more on this: {SHARED}",
                "owner": "data owner",
                "source": "x",
            }
        ],
    }


def test_a_limit_every_hypothesis_holds_is_said_once_and_each_own_limit_under_its_hypothesis():
    text = report_md(_objects(), _pkg())
    assert text.count(f"- {SHARED}\n") == 1
    assert "Limits that hold for every hypothesis" in text
    assert "Limits of H1 alone" in text and f"- {OWN['H1']}" in text
    assert "Limits of H3 alone" in text and f"- {OWN['H3']}" in text


def test_a_later_list_leaves_out_what_a_limit_above_states_and_says_how_many():
    text = report_md(_objects(), _pkg())
    owner_part = text.split("The data owner can say more on:")[1].split("\n\n")[1]
    assert SHARED not in owner_part and "1 more already stated above" in owner_part


def test_conditions_of_one_kind_and_rule_are_shown_once_with_the_other_subjects():
    text = report_md(_objects(), _pkg())
    assert text.count("nothing shows whether every kind of row") == 1
    assert "the same holds for 2 more: Gender/Target; Age/Target" in text


def test_lines_no_record_states_and_a_rule_held_by_one_line_stay_as_they_are():
    records = [{"kind": "k", "rule": "r", "subject": "A", "text": "alone"}]
    assert _grouped(["free", "alone"], records) == ["free", "alone"]


def test_the_designed_power_fills_a_trust_row_that_holds_none_and_says_where_it_comes_from():
    text = report_md(_objects(power_at_sesoi=None), _pkg(summary=True))
    assert "0.97 (measured by the design stage on simulated tables before the lock)" in text
    assert designed_power(_objects(), "H3") is None


def test_a_power_the_result_package_holds_is_shown_as_it_is():
    text = report_md(_objects(power_at_sesoi=0.5), _pkg(summary=True))
    assert "| 0.5 |" in text and "measured by the design stage" not in text


def test_only_words_a_model_wrote_carry_the_model_mark():
    assert _statement({"origin": "student", "statement": "Stated by the student: a."}) == (
        "Stated by the student: a."
    )
    assert _statement({"origin": "agent", "statement": "b"}) == "Model-written: b"


CASE = {
    "problem": {"text": "How well can dropout be predicted at the end of the first semester?"},
    "intent": {"text": "Decide whether a warning list can be relied on."},
    "constraints": ["Make no causal claim"],
    "references": [
        {"citation": "Realinho et al. (2022). doi:10.3390/data7110146", "note": "the data"}
    ],
}


def _assessed() -> dict[str, Any]:
    objects = _objects()
    objects[PLAN]["hypotheses"][0]["program"] = {"experiment_id": "H1-main"}
    objects[PLAN]["hypotheses"][0]["claim_type"] = "association"
    objects[BUNDLE]["verdicts"] = [
        {
            "experiment_id": "H1-main",
            "hypothesis_id": "H1",
            "verdict": "supported",
            "assessment": {"value": "inconclusive", "codes": ["not_computed"], "reason": "once"},
        }
    ]
    objects[BUNDLE]["confirmatory_results"] = [
        {"experiment_id": "H1-main", "se_method": "model", "estimate": {"value": -0.5}}
    ]
    return objects


def test_the_report_opens_with_the_question_and_the_state_of_each_claim_beside_its_verdict():
    text = report_md(_assessed(), _pkg(summary=True), case=CASE)
    head = text.split("### H1")[0]
    assert "How well can dropout be predicted" in head
    assert "Decide whether a warning list can be relied on." in head
    assert "- Make no causal claim" in head
    assert (
        "| H1 | Stated by the student: more, less. | association | supported | inconclusive |"
        in (head)
    )


def test_the_references_the_researcher_gave_are_in_the_data_section():
    text = report_md(_assessed(), _pkg(), case=CASE)
    data = text.split("## 6. The data and who decided what")[1]
    assert "- Realinho et al. (2022). doi:10.3390/data7110146 (the data)" in data


def test_the_main_estimate_says_how_its_standard_errors_were_computed():
    text = report_md(_assessed(), _pkg(summary=True))
    assert "Its standard errors: from the fitted model, rows read as independent." in text


def test_a_report_without_a_case_leaves_the_question_block_out():
    text = report_md(_assessed(), _pkg())
    assert "What the study set out to answer" not in text
