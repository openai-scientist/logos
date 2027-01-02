"""The phase criteria on five kinds of study: with an outcome, with none, a clean table, a dirty
one, and one with too little evidence. Each criterion is read from the record with a state:
no finding, no step, no pattern and no outcome are results, never gaps; a lack of evidence is
"unknown", never a pass; a criterion that cannot apply says why."""

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion, Look, Verification
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import UNDERSTANDING, settle_context
from logos_dataset.dictionary import declare_one_row_per_case, propose_meaning
from tests.bank_like import bank_like, checked_once
from tests.phasing import progress


def _study(tmp_path, frame, outcome=None, seal="random:0.2") -> Cleaning:
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    if outcome is None:
        record = checked_once(path, allow_unsealed=True)
    else:
        record = checked_once(path, outcome=outcome, positive="yes", seal_text=seal)
    return Cleaning(record, next(iter(record.items(DatasetVersion))))


def _states(cleaning, phase: str) -> dict[str, str]:
    (row,) = [p for p in progress(cleaning) if p["key"] == phase]
    return {c["key"]: c["state"] for c in row["exit"]}


def _left(cleaning, finding: str) -> bool:
    """Whether the finding is handed on as an error left as it is."""
    from logos_dataset.handoff import errors_left

    return any(x["id"].endswith(finding) for x in errors_left(cleaning, cleaning.head()))


def _clean(n=400, seed=2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "height_cm": rng.normal(170, 9, n).round(1),
            "weight_kg": rng.normal(70, 11, n).round(1),
            "city": rng.choice(["Hanoi", "Hue", "Danang"], n),
        }
    )


def _understood(cleaning: Cleaning) -> None:
    """Every column given a meaning, the unit settled and the data context settled."""
    for c in cleaning.frame.columns:
        propose_meaning(cleaning, column=str(c), meaning=f"the {c}", role="measure", by="a")
    declare_one_row_per_case(cleaning, by="a")
    settle_context(
        cleaning.record, by="agent:a", domain="a survey of adults", certainty="settled",
        evidence=[{"ref": "column:city"}],
        understanding=[
            {"topic": t, "conclusion": f"{t} read from the columns", "confidence": "high",
             "evidence": [{"ref": "column:city"}], "implication": "read as it is"}
            for t in UNDERSTANDING
        ],
    )  # fmt: skip


def test_too_little_evidence_is_unknown_never_a_pass(tmp_path):
    cleaning = _study(tmp_path, _clean())
    understand = _states(cleaning, "understand")
    assert understand["columns_read"] == "unknown" and understand["unit_settled"] == "unknown"
    assert understand["context_settled"] == "unknown" and understand["outcome_decided"] == "unknown"
    verify = _states(cleaning, "verify")
    assert verify == {"verified": "unknown", "critique": "na"}
    assert {p["key"]: p["decision"] for p in progress(cleaning)}["understand"] == "open"


def test_a_study_nobody_reviewed_never_reads_as_reviewed(tmp_path):
    cleaning = _study(tmp_path, _clean())
    (verify,) = [p for p in progress(cleaning) if p["key"] == "verify"]
    review = next(c for c in verify["exit"] if c["key"] == "critique")
    assert review["met"] and "not read by an independent reviewer" in review["why"]
    assert "none ran" in review["text"] and "is done" not in review["text"]


def test_a_clean_table_with_no_outcome_completes_without_a_finding_a_step_or_a_pattern(tmp_path):
    cleaning = _study(tmp_path, _clean())
    cleaning.declare_no_outcome()
    _understood(cleaning)
    phases = {p["key"]: p for p in progress(cleaning)}
    assert phases["understand"]["decision"] == "complete"
    assert _states(cleaning, "intake")["seal_decided"] == "na"  # nothing to keep aside
    assert _states(cleaning, "survey")["checks_ran"] == "pass"
    # no step is needed and none was made: the treatment is complete, a no-op with evidence
    for f in cleaning.findings():
        if f.kind not in handoff_reference() and not f.reads_outcome:
            cleaning.classify(f.id, "signal", "a real feature of the table", "a")
    assert _states(cleaning, "diagnose")["classified"] == "pass"
    assert _states(cleaning, "treat") == {
        "decided": "pass",
        "none_pending": "pass",
        "rebuilt": "pass",
    }
    explore = _states(cleaning, "explore")
    assert explore["outcome_looked"] == "na" and explore["patterns_checked"] == "na"
    assert explore["explored"] == "unknown"  # nothing explored yet is not a pass


def test_what_passes_says_what_it_rests_on_and_no_more(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")

    def of(phase: str, key: str) -> dict:
        (row,) = [p for p in progress(cleaning) if p["key"] == phase]
        return next(c for c in row["exit"] if c["key"] == key)

    settle_context(
        cleaning.record, by="agent:a", domain="bank calls", certainty="settled",
        evidence=[{"ref": "column:age"}],
        understanding=[
            {"topic": t, "conclusion": "read from the columns", "evidence": [{"ref": "column:age"}],
             "confidence": "low" if t == "provenance" else "high"}
            for t in UNDERSTANDING
        ],
    )  # fmt: skip
    context = of("understand", "context_settled")
    assert context["state"] == "pass" and "low confidence: provenance" in context["why"]
    cleaning.record.append(Look(check="eda_outcome", columns=["y"], seal="unsealed", rows_read=400,
                                rows_digest="d", comparisons=1, sequence=0))  # fmt: skip
    explored = of("explore", "explored")
    assert explored["state"] == "pass" and "checked against chance" not in explored["text"]
    assert "methods run 0" in explored["why"] and "looks at the outcome 1" in explored["why"]


def handoff_reference() -> tuple[str, ...]:
    return ("clear", "skipped", "leakage_reference", "noise_reference", "outcome_profile")


def test_verify_asks_the_recipe_now_to_rebuild_and_hold_not_a_clean_table(tmp_path):
    from logos_dataset.verify import verify

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    step = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                            findings=[code.id], reason="never contacted", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "the codebook")
    checked = verify(cleaning, cleaning.head())
    assert _states(cleaning, "verify")["verified"] == "pass"

    def verified_again(**condition: dict) -> None:
        conditions = [c for c in checked.conditions if c["name"] not in condition]
        cleaning.record.append(Verification(**{
            **checked.model_dump(exclude={"id", "version"}),
            "clean": False, "label": "again",
            "conditions": [*conditions, *({"name": k, **v} for k, v in condition.items())],
        }))  # fmt: skip

    # what the rerun still finds goes to the handoff as a limitation: no data is clean on
    # every check
    verified_again(rerun={"holds": False, "new_unhandled": [{"id": "f"}]})
    assert _states(cleaning, "verify")["verified"] == "pass"
    # and so does a finding judged an error and left with no step nor a decision to keep it
    error = next(f for f in cleaning.findings() if f.kind not in handoff_reference()
                 and "pdays" not in f.columns and not f.reads_outcome)  # fmt: skip
    cleaning.classify(error.id, "error", "a wrong value", "a")
    # judged an error after the verification ran: the verification did not see it fixed
    assert _left(cleaning, error.id)
    verified_again(findings={"holds": False, "errors_unfixed": [error.id]})
    assert _states(cleaning, "verify")["verified"] == "pass" and _left(cleaning, error.id)
    # a recipe that does not rebuild blocks
    verified_again(rebuild={"holds": False})
    assert _states(cleaning, "verify")["verified"] == "fail"
    # a later step makes the recipe new: the verification of the old one no longer counts
    params = {"values": [-1], "reason": "not_applicable"}
    more = cleaning.propose("to_missing", ["campaign"], params, reason="a code", by="agent:a")
    cleaning.approve(more.id, "ana", "the codebook")
    assert _states(cleaning, "verify")["verified"] == "unknown"


def test_a_step_on_the_column_fixes_an_error_only_if_the_rerun_no_longer_finds_it(tmp_path):
    from logos_dataset.verify import verify

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    cleaning.classify(code.id, "error", "999 is not a number of days", "a")

    def step_on_pdays(value: int, reason: str) -> None:  # a step that names no finding
        params = {"values": [value], "reason": reason}
        made = cleaning.propose("to_missing", ["pdays"], params, reason="a code", by="agent:a")
        cleaning.approve(made.id, "ana", "the codebook")
        verify(cleaning, cleaning.head())

    # it touches the column but leaves 999 in place: the error is left unfixed
    step_on_pdays(-7, "invalid")
    assert _left(cleaning, code.id)
    # it takes 999 out: the rerun no longer finds the error, it is fixed
    step_on_pdays(999, "not_applicable")
    assert not _left(cleaning, code.id)


def test_a_decision_names_its_finding_and_a_rejected_step_decides_nothing(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    cleaning.classify(code.id, "error", "999 is not a number of days", "a")
    step = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                            findings=[code.id], reason="never contacted", by="agent:a")  # fmt: skip
    cleaning.reject(step.id, "ana", "keep the code: the analysis reads it")

    def waiting() -> list[str]:
        (row,) = [p for p in progress(cleaning) if p["key"] == "treat"]
        decided = next(c for c in row["exit"] if c["key"] == "decided")
        return decided["evidence"].get("findings", [])

    # the step was refused: the finding still waits for a decision
    now = cleaning.finding(code.id).id
    assert now in waiting()
    kept = cleaning.keep_as_is(code.id, "the analysis reads 999 as never contacted", "ana")
    assert now in kept.based_on and now not in waiting()
