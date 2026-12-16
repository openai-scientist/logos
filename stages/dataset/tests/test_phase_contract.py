"""The phase criteria on five kinds of study: with an outcome, with none, a clean table, a dirty
one, and one with too little evidence. Each criterion is read from the record with a state:
no finding, no step, no pattern and no outcome are results, never gaps; a lack of evidence is
"unknown", never a pass; a criterion that cannot apply says why."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Verification
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import UNDERSTANDING, settle_context
from logos_dataset.dictionary import declare_one_row_per_case, propose_meaning
from logos_dataset.phases import PLAN
from logos_dataset.study import check
from tests.bank_like import bank_like
from tests.phasing import change, progress


def test_the_agent_can_classify_evidence_where_it_is_found_without_approving_a_recipe():
    in_survey = PLAN.tools_refused("survey")
    assert "data_classify_finding" not in in_survey
    assert "data_reject_finding" not in in_survey
    assert "data_approve_step" in in_survey
    assert "data_request_handoff" in in_survey
    # an answer of timing changes no data: it is recorded in Explore, with no way back
    assert "data_settle_timing" not in PLAN.tools_refused("explore")


def _study(tmp_path, frame, outcome=None, seal="random:0.2") -> Cleaning:
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    if outcome is None:
        check(path, record, allow_unsealed=True)
    else:
        check(path, record, outcome=outcome, positive="yes", seal_text=seal)
    return Cleaning(record, next(iter(record.items(DatasetVersion))))


def _states(cleaning, phase: str) -> dict[str, str]:
    (row,) = [p for p in progress(cleaning) if p["key"] == phase]
    return {c["key"]: c["state"] for c in row["exit"]}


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
    assert verify == {"verified": "unknown", "critique": "unknown"}
    assert {p["key"]: p["decision"] for p in progress(cleaning)}["understand"] == "open"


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


def handoff_reference() -> tuple[str, ...]:
    return ("clear", "skipped", "leakage_reference", "noise_reference", "outcome_profile")


def test_a_dirty_table_with_an_outcome_asks_a_decision_for_each_error_and_code(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    assert _states(cleaning, "understand")["outcome_decided"] == "pass"
    assert _states(cleaning, "intake")["seal_decided"] == "pass"
    assert _states(cleaning, "diagnose")["classified"] == "unknown"
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    # documented as a code, it is real information; left among the numbers, it needs a decision
    code = cleaning.classify(code.id, "signal", "999 means never contacted", "a")
    assert _states(cleaning, "treat")["decided"] == "unknown"
    step = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                            findings=[code.id], reason="never contacted", by="agent:a")  # fmt: skip
    assert _states(cleaning, "treat")["none_pending"] == "unknown"
    cleaning.approve(step.id, "ana", "the codebook")
    treat = _states(cleaning, "treat")
    assert treat["none_pending"] == "pass"
    (row,) = [p for p in progress(cleaning) if p["key"] == "treat"]
    decided = next(c for c in row["exit"] if c["key"] == "decided")
    assert code.id not in decided["evidence"].get("findings", [])
    explore = _states(cleaning, "explore")
    assert explore["outcome_looked"] == "unknown"  # an outcome not yet looked at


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
    # a finding judged an error and left with no step nor a decision to keep it blocks
    error = next(f for f in cleaning.findings() if f.kind not in handoff_reference()
                 and "pdays" not in f.columns and not f.reads_outcome)  # fmt: skip
    cleaning.classify(error.id, "error", "a wrong value", "a")
    # judged an error after the verification ran: the verification did not see it fixed
    assert _states(cleaning, "verify")["verified"] == "fail"
    verified_again(findings={"holds": False, "errors_unfixed": [error.id]})
    assert _states(cleaning, "verify")["verified"] == "fail"
    # and so does a recipe that does not rebuild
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
    assert _states(cleaning, "verify")["verified"] == "fail"
    # it takes 999 out: the rerun no longer finds the error, it is fixed
    step_on_pdays(999, "not_applicable")
    assert _states(cleaning, "verify")["verified"] == "pass"


def test_a_step_that_names_an_error_the_rerun_still_finds_leaves_it_until_kept(tmp_path):
    from logos_dataset.verify import verify

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    cleaning.classify(code.id, "error", "999 is not a number of days", "a")
    step = cleaning.propose("to_missing", ["pdays"], {"values": [-7], "reason": "invalid"},
                            findings=[code.id], reason="a code", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "the codebook")
    verify(cleaning, cleaning.head())
    assert _states(cleaning, "verify")["verified"] == "fail"
    # the researcher keeps it as it is: a decision, carried to the handoff
    cleaning.keep_as_is(code.id, "the analysis reads 999 as never contacted", "ana")
    assert _states(cleaning, "verify")["verified"] == "pass"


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


def test_the_rerun_carries_a_kept_finding_and_a_consequence_of_a_step_it_does_not_block(tmp_path):
    from logos_data.objects import Finding
    from logos_dataset.verify import _rerun

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    head = cleaning.head()

    def found(column: str) -> Finding:
        return Finding(check="rare_levels", check_version="1", kind="rare_event",
                       columns=[column], based_on=[head.id])  # fmt: skip

    detail, new = _rerun(cleaning, head, [found("pdays__flag"), found("job")], {"pdays__flag"})
    assert [f.columns for f in new] == [["job"]]
    assert [c["columns"] for c in detail["consequences"]] == [["pdays__flag"]]
    # kept as it is, the finding found again is decided
    cleaning.keep_as_is(new[0].id, "a rare level that is real", "ana")
    detail, new = _rerun(cleaning, head, [found("job")], set())
    assert detail["holds"] and not new


def test_a_move_refused_on_the_minimum_names_each_condition_with_its_state_and_reason(tmp_path):
    cleaning = _study(tmp_path, _clean())
    # no seal decided yet: the intake cannot be left, and says why
    with pytest.raises(ValueError, match="its minimum is open") as refused:
        change(cleaning, "understand")
    assert "(unknown: " in str(refused.value)
    assert "(pass:" not in str(refused.value) and "(na:" not in str(refused.value)


def test_final_review_is_available_when_the_run_reaches_review():
    from logos_dataset.phases import PLAN

    assert "run_final_review" in PLAN.tools_refused("survey")
    assert "run_final_review" not in PLAN.tools_refused("verify")
    assert "read_review_feedback" not in PLAN.tools_refused("handoff")


def test_a_finding_on_a_column_a_step_rewrote_is_its_consequence_not_new(tmp_path, monkeypatch):
    # 999 taken out as missing in pdays: what the checks find in pdays afterwards (its spread,
    # its drift) comes from that step, and is carried as its consequence
    from logos_data.objects import Finding
    from logos_dataset import verify as module

    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    code = next(f for f in cleaning.findings() if f.kind == "end_code")
    cleaning.classify(code.id, "error", "999 is not a number of days", "a")
    step = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                            findings=[code.id], reason="never contacted", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "the codebook")
    found = module.findings_of

    def with_drift(table, *args):
        drift = Finding(check="drift", check_version="1", kind="drift", columns=["pdays"],
                        based_on=[cleaning.version.id])  # fmt: skip
        return [*found(table, *args), drift]

    monkeypatch.setattr(module, "findings_of", with_drift)
    result = module.verify(cleaning, cleaning.head())
    rerun = next(c for c in result.conditions if c["name"] == "rerun")
    assert [c["columns"] for c in rerun["consequences"]] == [["pdays"]]
    assert not [f for f in rerun["new_unhandled"] if "pdays" in f["columns"]]
