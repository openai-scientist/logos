"""The phase criteria on five kinds of study: with an outcome, with none, a clean table, a dirty
one, and one with too little evidence. Each criterion is read from the record with a state:
no finding, no step, no pattern and no outcome are results, never gaps; a lack of evidence is
"unknown", never a pass; a criterion that cannot apply says why."""

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion
from logos_data.record import MemoryRecord
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import settle_context
from logos_dataset.dictionary import declare_one_row_per_case, propose_meaning
from logos_dataset.study import check
from tests.bank_like import bank_like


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
    (row,) = [p for p in handoff.progress(cleaning) if p["key"] == phase]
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
    )  # fmt: skip


def test_too_little_evidence_is_unknown_never_a_pass(tmp_path):
    cleaning = _study(tmp_path, _clean())
    understand = _states(cleaning, "understand")
    assert understand["columns_read"] == "unknown" and understand["unit_settled"] == "unknown"
    assert understand["context_settled"] == "unknown" and understand["outcome_decided"] == "unknown"
    verify = _states(cleaning, "verify")
    assert verify == {"verified_clean": "unknown", "critique": "unknown"}
    assert {p["key"]: p["decision"] for p in handoff.progress(cleaning)}["understand"] == "open"


def test_a_clean_table_with_no_outcome_completes_without_a_finding_a_step_or_a_pattern(tmp_path):
    cleaning = _study(tmp_path, _clean())
    cleaning.declare_no_outcome()
    _understood(cleaning)
    phases = {p["key"]: p for p in handoff.progress(cleaning)}
    assert phases["understand"]["decision"] == "complete"
    assert _states(cleaning, "intake")["seal_decided"] == "na"  # nothing to keep aside
    assert _states(cleaning, "survey")["checks_ran"] == "pass"
    # no step is needed and none was made: the treatment is complete, a no-op with evidence
    for f in cleaning.findings():
        if f.kind not in handoff_reference() and not f.reads_outcome:
            cleaning.classify(f.id, "signal", "a real feature of the table", "a")
    assert _states(cleaning, "diagnose")["classified"] == "pass"
    assert _states(cleaning, "treat") == {"decided": "pass", "none_pending": "pass"}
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
    (row,) = [p for p in handoff.progress(cleaning) if p["key"] == "treat"]
    decided = next(c for c in row["exit"] if c["key"] == "decided")
    assert code.id not in decided["evidence"].get("findings", [])
    explore = _states(cleaning, "explore")
    assert explore["outcome_looked"] == "unknown"  # an outcome not yet looked at


def test_moving_on_with_criteria_open_carries_each_with_its_state_and_reason(tmp_path):
    cleaning = _study(tmp_path, _clean())
    _, _, limits = handoff.change_phase(cleaning, "survey", by="ana", summary="Read it.")
    texts = [x.text for x in limits]
    assert any("(unknown: no data context yet)" in t for t in texts)
    assert not any("(pass:" in t or "(na:" in t for t in texts)
