"""What of a data hand-over a person who agreed to the one before is asked again: a change of
meaning or of a limit, named; never an explanation added, nor the same thing told in other words."""

import copy

import pytest

from management.workspace.data.service import changed_to_agree

BEFORE = {
    "suite_version": "1.3", "outcome": "score", "positive_class": None, "views": [],
    "critic_review": {"object_id": "r", "version": 1, "state": "current"},
    "constraints": [{"kind": "forbidden_column", "columns": ["id"], "value": None, "binding": True,
                     "rule": "never a predictor", "settled_by": "agent:a", "confirmed": False}],
    "limitations": [{"kind": "critique", "text": "Read once.", "columns": []},
                    {"kind": "phase_exit_unmet", "text": "not concluded: entity", "columns": []},
                    {"kind": "finding_open", "text": "-1 may be a code", "columns": ["score"]}],
    "readiness": {"level": "analysis", "levels": [{"level": "analysis", "conditions": [
        {"name": "phase_exits_met", "holds": False, "why": "not concluded: entity, sampling"}]}]},
    "verification": {"id": "v1", "clean": True, "limitations": []},
    "dictionary": [{"column": "dose", "meaning": "Dose given", "unit": "mg", "role": "measure",
                    "sourced": True}],
    "understanding": {
        "domain": "home visits", "certainty": "uncertain", "history": "unknown",
        "datasheet": {"creator": "unknown", "sampling": "Patients of one clinic"},
        "unknowns": [{"what": "who was left out", "implication": "It may not hold elsewhere."}],
        "items": [{"topic": "entity", "conclusion": "A visit.", "confidence": "high",
                   "implication": "Rows repeat a patient.", "evidence": [], "unknowns": []}]},
}  # fmt: skip


def _set(contract, path, value):
    *way, last = path
    for key in way:
        contract = contract[key]
    contract[last] = value


def _asked(*edits, **asked):
    now = copy.deepcopy(BEFORE)
    for path, value in edits:
        _set(now, path, value)
    return changed_to_agree(BEFORE, now, **asked)


WHY = ("readiness", "levels", 0, "conditions", 0, "why")
KNOWN = ("understanding",)
TOPIC = (*KNOWN, "items", 0)
OTHER_TOPIC = BEFORE["understanding"]["items"][0] | {"topic": "provenance"}


@pytest.mark.parametrize("edits", [
    [((*KNOWN, "items"), [*BEFORE["understanding"]["items"], OTHER_TOPIC]),
     (("limitations", 1, "text"), "nothing left"), (WHY, "not concluded: sampling")],
    [((*KNOWN, "unknowns"), [*BEFORE["understanding"]["unknowns"],
                             {"what": "when", "implication": "x"}])],
    [((*KNOWN, "datasheet", "creator"), "A clinic"), ((*KNOWN, "history"), "raw")],
    [((*TOPIC, "evidence"), [{"ref": "column:id"}])],
    # the person confirmed what was proposed; a later platform words the same review another way
    [(("constraints", 0, "confirmed"), True), (("constraints", 0, "settled_by"), "person:p")],
    [(("limitations", 0, "text"), "Reviewed one time."), (("suite_version",), "1.4")],
])  # fmt: skip
def test_what_only_explains_asks_nobody(edits):
    assert _asked(*edits) == []


@pytest.mark.parametrize(("path", "value", "named"), [
    (("dictionary", 0, "meaning"), "Dose refused", "the meaning of dose"),
    ((*TOPIC, "implication"), "Each row stands alone.", "concluded about entity"),
    ((*TOPIC, "confidence"), "low", "concluded about entity"),
    ((*KNOWN, "domain"), "retail fraud", "what the data are about"),
    ((*KNOWN, "datasheet", "sampling"), "All patients", "where the data come from (sampling)"),
    ((*KNOWN, "unknowns"), [], "who was left out (taken away)"),
    (("constraints",), [], "id: never a predictor (taken away)"),
])  # fmt: skip
def test_a_change_of_meaning_or_of_a_limit_is_named_whoever_approved_the_steps(path, value, named):
    for approved in (False, True):
        (said,) = _asked((path, value), steps_approved=approved)
        assert named in said


def test_what_an_approved_step_brings_is_not_asked_again():
    brought = [(("limitations", 2, "text"), "24 cells read as missing"),
               (("verification", "limitations"), [{"check": "rare"}]),
               (("dictionary",), [*BEFORE["dictionary"], BEFORE["dictionary"][0]
                                  | {"column": "dose__missing"}])]  # fmt: skip
    assert _asked(*brought, steps_approved=True) == []
    assert len(_asked(*brought)) == 4  # a limit gone, a limit new, the checks and the column
