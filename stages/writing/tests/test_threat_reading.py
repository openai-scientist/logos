"""The threats the Writing Bank ties to a study are read against its record: whether each applies,
on a ground the record holds, which checks of the record test it and how fully, and which way it
would move the result. A second reader must bear a reading out, and must find that each check
tests the threat's mechanism, else the reading is unclear and the check is dropped. A threat that
applies and no check tests fully is a limitation; one the record cannot settle is a checklist
item."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import ConfoundingSensitivity

from logos_writing.evidence import build_ledger
from logos_writing.threat_reading import (
    SecondRead,
    ThreatRead,
    bank_feedback,
    check_catalogue,
    checklist_items,
    evalue_id,
    limitation_text,
    read_problems,
    read_threats,
    statement_id,
    unchecked,
)

from .support.data import erp_bytes

BASE = ExperimentResultPackage.model_validate(json.loads(erp_bytes()))
PKG = BASE.model_copy(
    update={
        "results": BASE.results.model_copy(
            update={
                "confounding_sensitivity": [
                    ConfoundingSensitivity(
                        comparison_id="A1",
                        hypothesis_id=BASE.results.comparisons[0].analysis_id,
                        status="computed",
                        measure="or",
                        contrast="one unit",
                        evalue_point=2.5,
                        evalue_limit=1.8,
                        conversion="rare outcome",
                    )
                ]
            }
        )
    }
)
EVIDENCE = SimpleNamespace(pkg=PKG, ledger=build_ledger(PKG))
STUDY = {"protocol": {"population": "students of one institution", "question": "q"}}
THREATS = [
    {
        "id": "vt.confounding",
        "name": "Confounding",
        "mechanism": "m.",
        "mitigation": "adjust and bound by an E-value.",
        "status": "draft",
        "tied_to": ["design:rd.x"],
    },
    {
        "id": "vt.ambiguous-temporal-precedence",
        "name": "Order",
        "mechanism": "o.",
        "mitigation": "landmark.",
        "status": "draft",
        "tied_to": ["design:rd.x"],
    },
]
CTX = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review"))


def _ask(first: dict, second: dict, seen: list | None = None):
    def ask(ctx, name, *, role, system, task, schema, check):
        assert schema in (ThreatRead, SecondRead)
        if seen is not None:
            seen.append(task)
        out = schema.model_validate(first if schema is ThreatRead else second)
        return out, check(out, True)

    return ask


def _read(first: dict, second: dict, threats=THREATS, seen=None) -> dict[str, dict]:
    table = read_threats(_ask(first, second, seen), CTX, threats, STUDY, EVIDENCE)
    return {t["threat"]: t for t in table}


def _reading(threat: str, applies: str, **more) -> dict:
    return {
        "threat": threat,
        "applies": applies,
        "ground": "the rows are one institution's students",
        "refs": ["protocol.population"],
        **more,
    }


def _verdict(threat: str, reading: str = "agree", **more) -> dict:
    return {"threat": threat, "reading": reading, **more}


def test_the_reader_sees_every_check_of_the_record_with_what_it_changes():
    catalogue = {c["id"]: c for c in check_catalogue(PKG)}
    kinds = {c["kind"].split(",")[0] for c in catalogue.values()}
    assert {"analysis", "comparison", "assumption check"} <= kinds
    assert catalogue[evalue_id("A1")]["ledger"] == ["A1.evalue", "A1.evalue-limit"]
    seen: list = []
    _read({"readings": []}, {"verdicts": []}, seen=seen)
    assert seen[0]["checks"] and seen[0]["study"] == STUDY


def test_the_ledger_holds_the_evalues_of_the_record():
    ledger = EVIDENCE.ledger
    assert ledger["A1.evalue"].value == 2.5 and ledger["A1.evalue-limit"].value == 1.8
    assert "unmeasured confounder" in ledger["A1.evalue"].label


def test_a_check_that_tests_the_mechanism_fully_leaves_no_limitation():
    analysis = PKG.protocol.specification.analyses[0].analysis_id
    first = {"readings": [_reading("vt.confounding", "yes", checks=[analysis])]}
    second = {
        "verdicts": [_verdict("vt.confounding", checks=[{"check": analysis, "tests": "tests"}])]
    }
    table = _read(first, second, THREATS[:1])
    assert table["vt.confounding"]["coverage"] == "full"
    assert unchecked(list(table.values())) == []


def test_a_check_that_tests_part_of_it_leaves_a_limitation_with_what_stays_untested():
    first = {
        "readings": [
            _reading(
                "vt.confounding", "yes", checks=[evalue_id("A1")], direction="Toward no effect."
            )
        ]
    }
    second = {
        "verdicts": [
            _verdict(
                "vt.confounding",
                checks=[
                    {
                        "check": evalue_id("A1"),
                        "tests": "partly",
                        "untested": "whether such a confounder exists",
                    }
                ],
            )
        ]
    }
    t = _read(first, second, THREATS[:1])["vt.confounding"]
    assert t["coverage"] == "partial" and unchecked([t]) == [t]
    text = limitation_text(t, EVIDENCE.ledger)
    assert "{{A1.evalue}}" in text and "{{A1.evalue-limit}}" in text
    assert "which leaves open: whether such a confounder exists." in text
    assert "Its direction if it holds: toward no effect." in text


def test_a_check_the_second_reader_finds_off_the_mechanism_is_dropped():
    analysis = PKG.protocol.specification.analyses[0].analysis_id
    first = {"readings": [_reading("vt.confounding", "yes", checks=[analysis])]}
    second = {
        "verdicts": [
            _verdict(
                "vt.confounding",
                checks=[{"check": analysis, "tests": "not"}],
                why="adjusting for measured covariates does not test unmeasured ones",
            )
        ]
    }
    t = _read(first, second, THREATS[:1])["vt.confounding"]
    assert t["checks"] == [] and t["coverage"] == "none" and unchecked([t]) == [t]
    assert "no analysis that checks it" in limitation_text(t)


def test_an_answer_that_cites_nothing_the_record_holds_is_unclear():
    first = {
        "readings": [
            {"threat": "vt.confounding", "applies": "no", "ground": "g", "refs": ["nowhere.x"]},
            {"threat": "vt.ambiguous-temporal-precedence", "applies": "no", "ground": "g"},
        ]
    }
    second = {"verdicts": [_verdict(t["id"]) for t in THREATS]}
    table = _read(first, second)
    assert {t["applies"] for t in table.values()} == {"unclear"}
    assert all("cites nothing" in t["why"] for t in table.values())


def test_a_reading_the_second_reader_does_not_bear_out_is_a_checklist_item_not_a_limit():
    first = {"readings": [_reading(t["id"], "no") for t in THREATS]}
    second = {
        "verdicts": [
            _verdict("vt.confounding", "disagree", why="the record is silent on it"),
            _verdict("vt.ambiguous-temporal-precedence"),
        ]
    }
    table = _read(first, second)
    assert table["vt.confounding"]["applies"] == "unclear"
    assert table["vt.ambiguous-temporal-precedence"]["applies"] == "no"
    assert unchecked(list(table.values())) == []
    items = checklist_items(list(table.values()))
    assert len(items) == 1 and "Confounding" in items[0] and "silent" in items[0]


def test_a_draft_entry_whose_reasoning_does_not_stand_is_set_aside_and_told_to_the_bank():
    first = {
        "readings": [
            _reading(
                "vt.confounding",
                "yes",
                entry_holds=False,
                entry_note="the design assigned the exposure at random",
            )
        ]
    }
    second = {"verdicts": [_verdict("vt.confounding", entry_holds=False)]}
    t = _read(first, second, THREATS[:1])["vt.confounding"]
    assert t["applies"] == "no" and "at random" in t["why"]
    assert bank_feedback([t])[0]["kind"] == "entry_does_not_hold"


def test_a_threat_the_bank_lacks_is_read_like_a_draft_and_proposed_to_the_bank():
    added = {
        "name": "Grade inflation over cohorts",
        "mechanism": "grading standards drift between cohorts.",
        "mitigation": "compare cohorts.",
        "ground": "one institution's students",
        "refs": ["protocol.population"],
    }
    first = {"readings": [_reading(t["id"], "no") for t in THREATS], "added": [added]}
    second = {"verdicts": [*(_verdict(t["id"]) for t in THREATS), _verdict(added["name"])]}
    table = _read(first, second)
    t = table["new.grade-inflation-over-cohorts"]
    assert t["status"] == "proposed" and t["applies"] == "yes" and unchecked([t]) == [t]
    assert bank_feedback([t])[0]["kind"] == "proposed"
    assert any("bank lacks" in x for x in checklist_items([t]))
    # with no second reader bearing it out, it is only a suggestion
    second["verdicts"][-1] = _verdict(added["name"], "disagree")
    assert _read(first, second)["new.grade-inflation-over-cohorts"]["applies"] == "unclear"


def test_code_checks_refs_and_checks_against_the_record_and_that_each_threat_is_read():
    ids = {c["id"] for c in check_catalogue(PKG)}
    bad = ThreatRead.model_validate(
        {
            "readings": [
                {"threat": "vt.confounding", "applies": "no", "checks": ["Z9"]},
            ]
        }
    )
    found = read_problems(bad, THREATS, ids, STUDY, EVIDENCE.ledger)
    assert any("give the ground" in p for p in found)
    assert any("name in refs" in p for p in found)
    assert any("Z9 is no check" in p for p in found)
    assert any("read threat vt.ambiguous-temporal-precedence" in p for p in found)
    wrong = ThreatRead.model_validate(
        {"readings": [_reading(t["id"], "yes", refs=["protocol.nothing"]) for t in THREATS]}
    )
    assert any(
        "holds no protocol.nothing" in p for p in read_problems(wrong, THREATS, ids, STUDY, {})
    )
    good = ThreatRead.model_validate(
        {"readings": [_reading(t["id"], "yes", refs=["A1.evalue"]) for t in THREATS]}
    )
    assert read_problems(good, THREATS, ids, STUDY, EVIDENCE.ledger) == []


def test_the_limitation_of_a_threat_has_an_id_of_its_own():
    assert (
        statement_id("vt.ambiguous-temporal-precedence")
        == "LIM-threat-ambiguous-temporal-precedence"
    )


def test_a_reading_the_researcher_changed_at_the_lock_may_cite_their_reason():
    seen: list = []
    first = {
        "readings": [
            _reading("vt.confounding", "yes", refs=["researcher"]),
            _reading("vt.ambiguous-temporal-precedence", "no"),
        ]
    }
    second = {"verdicts": [_verdict(t["id"]) for t in THREATS]}
    comment = {"text": "confounding applies: no one assigned the exposure"}
    table = read_threats(
        _ask(first, second, seen), CTX, THREATS, STUDY, EVIDENCE, comments=[comment]
    )
    assert seen[0]["researcher_comments"] == [comment]
    assert {t["threat"]: t["applies"] for t in table}["vt.confounding"] == "yes"
    # with no comment, the same ref cites nothing the record holds
    again = _read(first, second)
    assert again["vt.confounding"]["applies"] == "unclear"


def test_both_readers_are_told_a_check_that_bounds_a_threat_tests_it_only_in_part():
    from logos_writing.threat_reading import SECOND_READ, THREAT_READ

    for prompt in (THREAT_READ, SECOND_READ):
        said = " ".join(prompt.split())
        assert "sensitivity analysis" in said and "rules" in said
        # the principle is general; what a threat's own checks are is the bank's mitigation
        assert "E-value" not in said
    said = " ".join(SECOND_READ.split())
    assert (
        'how strong the mechanism would have to be to change a result bounds it: "partly"' in said
    )


def test_a_reporting_guideline_the_bank_lacks_is_proposed_when_a_second_reader_agrees():
    from logos_writing.threat_reading import AddedStandard, ThreatRead, standard_items

    standard = {
        "name": "TRIPOD+AI",
        "why": "the question asks how well an outcome can be predicted",
        "ground": "the record's question asks for prediction",
        "refs": ["protocol.question"],
    }
    ThreatRead.model_validate({"readings": [], "added_standards": [standard]})
    assert AddedStandard.model_validate(standard).name == "TRIPOD+AI"
    (item,) = standard_items([standard])
    assert "TRIPOD+AI" in item and "Proposed to the bank" in item


def test_only_a_guideline_on_a_ground_the_record_holds_and_borne_out_is_kept():
    keep = {
        "name": "TRIPOD+AI",
        "why": "it predicts an outcome",
        "ground": "the population",
        "refs": ["protocol.population"],
    }
    doubted = {**keep, "name": "CONSORT"}
    loose = {**keep, "name": "STARD", "refs": ["protocol.nowhere"]}
    first = {"readings": [], "added_standards": [keep, doubted, loose]}
    second = {
        "verdicts": [
            _verdict("TRIPOD+AI"),
            _verdict("CONSORT", "disagree"),
            _verdict("STARD"),
        ]
    }
    found: list = []
    read_threats(_ask(first, second), CTX, THREATS, STUDY, EVIDENCE, standards=found)
    assert [s["name"] for s in found] == ["TRIPOD+AI"]


def test_a_ref_names_one_field_however_the_reader_writes_its_path():
    """A reader cites a field of the study by its path. The task gives the study under a name and
    the ledger as lines: a path with that name before it, a field set under a parent it does not
    have, and a ledger line copied whole all name what the record holds."""
    from logos_writing.threat_reading import held_refs, ledger_key, resolves

    study = {
        "case": {"intent": "decide", "problem": ""},
        "protocol": {"question": "how well?"},
        "deviations": [{"deviation_id": "D1"}],
    }
    for path in ("case.intent", "study.case.intent", "study.protocol.deviations", "deviations.0"):
        assert resolves(path, study), path
    # A field the record leaves empty, or does not have, is still not held.
    for path in ("case.problem", "study.case.problem", "study.protocol.verdicts", "study", ""):
        assert not resolves(path, study), path
    ledger = {"A1": 1, "A1.ci": 2}
    assert ledger_key("ledger:A1.ci = [0.097, 0.134] (95% interval of the gain)") == "A1.ci"
    assert ledger_key("study.ledger.A1") == "A1" and ledger_key("A1") == "A1"
    given = ["A1", "ledger:A1.ci = [0.097, 0.134] (95% interval)", "ledger.A1", "study.ledger"]
    assert held_refs(given, study, ledger, set()) == given
    assert held_refs(["ledger:A9 = 3 (none)", "ledger.A9"], study, ledger, set()) == []
    assert held_refs(["study.ledger"], study, {}, set()) == []


def test_a_threat_whose_ground_is_a_limit_the_record_states_is_stated_once_there():
    """The record states some limits itself: a condition of the evidence, a violated check, the
    exclusion rule. A threat whose reading cites one of them is that limitation read as a
    threat, so it gets no second statement; a threat that cites none keeps its own."""
    from logos_writing.threat_reading import stated_in, stating

    limits = {"LIM-condition-1", "LIM-condition-3-7", "LIM-independence", "LIM-exclusion"}
    assert stating(["protocol.population", "assurance.conditions.0"], limits) == ["LIM-condition-1"]
    # Conditions worded alike are one statement that names them all.
    assert stating(["study.assurance.conditions.6"], limits) == ["LIM-condition-3-7"]
    assert stating(["assurance.conditions.2.text"], limits) == ["LIM-condition-3-7"]
    assert stating(["independence", "protocol.exclusion_rule"], limits) == [
        "LIM-independence",
        "LIM-exclusion",
    ]
    # A condition the paper does not state, a check that held, a field with no limit of its own.
    assert stating(["assurance.conditions.4", "normality", "protocol.question", "A5"], limits) == []
    assert stated_in({"threat": "vt.low-power"}) == "LIM-threat-low-power"
    told = {"threat": "vt.single-dataset-generalisation", "stated_by": ["LIM-condition-1"]}
    assert stated_in(told) == "LIM-condition-1"


def test_a_ground_may_cite_a_flag_a_deviation_or_a_hypothesis_by_its_id():
    """The record names its flags, deviations and hypotheses by id as it names its checks: a
    reading that cites one cites the record (a stopped run sent a reading back for the flag
    F-early)."""
    from logos_writing.threat_reading import ThreatRead, ThreatReading, read_problems

    read = ThreatRead(
        readings=[ThreatReading(threat="vt.x", applies="yes", ground="g", refs=["F-early", "H3"])]
    )
    threats = [{"id": "vt.x"}]
    (told,) = read_problems(read, threats, set(), {}, {})
    assert "the record holds no F-early, H3" in told
    assert read_problems(read, threats, set(), {}, {}, named=frozenset({"F-early", "H3"})) == []


def test_what_the_checks_leave_open_is_said_once():
    """A judge answers for each check, so one point came back for H1, H2 and H3 in turn."""
    from logos_writing.threat_reading import left_open

    said = (
        "Holm adjustment addresses the family for H1; Holm adjustment addresses the family for "
        "H2.; The tests outside the family stay unadjusted."
    )
    assert left_open(said) == (
        "Holm adjustment addresses the family for H1; The tests outside the family stay unadjusted"
    )
    assert left_open("") == ""


def test_the_second_reader_is_told_which_items_its_verdicts_are_on():
    """COIL run 7: the second reader left out the threats the first had added and answered again
    whole for them, 31 seconds."""
    seen: list = []
    first = {"readings": [_reading(t["id"], "yes") for t in THREATS]}
    _read(first, {"verdicts": [_verdict(t["id"]) for t in THREATS]}, seen=seen)
    (second,) = [t for t in seen if t["kind"] == "threat_read_check"]
    assert second["verdict_on"] == [r["threat"] for r in second["readings"]]
    assert set(second["verdict_on"]) == {t["id"] for t in THREATS}


def test_a_verdict_a_later_answer_leaves_out_stands_as_it_was_given():
    """COIL run 52a0fa62: told of three verdicts it had left out, the second reader wrote all of
    them again, 31 seconds after 17."""
    from logos_writing.steps.common import entries_kept

    kept = entries_kept(*SecondRead.ENTRIES)
    before = SecondRead.model_validate({"verdicts": [_verdict("a"), _verdict("b", "disagree")]})
    later = SecondRead.model_validate({"verdicts": [_verdict("b", "agree"), _verdict("c")]})
    assert kept(later, before) == []
    assert [(v.threat, v.reading) for v in later.verdicts] == [
        ("b", "agree"),
        ("c", "agree"),
        ("a", "agree"),
    ]
    first = SecondRead.model_validate({"verdicts": [_verdict("a")]})
    assert kept(first, None) == [] and len(first.verdicts) == 1
