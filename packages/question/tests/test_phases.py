import pytest

from logos_data.objects import PhaseEntered
from logos_data.record import MemoryRecord
from logos_question import data_view, ethics, framing, phases
from logos_question.objects import (
    Chain,
    Critique,
    Decision,
    Gap,
    Handed,
    Hypothesis,
    Question,
    SourceCard,
)


def _states(record, data=None, **kw):
    return {p["key"]: p["state"] for p in phases.progress(record, data, **kw)}


def _exit(record, key, data=None, **kw):
    row = next(p for p in phases.progress(record, data, **kw) if p["key"] == key)
    return {e["key"]: e["met"] for e in row["exit"]}


def _question(family, targets, ceiling, **extra):
    return Question(
        text="What share of students work?",
        source="researcher",
        kind=family,
        family=family,
        targets=targets,
        ceiling=ceiling,
        proposed_by="agent:q",
        **extra,
    )


def test_nine_phases_start_at_frame():
    out = phases.progress(MemoryRecord(), None)
    assert [p["phase"] for p in out] == list(range(9))
    assert out[0]["current"] and out[0]["state"] == "in_progress"
    assert out[-1]["key"] == "handoff"


def test_every_exit_condition_carries_a_plain_hint_of_what_to_do_next():
    keys = {(p, k) for p, exits in phases.EXITS.items() for k, _ in exits}
    assert keys == set(phases.HINTS)
    for row in phases.progress(MemoryRecord(), None):
        assert all(c["hint"].strip() for c in row["exit"])


def test_frame_waits_for_the_goal_and_for_ethics_when_sensitive():
    record = MemoryRecord()
    assert _exit(record, "frame") == {
        "goal": False, "domain": True, "sensitive": False, "ethics": True
    }  # fmt: skip
    record.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:dat"))
    record.append(Decision(stop="sensitive", subject="study", choice="yes", by="person:dat"))
    assert _exit(record, "frame")["ethics"] is False
    record.append(Decision(stop="ethics", subject="purpose", choice="a survey", by="person:dat"))
    assert _exit(record, "frame")["ethics"] is False  # both questions about the data
    record.append(Decision(stop="ethics", subject="identify", choice="no", by="person:dat"))
    assert _states(record)["frame"] == "done"
    shown = {i["key"]: i for i in phases.progress(record, None)[0]["ethics"]["items"]}
    assert [k for k, i in shown.items() if i["answered"]] == ["purpose", "identify", "transparency"]
    assert shown["harm"]["when"] == "question" and shown["transparency"]["when"] == "system"


def test_not_knowing_whether_the_study_is_sensitive_asks_the_ethics_checklist():
    record = MemoryRecord()
    record.append(Decision(stop="goal", subject="study", choice="learn", by="person:dat"))
    record.append(
        Decision(stop="sensitive", subject="study", choice="", known=False, by="person:dat")
    )
    assert _exit(record, "frame")["ethics"] is False
    record.append(Decision(stop="sensitive", subject="study", choice="no", by="person:dat"))
    assert _states(record)["frame"] == "done"


@pytest.mark.parametrize(
    ("choice", "sensitive"),
    [("no", False), ("No, it does not", False), ("Không", False),
     ("Không có dữ liệu nhạy cảm", False), ("yes", True), ("Có", True), ("nobody knows", True)],
)  # fmt: skip
def test_a_no_in_the_researchers_own_words_is_read_as_not_sensitive(choice, sensitive):
    record = MemoryRecord()
    record.append(Decision(stop="sensitive", subject="study", choice=choice, by="person:dat"))
    assert phases.sensitive_of(record) is sensitive


@pytest.mark.parametrize(
    ("text", "kind"),
    [("gender", "sex_gender"), ("Giới tính", "sex_gender"), ("dan_toc", "ethnicity_race"),
     ("household_income", "income"), ("bệnh nền", "health"), ("religion", "religion"),
     ("Chẩn đoán: M ác tính, B lành tính", "health"), ("tumor size", "health"),
     ("trace_id", None), ("sextant", None), ("lượng mưa", None), ("gpa", None)],
)  # fmt: skip
def test_code_reads_a_sensitive_column_from_its_name_or_meaning(text, kind):
    assert data_view.sensitive_kind(text) == kind


def _with_data(**extra):
    base = dict(
        version="v", columns=frozenset({"work_hours", "gpa", "ethnicity"}), roles={},
        confirmed={}, domain="student life", certainty="settled", domain_by_person=False,
        sensitive={"ethnicity": "ethnicity_race"},
    )  # fmt: skip
    return data_view.DataView(**{**base, **extra})


def test_with_data_the_researcher_is_not_asked_again_whether_the_data_is_sensitive():
    record = MemoryRecord()
    record.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:dat"))
    targets = {"outcome": ["gpa"], "exposure": ["work_hours"]}
    record.append(_question("associate", targets, "explore"))
    assert _exit(record, "frame", _with_data()) == {
        "goal": True, "domain": True, "sensitive": True, "ethics": True
    }  # fmt: skip


def test_with_data_a_question_on_a_sensitive_column_asks_the_ethics_checklist():
    record = MemoryRecord()
    record.append(Decision(stop="goal", subject="study", choice="decide a fund", by="person:dat"))
    targets = {"outcome": ["gpa"], "exposure": ["ethnicity"]}
    record.append(_question("associate", targets, "explore"))
    data = _with_data()
    assert _exit(record, "frame", data)["ethics"] is False
    row = phases.progress(record, data)[0]
    assert row["sensitive_columns"] == ["ethnicity"]
    for key in ethics.DATA_KEYS:
        record.append(Decision(stop="ethics", subject=key, choice="answered", by="person:dat"))
    assert _exit(record, "frame", data)["ethics"] is True


def test_a_critique_is_stale_once_a_question_changes():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(Critique(state="not_independent", reason="missing", on=phases.subjects(record)))
    assert _exit(record, "check")["critique"] is True
    record.append(_question("explore", {}, "explore"))
    assert phases.critique_state(record) == "stale"
    assert _exit(record, "check")["critique"] is False


def test_a_describe_study_skips_theory_threats_and_hypotheses():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    states = _states(record)
    assert [states[k] for k in ("theory", "threats", "hypotheses")] == ["not_applicable"] * 3


def test_a_prediction_question_names_its_threats_a_leak_or_a_tuned_evaluation():
    record = MemoryRecord()
    record.append(_question("predict", {}, "explore"))
    assert _exit(record, "threats") == {"named": False, "sketched": True, "reviewed": False}


def test_an_effect_question_needs_threats_review_and_a_hypothesis():
    record = MemoryRecord()
    question = record.append(_question("effect", {}, "explore"))
    assert _states(record)["theory"] != "not_applicable"
    assert _exit(record, "threats") == {"named": False, "sketched": False, "reviewed": False}
    assert _exit(record, "hypotheses") == {"standing": False}
    record.append(
        Hypothesis(
            question=question.id,
            form="effect",
            statement="More hours, lower GPA.",
            refuted_if="Inside the SESOI.",
            chain=Chain(
                theory="Time allocation",
                theory_grounds=["sourcecard-1"],
                mechanism="Work hours displace study hours",
            ),
            look="before",
            proposed_by="agent:q",
        )
    )
    assert _exit(record, "hypotheses") == {"standing": True}


def test_only_the_latest_version_of_a_question_counts():
    record = MemoryRecord()
    old = record.append(_question("effect", {}, "causal"))
    assert _exit(record, "question")["framed"] is False
    record.append(_question("describe", {}, "describe", based_on=[old.id]))
    assert _exit(record, "question") == {"candidates": True, "framed": True, "decides": False}


def test_the_use_alone_meets_the_goal_and_a_and_b_are_asked_once_a_question_exists():
    record = MemoryRecord()
    framing.write_purpose(record, use="Decide on a support fund", by="person:a")
    assert _exit(record, "frame")["goal"] is True
    record.append(_question("describe", {}, "describe"))
    assert _exit(record, "question")["decides"] is False
    framing.write_outcomes(record, if_a="open the fund", if_b="spend elsewhere", by="person:a")
    assert _exit(record, "question")["decides"] is True
    assert framing.purpose(record).use == "Decide on a support fund"


def test_not_knowing_what_a_and_b_lead_to_does_not_block():
    record = MemoryRecord()
    record.append(_question("describe", {}, "describe"))
    record.append(
        Decision(
            stop=phases.DECIDES,
            subject="outcomes",
            choice="Tôi không biết",
            known=False,
            by="person:a",
        )  # fmt: skip
    )
    assert _exit(record, "question")["decides"] is True


def test_literature_keeps_only_checked_quotes_and_gaps_need_a_person():
    record = MemoryRecord()
    unchecked = record.append(
        SourceCard(title="Work and grades", included=True, reason="on topic", proposed_by="agent:q")
    )
    assert _exit(record, "literature") == {
        "protocol": False, "screened": True, "quotes": False, "appraised": False
    }  # fmt: skip
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[unchecked.id],
        )
    )
    assert _exit(record, "gaps")["named"] is False
    checked = record.append(
        SourceCard(
            title="Work in Vietnam",
            quote="x",
            quote_checked=True,
            included=True,
            reason="on topic",
            proposed_by="agent:q",
        )
    )
    record.append(
        Gap(
            kind="context",
            text="No study of Vietnamese students",
            proposed_by="agent:q",
            based_on=[checked.id],
        )
    )
    assert _exit(record, "gaps") == {"named": True, "confirmed": False, "refined": False}


def test_the_questions_are_read_again_against_the_gap_and_a_change_of_meaning_reopens_it():
    record = MemoryRecord()
    draft = record.append(_question("describe", {}, "describe"))
    record.append(Decision(stop="gap", subject="study", choice="context", by="person:dat"))
    assert _exit(record, "gaps")["refined"] is False
    record.append(Decision(stop="refine", subject="study", choice="kept", by="person:dat"))
    assert _exit(record, "gaps")["refined"] is True
    named = draft.model_copy(
        update={"id": "q-threats", "threats": ["income"], "based_on": [draft.id]}
    )
    record.append(named)
    assert _exit(record, "gaps")["refined"] is True
    narrowed = named.model_copy(
        update={"id": "q-narrow", "population": "Vietnamese students", "based_on": [named.id]}
    )
    record.append(narrowed)
    assert _exit(record, "gaps")["refined"] is False
    record.append(Decision(stop="refine", subject="study", choice="revised", by="person:dat"))
    assert _exit(record, "gaps")["refined"] is True
    record.append(_question("describe", {}, "describe"))
    assert _exit(record, "gaps")["refined"] is False


def test_handoff_needs_one_chosen_main_question():
    record = MemoryRecord()
    chosen = record.append(_question("describe", {}, "describe", main=True, chosen_by="person:dat"))
    assert _exit(record, "handoff") == {"chosen": True, "purpose_fit": False, "ethics": True,
                                       "handed": False}
    record.append(Handed(question=chosen.id, document_sha256="a" * 64, by="person:dat"))
    assert _exit(record, "handoff") == {"chosen": True, "purpose_fit": False, "ethics": True,
                                       "handed": True}
    record.append(Decision(stop="sensitive", subject="study", choice="yes", by="person:dat"))
    # the questions about the question are asked once there is one
    record.append(Decision(stop="ethics", subject="harm", choice="no", by="person:dat"))
    assert _exit(record, "handoff")["ethics"] is False
    record.append(Decision(stop="ethics", subject="overreach", choice="no", by="person:dat"))
    assert _exit(record, "handoff")["ethics"] is True


def test_an_uncertain_domain_holds_frame_until_a_person_decides():
    from tests.test_rules import _record

    record = _record(certainty="uncertain")
    data = data_view.read(record)
    assert _exit(record, "frame", data)["domain"] is False
    record.append(Decision(stop="domain", subject="data", choice="student life", by="person:dat"))
    assert _exit(record, "frame", data)["domain"] is True


def test_phases_of_the_stage_never_move_the_data_stage():
    record = MemoryRecord()
    phases.change_phase(record, None, "question", by="person:dat", summary="set the goal")
    assert phases.current_phase(record) == "question"
    assert list(record.items(PhaseEntered)) == []
    with pytest.raises(ValueError, match="needs a reason"):
        phases.change_phase(record, None, "frame", by="person:dat", summary="back")
    with pytest.raises(ValueError, match="needs a summary"):
        phases.change_phase(record, None, "gaps", by="person:dat", summary="  ")
    phases.change_phase(
        record, None, "frame", by="person:dat", summary="back", reason="the goal changed"
    )
    assert phases.current_phase(record) == "frame"


def test_moving_on_with_a_phase_unfinished_carries_its_open_conditions():
    record = MemoryRecord()
    plan = phases.phase_change(record, None, "literature")
    assert plan["from"] == "frame" and plan["back"] is False
    assert plan["carried"] and all(
        t.startswith(("Mục tiêu", "Loại câu hỏi")) for t in plan["carried"]
    )
    assert record.lines == []  # a preview writes nothing
    done, _ = phases.change_phase(record, None, "literature", by="person:dat", summary="skip")
    assert done.carried == plan["carried"]
    phases.change_phase(record, None, "frame", by="person:dat", summary="b", reason="redo")
    assert phases.summaries(record)[-1].carried == []  # going back carries nothing
    assert phases.carried(record) == plan["carried"]


def test_code_proposes_what_it_sees_about_identifying_a_person():
    data = data_view.DataView(
        version="v1", columns=frozenset({"ho_ten", "gpa", "khoa"}), rows=20,
        roles={}, confirmed={}, domain=None, certainty=None, domain_by_person=False,
        distinct={"khoa": 10, "gpa": 2},
    )  # fmt: skip
    seen = ethics.identify_seen(data)
    assert seen["identifiers"] == ["ho_ten"] and seen["small_groups"] == ["khoa"]
    assert ethics.identify_seen(None)["text"] == ""


def test_a_measured_value_is_not_read_as_a_small_group():
    # a radius holds nearly one value a row, yet it names nobody; a hometown with few rows may
    data = data_view.DataView(
        version="v1", columns=frozenset({"radius", "que_quan"}), rows=569,
        roles={"radius": "measure"}, confirmed={"que_quan": "stratum"}, domain=None,
        certainty=None, domain_by_person=False, distinct={"radius": 456, "que_quan": 300},
    )  # fmt: skip
    assert ethics.small_groups(data, data.columns) == ["que_quan"]
    assert ethics.identify_seen(data)["small_groups"] == ["que_quan"]
