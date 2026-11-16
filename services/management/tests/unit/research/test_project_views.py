"""The project views are pure: the same records give the same views, a view never shows an
estimate, and a verdict word reaches a run only from another dataset snapshot."""

import json
import random
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from logos_contract import NOTE_MAX_CHARS

from management.research.project_record import note_refusal
from management.research.project_views import build_views, tried_counts

NOW = datetime(2026, 11, 2, tzinfo=UTC)
SNAP_A, SNAP_B = "a" * 64, "b" * 64
ROWS = "c" * 64
CLAIM = "remote_work|job_satisfaction|>0"
#: Values no view may show: the numbers of a result.
MARKERS = (0.123456789, 0.987654321, 0.000123456, 0.55555555)


def record(offset=0, *, kind="test", run=None, snapshot=SNAP_A, rows=ROWS, payload=None, **more):
    when = NOW + timedelta(minutes=offset)
    return SimpleNamespace(
        id=uuid4(),
        kind=kind,
        run_id=run or uuid4(),
        stage_run_id=uuid4(),
        claim_key=more.pop("claim_key", CLAIM if kind == "test" else None),
        claim_scope=more.pop("claim_scope", "s1"),
        hypothesis_ids=more.pop("hypothesis_ids", ["H1"]),
        snapshot_sha256=snapshot,
        rows=rows,
        observed_at=when,
        recorded_at=when,
        source=more.pop("source", "code"),
        payload=payload if payload is not None else {},
        **more,
    )


def a_test(offset=0, **more):
    payload = {
        "stage_key": "execution",
        "test_kind": "confirmatory",
        "verdict": "supported",
        "grade": "B",
    }
    return record(offset, payload=payload | more.pop("payload", {}), **more)


def views_of(records, snapshot=SNAP_B, run_id="run-now", **more):
    return build_views(
        records,
        run_id=run_id,
        viewer_snapshot=snapshot,
        problem="Compare two retrieval methods",
        tokens_used=10,
        token_budget=100,
        brief_chars=more.pop("brief_chars", 6000),
        lesson_min_runs=more.pop("lesson_min_runs", 3),
        run_files=more.pop("run_files", None),
    )


def text_of(views) -> str:
    return views.model_dump_json(by_alias=True)


def shows_estimate(value) -> bool:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return any(str(marker) in text for marker in MARKERS)


def planted(snapshot=SNAP_A):
    """A record whose payload holds the numbers of a result, as a careless writer might store."""
    return a_test(
        snapshot=snapshot,
        payload={
            "estimate": MARKERS[0],
            "ci_low": MARKERS[1],
            "ci_high": MARKERS[2],
            "p": MARKERS[3],
            "text": "a dead end in words",
        },
    )


def test_a_replay_of_the_records_gives_the_same_views_byte_for_byte():
    records = [a_test(i, run=uuid4()) for i in range(12)] + [
        record(
            20,
            kind="stage_outcome",
            claim_key=None,
            payload={"stage_key": "execution", "status": "FAILED", "gaps": ["g"], "text": "no"},
        )
    ]
    shuffled = records[:]
    random.Random(4).shuffle(shuffled)

    first, replay = views_of(records), views_of(shuffled)

    assert text_of(first) == text_of(replay)
    assert first.brief == replay.brief and first.brief


def test_no_view_shows_an_estimate_an_interval_or_a_p_value_and_the_matcher_finds_one_in_a_record():
    record_with_numbers = planted()
    assert shows_estimate(record_with_numbers.payload)  # the matcher finds the values when present

    for snapshot in (SNAP_A, SNAP_B, None):
        views = views_of([record_with_numbers, planted(SNAP_B)], snapshot=snapshot)
        assert not shows_estimate(text_of(views))
        assert views.records[0].text == "a dead end in words"  # the allowed words stay


def test_a_verdict_word_is_absent_on_the_same_snapshot_and_present_on_another():
    found = [a_test(snapshot=SNAP_A)]

    same = views_of(found, snapshot=SNAP_A)
    other = views_of(found, snapshot=SNAP_B)

    assert (same.records[0].verdict, same.records[0].grade) == (None, None)
    assert same.claims[0].verdicts == [] and same.claims[0].status == "unresolved"
    assert (other.records[0].verdict, other.records[0].grade) == ("supported", "B")
    assert other.claims[0].status == "supported"
    assert '"verdict":"supported"' not in text_of(same).replace(" ", "")
    assert '"verdict":"supported"' in text_of(other).replace(" ", "")


def test_a_run_whose_snapshot_is_unknown_sees_no_verdict_word():
    views = views_of([a_test(snapshot=SNAP_A)], snapshot=None)

    assert views.records[0].verdict is None and views.claims[0].verdicts == []


def test_two_verdicts_on_other_snapshots_that_disagree_make_the_claim_contested():
    found = [
        a_test(1, snapshot=SNAP_A),
        a_test(2, snapshot=SNAP_A, payload={"verdict": "not_supported"}),
    ]

    views = views_of(found, snapshot=SNAP_B)

    assert views.claims[0].status == "contested" and views.claims[0].tests == 2
    assert views.brief.index("is contested") > 0


def test_the_tried_ledger_counts_every_run_on_the_same_snapshot_and_rows_only():
    mine = uuid4()
    scan = {"test_kind": "subgroup_scan"}
    found = [
        a_test(1, payload=scan),
        a_test(2, payload=scan),
        a_test(3, payload=scan, rows="d" * 64),
        a_test(4, payload=scan, run=mine),  # a scan of the same run was tried on the same rows too
        a_test(5, payload={"test_kind": "confirmatory"}),
        a_test(6, payload=scan, snapshot=SNAP_B),
    ]

    counts = {(t.snapshot_sha256, t.rows, t.procedure): t.count for t in tried_counts(found)}

    assert counts == {
        (SNAP_A, ROWS, "subgroup_scan"): 3,
        (SNAP_A, "d" * 64, "subgroup_scan"): 1,
        (SNAP_A, ROWS, "confirmatory"): 1,
        (SNAP_B, ROWS, "subgroup_scan"): 1,
    }


def test_the_tried_ledger_counts_a_screen_of_many_tests_as_one_procedure():
    screen = {"test_kind": "exposure_scan", "count": 46}
    found = [a_test(1, payload=screen), a_test(2, payload=screen | {"count": 4})]

    (counted,) = tried_counts(found)

    assert (counted.count, counted.procedures) == (50, 2)


def test_the_brief_names_both_units_of_the_ledger():
    found = [a_test(1, payload={"test_kind": "exposure_scan", "count": 46})]

    views = views_of(found, snapshot=SNAP_A)

    assert "46 exposure_scan tests in 1 procedures already tried on these rows" in views.brief


def test_the_brief_stays_under_its_cap_with_fifty_runs_and_cuts_the_oldest_first():
    records = []
    for n in range(50):
        run = uuid4()
        records.append(a_test(n, run=run, claim_key=f"x{n:02d}|y|>0", snapshot=SNAP_A))
        records.append(
            record(
                n,
                kind="stage_outcome",
                run=run,
                claim_key=None,
                payload={
                    "stage_key": "execution",
                    "status": "FAILED",
                    "text": f"dead end {n:02d}",
                },
            )
        )

    views = views_of(records, snapshot=SNAP_A, brief_chars=1500)

    assert len(views.brief) <= 1500
    assert views.brief_cut > 0 and f"{views.brief_cut} older items cut" in views.brief
    assert views.brief.startswith("Research case: Compare two retrieval methods")
    assert "Dead ends (50)" in views.brief  # the count stays whatever is cut
    assert len(views.records) == 100  # project_records still has every item


def test_a_small_cap_still_holds_the_brief():
    views = views_of([a_test()], snapshot=SNAP_A, brief_chars=500)

    assert len(views.brief) <= 500 and views.brief_cut == 0


def test_a_review_finding_kind_that_recurs_becomes_a_lesson():
    findings = [
        record(i, kind="finding", claim_key=None, payload={"finding_kind": "power"})
        for i in range(3)
    ]

    assert views_of(findings).lessons == ["review finding 'power' recurred in 3 stage runs"]
    assert views_of(findings[:2]).lessons == []


def test_a_note_with_a_digit_or_an_unresolved_reference_is_refused_and_a_clean_one_is_kept():
    known = {str(uuid4())}
    (ref,) = known

    assert "digit" in note_refusal("the effect is 0.4 in the sample", known)
    assert "digit" in note_refusal("I tried 2 models", known)
    assert "do not exist" in note_refusal("see {{record:not-a-record}}", known)
    assert "do not exist" in note_refusal("see {{claim:no|such|>0}}", known)
    assert "digit" in note_refusal("see {{ref:" + ref + "}} for 3 cases", known)
    assert "characters" in note_refusal("x" * (NOTE_MAX_CHARS + 1), known)
    assert note_refusal("   ", known) is not None
    # positive control: the same checks pass a note that follows the rules
    assert note_refusal(f"the dead end is described in {{{{record:{ref}}}}}", known) is None
    claim = "remote_work|job_satisfaction|>0"
    assert note_refusal("the claim {{claim:" + claim + "}} is open", known, {claim}) is None
    assert note_refusal("a subgroup of the older cohort looked different", known) is None


def test_the_brief_of_a_later_run_holds_what_the_researcher_decided_and_not_what_a_model_did():
    asked = {"stage_key": "experiment_design", "status": "answer_gate"}
    mine = record(
        kind="answer",
        source="researcher",
        payload=asked | {"text": "Lock the whole analysis plan. - Approve"},
    )
    pi = record(kind="answer", source="model", payload=asked | {"text": "PI picked option a"})
    brief = views_of([mine, pi]).brief
    assert "Decisions of the researcher:" in brief
    assert "- experiment_design: Lock the whole analysis plan. - Approve" in brief
    # positive control: the matcher finds the model's line if it were listed
    assert "PI picked option a" not in brief
    assert "Decisions of the researcher" not in views_of([pi]).brief


def test_a_gate_keeps_its_decision_line_without_the_frame_label():
    from management.research.project_record import gate_question

    prompt = "Decision: Lock the whole analysis plan.\nThe data shows: plan\nSuggested: Approve."
    assert gate_question({"prompt": prompt}) == {"question": "Lock the whole analysis plan."}
    assert gate_question({"prompt": "Allow x?"}) == {"question": "Allow x?"}
    assert gate_question(None) == {} and gate_question({"prompt": " "}) == {}
    long = gate_question({"prompt": "word " * 100})["question"]
    assert len(long) <= 200 and long.endswith("...")


def kept(word, *, run, snapshot=SNAP_A, offset=0, topic="outcome", column="outcome"):
    payload = {"stage_key": "dataset", "topic": topic, "column": column, "word": word}
    return record(
        offset,
        kind="answer",
        source="researcher",
        run=run,
        snapshot=snapshot,
        payload=payload | {"text": "Choose the outcome column of your study."},
    )


def test_a_stage_run_that_starts_again_gets_the_answers_an_earlier_stage_run_of_its_run_got():
    """The viewing run's own answers are offered: a stage run that started from nothing inside the
    run has lost them, and they are the researcher's."""
    views = views_of([kept("income", run="run-now")], snapshot=SNAP_A)
    (answer,) = views.earlier_answers
    assert (answer.topic, answer.column, answer.word) == ("outcome", "outcome", "income")
    assert answer.run_id == "run-now"
    assert answer.question == "Choose the outcome column of your study."
    assert "outcome of outcome: income (earlier in this run" in views.brief
    # positive control: the same answer made on another file is never offered
    elsewhere = [kept("income", run="run-now", snapshot=SNAP_B)]
    assert views_of(elsewhere, snapshot=SNAP_A).earlier_answers == []
    assert [a.word for a in views_of(elsewhere, snapshot=SNAP_B).earlier_answers] == ["income"]


def test_an_answer_given_before_the_snapshot_was_known_matches_by_the_file_its_run_read():
    """A dataset stage answers before the case names a snapshot: the record has none, and the file
    each run was started on decides."""
    earlier = kept("income", run="run-1", snapshot=None)
    files = {"run-1": SNAP_A, "run-now": SNAP_A}
    views = views_of([earlier], snapshot=None, run_files=files)
    assert [a.word for a in views.earlier_answers] == ["income"]
    # positive control: the next run read another file, so nothing is offered
    other = views_of([earlier], snapshot=None, run_files={"run-1": SNAP_A, "run-now": SNAP_B})
    assert other.earlier_answers == []
    # and without the file of the earlier run nothing is known
    assert views_of([earlier], snapshot=None, run_files={"run-now": SNAP_A}).earlier_answers == []
