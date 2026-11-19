"""The project views are pure: the same records give the same views, a view never shows an
estimate, and a verdict word reaches a run only from another dataset snapshot."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from logos_contract import NOTE_MAX_CHARS

from management.research.project_record import note_refusal
from management.research.project_views import build_views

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
