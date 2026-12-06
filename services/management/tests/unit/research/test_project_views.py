"""The project views are pure: the same records give the same views, a view never shows an
estimate, and a verdict word reaches a run only from another dataset snapshot."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_contract import NOTE_MAX_CHARS

from management.research.project_record import note_refusal
from management.research.project_views import (
    EarlierTry,
    build_views,
    earlier_entries,
    lineage,
    open_requests,
)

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
        supersedes=more.pop("supersedes", None),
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
        scope=more.pop("scope", None),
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


def digest(artifact):
    return hashlib.sha256(artifact.encode()).hexdigest()


def an_object(offset, artifact, stage_run, pins=(), schema="x/v1", sha=None, **more):
    payload = {
        "stage_key": more.pop("stage_key", "execution"),
        "schema_id": schema,
        "artifact_id": artifact,
        "sha256": sha or digest(artifact),
        "pins": [{"artifact_id": p, "schema_id": "x/v1", "sha256": digest(p)} for p in pins],
    }
    found = record(offset, kind="object", payload=payload, **more)
    found.stage_run_id = stage_run
    return found


def a_request(offset, to="hypothesis", state="open", **payload):
    body = {
        "from_scope": "execution",
        "to": to,
        "request_kind": "revisit",
        "reasons": ["the exposure is measured after the outcome"],
        "evidence_refs": ["rec-1"],
        "request_state": state,
    }
    return record(offset, kind="request", source="model", payload=body | payload)


def test_the_live_view_shows_requests_and_pins_and_never_a_number_or_a_sealed_verdict():
    # a careless writer stored the numbers of a result on a request, an object and a test
    carelessly = {"estimate": MARKERS[0], "ci_low": MARKERS[1], "p": MARKERS[3]}
    found = [
        a_request(0, **carelessly),
        an_object(1, "a1", uuid4()),
        planted(SNAP_A),
    ]
    found[1].payload |= carelessly
    assert shows_estimate(found[0].payload)  # positive control: the matcher sees the numbers

    views = views_of(found, snapshot=SNAP_A, scope="hypothesis")

    assert not shows_estimate(text_of(views))
    # same snapshot as the viewer: the verdict of the planted test stays sealed
    assert all(r.verdict is None and r.grade is None for r in views.records)
    other = views_of(found, snapshot=SNAP_B)  # positive control: another snapshot shows it
    assert next(r for r in other.records if r.kind == "test").verdict == "supported"
    assert [r.request_kind for r in views.requests] == ["revisit"]
    assert views.requests[0].reasons == ["the exposure is measured after the outcome"]
    assert any(r.kind == "object" and r.artifact_id == "a1" for r in views.records)


def test_a_scope_sees_only_the_open_requests_addressed_to_it():
    first = a_request(0, to="hypothesis")
    answered = a_request(1, to="hypothesis")
    later = a_request(2, to="hypothesis", state="answered")
    later.supersedes = answered.id
    elsewhere = a_request(3, to="dataset")

    shown = open_requests([first, answered, later, elsewhere], "hypothesis")

    assert [r.id for r in shown] == [first.id]


def test_a_finding_traces_back_through_its_pins_to_the_data_snapshot():
    data, hypo, plan, result = uuid4(), uuid4(), uuid4(), uuid4()
    chain = [
        an_object(0, "d1", data, schema="dataset/v1", stage_key="dataset"),
        an_object(1, "h1", hypo, pins=["d1"], stage_key="hypothesis"),
        an_object(2, "p1", plan, pins=["h1", "d1"], stage_key="experiment_design"),
        an_object(3, "r1", result, pins=["p1", "z9"], stage_key="execution"),
    ]
    finding = a_test(4)
    finding.stage_run_id = result

    found = lineage([*chain, finding], str(finding.id))

    assert [s.artifact_id for s in found.steps] == ["r1", "p1", "h1", "d1"]
    assert [s.stage_key for s in found.steps] == [
        "execution",
        "experiment_design",
        "hypothesis",
        "dataset",
    ]
    assert [p.artifact_id for p in found.unresolved] == ["z9"]  # a pin no stage published
    assert found.snapshot_sha256 == SNAP_A
    assert lineage(chain, "no-such-record") is None
    # positive control: a pin whose hash differs from the published object does not resolve
    changed = [*chain[:3], an_object(3, "r1", result, pins=["p1"], stage_key="execution")]
    changed[2] = an_object(2, "p1", plan, pins=["h1"], sha="9" * 64, stage_key="experiment_design")
    again = lineage([*changed, finding], str(finding.id))
    assert [s.artifact_id for s in again.steps] == ["r1"]
    assert [p.artifact_id for p in again.unresolved] == ["p1"]


def an_entry(subject, **more):
    return {
        "id": subject,
        "kind": "decision",
        "subject": subject,
        "value": None,
        "source": "agent",
        "state": "suggested",
        "by": "agent",
        "stage": "experiment_design",
        **more,
    }


@pytest.mark.parametrize(
    ("stage", "kept", "reason"),
    [
        ("experiment_design", "fork:H1:drop plant", "plant is a mediator"),
        ("hypothesis", "covariate_role:H1:age", "age is fixed before the exposure"),
    ],
)
def test_a_redo_reads_the_agents_earlier_judgements_and_never_a_sealed_entry(stage, kept, reason):
    other = "hypothesis" if stage == "experiment_design" else "experiment_design"
    ledger = [
        an_entry(kept, reason=reason, stage=stage),
        an_entry("claim:H1", stage=stage),
        an_entry("answer_selected:H1", stage=stage),
        # an entry the earlier try itself took from before
        an_entry("fork:H2:old", iteration=1, stage=stage),
        an_entry("fork:H3:theirs", stage=other),  # another stage's entry
    ]

    shown = earlier_entries([EarlierTry(2, ledger, "the rival is untested", stage)])

    assert [(e.id, e.iteration, e.sent_back) for e in shown] == [
        (f"i2:{kept}", 2, "the rival is untested")
    ]
    assert shown[0].reason == reason


def test_a_request_raised_in_the_run_reaches_a_stage_of_the_same_run():
    from management.research.project_artifact import read_in_run

    mine = uuid4()
    request = a_request(0, to="experiment_design")
    request.run_id = mine
    kept = [request, a_test(1, run=mine), an_object(2, "a1", uuid4(), run=mine)]
    seen = read_in_run(kept, mine, set())
    assert [r.kind for r in seen] == ["request", "test"]
    views = views_of(seen, scope="experiment_design", run_id=str(mine))
    assert [r.request_kind for r in views.requests] == ["revisit"]
    # control: a record of another run puts every record in view, the request among them
    other = [*kept, a_test(3, run=uuid4())]
    assert read_in_run(other, mine, set()) == other


def test_only_the_scope_a_request_was_raised_to_settles_it_and_it_stops_being_open():
    import asyncio

    from management.research.project_record import settle_request_of_stage

    class Db:
        def __init__(self, found):
            self.found, self.added = found, []

        async def get(self, _model, _id):
            return self.found

        async def scalar(self, _query):
            return None

        def add(self, row):
            self.added.append(row)

        async def flush(self):
            pass

    run = SimpleNamespace(id=uuid4(), project_id=uuid4())
    asked = a_request(0, to="experiment_design")
    asked.project_id = run.project_id
    say = SimpleNamespace(
        request_id=str(asked.id), state="declined", reason="the plan keeps its test"
    )

    def settle(scope):
        db = Db(asked)
        stage = SimpleNamespace(stage_key=scope)
        done = asyncio.run(settle_request_of_stage(db, run, stage, say))
        return done, db.added

    assert settle("execution") == (False, [])  # control: not the scope it was raised to
    done, added = settle("experiment_design")
    assert done and len(added) == 1
    (new,) = added
    assert (new.supersedes, new.payload["request_state"], new.source) == (
        asked.id,
        "declined",
        "model",
    )
    assert new.payload["settled_by"] == "experiment_design"
    assert open_requests([asked], "experiment_design") == [asked]
    assert open_requests([asked, new], "experiment_design") == []
