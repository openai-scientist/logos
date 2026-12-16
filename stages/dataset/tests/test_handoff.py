"""Phase 8 on a Bank-shaped table: a column known only after the outcome becomes a forbidden
predictor, the seal's row order becomes "do not shuffle", a step that learns from the data asks to
be fitted in the fold, purpose views keep their reasons, readiness follows checkable conditions,
and the document is valid against its versioned schema, generated from its pydantic model."""

import json

import pytest

from logos_data.objects import Coverage, Finding
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.layers import frame_sha256
from logos_dataset.verify import verify
from tests.bank_like import checked_bank
from tests.phasing import progress


def _kinds(document):
    return {c["kind"]: c for c in document["constraints"]}


def _related_finding(cleaning, column):
    """An outcome association the suite would report on ``column`` (the table is synthetic)."""
    finding = Finding(
        check="outcome_relation",
        check_version="1",
        kind="outcome_association",
        columns=[column, "y"],
        statistics={"p_value": 1e-9, "noise_bar": 0.01},
        part="exploration",
        reads_outcome=True,
        based_on=[cleaning.version.id],
    )
    cleaning.record.append(finding)
    return finding


def test_a_column_known_after_the_outcome_is_handed_on_as_forbidden(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _related_finding(cleaning, "duration")
    asked = {q["column"]: q for q in handoff.timing_questions(cleaning)}
    assert asked["duration"]["question"] == "Is duration known before y is observed?"
    assert asked["duration"]["answer"] is None
    before = handoff.handoff(cleaning)
    assert "duration" in [q["column"] for q in before["open_questions"]]
    assert "forbidden_column" not in _kinds(before)

    answer, constraint = handoff.answer_timing(
        cleaning, "duration", False, "the call's length is known when the call ends", "ana"
    )
    assert constraint is not None and constraint.columns == ["duration"]
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    kinds = _kinds(document)
    assert kinds["forbidden_column"]["columns"] == ["duration"]
    assert kinds["forbidden_column"]["binding"] is True
    assert answer.id in kinds["forbidden_column"]["based_on"]
    assert kinds["keep_row_order"]["binding"] is True  # sealed by the row order: no shuffling
    assert document["positive_class"] == "yes" and document["outcome"] == "y"
    assert "duration" not in [q["column"] for q in document["open_questions"]]
    json.dumps(document)  # plain JSON

    # a later answer replaces the earlier one: the column is no longer handed on
    handoff.answer_timing(cleaning, "duration", True, "recorded before the call here", "binh")
    assert "forbidden_column" not in _kinds(handoff.handoff(cleaning))


def test_open_timing_questions_are_handed_on_as_a_limitation_that_names_their_columns(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    _related_finding(cleaning, "duration")

    def limit(document):
        return [x for x in document["limitations"] if x["kind"] == handoff.TIMING_OPEN]

    before = handoff.handoff(cleaning)
    assert handoff.schema_errors(before) == []
    [carried] = limit(before)
    assert carried["columns"] == [q["column"] for q in before["open_questions"]]
    assert "duration" in carried["columns"] and "duration" in carried["text"]

    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], q["column"] != "duration", "documented", "an")
    assert limit(handoff.handoff(cleaning)) == []


def test_answers_and_views_are_refused_when_they_break_the_rules(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    with pytest.raises(handoff.HandoffError):
        handoff.answer_timing(cleaning, "y", False, "r", "ana")
    with pytest.raises(handoff.HandoffError):
        handoff.answer_timing(cleaning, "nope", False, "r", "ana")
    with pytest.raises(handoff.HandoffError):
        handoff.answer_timing(cleaning, "duration", False, "  ", "ana")
    handoff.answer_timing(cleaning, "duration", False, "after the call", "ana")
    common = {"name": "v", "purpose": "predict y", "reason": "the model", "by": "ana"}
    with pytest.raises(handoff.HandoffError, match="known only after the outcome"):
        handoff.purpose_view(cleaning, columns=["age", "duration", "y"], **common)
    with pytest.raises(handoff.HandoffError, match="not chosen by the outcome"):
        handoff.purpose_view(
            cleaning,
            columns=["age", "y"],
            filters=[{"column": "y", "op": "==", "value": "yes", "reason": "r"}],
            **common,
        )
    with pytest.raises(handoff.HandoffError, match="needs a reason"):
        handoff.purpose_view(
            cleaning,
            columns=["age", "y"],
            filters=[{"column": "age", "op": ">=", "value": 18, "reason": ""}],
            **common,
        )
    # describing the calls may hold duration: there is no outcome in the view
    described = handoff.purpose_view(
        cleaning,
        name="calls",
        purpose="describe the calls",
        columns=["duration", "campaign"],
        reason="how long the calls were",
        by="ana",
    )
    assert described.rows == len(cleaning.frame)


def test_a_purpose_view_keeps_its_filters_and_the_hash_of_its_table(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    view = handoff.purpose_view(
        cleaning,
        name="adults",
        purpose="predict y for adults under 60",
        columns=["age", "job", "campaign", "y"],
        filters=[
            {"column": "age", "op": "<", "value": 60, "reason": "the offer is for under 60"},
            {"column": "job", "op": "!=", "value": "unknown", "reason": "job is asked"},
        ],
        reason="the deployed model's population",
        by="ana",
    )
    frame = cleaning.frame
    expected = frame[(frame.age < 60) & (frame.job != "unknown")]
    assert view.rows == len(expected)
    again = handoff.tier3(cleaning.frame, view.columns, view.filters).reset_index(drop=True)
    assert frame_sha256(again) == view.tier3_sha256
    (listed,) = handoff.handoff(cleaning)["views"]
    assert listed["id"] == view.id and listed["filters"][0]["reason"]


def test_a_step_that_learns_from_the_data_asks_to_be_fitted_in_the_fold(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    step = cleaning.propose("standardize", ["age"], reason="scale", by="ana")
    learn = _kinds(handoff.handoff(cleaning))["learn_in_fold"]
    assert learn["columns"] == ["age"] and learn["binding"] is True
    # taken out of the Working Revision, it is no longer handed on
    kept = [s for s in cleaning.step_dicts() if s["id"] != step.id]
    cleaning = Cleaning(record, version, steps=kept)
    assert "learn_in_fold" not in _kinds(handoff.handoff(cleaning))


def test_a_code_taken_out_for_a_reason_not_known_is_handed_on_as_a_limitation(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    params = {"values": [999], "reason": "unknown"}
    step = cleaning.propose(
        "to_missing", ["pdays"], params, reason="the codebook and previous disagree", by="ana"
    )
    cleaning.approve(step.id, "ana")
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    limited = [x for x in document["limitations"] if x["kind"] == handoff.CODE_MEANING_UNKNOWN]
    assert [x["columns"] for x in limited] == [["pdays"]]
    assert "999" in limited[0]["text"]
    scoped = document["readiness"]["scoped"]
    assert any(x["limitation"] == limited[0]["id"] for x in scoped)
    # a reason that is known carries no such limitation
    kept = [s for s in cleaning.step_dicts() if s["id"] != step.id]
    cleaning = Cleaning(record, version, steps=kept)
    known = cleaning.propose(
        "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
        reason="never contacted", by="ana",
    )  # fmt: skip
    cleaning.approve(known.id, "ana")
    assert not [
        x for x in handoff.handoff(cleaning)["limitations"]
        if x["kind"] == handoff.CODE_MEANING_UNKNOWN
    ]  # fmt: skip


def test_a_step_on_an_assumption_carries_it_to_the_handoff_and_one_on_evidence_does_not(
    tmp_path,
):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    nines = next(f for f in cleaning.findings() if f.columns == ["pdays"] and not f.reads_outcome)
    params = {"values": [999], "reason": "not_applicable"}
    assumed = cleaning.propose(
        "to_missing", ["pdays"], params, reason="looks like a code", by="ana"
    )
    assert assumed.basis == "assumption" and assumed.evidence == []
    cleaning.approve(assumed.id, "ana", by_agent=True)
    assert cleaning.step(assumed.id).approved_by == "agent"
    assert cleaning.step(assumed.id).basis == "assumption"  # an approval is no evidence
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    limited = [x for x in document["limitations"] if x["kind"] == handoff.TREATED_ON_ASSUMPTION]
    assert [x["columns"] for x in limited] == [["pdays"]]
    assert "looks like a code" in limited[0]["text"]
    # the same step on evidence carries no such limitation
    cleaning = Cleaning(record, version, steps=[])
    evidenced = cleaning.propose(
        "to_missing", ["pdays"], params, reason="999 marks a client never contacted", by="ana",
        evidence=[nines.id],
    )  # fmt: skip
    assert evidenced.basis == "evidence"
    cleaning.approve(evidenced.id, "ana")
    assert cleaning.step(evidenced.id).approved_by == "researcher"
    document = handoff.handoff(cleaning)
    assert not [
        x for x in document["limitations"] if x["kind"] == handoff.TREATED_ON_ASSUMPTION
    ]  # fmt: skip
    assert document["understanding"] is None and document["candidates"] == []
    with pytest.raises(CleaningError, match="no object of the record"):
        cleaning.propose("clip", ["age"], {"lower": 20}, reason="r", by="ana", evidence=["nope"])


def test_readiness_rises_with_its_conditions_and_progress_names_nine_phases(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    first = handoff.handoff(cleaning)["readiness"]
    assert first["level"] == "exploration"
    analysis = next(x for x in first["levels"] if x["level"] == "analysis")
    names = {c["name"]: c["holds"] for c in analysis["conditions"]}
    assert names["verified_clean"] is False and names["outcome_named"] is True

    phases = progress(cleaning)
    assert [p["phase"] for p in phases] == list(range(9))
    states = {p["key"]: p["state"] for p in phases}
    assert states["intake"] == "done" and states["handoff"] == "not_started"
    assert states["verify"] == "not_started"


def test_verified_clean_counts_toward_analysis(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    head = cleaning.head()
    result = verify(cleaning, head)
    analysis = next(
        x for x in handoff.readiness(cleaning, head)["levels"] if x["level"] == "analysis"
    )
    verified = next(c for c in analysis["conditions"] if c["name"] == "verified_clean")
    assert verified["holds"] is result.clean
    assert verified["why"] == result.label


def test_the_schema_is_generated_from_the_model_and_versioned(tmp_path):
    assert handoff.Handoff.model_json_schema(by_alias=True) == handoff.SCHEMA
    assert handoff.SCHEMA["$id"].endswith(f"/{handoff.HANDOFF_VERSION}.json")
    record, version = checked_bank(tmp_path)
    document = handoff.handoff(Cleaning(record, version))
    assert handoff.Handoff.model_validate(document).schema_version == handoff.HANDOFF_VERSION
    broken = {**document, "constraints": [{**document["constraints"][0], "kind": "anything"}]}
    assert handoff.schema_errors(broken)


# ---- the fixes after review: the gate, branches, readiness --------------------------------------


def _open_the_chart(cleaning, expected):
    """State a prediction and open the chart of the outcome, as ``eda/outcome`` does."""
    from logos_data.params import Params
    from logos_dataset import eda
    from logos_dataset.profile import profile
    from logos_dataset.seal import SealGate

    fast = Params(permutations=40)
    prof = profile(cleaning.ingested, cleaning.outcome, fast)
    gate = SealGate(cleaning.frame, cleaning.seal, cleaning.record)
    return eda.outcome_view(prof, gate, expected=expected, p=fast)


def test_relations_to_the_outcome_are_withheld_until_a_prediction_opens_the_chart(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    finding = _related_finding(cleaning, "duration")
    assert handoff.outcome_open(cleaning) is False

    asked = handoff.timing_questions(cleaning, gated=True)
    hidden = [q for q in asked if q.get("withheld")]
    assert len(hidden) == len(handoff.timing_questions(cleaning)) >= 1
    text = json.dumps(asked)
    assert "duration" not in text and finding.id not in text and "p = " not in text
    document = handoff.handoff(cleaning, gated=True)
    assert document["open_questions"] == []
    timing = next(
        c
        for x in document["readiness"]["levels"]
        for c in x["conditions"]
        if c["name"] == "timing_answered"
    )
    assert timing["holds"] is False and str(len(hidden)) in timing["why"]
    assert finding.id not in json.dumps(document)

    _open_the_chart(cleaning, ["duration"])
    assert handoff.outcome_open(cleaning) is True
    shown = handoff.timing_questions(cleaning, gated=True)
    assert "duration" in [q["column"] for q in shown]
    opened = handoff.handoff(cleaning, gated=True)
    assert "duration" in [q["column"] for q in opened["open_questions"]]


def _clean_verdict(cleaning):
    """A verification that found the head clean (the synthetic table is not, by design)."""
    from logos_data.objects import Verification

    head = cleaning.head()
    cleaning.record.append(
        Verification(
            clean_version=head.id,
            conditions=[],
            rebuilt_sha256=head.tier2_sha256,
            limitations=[],
            clean=True,
            label="clean",
            based_on=[head.id],
        )
    )
    return head


def test_analysis_needs_the_relation_to_the_outcome_checked_after_the_seal(tmp_path):
    from logos_data.objects import DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check
    from tests.bank_like import bank_like

    path = tmp_path / "bank.csv"
    bank_like().to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes")  # no seal: the outcome checks are skipped
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    head = _clean_verdict(cleaning)
    state = handoff.readiness(cleaning, head)
    assert state["level"] == "exploration"
    analysis = next(x for x in state["levels"] if x["level"] == "analysis")
    ran = next(c for c in analysis["conditions"] if c["name"] == "outcome_checked")
    assert ran["holds"] is False and ran["why"]

    (tmp_path / "sealed").mkdir()
    sealed_record, sealed_version = checked_bank(tmp_path / "sealed")
    sealed = Cleaning(sealed_record, sealed_version)
    for q in handoff.timing_questions(sealed):
        handoff.answer_timing(sealed, q["column"], True, "known before", "ana")
    head = _clean_verdict(sealed)
    reached = {x["level"]: x["reached"] for x in handoff.readiness(sealed, head)["levels"]}
    assert reached["analysis"] is True


def test_a_constraint_on_the_agents_word_alone_is_handed_on_unconfirmed(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    handoff.answer_timing(cleaning, "duration", False, "logged after the call", "agent:assistant")

    def forbidden():
        made = handoff.constraints(cleaning)
        return next(
            c for c in made if c["kind"] == "forbidden_column" and c["columns"] == ["duration"]
        )

    made = forbidden()
    assert (made["settled_by"], made["confirmed"]) == ("agent:assistant", False)
    handoff.answer_timing(cleaning, "duration", False, "the codebook says so", "person:ana")
    assert (forbidden()["settled_by"], forbidden()["confirmed"]) == ("person:ana", True)


def test_a_look_at_the_outcome_before_the_seal_keeps_the_version_from_confirming(tmp_path):
    """The rows a look read before the seal no longer confirm anything: the confirmation level
    is not reached, and says why."""
    from logos_data.objects import Look

    record, version = checked_bank(tmp_path)
    sealed = Cleaning(record, version)
    head = _clean_verdict(sealed)

    def confirmation():
        levels = handoff.readiness(sealed, head)["levels"]
        level = next(x for x in levels if x["level"] == "confirmation")
        return next(c for c in level["conditions"] if c["name"] == "seal_before_looks")

    assert confirmation()["holds"] is True
    record.append(Look(check="eda_outcome", columns=["y"], seal="unsealed", rows_read=400,
                       rows_digest="d" * 64, comparisons=1, sequence=0))  # fmt: skip
    late = confirmation()
    assert late["holds"] is False and "late seal: 1 looks" in late["why"] and "400" in late["why"]


def test_a_workspace_without_a_seal_opens_the_chart_with_a_prediction_too(tmp_path):
    from logos_data.objects import DatasetVersion
    from logos_data.params import Params
    from logos_data.record import MemoryRecord
    from logos_dataset import eda
    from logos_dataset.profile import profile
    from logos_dataset.seal import SealGate
    from logos_dataset.study import check
    from tests.bank_like import bank_like

    path = tmp_path / "bank.csv"
    bank_like().to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", allow_unsealed=True)
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    assert cleaning.seal is None
    _related_finding(cleaning, "duration")
    assert handoff.outcome_open(cleaning) is False
    assert all(q["withheld"] for q in handoff.timing_questions(cleaning, gated=True))

    fast = Params(permutations=40)
    prof = profile(cleaning.ingested, cleaning.outcome, fast)
    with pytest.raises(eda.NotSealed):  # a Workspace not opened to go without a seal
        eda.outcome_view(prof, SealGate(cleaning.frame, None, record), expected=["age"], p=fast)
    gate = SealGate(cleaning.frame, None, record, allow_unsealed=True)
    view = eda.outcome_view(prof, gate, expected=["duration"], p=fast)
    assert view.item.part == "all" and view.item.spec is not None
    # each question the chart raised is kept, traced to its look and the prediction before it
    from logos_data.objects import RaisedQuestion

    raised = list(record.items(RaisedQuestion))
    assert len(raised) == len(view.questions) > 0
    # a column known only after the outcome raises no question to hand on
    kept = eda.outcome_view(prof, gate, expected=["duration"], p=fast,
                            forbidden=frozenset({"duration"}))  # fmt: skip
    assert not any("duration" in q["columns"] for q in kept.questions)
    origin = {view.look.id, view.prediction.id}
    assert all(q.look == view.look.id and q.prediction == view.prediction.id for q in raised)
    assert all(origin <= set(q.based_on) for q in raised)
    assert handoff.outcome_open(cleaning) is True
    assert "duration" in [q["column"] for q in handoff.timing_questions(cleaning, gated=True)]

    head = _clean_verdict(cleaning)
    analysis = next(
        x for x in handoff.readiness(cleaning, head)["levels"] if x["level"] == "analysis"
    )
    ran = next(c for c in analysis["conditions"] if c["name"] == "outcome_checked")
    assert ran["holds"] is True and "no seal" in ran["why"]


def _unknown_finding(cleaning, column):
    finding = Finding(
        check="extreme_values",
        check_version="1",
        kind="extreme_value",
        columns=[column],
        part="all",
        reads_outcome=False,
        based_on=[cleaning.version.id],
    )
    cleaning.record.append(finding)
    return finding


def test_an_unknown_finding_limits_the_label_only_where_it_touches_the_question(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    unused = _unknown_finding(cleaning, "duration")
    outcome = _unknown_finding(cleaning, "y")

    def listed(limitations):
        return {x["id"] for x in limitations if x["kind"] == "finding"}

    # no view yet: the whole table is handed over, every unknown limits the label
    whole = verify(cleaning, cleaning.head())
    assert {unused.id, outcome.id} <= listed(whole.limitations)

    view = {"name": "model", "purpose": "predict y", "reason": "the model", "by": "ana"}
    handoff.purpose_view(cleaning, columns=["age", "y"], **view)
    narrowed = verify(cleaning, cleaning.head())
    assert unused.id not in listed(narrowed.limitations)
    assert outcome.id in listed(narrowed.limitations)
    assert f"{len(narrowed.limitations)} limitations left" in narrowed.label
    assert len(narrowed.limitations) < len(whole.limitations)
    card = next(c for c in record.items(Coverage) if c.id in narrowed.based_on)
    assert unused.id in {e["id"] for e in card.see_also}
    assert outcome.id not in {e["id"] for e in card.see_also}

    # a view made after the verification that holds the column counts it again
    handoff.purpose_view(cleaning, columns=["duration"], **{**view, "name": "calls"})
    handed = handoff.handoff(cleaning)["verification"]
    assert unused.id in listed(handed["limitations"])
    assert f"{len(handed['limitations'])} limitations left" in handed["label"]
