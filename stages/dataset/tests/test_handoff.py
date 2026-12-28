"""Phase 8 on a Bank-shaped table: a column known only after the outcome becomes a forbidden
predictor, the seal's row order becomes "do not shuffle", a step that learns from the data asks to
be fitted in the fold, purpose views keep their reasons, readiness follows checkable conditions,
and the document is valid against its versioned schema, generated from its pydantic model."""

import json

import pytest

from logos_data.objects import Coverage, Finding
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.dictionary import add_document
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

    # a later answer replaces the earlier one: the column is no longer forbidden
    handoff.answer_timing(cleaning, "duration", True, "recorded before the call here", "binh")
    assert "forbidden_column" not in _kinds(handoff.handoff(cleaning))


def test_a_column_filled_in_without_being_sure_stays_a_limitation(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], True, "by its meaning", "agent:assistant",
                              q["column"] != "duration")  # fmt: skip
    (open_,) = handoff.timing_open(cleaning)
    assert open_["columns"] == ["duration"]
    given = {q["column"]: q["answer"] for q in handoff.timing_questions(cleaning)}
    assert given["duration"]["sure"] is False and given["duration"]["by"] == "agent:assistant"
    assert handoff.schema_errors(handoff.handoff(cleaning)) == []
    handoff.answer_timing(cleaning, "duration", True, "recorded before the call here", "ana")
    assert handoff.timing_open(cleaning) == []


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
    doc = add_document(record, "codes.txt", "pdays 999: never contacted.", "upload")
    evidenced = cleaning.propose(
        "to_missing", ["pdays"], params, reason="999 marks a client never contacted", by="ana",
        evidence=[nines.id, doc.sha256],
    )  # fmt: skip
    # a document is cited by the sha256 the agent is shown, and kept by its id
    assert evidenced.basis == "evidence" and evidenced.evidence == [nines.id, doc.id]
    cleaning.approve(evidenced.id, "ana")
    assert cleaning.step(evidenced.id).approved_by == "researcher"
    document = handoff.handoff(cleaning)
    assert not [
        x for x in document["limitations"] if x["kind"] == handoff.TREATED_ON_ASSUMPTION
    ]  # fmt: skip
    assert document["understanding"] is None and document["candidates"] == []
    with pytest.raises(CleaningError, match="no object of the record"):
        cleaning.propose("clip", ["age"], {"lower": 20}, reason="r", by="ana", evidence=["nope"])


def test_readiness_starts_at_exploration_and_progress_names_nine_phases(tmp_path):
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

    def verified(head):
        levels = {x["level"]: x["conditions"] for x in handoff.readiness(cleaning, head)["levels"]}
        return next(c for c in levels["analysis"] if c["name"] == "verified_clean")

    assert verified(cleaning.head())["holds"] is False  # nobody verified it yet
    found = verified(_verdict(cleaning, clean=False))
    assert found["holds"] is False and found["why"] == "not clean"
    assert verified(_verdict(cleaning))["holds"] is True


def test_findings_left_open_are_stated_and_only_a_broken_rebuild_lowers_the_level(tmp_path):
    """A Diamonds study with whole sealed rows could confirm nothing: one finding not checked
    again and repeated rows found again after a flag column held its data at exploration."""
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)

    def read(*conditions):
        head = _verdict(cleaning, clean=False)
        last = record.items(handoff.Verification)
        made = list(last)[-1].model_copy(update={"conditions": list(conditions)})
        record.append(made.model_copy(update={"id": f"verification-{len(conditions)}"}))
        ready = handoff.readiness(cleaning, head)
        analysis = next(x for x in ready["levels"] if x["level"] == "analysis")
        others = [c["name"] for c in analysis["conditions"] if not c["holds"]]
        return analysis["reached"], others, handoff.findings_open(cleaning, head)

    rerun = {"name": "rerun", "holds": False}
    opened = {"name": "findings", "holds": False, "errors_unfixed": ["finding-1"]}
    reached, unmet, _ = read(opened, rerun)
    assert reached is True and set(unmet) == {"verified_clean"}
    reached, _, limits = read({"name": "rebuild", "holds": False})
    assert not reached and limits == []


def test_three_extreme_cells_left_as_errors_are_told_and_lower_no_level(tmp_path):
    from logos_data.objects import DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check
    from logos_dataset.verify import verify
    from tests.bank_like import bank_like

    frame = bank_like()
    for column in ("age", "campaign"):
        frame.loc[frame.index[:3], column] = [90000, 80000, 70000]
    frame.to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="age", seal_text="random:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    for column in ("campaign", "age"):
        cleaning.record.append(Finding(
            check="extreme_values", check_version="1", kind="extreme_values", columns=[column],
            counts={"n_beyond": 3, "n_apart": 3}, status="error", part="all",
            reads_outcome=column == "age", based_on=[cleaning.version.id],
        ))  # fmt: skip
    head = cleaning.head()
    verify(cleaning, head)
    levels = {x["level"]: x["reached"] for x in handoff.readiness(cleaning, head)["levels"]}
    assert levels["analysis"] is True
    first, *rest = handoff.handoff(cleaning)["limitations"]
    assert first["kind"] == handoff.ERROR_LEFT and first["columns"] == ["age"]  # the outcome first
    assert "judged an error and left as it is in age" in first["text"]
    assert ["campaign"] in [x["columns"] for x in rest if x["kind"] == handoff.ERROR_LEFT]


def test_a_document_that_breaks_the_schema_is_refused(tmp_path):
    record, version = checked_bank(tmp_path)
    document = handoff.handoff(Cleaning(record, version))
    assert handoff.Handoff.model_validate(document).schema_version == handoff.HANDOFF_VERSION
    assert not handoff.schema_errors(document)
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
    assert finding.id not in json.dumps(document)

    _open_the_chart(cleaning, ["duration"])
    assert handoff.outcome_open(cleaning) is True
    shown = handoff.timing_questions(cleaning, gated=True)
    assert "duration" in [q["column"] for q in shown]
    opened = handoff.handoff(cleaning, gated=True)
    assert "duration" in [q["column"] for q in opened["open_questions"]]


def _verdict(cleaning, clean: bool = True):
    """A verification of the head that found it clean, or not."""
    from logos_data.objects import Verification

    head = cleaning.head()
    cleaning.record.append(
        Verification(
            clean_version=head.id,
            conditions=[],
            rebuilt_sha256=head.tier2_sha256,
            limitations=[],
            clean=clean,
            label="clean" if clean else "not clean",
            based_on=[head.id],
        )
    )
    return head


def test_a_relation_to_the_outcome_nobody_checked_is_stated_and_lowers_nothing(tmp_path):
    from logos_data.objects import DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.study import check
    from tests.bank_like import bank_like

    path = tmp_path / "bank.csv"
    bank_like().to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes")  # no seal: the outcome checks are skipped
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    head = _verdict(cleaning)
    state = handoff.readiness(cleaning, head)
    analysis = next(x for x in state["levels"] if x["level"] == "analysis")
    ran = next(c for c in analysis["conditions"] if c["name"] == "outcome_checked")
    assert ran["holds"] is False and ran["why"]
    assert analysis["reached"] is True
    said = [x["text"] for x in handoff.handoff(cleaning)["limitations"]
            if x["kind"] == handoff.CHECK_NOT_RUN]  # fmt: skip
    assert ran["why"] in said and any("leakage was not checked" in x for x in said)

    (tmp_path / "sealed").mkdir()
    sealed_record, sealed_version = checked_bank(tmp_path / "sealed")
    sealed = Cleaning(sealed_record, sealed_version)
    for q in handoff.timing_questions(sealed):
        handoff.answer_timing(sealed, q["column"], True, "known before", "ana")
    head = _verdict(sealed)
    reached = {x["level"]: x["reached"] for x in handoff.readiness(sealed, head)["levels"]}
    assert reached["analysis"] is True


def test_a_unit_not_known_is_handed_on_as_a_limitation_and_lowers_no_level(tmp_path):
    from logos_dataset.dictionary import UNIT_UNKNOWN, declare_unit_unknown

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], True, "known before", "ana")
    head = _verdict(cleaning)
    before = handoff.readiness(cleaning, head)
    assert before["level"] == "confirmation"
    declare_unit_unknown(cleaning, "no client id")
    after = handoff.readiness(cleaning, head)
    unit = next(c for c in after["levels"][2]["conditions"] if c["name"] == "unit_known")
    assert unit["holds"] is False and after["level"] == "confirmation"
    assert UNIT_UNKNOWN in [x["kind"] for x in handoff.handoff(cleaning)["limitations"]]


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
    head = _verdict(sealed)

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

    head = _verdict(cleaning)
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
