"""Phase 8 on a Bank-shaped table: a column known only after the outcome becomes a forbidden
predictor, the seal's row order becomes "do not shuffle", a step that learns from the data asks to
be fitted in the fold, purpose views keep their reasons, readiness follows checkable conditions,
and the document is valid against its versioned schema, generated from its pydantic model."""

import json

import pytest

from logos_data.objects import Finding
from logos_data.statements import AFTER_OUTCOME, BEFORE_OUTCOME, Statement, known_of, standing
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.dictionary import add_document
from logos_dataset.layers import frame_sha256
from tests.bank_like import checked_bank


def _kinds(document):
    return {c["kind"]: c for c in document["constraints"]}


def tell(cleaning, moments, words="documented", status="said", by="user:ana"):
    """What the project knows of these columns' time, over what it knew."""
    held = [s.now for s in known_of(cleaning.record).values()]
    held += [Statement(c, "timing", m, status, words, "", by, id=f"{c}-{by}-{m}")
             for c, m in moments.items()]  # fmt: skip
    cleaning.record.known = standing(held)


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

    tell(cleaning, {"duration": AFTER_OUTCOME}, "the call's length is known when the call ends")
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    kinds = _kinds(document)
    assert kinds["forbidden_column"]["columns"] == ["duration"]
    assert kinds["forbidden_column"]["binding"] is True
    assert "call ends" in kinds["forbidden_column"]["value"]["reason"]
    assert kinds["keep_row_order"]["binding"] is True  # sealed by the row order: no shuffling
    assert document["positive_class"] == "yes" and document["outcome"] == "y"
    assert "duration" not in [q["column"] for q in document["open_questions"]]
    json.dumps(document)  # plain JSON

    # a later answer replaces the earlier one: the column is no longer forbidden
    tell(cleaning, {"duration": BEFORE_OUTCOME}, "recorded before the call here")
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

    columns = [q["column"] for q in handoff.timing_questions(cleaning)]
    # nobody could say, or an assistant took it so: still open
    tell(cleaning, dict.fromkeys(columns, None), status="not_known")
    assert limit(handoff.handoff(cleaning))[0]["columns"] == columns
    tell(cleaning, dict.fromkeys(columns, BEFORE_OUTCOME) | {"duration": AFTER_OUTCOME})
    assert limit(handoff.handoff(cleaning)) == []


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
    # said in words, never by the kind's code
    said = "values read as missing in pdays: rests on an assumption, not on evidence"
    assert limited[0]["text"].startswith(said)
    assert "looks like a code" in limited[0]["text"]
    # the same step on evidence carries no such limitation
    cleaning = Cleaning(record, version, steps=[])
    doc = add_document(record, "codes.txt", "pdays 999: never contacted.", "upload")
    evidenced = cleaning.propose(
        "to_missing", ["pdays"], params, reason="999 marks a client never contacted", by="ana",
        evidence=[nines.id, doc.sha256],
    )  # fmt: skip
    # a document is cited by the sha256 the agent is shown, and kept by its id; that 999 stands
    # apart says nothing of what it means
    assert evidenced.basis == "evidence" and evidenced.evidence == [doc.id]
    cleaning.approve(evidenced.id, "ana")
    assert cleaning.step(evidenced.id).approved_by == "researcher"
    document = handoff.handoff(cleaning)
    assert not [
        x for x in document["limitations"] if x["kind"] == handoff.TREATED_ON_ASSUMPTION
    ]  # fmt: skip
    assert document["understanding"] is None and document["candidates"] == []
    with pytest.raises(CleaningError, match="no object of the record"):
        cleaning.propose("clip", ["age"], {"lower": 20}, reason="r", by="ana", evidence=["nope"])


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
    assert not reached
    # each open finding goes on whole, with its columns, never as a count
    nines = next(x for x in limits if x["columns"] == ["pdays"])
    assert nines["kind"] == "finding_open" and "1,096 of 1,200" in nines["text"]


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


def test_a_constraint_on_the_agents_word_alone_is_handed_on_unconfirmed(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    tell(cleaning, {"duration": AFTER_OUTCOME}, "logged after", "assumed", "agent:assistant")

    def forbidden():
        made = handoff.constraints(cleaning)
        return next(
            c for c in made if c["kind"] == "forbidden_column" and c["columns"] == ["duration"]
        )

    made = forbidden()
    assert (made["settled_by"], made["confirmed"]) == ("agent:assistant", False)
    tell(cleaning, {"duration": AFTER_OUTCOME}, "after the call")
    assert (forbidden()["settled_by"], forbidden()["confirmed"]) == ("user:ana", True)


def test_steps_proposed_once_the_outcome_was_read_are_handed_on_as_such(tmp_path):
    """Run 0102-040956-abb1: the average of each group was told first and the steps came after,
    and the handoff said that the outcome was not looked at."""
    from logos_data.objects import Look

    def late(cleaning):
        found = handoff.recipe_limitations(cleaning, cleaning.head())
        return [x["text"] for x in found if x["kind"] == handoff.AFTER_OUTCOME]

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    before = cleaning.propose("clip", ["age"], {"low": 18, "high": 90}, reason="r", by="ana")
    cleaning.approve(before.id, "ana")
    assert late(cleaning) == []
    record.append(Look(check="agent_run", columns=["y"], seal="unsealed", rows_read=400,
                       rows_digest="d" * 64, comparisons=1, sequence=0))  # fmt: skip
    after = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "unknown"},
                             reason="a code", by="ana")  # fmt: skip
    cleaning.approve(after.id, "ana", reason="a code whatever the answer")
    (told,) = late(cleaning)
    assert "1 of the 2 cleaning steps" in told and "pdays" in told and "age" not in told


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
