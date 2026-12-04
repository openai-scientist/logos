"""The reading of each main result: one model call, checked part by part by code. No verdict,
grade or next step reads the object."""

import pytest

from logos_execution.tools.interpret import (
    KINDS,
    STRENGTH,
    Reading,
    _Answer,
    _found,
    answer_problems,
    facts_of,
    mains,
    records_of,
)
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """A run after the unseal."""
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("interpretation")))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def good_answer(ws) -> dict:
    """A valid answer built from the records of the run: one live explanation for each
    hypothesis, the other parts left out with a reason."""
    records = records_of(ws)
    return {
        "readings": [
            {
                "hypothesis_id": h["id"],
                "explanations": [
                    {
                        "kind": KINDS[0],
                        "tag": "speculation",
                        "statement": f"A {KINDS[0]} story could be behind {h['id']}.",
                        "support": "The main result fits it.",
                        "against": "Nothing in this run.",
                        "test": f"Compare the {KINDS[0]} story with the others.",
                        "refs": [sorted(records[h["id"]])[0]],
                    }
                ],
                "left_out": {
                    "rests_on": "nothing",
                    "size": "nothing",
                    "answer": "not asked",
                    "against_known": "no cards",
                    "would_change": "nothing",
                },
            }
            for h, _ in mains(ws)
        ],
    }


def problems_of(ws, raw: dict, assessment: str | None = None) -> list[str]:
    hypotheses = [{**h, "assessment": assessment} for h, _ in mains(ws)]
    return answer_problems(_Answer.model_validate(raw), hypotheses, records_of(ws), facts_of(ws))


def test_a_digit_stands_only_inside_a_mark_of_a_fact_of_the_hypothesis(done):
    _, ws = done
    hid = mains(ws)[0][0]["id"]
    key = next(iter(facts_of(ws)[hid]))
    raw = good_answer(ws)
    explanation = raw["readings"][0]["explanations"][0]

    explanation["statement"] = f"The gap of {{{{{key}}}}} could be {hid}-main alone."
    assert problems_of(ws, raw) == []  # a mark and an id hold digits and pass

    explanation["statement"] = "The gap of 0.4 could be chance."
    assert any("number outside a mark" in p for p in problems_of(ws, raw))

    explanation["statement"] = "The gap of {{v.H9.value}} could be chance."
    assert any("not in the task" in p for p in problems_of(ws, raw))


@pytest.mark.parametrize(
    ("assessment", "word", "refused"),
    [
        ("exploratory", "confirmed", True),
        ("inconclusive", "supported", True),
        ("exploratory", "not confirmed", False),
        ("exploratory", "unsupported", False),
        ("supported", "supported", False),  # control: a claim that is supported may say so
        ("exploratory", "được xác nhận", True),
        ("exploratory", "chưa được xác nhận", False),
        ("supported", "được ủng hộ", False),  # control in Vietnamese
        ("exploratory", "chứng minh", True),
        ("exploratory", "proves", True),
        ("supported", "proves", True),  # proof is more than any assessment
        ("supported", "chưa chứng minh", False),
        ("exploratory", "not proven", False),
    ],
)
def test_a_statement_claims_no_more_than_the_claim_assessment(done, assessment, word, refused):
    _, ws = done
    raw = good_answer(ws)
    raw["readings"][0]["explanations"][0]["statement"] = f"The gap is {word} by this run."
    hypotheses = [{**h, "assessment": assessment} for h, _ in mains(ws)]
    subject = Reading(_Answer.model_validate(raw), hypotheses, records_of(ws), facts_of(ws))
    assert any(f.rule == STRENGTH for f in _found(subject)) is refused


def test_a_digit_inside_a_column_name_of_the_table_is_no_number(done):
    _, ws = done
    hid = mains(ws)[0][0]["id"]
    raw = good_answer(ws)
    raw["readings"][0]["explanations"][0]["statement"] = (
        "If Units 1st sem (enrolled) came first, it could confound the link."
    )
    answer = _Answer.model_validate(raw)
    hypotheses = [h for h, _ in mains(ws)]
    loose = _found(Reading(answer, hypotheses, records_of(ws), facts_of(ws)))
    assert any(hid in f.text and "number outside a mark" in f.text for f in loose)
    named = _found(
        Reading(
            answer,
            hypotheses,
            records_of(ws),
            facts_of(ws),
            frozenset({"Units 1st sem (enrolled)"}),
        )
    )
    assert not any("number outside a mark" in f.text for f in named)


def test_who_made_an_assumption_comes_from_the_records_it_cites_not_the_model(done):
    from logos_execution.tools.interpret import DECISION, published, task_for

    ctx, ws = done
    task = task_for(ctx, ws)
    hid = mains(ws)[0][0]["id"]
    own = task.records[hid]
    # a record with an actor, and a result, which names none
    code_ref = next(r for r, v in sorted(own.items()) if v.get("by") == "code")
    result_ref = next(r for r, v in sorted(own.items()) if not v.get("by"))
    own[f"{hid}.said"] = {"kind": DECISION, "text": "the researcher set it", "by": "researcher"}

    def maker(*cited: str) -> str:
        raw = good_answer(ws)
        raw["readings"][0]["rests_on"] = [
            {
                "assumption": "An adjusted column comes before the exposure.",
                "made_by": "researcher",  # the model's word, which code does not take
                "alternatives": [
                    {"case": "It does.", "reading": "The estimate stands.", "refs": [result_ref]},
                    {"case": "It does not.", "reading": "It moves.", "refs": [result_ref]},
                ],
                "settles": "The researcher's answer on the order.",
                "refs": list(cited),
            }
        ]
        del raw["readings"][0]["left_out"]["rests_on"]
        out = published(task, _Answer.model_validate(raw))
        return out["readings"][0]["rests_on"][0]["made_by"]

    assert maker(code_ref) == "code"  # no cited record is the researcher's
    assert maker(result_ref) == "no_one"  # no cited record names an actor: the word is unchecked
    assert maker(f"{hid}.said") == "researcher"  # control: a cited researcher record is
    assert maker(f"{hid}.said", code_ref) == "agent"  # a mix of actors is a composite reading


def test_a_reason_that_is_published_holds_no_mark(done):
    ctx, ws = done
    from logos_execution.tools.interpret import published, task_for

    task = task_for(ctx, ws)
    hid = mains(ws)[0][0]["id"]
    value = next(v for v in facts_of(ws)[hid].values() if isinstance(v, float))
    raw = good_answer(ws)
    raw["readings"][0]["explanations"][0]["statement"] = f"The gap of {value} could be chance."
    out = published(task, _Answer.model_validate(raw))
    reasons = [d["reason"] for r in out["readings"] for d in r["not_published"]]
    assert reasons, out["readings"]
    assert not any("{{" in reason for reason in reasons)


@pytest.mark.parametrize(("recorded", "author"), [(None, "agent"), ("researcher", "researcher")])
def test_a_rival_is_made_by_the_actor_its_own_record_names(done, monkeypatch, recorded, author):
    """The actor of a rival the model may cite is the plan's record of it; a rival the record
    gives no author is the agent's, never the researcher's."""
    from logos_execution import rivals
    from logos_execution.tools import interpret

    _, ws = done
    hid = mains(ws)[0][0]["id"]
    rival = {"kind": "confounder", "statement": "plant differences", "columns": ["plant"]}
    entry = {
        "id": f"{hid}.rival1",
        "hypothesis_id": hid,
        "rival": {**rival, **({"by": recorded} if recorded else {})},
        "test": rivals.GAP,
        "reason": "none",
    }
    held = interpret.listing
    monkeypatch.setattr(
        interpret, "listing", lambda w, name: [entry] if name == rivals.KEY else held(w, name)
    )
    assert records_of(ws)[hid][entry["id"]]["by"] == author
