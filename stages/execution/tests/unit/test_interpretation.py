"""The competing explanations of each main result: one model call, checked by code, retried once
and kept as a finding when it still fails. No verdict, grade or next step reads the object."""

import copy

import pytest
from logos_engine.harness import Actor, bound_workspace
from logos_engine.testing import ProbeCtx, tool_reply

from logos_execution import items
from logos_execution.report.result_package import build_package
from logos_execution.tools.interpret import (
    KEY,
    KINDS,
    SYSTEM_PROMPT,
    _Answer,
    answer_problems,
    check_interpretation,
    facts_of,
    interpret,
    interpretation_call,
    mains,
    records_of,
)
from logos_execution.workspace import plan_of, put
from tests.support import world

REASONS = [
    {"id": "PM1", "text": "The survey mode changed between the waves."},
    {"id": "PM2", "text": "Staff who left are missing."},
]


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """A run after the unseal and one confirmed candidate, with two reasons of the researcher in
    the plan."""
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("interpretation")))
    put(ws, "plan", {**ws.get("plan"), "premortem": REASONS})
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    return ctx, ws


def good_answer(ws, *, status="matched") -> dict:
    """A valid answer built from the records of the run: every kind once for each hypothesis."""
    records = records_of(ws)
    first = mains(ws)[0][0]["id"]
    marks = [
        {"item_id": "PM1", "status": status, "refs": [f"{first}-main"]},
        {"item_id": "PM2", "status": "not_testable", "refs": []},
    ]
    return {
        "readings": [
            {
                "hypothesis_id": h["id"],
                "explanations": [
                    {
                        "kind": kind,
                        "statement": f"A {kind.split('_')[0]} story could be behind {h['id']}.",
                        "test": f"Compare the {kind.split('_')[0]} story with the others.",
                        "refs": [sorted(records[h["id"]])[0]],
                    }
                    for kind in KINDS
                ],
            }
            for h, _ in mains(ws)
        ],
        "premortem": marks,
    }


def problems_of(ws, raw: dict) -> list[str]:
    hypotheses = [h for h, _ in mains(ws)]
    return answer_problems(
        _Answer.model_validate(raw), hypotheses, records_of(ws), facts_of(ws), REASONS
    )


async def run(ws, *replies, run_id="probe-run"):
    model = ProbeCtx("execution", [tool_reply(("finish", r)) for r in replies])
    model.run_id = run_id
    with bound_workspace(ws):
        result = await interpret(model, ws)
    return model, result, ws.get(KEY)


def snapshot_of_judging(ws):
    return {k: copy.deepcopy(ws.get(k)) for k in ("verdicts", "flags", "grades", "evalues")}


async def test_a_good_reply_is_stored_and_every_reference_resolves(done):
    _, ws = done
    judged = snapshot_of_judging(ws)
    model, result, stored = await run(ws, good_answer(ws))
    assert result["ok"] and stored["findings"] == [] and len(model.llm.sent) == 1
    records = records_of(ws)
    assert [r["hypothesis_id"] for r in stored["readings"]] == [h["id"] for h, _ in mains(ws)]
    for reading in stored["readings"]:
        assert sorted(e["kind"] for e in reading["explanations"]) == sorted(KINDS)
        for e in reading["explanations"]:
            assert e["refs"] and set(e["refs"]) <= set(records[reading["hypothesis_id"]])
    assert snapshot_of_judging(ws) == judged  # nothing the judging made is read or changed


async def test_the_reasons_of_the_researcher_reach_the_list_and_are_marked(done):
    _, ws = done
    _, _, stored = await run(ws, good_answer(ws))
    assert stored["premortem"] == [
        {"item_id": "PM1", "text": REASONS[0]["text"], "status": "matched", "refs": ["H1-main"]},
        {"item_id": "PM2", "text": REASONS[1]["text"], "status": "not_testable", "refs": []},
    ]


async def test_a_bad_reference_is_retried_once_then_kept_as_a_finding(done):
    _, ws = done
    bad = good_answer(ws)
    bad["readings"][0]["explanations"][0]["refs"] = ["H9-main"]
    model, result, stored = await run(ws, bad)
    assert len(model.llm.sent) == 2  # the first try and one retry, no more
    assert "H9-main" in str(model.llm.sent[1])  # the retry carries the problem back
    assert not result["ok"] and stored["readings"] == [] and stored["premortem"] == []
    assert any("H9-main" in f for f in stored["findings"])


async def test_the_retry_can_repair_the_answer(done):
    _, ws = done
    bad = good_answer(ws)
    bad["readings"][0]["explanations"][0]["refs"] = ["H9-main"]
    model, _, stored = await run(ws, bad, good_answer(ws))
    assert len(model.llm.sent) == 2 and stored["findings"] == [] and stored["readings"]


def test_the_checker_finds_the_bad_id_and_passes_the_good_answer(done):
    _, ws = done
    good = good_answer(ws)
    assert problems_of(ws, good) == []
    other = copy.deepcopy(good)
    other["readings"][0]["explanations"][0]["refs"] = [f"{mains(ws)[1][0]['id']}-main"]
    # a record of another hypothesis is not a record of this one
    assert any("not records of" in p for p in problems_of(ws, other))
    other["readings"][0]["explanations"][0]["refs"] = ["nowhere"]
    assert any("nowhere" in p for p in problems_of(ws, other))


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


def test_a_cause_word_is_refused_only_when_the_claim_is_not_causal(done):
    _, ws = done
    claims = {h["id"]: h["claim_type"] for h, _ in mains(ws)}
    causal = next(h for h, c in claims.items() if c == "causal")
    other = next(h for h, c in claims.items() if c != "causal")
    for hid, refused in ((other, True), (causal, False)):
        raw = good_answer(ws)
        reading = next(r for r in raw["readings"] if r["hypothesis_id"] == hid)
        reading["explanations"][0]["statement"] = "Remote work could lower the score."
        reading["explanations"][1]["statement"] = "Remote work could affect the score."
        found = [p for p in problems_of(ws, raw) if "may state a cause" in p]
        assert bool(found) is refused, (hid, found)


def _limit_answer(ws) -> dict:
    """A valid answer whose selection story of a non-causal hypothesis states a limit with
    "because"."""
    raw = good_answer(ws)
    other = next(h["id"] for h, _ in mains(ws) if h["claim_type"] != "causal")
    reading = next(r for r in raw["readings"] if r["hypothesis_id"] == other)
    selection = next(e for e in reading["explanations"] if e["kind"] == "selection")
    selection["statement"] = (
        "We cannot tell who is behind the gap, because the sample chose itself."
    )
    return raw


async def test_a_limit_stated_with_because_is_kept_and_marked_for_review(done):
    _, ws = done
    limit = _limit_answer(ws)
    model, result, stored = await run(ws, limit, limit)
    assert len(model.llm.sent) == 2  # pointed out once, then the model's word is kept
    assert "because" in str(model.llm.sent[1]) and "states a limit" in str(model.llm.sent[1])
    assert result["ok"] and stored["readings"] and stored["premortem"]
    assert [f for f in stored["findings"] if f.startswith("wording to review")]
    statements = [e["statement"] for r in stored["readings"] for e in r["explanations"]]
    assert any("because the sample chose itself" in s for s in statements)


async def test_a_word_to_review_does_not_hide_a_problem_that_keeps_the_answer_out(done):
    _, ws = done
    bad = _limit_answer(ws)
    bad["readings"][0]["explanations"][0]["refs"] = ["H9-main"]
    _, result, stored = await run(ws, bad, bad)
    assert not result["ok"] and stored["readings"] == []
    assert any("H9-main" in f for f in stored["findings"])


def test_each_item_of_the_researcher_is_marked_once_and_matched_needs_a_result(done):
    _, ws = done
    raw = good_answer(ws)
    raw["premortem"] = raw["premortem"][:1]
    assert any("one premortem entry" in p for p in problems_of(ws, raw))

    raw = good_answer(ws)
    raw["premortem"][0]["refs"] = []
    assert any("matched but cites no result" in p for p in problems_of(ws, raw))

    raw = good_answer(ws)
    raw["premortem"][0]["refs"] = [f"H1.{'x'}"]
    assert any("not results of the run" in p for p in problems_of(ws, raw))

    raw = good_answer(ws)
    raw["readings"][0]["explanations"].pop()
    assert any("exactly one explanation of each kind" in p for p in problems_of(ws, raw))


def test_every_rule_of_the_prompt_is_one_the_checker_enforces():
    for phrase in ("six explanations", "an id from the task", "not causal", "premortem entry"):
        assert phrase in SYSTEM_PROMPT


def test_the_item_is_red_until_the_object_exists_and_code_makes_the_call(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    assert not check_interpretation(ws).ok and interpretation_call(ws) is None  # sealed
    keyed = {item.key: item for item in items.CONTRACT}["interpretation"]
    assert keyed.requires == ("verdicts", "replication", "exploration")
    assert keyed.by_code is interpretation_call
    world.call(ctx, ws, "request_unseal")
    assert not check_interpretation(ws).ok
    assert interpretation_call(ws)[0] == "interpret"
    put(ws, KEY, {"readings": [], "premortem": [], "findings": []}, Actor.agent)
    assert check_interpretation(ws).ok and interpretation_call(ws) is None


async def test_the_package_carries_the_interpretation_and_stays_valid(done):
    _, ws = done
    await run(ws, good_answer(ws))
    package = build_package(ws)
    assert package is not None
    written = package["results"]["interpretation"]
    assert [r["hypothesis_id"] for r in written["readings"]] == [h["id"] for h, _ in mains(ws)]
    assert [m["item_id"] for m in written["premortem"]] == ["PM1", "PM2"]
    assert plan_of(ws).premortem == REASONS
