"""A revision run (``inputs.revision``) starts critique from the set the researcher accepted."""

from __future__ import annotations

import json
import re

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES, REVISION_DIFF, REVISION_RESPONSE

from logos_hypothesis.steps import ORDER
from tests.conftest import params
from tests.support import choose, open_gate, output_json, primary, published

pytestmark = pytest.mark.slow

ACCEPTED_ID_PREFIX = "art-"


def _finding(n: int, accepted_id: str, locator: str = "item:H1/statement") -> dict:
    return {
        "finding_id": f"R{n}",
        "anchor": {"artifact_id": accepted_id, "locator": locator},
        "severity": "major",
        "author": "researcher",
        "issue": f"Researcher problem {n}.",
        "suggestion": f"Fix {n}.",
    }


def _revision_inputs(prior: str, accepted_id: str, **overrides) -> dict:
    return {
        "params": params(),
        "prior_engine_run_id": prior,
        "revision": True,
        "feedback": [
            {
                "source_stage_key": "experiment_design",
                "note": "Make H1 testable.",
                "findings": [_finding(1, accepted_id), _finding(2, accepted_id)],
            }
        ],
        **overrides,
    }


def _accepted_id(h) -> str:
    found = [i for i, (meta, _) in h.platform.artifacts.items() if meta.primary]
    assert len(found) == 1
    return found[0]


def _uploaded(h, schema: str) -> list[tuple[str, dict]]:
    return [
        (artifact_id, json.loads(content))
        for artifact_id, (meta, content) in h.platform.artifacts.items()
        if meta.schema_id == schema
    ]


def _previous_line(h) -> str:
    """The "Previous hypotheses: ..." line of the last hypothesis_gen prompt."""
    prompt = [c for c in h.llm.calls if c.key == "hypothesis_gen"][-1].user
    return re.search(r"Previous hypotheses: (.*)", prompt).group(1)


def _line(doc: dict) -> str:
    return "; ".join(f"{h['id']}: {h['statement']}" for h in doc["hypotheses"])


async def test_a_revision_runs_critique_from_the_accepted_set_and_answers_every_finding(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    accepted_id = _accepted_id(h)
    accepted = output_json(h, first, "critique", "s08.hypotheses.json")
    calls = len(h.llm.calls)

    inputs = _revision_inputs(first, accepted_id)
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)

    events = await h.events(second)
    revising = [e for e in events if e["type"] == "hypothesis.run_revising"]
    assert [e["payload"]["steps"] for e in revising] == [list(ORDER[: ORDER.index("critique")])]
    assert revising[0]["payload"]["findings"] == 2
    new_calls = h.llm.calls[calls:]
    assert {c.key for c in new_calls}.isdisjoint(
        {"topic_init", "search_strategy", "topic_evaluation", "synthesis"}
    )
    gen = [c for c in new_calls if c.key == "hypothesis_gen"]
    assert gen and "finding R1 at item:H1/statement" in gen[0].user
    assert "finding R2 at" in gen[0].user and "Make H1 testable." in gen[0].user
    assert "not_fixed" in gen[0].user and "new literature or new data" in gen[0].user
    assert _line(accepted) in gen[0].user
    answers = output_json(h, second, "critique", "s08.revision_responses.json")["items"]
    assert {a["finding_id"] for a in answers} >= {"R1", "R2"}
    (_, diff), (_, response) = _uploaded(h, REVISION_DIFF)[0], _uploaded(h, REVISION_RESPONSE)[0]
    for doc in (diff, response):
        assert doc["round"] == 1 and doc["artifact_before"] == accepted_id
        assert doc["artifact_after"] != accepted_id
    assert {i["finding_id"] for i in response["items"]} >= {"R1", "R2"}


async def test_a_revision_does_not_bring_back_what_the_gate_dropped(make):
    h = await make()
    first = await h.create("light")
    await choose(h, first, await open_gate(h, first, "shortlist"), "approve")
    gate = await open_gate(h, first, "hypotheses")
    draft = json.loads(h.platform.artifact(gate["artifact_ids"][0])[1])
    ids = [x["id"] for x in draft["hypotheses"]]
    assert len(ids) >= 2
    await h.answer(first, gate["gate_id"], params={"dropped": [ids[0]]})
    await published(h, first)
    accepted_id = _accepted_id(h)
    final = primary(h)[1]
    assert ids[0] not in [x["id"] for x in final["hypotheses"]]
    dropped = next(x for x in draft["hypotheses"] if x["id"] == ids[0])

    inputs = _revision_inputs(first, accepted_id)
    inputs["feedback"][0]["findings"] = [_finding(1, accepted_id, f"item:{ids[1]}/statement")]
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)

    previous = _previous_line(h)
    assert f"{ids[0]}:" not in previous and dropped["statement"] not in previous
    assert f"{ids[1]}:" in previous
    # the lock of the first run wrote the changed set: it is where the draft was read from
    locked = output_json(h, first, "lock", "s08.hypotheses.json")
    assert previous == _line(locked)


async def test_a_dropped_hypothesis_is_also_dropped_when_lock_wrote_no_set(make):
    """The gate dropped nothing the lock had to rewrite: the critique's set is the draft."""
    h = await make()
    first = await h.create("light")
    await choose(h, first, await open_gate(h, first, "shortlist"), "approve")
    gate = await open_gate(h, first, "hypotheses")
    await h.answer(first, gate["gate_id"])
    await published(h, first)
    accepted_id = _accepted_id(h)
    accepted = output_json(h, first, "critique", "s08.hypotheses.json")

    second = await h.create(
        "auto", stage_run_id="sr-2", inputs=_revision_inputs(first, accepted_id)
    )
    await published(h, second)
    assert _previous_line(h) == _line(accepted)


async def test_a_revision_after_a_code_change_answers_the_findings_on_the_fresh_draft(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    accepted_id = _accepted_id(h)
    h.manager.build = "code-after-the-fix"
    calls = len(h.llm.calls)

    second = await h.create(
        "auto", stage_run_id="sr-2", inputs=_revision_inputs(first, accepted_id)
    )
    await published(h, second)

    events = await h.events(second)
    assert [e for e in events if e["type"] == "hypothesis.run_revising"] == []
    assert {c.key for c in h.llm.calls[calls:]} >= {"topic_init", "hypothesis_gen"}
    fresh = output_json(h, second, "hypothesize", "s08.hypotheses.json")
    gen = [c for c in h.llm.calls[calls:] if c.key == "hypothesis_gen"]
    assert "finding R1 at" in gen[1].user and _line(fresh) in gen[1].user
    answers = output_json(h, second, "critique", "s08.revision_responses.json")["items"]
    assert {a["finding_id"] for a in answers} >= {"R1", "R2"}


async def test_a_normal_run_does_not_start_from_a_prior_set(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    events = await h.events(first)
    assert [e for e in events if e["type"] == "hypothesis.run_revising"] == []
    gen = [c for c in h.llm.calls if c.key == "hypothesis_gen"]
    assert len(gen) == 1 and "finding R1" not in gen[0].user
    assert "Reviewer feedback on the previous attempt" not in gen[0].user


async def test_the_before_document_is_the_accepted_set_not_the_finding_anchor(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    accepted_id = _accepted_id(h)
    history = h.platform.add_input(
        HYPOTHESIS_HYPOTHESES, h.platform.artifact(accepted_id)[1], artifact_id=accepted_id
    )
    inputs = _revision_inputs(first, "art-another-set", history=[history])
    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)

    (_, diff), (_, response) = _uploaded(h, REVISION_DIFF)[0], _uploaded(h, REVISION_RESPONSE)[0]
    assert diff["artifact_before"] == response["artifact_before"] == accepted_id


async def test_a_revision_on_a_fresh_draft_publishes_the_answers_against_that_draft(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    accepted_id = _accepted_id(h)
    h.manager.build = "code-after-the-fix"

    second = await h.create(
        "auto", stage_run_id="sr-2", inputs=_revision_inputs(first, accepted_id)
    )
    await published(h, second)

    (_, diff), (_, response) = _uploaded(h, REVISION_DIFF)[0], _uploaded(h, REVISION_RESPONSE)[0]
    assert diff["artifact_before"] == response["artifact_before"] != accepted_id
    assert {i["finding_id"] for i in response["items"]} >= {"R1", "R2"}
    gen = [c for c in h.llm.calls if c.key == "hypothesis_gen" and "finding R1 at" in c.user]
    assert gen and "no longer exists" in gen[0].user


def _blocking() -> dict:
    return {"findings": [{
        "hypothesis_id": "H1", "field": "prediction", "severity": "blocking",
        "category": "baseline", "kind": "fix", "due": "now",
        "issue": "the comparison condition is missing", "suggestion": "state the baseline",
    }]}  # fmt: skip


def _resolved() -> dict:
    return {"findings": [], "resolutions": [
        {"finding_id": "F1-1", "status": "resolved", "reason": "the baseline is now stated"}
    ]}  # fmt: skip


async def test_revision_rounds_start_at_one_when_no_researcher_revision_was_sent(make):
    h = await make()
    first = await h.create("auto")
    await published(h, first)
    accepted_id = _accepted_id(h)
    h.llm.overrides["hypothesis_review"] = [_blocking(), _resolved()]
    inputs = _revision_inputs(first, accepted_id)
    inputs["feedback"] = [{"source_stage_key": "experiment_design", "note": " ", "findings": []}]

    second = await h.create("auto", stage_run_id="sr-2", inputs=inputs)
    await published(h, second)

    (_, diff) = _uploaded(h, REVISION_DIFF)[-1]
    assert diff["round"] == 1
