"""The agent proposes the structure a text column carries through the API with a scripted model:
code checks it on the column, a proposal that leaves a level out or names no evidence is refused,
a checked one waits for the researcher as a step, and no record names a rare level."""

import json

from agents.testing import function_call

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import RAW_VALUE, agent_session, at_phase, records
from tests.integration.workspace.test_workspace_prepare import (
    _finished,
    _prepared,
    _received,
    _say,
)


def _propose(call_id: str, kind: str, spec: dict, evidence: str = "the level names say it"):
    return function_call(
        "data_propose_text_structure",
        {"column": "city", "kind": kind, "spec_json": json.dumps(spec), "evidence": evidence,
         "reason": "the city column"},
        call_id=call_id,
    )  # fmt: skip


async def test_a_text_structure_is_checked_then_waits_for_the_researcher(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])
        order = {"order": ["hanoi", "hue", "danang"], "outside": ["unknown"]}
        await _say(
            harness, client, s, ws, sess,
            _propose("left", "ordinal", order),  # one rare level is neither placed nor outside
            _propose("bare", "list", {"separator": ";"}, evidence=" "),
            _propose("ok", "list", {"separator": ";"}),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        steps = (await client.get(f"{base}/steps")).json()["data"]
    done = _finished(rows)
    assert done["left"]["status"] == "refused" and done["bare"]["status"] == "refused"
    assert "neither in the order nor outside it" in _received(s, "left")
    assert "with its evidence" in _received(s, "bare")
    assert done["ok"]["status"] == "ran", done["ok"]
    (step,) = [x for x in steps if x["kind"] == "structure_text"]
    assert step["state"] == "proposed" and step["columns"] == ["city"]
    assert set(step["params"]["spec"]["items"]) == {"hanoi", "hue", "danang", "unknown"}
    text = json.dumps([r.payload for r in rows], ensure_ascii=False, default=str)
    assert RAW_VALUE not in text
