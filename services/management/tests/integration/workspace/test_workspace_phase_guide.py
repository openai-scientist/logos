"""Code guides the agent through a phase so it need not guess: a proposal returns the id of what
it made and the next call takes it at once; a step named wrong is refused with the steps that
wait; the catalogue of steps is in the schema of ``data_propose_step``, made from ``CATALOGUE``;
``read_input`` given the name of a kind lists the ids of that kind; the list of work of each phase
carries ids, the phase entered does the deterministic work itself, and a published version keeps
its handoff. Scripted model; the data are the synthetic table of the other Workspace tests."""

import json
from types import SimpleNamespace
from uuid import UUID, uuid4

from agents.function_schema import function_schema
from agents.testing import function_call
from logos_data import steps as steps_core

from management.workspace.data.tools import data_toolkit
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, records
from tests.integration.workspace.test_workspace_prepare import (
    _finished,
    _prepared,
    _received,
    _say,
)


def _output(s, call_id: str) -> dict:
    return json.loads(_received(s, call_id))


async def test_a_proposed_step_returns_its_id_and_preview_and_reject_take_it(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="together")
        params = json.dumps({"values": [999], "reason": "not_applicable"})
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_step",
                {
                    "kind": "to_missing",
                    "columns": ["pdays"],
                    "reason": "999 is no number of days",
                    "alternative": "flag_value",
                    "why_not": "one code",
                    "params_json": params,
                },
                call_id="p1",
            ),
        )
        made = _output(s, "p1")
        assert made["kind"] == "to_missing" and made["columns"] == ["pdays"]
        assert made["state"] == "proposed" and made["id"]
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("data_preview_step", {"step_id": made["id"]}, call_id="v1"),
            function_call("data_preview_step", {"step_id": "latest"}, call_id="v2"),
        )
        rows = await records(harness, ws["id"])
        assert _finished(rows)["v1"]["status"] == "ran", _received(s, "v1")
        wrong = _received(s, "v2")
        assert (
            wrong.startswith("refused") and made["id"] in wrong and "to_missing on pdays" in wrong
        )
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_reject_step", {"step_id": made["id"], "reason": "not now"}, call_id="r1"
            ),
        )
        # decision-rights-1: in together mode the rejection runs at once, provisionally; the
        # researcher sees it in their list and confirms it there
        assert _finished(await records(harness, ws["id"]))["r1"]["status"] == "ran"
        steps = (await client.get(f"{base}/steps")).json()["data"]
        assert [(x["state"], x["reviewer"]) for x in steps if x["id"] == made["id"]] == [
            ("rejected", "agent:provisional")
        ]
        item = f"step:{made['id']}"
        listed = {
            i["id"]: i for i in (await client.get(f"{base}/progress")).json()["data"]["decisions"]
        }
        assert listed[item]["state"] == "provisional"
        done = await client.post(
            f"{base}/decisions/{item}", json={"response": "decide", "value": False},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 200, done.text
        listed = (await client.get(f"{base}/progress")).json()["data"]["decisions"]
        steps = (await client.get(f"{base}/steps")).json()["data"]
    assert item not in [i["id"] for i in listed]
    assert [x["state"] for x in steps if x["id"] == made["id"]] == ["rejected"]


def _schema(monkeypatch=None):
    context = SimpleNamespace(
        user_id=uuid4(), role="assistant", model="m", app_state=None, workspace_id=uuid4()
    )
    (spec,) = [t for t in data_toolkit(context) if t.name == "data_propose_step"]
    return function_schema(spec.fn, name_override=spec.name)


def test_the_catalogue_of_steps_is_the_schema_of_data_propose_step(monkeypatch):
    schema = _schema()
    kinds = schema.params_json_schema["properties"]["kind"]["enum"]
    assert kinds == list(steps_core.CATALOGUE)
    text = schema.description or ""
    for reason in steps_core.MISSING_REASONS:
        assert reason in text  # the values to_missing takes
    assert "to_missing:" in text and "Needs: values" in text
    assert "forbidden_column" in text  # a column known after the outcome is no step

    fake = steps_core.Kind(
        lambda frame, columns, params: frame,
        "value",
        ("width",),
        when="a fake step of this test only",
        shapes={"width": "a number"},
    )
    monkeypatch.setitem(steps_core.CATALOGUE, "fake_step", fake)
    grown = _schema()
    assert "fake_step" in grown.params_json_schema["properties"]["kind"]["enum"]
    assert "fake_step: a fake step of this test only. Needs: width (a number)." in (
        grown.description or ""
    )


async def test_read_input_given_a_kind_lists_the_ids_of_that_kind(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("read_input", {"object_id": "findings"}, call_id="k1"),
            function_call("read_input", {"object_id": "study_record"}, call_id="k2"),
        )
        rows = await records(harness, ws["id"])
    ids = {r.object_id for r in rows if r.object_kind == "data.finding"}
    listed = _received(s, "k1")
    assert listed.startswith("refused") and ids and all(i in listed for i in ids)
    kinds = _received(s, "k2")
    assert kinds.startswith("refused") and "finding" in kinds and "seal" in kinds


# ---- the list of work of each phase -------------------------------------------------------------


async def _progress(client, base: str) -> dict:
    answer = await client.get(f"{base}/progress")
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


def _phase(progress: dict, key: str) -> dict:
    return next(p for p in progress["phases"] if p["key"] == key)


async def test_progress_and_phase_now_carry_the_list_of_work_with_ids_and_doers(
    harness: Harness,
):
    from logos_data.decisions import DECISIONS

    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        progress = await _progress(client, base)
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="f"))
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="g"))
        rows = await records(harness, ws["id"])
    for phase in progress["phases"]:
        for item in phase["todo"]:
            # decision-rights-1: who decides each item is the one table of kinds
            assert item["id"] and item["doer"] == DECISIONS[item["kind"]].decider
        done = all(c["met"] for c in phase["exit"])
        # an empty list only when the exit conditions hold, or the phase ahead has no item yet
        # (decision-rights-1: then it has not started)
        assert phase["todo"] or done or phase["state"] == "not_started"
        assert not (done and [i for i in phase["todo"] if i["phase"] == phase["key"]])
    understand = _phase(progress, "understand")["todo"]
    kinds = [i["kind"] for i in understand]
    assert "meaning" in kinds  # no column has a meaning yet
    # decision-rights-1: the meanings come first; a timing item arises only from a source (a
    # document says when, or a finding once the outcome is open), and this table has none
    assert kinds[0] == "meaning" and "timing" not in kinds
    diagnose = _phase(progress, "diagnose")["todo"]
    assert diagnose and all(i["kind"] == "classify" for i in diagnose)
    # the intake is done (the seal is decided): its list is empty, and code offered the move
    told = s.model.calls[0].system_instructions
    assert "List of work: empty" in told
    (ready,) = [r.payload for r in rows if r.kind == "phase.ready"]
    assert (ready["phase"], ready["to"]) == ("intake", "understand") and ready["text"]


async def test_entering_the_verification_rebuilds_and_starts_the_critique_by_itself(
    harness: Harness, monkeypatch
):
    from management.workspace.data import critic, service
    from tests.integration.workspace.helpers import settle

    started = []
    real = critic.Critics.start

    def spy(self, *args, **kwargs):
        started.append(kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(critic.Critics, "start", spy)
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        moved = await client.post(
            f"{base}/phase", json={"to": "verify", "summary": "Cleaned."}, headers=s.headers
        )
        assert moved.status_code == 201, moved.text
        await settle(harness)
        rows = await records(harness, ws["id"])
        work = [r for r in rows if r.kind == "phase.work"]
        assert work and work[-1].payload["ok"] is True and work[-1].actor_kind == "system"
        assert [r for r in rows if r.object_kind == "data.verification"]
        assert started and started[-1].get("only_if_needed") is True

        def broken(record, version_id):
            raise service.CleaningError("the rebuild could not read the table")

        monkeypatch.setattr(service, "verify", broken)
        back = await client.post(
            f"{base}/phase",
            json={"to": "treat", "summary": "Back.", "reason": "redo"},
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        again = await client.post(
            f"{base}/phase", json={"to": "verify", "summary": "Again."}, headers=s.headers
        )
        assert again.status_code == 201, again.text
        verify = _phase(await _progress(client, base), "verify")
    # decision-rights-1: a failed entry is the item ``entry`` of its phase, with why
    (failed,) = [i for i in verify["todo"] if i["kind"] == "entry"]
    assert "could not read the table" in failed["reason"]


# ---- the system classifies a finding a checked document entry explains ---------------------------


def _hours_table(n: int = 300, seed: int = 11) -> bytes:
    import io

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 41, n)
    hours[rng.choice(n, 30, replace=False)] = 99
    minutes = rng.integers(0, 50, n)
    minutes[rng.choice(n, 30, replace=False)] = 999
    frame = pd.DataFrame({"hours": hours, "minutes": minutes, "plot": rng.choice(["a", "b"], n)})
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def test_a_code_finding_a_document_entry_explains_is_classified_by_the_system(
    harness: Harness,
):
    from uuid import UUID

    from logos_data.dictionary import add_document

    from management.workspace.data import service
    from management.workspace.data.jobs import jobs_of
    from management.workspace.data.store import Actor
    from tests.helpers.datasets import upload_dataset
    from tests.integration.workspace.helpers import study, workspace

    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=_hours_table(), filename="farm.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        answer = await client.post(
            f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
        )
        assert answer.status_code == 202, answer.text
        await jobs_of(harness.app.state).settle()
        quote = "In hours, 99 means the hours were not recorded."
        actor = Actor("agent", None, "assistant:test")

        def keep(record):
            doc = add_document(record, "codebook", f"Codebook.\n{quote}\n", "upload")
            return service.extract_from_document(
                record,
                "agent:assistant",
                document_sha256=doc.sha256,
                kind="code",
                content="99 is not recorded",
                quote=quote,
                columns=["hours"],
                code="99",
            )

        made = await jobs_of(harness.app.state).run(harness.app.state, UUID(ws["id"]), keep, actor)
        found = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), service.findings, actor
        )
    codes = {f["columns"][0]: f for f in found if f["kind"] == "end_code"}
    assert codes["hours"]["status"] == "error"
    assert codes["hours"]["reason"].startswith("system:")
    assert made["extract"]["id"] in codes["hours"]["reason"] and quote in codes["hours"]["reason"]
    assert codes["minutes"]["status"] == "unknown"  # no entry says what 999 is


# ---- questions the list of work decides ----------------------------------------------------------


def _question(items):
    return {
        "question": "What do you expect to see of y?", "kind": "fact",
        "context": {"seen": "the outcome is not shown yet", "refs": []},
        # decision-rights-1: every question offers options, one recommended, and "unknown"
        "options": [
            {"label": "y rises with age", "consequence": "a prediction to check",
             "recommended": True, "value": "y rises with age"},
            {"label": "I do not know", "consequence": "no prediction", "recommended": False,
             "value": "unknown"},
        ],
        "explanation": "only you know what you expect", "safe_default": "no prediction",
        "scope": [], "blocks": [], "items": items,
    }  # fmt: skip


async def test_a_question_serves_an_open_item_of_the_researcher_or_is_refused(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("ask_researcher", _question([]), call_id="q0"),
        )
        refused = _received(s, "q0")
        assert refused.startswith("refused") and "no_researcher_item" in refused
        assert "prediction" in refused  # the open items are listed
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("ask_researcher", _question(["prediction"]), call_id="q1"),
        )
        rows = await records(harness, ws["id"])
    # decision-rights-1: the question never stops the turn; it is kept open, and the item is
    # provisional on the recommended option until the researcher answers
    assert not [r for r in rows if r.kind == "approval.requested" and r.payload["call_id"] == "q1"]
    assert [r for r in rows if r.kind == "ask.open"]
    sent = json.loads(_received(s, "q1"))
    assert sent["response"] == "provisional" and sent["value"] == "y rises with age"


async def test_a_step_waiting_is_on_its_own_card_and_shows_before_the_handoff(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"], mode="together")
        params = json.dumps({"values": [999], "reason": "not_applicable"})
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_propose_step",
                {
                    "kind": "to_missing",
                    "columns": ["pdays"],
                    "reason": "a code",
                    "alternative": "flag_value",
                    "why_not": "one code",
                    "params_json": params,
                },
                call_id="p1",
            ),
        )
        step = _output(s, "p1")["id"]
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call("ask_researcher", _question([step]), call_id="q1"),
        )
        progress = await _progress(client, base)
    refused = _received(s, "q1")
    assert refused.startswith("refused") and step in refused  # in the list, not a question
    # decision-rights-1: the step is an item of the treatment the researcher decides, and it is
    # in their list of decisions before the handoff
    (item,) = [i for i in _phase(progress, "treat")["todo"] if i["kind"] == "step"]
    assert item["id"] == f"step:{step}" and item["doer"] == "researcher"
    assert f"step:{step}" in [i["id"] for i in progress["decisions"]]


# ---- the handoff kept with the published version -------------------------------------------------


async def test_a_published_version_keeps_its_handoff(harness: Harness):
    from logos_data.handoff import schema_errors

    from tests.integration.workspace.helpers import study
    from tests.integration.workspace.test_dataset_lifecycle import (
        SCORES,
        _intake,
        _opened,
        _published,
        _upload,
    )

    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"], "prepare_for_others", name="Hand")
        published = await _published(client, s, ws, 1)
    from management.datasets.models import DatasetVersion

    async with harness.app.state.session_factory() as db:
        version = await db.get(DatasetVersion, UUID(published["id"]))
        handed = version.source_details["handoff"]
    assert schema_errors(handed) == []
    assert {"constraints", "readiness"} <= set(handed)
