"""An Explore Workspace on a sealed version reads its exploration rows through the part written at
publication, may open the confirmation part with a reason that is kept, and nominates a finding to
a question Workspace with the looks it took and the FDR correction."""

from __future__ import annotations

import base64
import io
from datetime import UTC, datetime
from uuid import UUID

import pandas as pd
import pytest
from logos_design.ceiling import seen
from logos_design.model import DataFacts, Sealed

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.explore.models import ProjectExploreSession, ProjectExploreStep
from management.workspace import context, objects
from management.workspace.data import lifecycle_routes
from management.workspace.data.jobs import jobs_of
from management.workspace.design.facts import with_current_exposure
from management.workspace.models import Workspace
from management.workspace.opened import rows_opened, sealed_by
from management.workspace.question.store import with_openings
from management.workspace.record import Actor, append_record, study_writes
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    intake_of,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_explore_workspace import (  # noqa: F401 - the fixture
    DIALOG,
    LocalSandbox,
    _ask,
    _explorer,
    _meanings,
    _pin,
    agent_env,
    clinic_csv,
)
from tests.integration.workspace.test_workspace_data import _job

pytestmark = pytest.mark.usefixtures("agent_env")

EXPLORER = "http://explorer.test"
AGENT = Actor("agent", None, "assistant:test")
ROWS = 300
CONFIRMATION = 60
#: A result with a p value per clinic (made up by the code, as a test of the clinic would print).
P_CODE = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data.parquet')\n"
    "result_df = df.groupby('clinic', as_index=False).agg(n=('clinic', 'size'))\n"
    "result_df['p_value'] = [0.01, 0.04, 0.30][: len(result_df)]\n"
)


async def _published(harness, client, s, method: str, fraction: float, version_id=None):
    """A data Workspace that sealed the clinic rows and published: its version and its handoff."""
    data = await workspace(client, s)
    base = f"{s.base}/{data['id']}/data"
    if version_id is None:
        up = await upload_dataset(
            client, s.session, s.project["id"], content=clinic_csv(), filename="clinic.csv"
        )
        assert up.status_code == 201, up.text
        version_id = await intake_of(client, s, up.json()["data"])
    await open_data(client, s, data, version_id, outcome="no_show", purpose="explore")
    checks = await client.post(
        f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
    )
    await _job(harness, client, base, checks)
    sealed = await client.post(
        f"{base}/seal", json={"method": method, "fraction": fraction}, headers=s.headers
    )
    made = await _job(harness, client, base, sealed)
    assert made["seal"]["confirmation_rows"] == round(ROWS * fraction)
    await jobs_of(harness.app.state).run(harness.app.state, UUID(data["id"]), _meanings, AGENT)
    await verify(harness, client, s, base)
    published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
    assert published.status_code == 201, published.text
    (handoff,) = [r for r in await records(harness, data["id"]) if r.object_kind == "data.handoff"]
    return published.json()["data"], handoff, version_id


async def _sealed_setup(harness: Harness, client):
    """A data Workspace that sealed a fifth of the clinic rows and published, an Explore
    Workspace pinning the version, and a question Workspace."""
    s = await study(harness, client)

    async def build():
        version, handoff, _ = await _published(harness, client, s, "random", 0.2)
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        question = await workspace(client, s, kind="question", name="Hypothesis")
        return explore, pinned, question, version

    explore, pinned, question, version = await harness.remembered(
        client, ("sealed_explore",), build
    )
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    harness.app.state.settings.explorer_url = EXPLORER
    return s, explore, pinned, question, version


def _rows_sent(sent: dict) -> int:
    return len(pd.read_parquet(io.BytesIO(base64.b64decode(sent["table"]))))


async def test_a_sealed_version_is_read_through_its_part_and_each_question_is_a_look(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, _, _, version = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        cell = (await _ask(client, s, explore)).json()["data"]
        async with harness.factory() as db:
            stored = await db.get(DatasetVersion, UUID(version["id"]))
            recorded = stored.source_details["seal_part"]
        looks = [r for r in await records(harness, explore["id"]) if r.kind == "explore.look"]

    assert recorded["rows"] == ROWS and recorded["confirmation_rows"] == CONFIRMATION
    assert stored.source_details["research_contract"]  # the contract still names the sealed part
    assert cell["status"] == "ok", cell
    assert cell["part"] == "exploration" and cell["part_text"]
    assert cell["rows_read"] == ROWS - CONFIRMATION
    assert _rows_sent(sent[0]) == ROWS - CONFIRMATION
    assert cell["chart"]["usermeta"]["logos"]["part"] == "exploration"
    assert [r.payload["cell"] for r in looks][0] == cell["id"]
    assert looks[0].payload["seal_id"] == recorded["seal_id"]
    assert [r.payload["part"] for r in looks] == ["exploration"]


async def _broken(harness: Harness, version_id: str, how: str) -> None:
    store = harness.app.state.file_store
    async with harness.factory() as db:
        stored = await db.get(DatasetVersion, UUID(version_id))
        details = dict(stored.source_details)
        part = details["seal_part"]
        if how == "no record":
            del details["seal_part"]
            stored.source_details = details
            await db.commit()
            return
        await store.delete(part["storage_key"])
        if how == "changed file":
            changed = io.BytesIO()
            pd.DataFrame({"confirmation": [False] * ROWS}).to_parquet(changed, index=False)

            async def chunks():
                yield changed.getvalue()

            await store.put(part["storage_key"], chunks())


@pytest.mark.parametrize("how", ["no record", "no file", "changed file"])
async def test_a_seal_that_cannot_be_told_is_never_read_whole_and_publishing_again_mends_it(
    harness: Harness, how: str
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, _, _, version = await _sealed_setup(harness, client)
        settings = harness.app.state.settings
        settings.explore_data_project_ids += f",{s.project['id']}"
        _explorer(harness, sent)
        await _broken(harness, version["id"], how)
        refused = await _ask(client, s, explore)
        sessions = f"/api/v1/projects/{s.project['id']}/explore/sessions"

        async def project_asks(version_id: str):
            body = {"dataset_version_ids": [version_id]}
            made = await client.post(sessions, json=body, headers=s.headers)
            url = f"{sessions}/{made.json()['data']['id']}"
            seen = (await client.get(f"{url}/data")).json()["data"][0]
            asked = await client.post(f"{url}/ask", json={"question": "q?"}, headers=s.headers)
            return seen, asked

        seen, asked = await project_asks(version["id"])
        looks = [r for r in await records(harness, explore["id"]) if r.kind == "explore.look"]
        assert not sent and not looks
        source = version["source"]["workspace_id"]
        again = await client.post(
            f"{s.base}/{source}/data/revisions/1/publish", json={"republish": True},
            headers=s.headers,
        )  # fmt: skip
        assert again.status_code == 201, again.text
        part = again.json()["data"]["source"]["seal_part"]
        mended, _ = await project_asks(again.json()["data"]["id"])
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "EXPLORE_TABLE_UNREADABLE"
    assert "publish the data again" in refused.json()["message"]
    assert seen["error"] == asked.json()["error"]["code"] == "PARENT_UNREADABLE"
    assert part["seal_id"] == version["source"]["seal_part"]["seal_id"]
    assert part["exploration_digest"] == version["source"]["seal_part"]["exploration_digest"]
    assert (mended["part"], mended["row_count"]) == ("exploration", ROWS - CONFIRMATION)


async def test_a_store_that_does_not_answer_is_said_as_that(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s, explore, _, _, version = await _sealed_setup(harness, client)
        store, opened = harness.app.state.file_store, harness.app.state.file_store.open

        def down(key):
            if key == version["source"]["seal_part"]["storage_key"]:
                raise ConnectionError("no answer")
            return opened(key)

        monkeypatch.setattr(store, "open", down)
        refused = await _ask(client, s, explore)
    assert refused.status_code == 409 and "try again" in refused.json()["message"]
    assert "publish" not in refused.json()["message"]


async def test_the_confirmation_part_opens_only_with_a_reason_and_stays_open(harness: Harness):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, pinned, _, _ = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        url = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation"
        short = await client.post(url, json={"reason": "  "}, headers=s.headers)
        reason = "The exploration rows hold too few east clinic visits to see the wait at all."
        opened = await client.post(url, json={"reason": reason}, headers=s.headers)
        again = await client.post(url, json={"reason": reason}, headers=s.headers)
        cell = (await _ask(client, s, explore)).json()["data"]
        other = await workspace(client, s, kind="explore", name="Another Explore")
        await _pin(client, s, other, pinned["object_id"])
        beside = (await _ask(client, s, other)).json()["data"]
        kept = [
            r for r in await records(harness, explore["id"])
            if r.kind == "explore.confirmation_opened"
        ]  # fmt: skip

    assert short.status_code == 422 and short.json()["error"]["code"] == "REASON_REQUIRED"
    assert opened.status_code == 201, opened.text
    assert again.status_code == 409 and again.json()["error"]["code"] == "ALREADY_OPENED"
    (record,) = kept
    assert record.payload["reason"] == reason
    assert cell["part"] == "all_opened" and cell["rows_read"] == ROWS
    assert _rows_sent(sent[-1]) == ROWS
    assert beside["part"] == "all_opened" and beside["rows_read"] == ROWS  # opened is opened


async def test_rows_a_final_check_opened_are_read_only_once_its_result_is(harness: Harness):
    """A sealed run that was slow or cut off had Explore read every kept row meanwhile."""
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, pinned, question, version = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        async with harness.factory() as db:
            stored = await db.get(DatasetVersion, UUID(version["id"]))
            seal_id = stored.source_details["seal_part"]["seal_id"]
        family = {"object_id": "family", "version": 1}
        beside = await workspace(client, s, kind="question", name="A second study")
        read = []
        # both opened the same rows; the second to open is read first, and the first still confirms
        for at, kind, held in (
            (question, "execution.seal_opened", {"seal_id": seal_id, "opened_before": False}),
            (beside, "execution.seal_opened", {"seal_id": seal_id, "opened_before": True}),
            (beside, "execution.read", {}),
            (question, "execution.read", {}),
        ):
            async with study_writes(harness.app.state, UUID(at["id"])) as db:
                await append_record(db, UUID(at["id"]), kind=kind, actor_kind="system",
                                    actor_user_id=None,
                                    payload={"family": family, "summary": "", **held})  # fmt: skip
            asked = await _ask(client, s, explore, question=f"{len(read)}")
            read.append(asked.json()["data"]["part"])
            if len(read) == 1:
                url = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation"
                early = await client.post(url, json={"reason": "To see all."}, headers=s.headers)

    assert read == ["exploration"] * 3 + ["all_opened"]
    assert [_rows_sent(x) for x in sent] == [ROWS - CONFIRMATION] * 3 + [ROWS]
    assert early.status_code == 409 and "once the result" in early.json()["message"]


async def test_rows_opened_under_one_split_are_seen_under_another(harness: Harness):
    """The clinic table split three ways; only the first split is opened."""
    async with harness.client() as client:
        s = await study(harness, client)
        first, handoff, table = await _published(harness, client, s, "random", 0.2)
        wider, _, _ = await _published(harness, client, s, "random", 0.3, table)
        last, _, _ = await _published(harness, client, s, "tail_by_order", 0.2, table)
        masks, seals = [], []
        for version in (first, wider, last):
            async with harness.factory() as db:
                part = (await db.get(DatasetVersion, UUID(version["id"]))).source_details[
                    "seal_part"
                ]
            file = harness.app.state.file_store.open(part["storage_key"])
            raw = b"".join([chunk async for chunk in file])
            masks.append(pd.read_parquet(io.BytesIO(raw))["confirmation"])
            seals.append(part["seal_id"])
        project = UUID(s.project["id"])
        facts = [
            DataFacts(
                handoff_schema_version="1.3", workspace_id="ws", data_version_id="dv",
                clean_version_id="cv", clean_sha256="a" * 64, rows=ROWS, columns=[],
                outcome="no_show", outcome_kind="binary",
                readiness="confirmation", published=True,
                sealed=Sealed(id=seal, method="random", rows=int(mask.sum())),
            )
            for seal, mask in zip(seals, masks, strict=True)
        ]  # fmt: skip
        async with harness.factory() as db:
            before = [await with_current_exposure(db, project, f) for f in facts]
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        opened = await client.post(
            f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation",
            json={"reason": "Too few east clinic visits to see the wait."}, headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 201, opened.text
        async with harness.factory() as db:
            after = [await with_current_exposure(db, project, f) for f in facts]
            question = [await with_openings(db, project, {"seal": {"id": x}}) for x in seals]
            counts = [await rows_opened(db, project, x) for x in seals]
            unpublished = await rows_opened(db, project, "seal-of-no-version")

    # each of the three read the outcome on rows another keeps
    assert [f.sealed.spent for f in before] == [True] * 3
    assert "another study of this project already saw" in seen(before[0]).lower()
    assert [f.sealed.spent for f in after] == [True] * 3
    # its rows cannot be followed to those opened: they count as seen
    assert unpublished is not None and unpublished.rows is None
    # counted on the parts themselves, row by row
    shared = [int((masks[0] & m).sum()) for m in masks]
    assert shared[1] == 60 and 0 < shared[2] < 60
    assert counts[0].same_split and [c.rows for c in counts[1:]] == shared[1:]
    for fact, asked, n in zip(after[1:], question[1:], shared[1:], strict=True):
        said = (
            f"{n} of these rows were opened under another split of the same data, and the rows "
            "kept aside confirm only as a whole"
        )
        assert asked["seal"]["opened"] == said and said in seen(fact)


async def test_a_nomination_carries_the_looks_and_the_fdr_correction_through_a_link(
    harness: Harness,
):
    sent: list[dict] = []
    p_answer = {
        "status": "ok", "code": P_CODE, "rows": [], "row_count": 0,
        "chart": {"chart_type": "bar", "encodings": {"x": "clinic", "y": "n"}},
        "dialog": DIALOG, "output_variable": "result_df",
        "model_saw": {"calls": 1, "sample_rows": 10, "prompt_chars": 100},
    }  # fmt: skip
    async with harness.client() as client:
        s, explore, _, question, _ = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        first = (await _ask(client, s, explore)).json()["data"]
        await _ask(client, s, explore, question="mean wait again")
        _explorer(harness, sent, answer=p_answer)
        tested = (await _ask(client, s, explore, question="does the clinic matter?")).json()["data"]
        nominated = await client.post(
            f"{s.base}/{explore['id']}/explore/nominations",
            json={"cell_ids": [first["id"], tested["id"]], "target_workspace_id": question["id"],
                  "statement": "The wait differs by clinic.",
                  "message": "A finding to test on the confirmation rows."},
            headers=s.headers,
        )  # fmt: skip
        assert nominated.status_code == 201, nominated.text
        body = nominated.json()["data"]
        projects = s.base[: -len("/workspaces")]
        link = (await client.get(f"{projects}/links/{body['link_id']}")).json()["data"]
        decided = await client.post(
            f"{projects}/links/{body['link_id']}/decision",
            json={"version": 1, "decision": "approve"}, headers=s.headers,
        )  # fmt: skip
        # the Question works from sources selected for it: the finding joins them, no 422
        opened = await client.post(
            f"{s.base}/{question['id']}/runs", headers=s.headers,
            json={"title": "Review", "question_intake": {"mode": "literature_only"}},
        )  # fmt: skip
        assert opened.status_code == 201, opened.text
        answered = await client.post(
            f"{projects}/links/{body['link_id']}/response", headers=s.headers,
            json={"accept": True, "closes_run_id": opened.json()["data"]["id"]},
        )  # fmt: skip
        pins = [r for r in await records(harness, question["id"]) if r.kind == "input.pinned"]
        runs = (await client.get(f"{s.base}/{question['id']}/runs")).json()["data"]
        manifest = await context.assemble(harness.app.state, UUID(question["id"]))

    assert tested["status"] == "ok", tested
    assert body["claim_level"] == "exploratory" and body["confirmation"] == "sealed"
    assert body["looks"] == 3  # every question asked of the sealed content
    one, two = body["cells"]
    assert one["correction"] == {"method": None, "m": 3, "label": "uncorrected"}
    correction = two["correction"]
    assert correction["method"] == "benjamini_hochberg" and correction["m"] == 3
    assert correction["adjusted"] == pytest.approx([0.03, 0.06, 0.30])
    (item,) = link["items"]
    assert item["kind"] == "explore.nomination"
    assert item["preview"]["statement"] == "The wait differs by clinic."
    assert "wrote no summary" not in item["preview"]["brief"]["reading"]
    assert decided.status_code == 200, decided.text
    assert answered.status_code == 200, answered.text
    assert any(r.refs and r.refs[0].get("kind") == "explore.nomination" for r in pins)
    assert [r["status"] for r in runs] == ["running", "stopped"]
    assert runs[0]["question_intake"]["mode"] == "literature_only"
    assert any("explore.nomination" in i.title for i in manifest.items if i.source == "input")


async def _seal_id(harness: Harness, version: dict) -> str:
    async with harness.factory() as db:
        stored = await db.get(DatasetVersion, UUID(version["id"]))
        return stored.source_details["seal_part"]["seal_id"]


async def _record(harness: Harness, ws: dict, kind: str, payload: dict) -> None:
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        await append_record(db, UUID(ws["id"]), kind=kind, actor_kind="system",
                            actor_user_id=None, payload={"summary": "", **payload})  # fmt: skip


@pytest.mark.parametrize("by", ["an older cell", "a project step", "another data Workspace"])
async def test_a_read_of_every_row_is_an_opening_even_after_publishing_again(
    harness: Harness, monkeypatch, by: str
):
    async with harness.client() as client:
        s, explore, pinned, _, version = await _sealed_setup(harness, client)
        project, seal_id = UUID(s.project["id"]), await _seal_id(harness, version)
        async with harness.factory() as db:
            before = await rows_opened(db, project, seal_id)
        if by == "another data Workspace":  # one opened before that was refused

            async def nothing(*_):
                return None

            monkeypatch.setattr(lifecycle_routes, "refuse_kept", nothing)
            await open_data(client, s, await workspace(client, s), version["id"])
        else:
            await _broken(harness, version["id"], "no record")
        if by == "an older cell":
            await _record(harness, explore, "explore.look", {
                "seal_id": None, "dataset_version_id": version["id"], "part": "all_untraced",
            })  # fmt: skip
        if by == "a project step":
            async with harness.factory() as db:
                user = (await db.get(DatasetVersion, UUID(version["id"]))).created_by_user_id
                session = ProjectExploreSession(
                    project_id=project, title="t", created_by=user,
                    dataset_version_ids=[version["id"]],
                )  # fmt: skip
                db.add(session)
                await db.flush()
                db.add(ProjectExploreStep(
                    session_id=session.id, question="q?", status="ok", part="all",
                    tables=[{"dataset_version_id": version["id"], "part": "all"}], created_by=user,
                ))  # fmt: skip
                await db.commit()
        again = await client.post(
            f"{s.base}/{version['source']['workspace_id']}/data/revisions/1/publish",
            json={"republish": True}, headers=s.headers,
        )  # fmt: skip
        assert again.json()["data"]["source"]["seal_part"]["seal_id"] == seal_id
        async with harness.factory() as db:
            after = await rows_opened(db, project, seal_id)
        url = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation"
        opened = await client.post(url, json={"reason": "To see all."}, headers=s.headers)
    assert before is None
    assert after is not None and after.same_split
    # nobody opened them with a reason yet: Explore still may
    assert opened.status_code == (201 if by == "another data Workspace" else 409), opened.text


async def test_a_new_data_workspace_waits_for_the_final_check_of_a_sealed_publication(
    harness: Harness,
):
    async with harness.client() as client:
        s, _, _, question, version = await _sealed_setup(harness, client)
        new = await workspace(client, s, name="A second study")
        url = f"{s.base}/{new['id']}/data"
        body = {"version_id": version["id"], "purpose": "explore"}
        checks = {"dataset_version_id": version["id"]}
        refused = [
            await client.post(f"{url}/open", json=body, headers=s.headers),
            await client.post(f"{url}/checks", json=checks, headers=s.headers),
        ]
        async with harness.factory() as db:
            stored = await db.get(DatasetVersion, UUID(version["id"]))
            with pytest.raises(APIError) as beside:
                await lifecycle_routes.open_version(
                    harness.app.state, db, None, await db.get(Workspace, UUID(new["id"])),
                    stored.parent_version_id, "explore", None,
                    [{"version_id": version["id"], "role": "stack"}],
                )  # fmt: skip
        family = {"object_id": "family", "version": 1}
        seal_id = await _seal_id(harness, version)
        await _record(harness, question, "execution.seal_opened",
                      {"family": family, "seal_id": seal_id, "opened_before": False})  # fmt: skip
        await _record(harness, question, "execution.read", {"family": family})
        opened = await client.post(f"{url}/open", json=body, headers=s.headers)
    for answer in refused:
        assert answer.status_code == 409, answer.text
        assert answer.json()["error"]["code"] == "ROWS_KEPT_ASIDE"
        assert "run the final check first" in answer.json()["message"]
    assert beside.value.code == "ROWS_KEPT_ASIDE"
    assert opened.status_code == 201, opened.text


@pytest.mark.parametrize("replayed", [False, True])
async def test_an_older_answer_over_every_row_is_not_sent_again(harness: Harness, replayed: bool):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, pinned, _, version = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        held = {
            "status": "ok", "question": "q?", "input_id": pinned["id"], "dialog": DIALOG,
            "dataset_version_id": version["id"], "table_columns": ["clinic"],
            "result": {"rows": [{"clinic": "kept"}]},
        }  # fmt: skip
        async with study_writes(harness.app.state, UUID(explore["id"])) as db:
            own, made = await db.get(Workspace, UUID(explore["id"])), None
            for part in ["all_untraced", *(["exploration"] if replayed else [])]:
                made = await objects.create_object(
                    db, own, object_kind="explore.cell", data={**held, "part": part},
                    status="committed", actor_kind="system", actor_user_id=None,
                    object_id=made.object_id if made else None,
                )  # fmt: skip
            old = made.object_id
        after = (await _ask(client, s, explore, parent_cell_id=old)).json()["data"]
        fine = (await _ask(client, s, explore, parent_cell_id=after["id"])).json()["data"]
    assert after["status"] == "ok" and after["parent_left_out"] is True
    assert "kept aside" in after["part_text"]
    assert "dialog" not in sent[0] and "sample" not in sent[0]
    assert "parent_left_out" not in fine and sent[1]["dialog"] == DIALOG


async def test_rows_in_another_order_than_the_seal_s_are_sealed_from_their_intake(
    harness: Harness,
):
    """The seal cannot be followed to them: the refusal names a way that works."""
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.settings.explorer_url = EXPLORER
        harness.app.state.workspace_sandbox = lambda: (LocalSandbox(), None)
        _explorer(harness, [])
        frame = pd.read_csv(io.BytesIO(clinic_csv()))
        intakes = []
        for name, rows in (("first", frame), ("shuffled", frame.sample(frac=1, random_state=1))):
            up = await upload_dataset(
                client, s.session, s.project["id"], name=name, filename=f"{name}.csv",
                content=rows.to_csv(index=False).encode(),
            )  # fmt: skip
            assert up.status_code == 201, up.text
            intakes.append(await intake_of(client, s, up.json()["data"]))
        data = await workspace(client, s)
        base = f"{s.base}/{data['id']}/data"
        for path, body in (
            ("checks", {"dataset_version_id": intakes[0], "outcome": "no_show"}),
            ("seal", {"method": "random", "fraction": 0.2}),
            ("checks", {"dataset_version_id": intakes[1]}),
        ):
            if body == {"dataset_version_id": intakes[1]}:
                await open_data(client, s, data, intakes[1], outcome="no_show", purpose="explore")
            sent = await client.post(f"{base}/{path}", json=body, headers=s.headers)
            await _job(harness, client, base, sent)
        await jobs_of(harness.app.state).run(harness.app.state, UUID(data["id"]), _meanings, AGENT)
        await verify(harness, client, s, base)
        made = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert made.status_code == 201, made.text
        assert "seal_part" not in made.json()["data"]["source"]
        explore = await workspace(client, s, kind="explore", name="Explore")
        (handoff,) = [
            r for r in await records(harness, data["id"]) if r.object_kind == "data.handoff"
        ]
        await _pin(client, s, explore, handoff.object_id)
        refused = await _ask(client, s, explore)
        _, own, _ = await _published(harness, client, s, "random", 0.2, intakes[1])
        other = await workspace(client, s, kind="explore", name="Another")
        await _pin(client, s, other, own.object_id)
        read = (await _ask(client, s, other)).json()["data"]
    assert refused.status_code == 409
    assert "seal its intake in a new Data Workspace" in refused.json()["message"]
    assert (read["part"], read["rows_read"]) == ("exploration", ROWS - CONFIRMATION)


async def _study_beside(harness, client, s, intake: str, outcome: str, seal: dict | None):
    """Another data Workspace on the same intake, up to its seal: it and its checks' result."""
    data = await workspace(client, s, name=f"On {outcome}")
    base = f"{s.base}/{data['id']}/data"
    await open_data(client, s, data, intake, outcome=outcome, purpose="explore")
    checks = await client.post(
        f"{base}/checks", json={"dataset_version_id": intake}, headers=s.headers
    )
    checked = await _job(harness, client, base, checks)
    if seal is None:
        return data, checked, None
    sealed = await client.post(f"{base}/seal", json=seal, headers=s.headers)
    return data, checked, (await _job(harness, client, base, sealed))["seal"]


@pytest.mark.parametrize("outcome", ["no_show", "clinic"])
async def test_studies_of_one_table_under_two_splits_each_saw_the_other_s_rows(
    harness: Harness, outcome: str
):
    """As its outcome or as an ordinary column; unsealed, an ordinary column is read whole."""
    async with harness.client() as client:
        s = await study(harness, client)
        project = UUID(s.project["id"])
        version, _, intake = await _published(harness, client, s, "random", 0.2)
        mine = await _seal_id(harness, version)
        async with harness.factory() as db:
            alone = await rows_opened(db, project, mine, "no_show")
        _, _, theirs = await _study_beside(
            harness, client, s, intake, outcome, {"method": "tail_by_order", "fraction": 0.2}
        )
        async with harness.factory() as db:
            found = [
                await rows_opened(db, project, mine, "no_show"),
                await rows_opened(db, project, theirs["id"], outcome),
            ]
    assert alone is None
    for opened in found:
        assert opened is not None and opened.study
        assert opened.text == "another study of this project already saw these rows"


async def test_a_second_study_takes_the_split_its_table_has(harness: Harness):
    """The same outcome stays unseen; with another, each read the other's as an ordinary column."""
    async with harness.client() as client:
        s = await study(harness, client)
        project = UUID(s.project["id"])
        version, _, intake = await _published(harness, client, s, "random", 0.2)
        mine = await _seal_id(harness, version)
        # sealed as proposed; and one that goes without a seal and reads the outcome at once
        _, checked, theirs = await _study_beside(
            harness, client, s, intake, "no_show", {"method": "random"}
        )
        data, _, _ = await _study_beside(harness, client, s, intake, "no_show", None)
        base = f"{s.base}/{data['id']}/data"
        read = await client.post(
            f"{base}/checks", json={"dataset_version_id": intake, "outcome": "no_show"},
            headers=s.headers,
        )  # fmt: skip
        read = await _job(harness, client, base, read)
        async with harness.factory() as db:
            same = await rows_opened(db, project, mine, "no_show")
        _, _, other = await _study_beside(
            harness, client, s, intake, "clinic", {"method": "random"}
        )
        async with harness.factory() as db:
            found = [await rows_opened(db, project, mine, x) for x in ("no_show", "clinic")]
    proposed = checked["recommendation"]
    assert (proposed["method"], proposed["fraction"]) == ("random", 0.2)
    assert "Another study of this project already keeps these rows aside" in proposed["reason"]
    assert theirs["id"] == read["seal"]["id"] == other["id"] == mine
    assert same is None
    assert all(x is not None and x.study for x in found)


async def test_a_seal_of_no_publication_is_spent_by_its_own_data_only(harness: Harness):
    """Not by an opening of other data; by a read of its raw file in project Explore,
    before the seal too."""
    async with harness.client() as client:
        s, explore, pinned, _, _ = await _sealed_setup(harness, client)
        project = UUID(s.project["id"])
        rows = pd.read_csv(io.BytesIO(clinic_csv())).assign(age=range(ROWS))
        up = await upload_dataset(
            client, s.session, s.project["id"], name="Ages", filename="ages.csv",
            content=rows.to_csv(index=False).encode(),
        )  # fmt: skip
        assert up.status_code == 201, up.text
        dataset = up.json()["data"]
        intake = await intake_of(client, s, dataset)
        _, _, seal = await _study_beside(
            harness, client, s, intake, "no_show", {"method": "random", "fraction": 0.2}
        )
        url = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation"
        opened = await client.post(url, json={"reason": "To see all."}, headers=s.headers)
        assert opened.status_code == 201, opened.text
        found = []
        for columns in (None, ["age"], ["no_show"]):
            async with harness.factory() as db:
                if columns:
                    raw = await db.get(DatasetVersion, UUID(dataset["latest_version"]["id"]))
                    session = ProjectExploreSession(
                        project_id=project, title="t", created_by=raw.created_by_user_id,
                        dataset_version_ids=[str(raw.id)],
                    )  # fmt: skip
                    db.add(session)
                    await db.flush()
                    table = {"dataset_version_id": str(raw.id), "part": "all", "columns": columns}
                    db.add(ProjectExploreStep(
                        session_id=session.id, question="q?", status="ok", part="all",
                        tables=[table], created_by=raw.created_by_user_id,
                        created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    ))  # fmt: skip
                    await db.commit()
                found.append(await rows_opened(db, project, seal["id"], "no_show"))
    assert found[:2] == [None, None]
    assert found[2] is not None and not found[2].recorded


def test_an_older_contract_with_two_seals_means_the_one_in_force():
    kept = [{"kind": "sealed_part", "value": x} for x in ("seal-replaced", "seal-in-force")]
    version = DatasetVersion(source_details={"research_contract": {"constraints": kept}})
    assert sealed_by(version) == "seal-in-force"
