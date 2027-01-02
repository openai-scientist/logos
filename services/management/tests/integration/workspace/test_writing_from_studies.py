"""A paper from several approved studies, through the Workspace: what may be chosen, who may choose
it, what is asked before the writing starts, and what the engine is given."""

import hashlib
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from management.workspace import links, objects
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.writing import host
from tests.helpers.harness import Harness
from tests.helpers.projects import create_project
from tests.helpers.studies import HARM, RANK, package_files
from tests.integration.workspace.helpers import study, workspace

WORDS = {
    "question": "Do the weights change the accuracy of the probabilities and not the ranking?",
    "purpose": "For analysts who act on predicted probabilities.",
    "reason": "They compare the same models under plans of their own.",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def in_project(client, s, name: str):
    """The same person in another project of theirs."""
    project = await create_project(client, s.session, name=name)
    return SimpleNamespace(
        **{**vars(s), "project": project, "base": f"/api/v1/projects/{project['id']}/workspaces"}
    )


async def approved(harness, client, s, *, status=links.ACCEPTED, compared=(HARM, RANK), **said):
    """A study run in the project of ``s``, its package handed on to a Writing Workspace in a link
    that ended as ``status``: the package's {object_id, version}."""
    source = await workspace(client, s, kind="execution", name="Execution")
    target = await workspace(client, s, kind="writing", name="Its own paper")
    user = UUID(s.session["user"]["id"])
    async with study_writes(harness.app.state, UUID(source["id"])) as db:
        held = await db.get(Workspace, UUID(source["id"]))
        design = await objects.create_object(
            db, held, object_kind="design.protocol", status="committed", actor_kind="user",
            actor_user_id=user, data={"title": "Plan"},
        )  # fmt: skip
        await append_record(db, held.id, kind="execution.run_started", payload={},
                            actor_kind="user", actor_user_id=user)  # fmt: skip
        ref = {"object_id": design.object_id, "version": design.version}
        files = package_files(*compared, products=({"kind": "design.protocol", "ref": ref},),
                              **said)  # fmt: skip
        files.setdefault("products.json", "[]")
        files["SHA256SUMS"] = "".join(f"{_sha(b)}  {n}\n" for n, b in sorted(files.items())
                                      if n != "SHA256SUMS")  # fmt: skip
        made = await objects.create_object(
            db, held, object_kind="execution.package", status="committed", actor_kind="user",
            actor_user_id=user,
            data={"title": "A study", "sha256": _sha(files["SHA256SUMS"]), "files": files},
        )  # fmt: skip
        item = {"object_id": made.object_id, "version": made.version, "kind": "execution.package"}
        await append_record(
            db, held.id, kind=f"link.{status}", actor_kind="user", actor_user_id=user,
            object_id=str(uuid4()), object_kind=links.LINK, version=3, status=status,
            payload={"data": {"target": {"workspace_id": target["id"]}, "items": [item],
                              "decision": {"approved_items": [item]}}},
        )  # fmt: skip
    return {"object_id": made.object_id, "version": made.version}


@pytest.fixture
def started(monkeypatch):
    """What the writing engine is started with, in place of a run."""
    calls: list[dict] = []

    async def start(app_state, workspace, user_id, *, documents, **given):
        calls.append({**given, "erp": documents[0]})

    async def view(app_state, db, workspace):
        return {}

    monkeypatch.setattr(host, "start", start)
    monkeypatch.setattr(host, "view", view)
    return calls


async def test_a_paper_is_started_from_approved_studies_of_the_members_projects(
    harness: Harness, started
):
    async with harness.client() as client:
        s = await study(harness, client)
        other = await in_project(client, s, "Study B")
        one = await approved(harness, client, s)
        two = await approved(harness, client, other, shift=0.01)
        await approved(harness, client, other, status=links.APPROVED)  # not accepted: no study yet
        paper = await workspace(client, s, kind="writing", name="One paper")
        base = f"{s.base}/{paper['id']}/writing"

        listed = (await client.get(f"{base}/studies")).json()["data"]
        assert [(x["object_id"], x["project"]["name"], x["project"]["own"]) for x in listed] == [
            (one["object_id"], "Study A", True), (two["object_id"], "Study B", False),
        ]  # fmt: skip
        assert len(listed[0]["compares"]) == 2 and listed[0]["problem"] is None
        # the choice is by the question: the list never says what a study found
        assert not {"verdict", "conclusion", "estimate", "outcome"} & set(listed[0])

        chosen = [{**one, "name": "First"}, {**two, "name": "Second"}]
        said = await client.post(f"{base}/studies/check", json={"studies": chosen},
                                 headers=s.headers)  # fmt: skip
        assert said.status_code == 200, said.text
        assert said.json()["data"]["problems"] == [] and said.json()["data"]["left_out"] == []
        assert [x["studies"] for x in said.json()["data"]["shared"]] == [["First", "Second"]] * 2

        body = {"studies": {"studies": chosen, **WORDS}}
        made = await client.post(f"{base}/manuscript", json=body, headers=s.headers)
        assert made.status_code == 202, made.text
        (given,) = started
        assert [x["name"] for x in given["erp"]["studies"]] == ["First", "Second"]
        assert given["erp"]["study_choice"]["reason"] == WORDS["reason"]
        assert all(x["object_id"] in given["source"]["packages"] for x in (one, two))
        assert given["source"]["studies"]["reason"] == WORDS["reason"]


async def test_an_approved_study_of_the_same_comparison_is_left_out_with_a_reason(
    harness: Harness, started
):
    async with harness.client() as client:
        s = await study(harness, client)
        refs = [await approved(harness, client, s, shift=x) for x in (0.0, 0.01, 0.02)]
        paper = await workspace(client, s, kind="writing", name="One paper")
        base = f"{s.base}/{paper['id']}/writing"
        chosen = [{**r, "name": f"Study {i}"} for i, r in enumerate(refs[:2], start=1)]
        said = await client.post(f"{base}/studies/check", json={"studies": chosen},
                                 headers=s.headers)  # fmt: skip
        assert [x["object_id"] for x in said.json()["data"]["left_out"]] == [refs[2]["object_id"]]

        body = {"studies": chosen, **WORDS}
        silent = await client.post(f"{base}/manuscript", json={"studies": body}, headers=s.headers)
        assert silent.status_code == 422, silent.text
        assert silent.json()["error"]["code"] == "LEFT_OUT_REASON_REQUIRED" and not started

        body["left_out"] = [{**refs[2], "reason": "Its data overlap the first study's."}]
        made = await client.post(f"{base}/manuscript", json={"studies": body}, headers=s.headers)
        assert made.status_code == 202, made.text
        (left,) = started[0]["erp"]["study_choice"]["left_out"]
        assert left["reason"] == "Its data overlap the first study's."


async def test_a_study_is_refused_that_is_not_the_members_or_not_approved(
    harness: Harness, started
):
    async with harness.client() as theirs:
        t = await study(harness, theirs, email="other@example.com")
        hidden = await approved(harness, theirs, t)
    async with harness.client() as client:
        s = await study(harness, client)
        mine = await approved(harness, client, s)
        waiting = await approved(harness, client, s, status=links.APPROVED, shift=0.01)
        paper = await workspace(client, s, kind="writing", name="One paper")
        base = f"{s.base}/{paper['id']}/writing"
        listed = (await client.get(f"{base}/studies")).json()["data"]
        assert [x["object_id"] for x in listed] == [mine["object_id"]]
        for wrong in (hidden, waiting, {**mine, "version": 7}):
            chosen = [{**mine, "name": "Mine"}, {**wrong, "name": "Wrong"}]
            if wrong["object_id"] == mine["object_id"]:
                chosen = chosen[1:]
            for path, body in (
                ("studies/check", {"studies": chosen}),
                ("manuscript", {"studies": {"studies": chosen, **WORDS}}),
            ):
                said = await client.post(f"{base}/{path}", json=body, headers=s.headers)
                assert said.status_code == 404, said.text
                assert said.json()["error"]["code"] == "STUDY_NOT_APPROVED"
        assert not started


async def test_one_study_twice_or_two_of_one_name_are_refused(harness: Harness, started):
    async with harness.client() as client:
        s = await study(harness, client)
        one = await approved(harness, client, s)
        two = await approved(harness, client, s, shift=0.01)
        paper = await workspace(client, s, kind="writing", name="One paper")
        base = f"{s.base}/{paper['id']}/writing"
        for chosen, code in (
            ([{**one, "name": "A"}, {**one, "name": "B"}], "SAME_STUDY_TWICE"),
            ([{**one, "name": "A"}, {**two, "name": "a"}], "SAME_NAME_TWICE"),
        ):
            said = await client.post(f"{base}/studies/check", json={"studies": chosen},
                                     headers=s.headers)  # fmt: skip
            assert said.status_code == 422 and said.json()["error"]["code"] == code, said.text
        alone = await client.post(
            f"{base}/manuscript", json={"studies": {"studies": [{**one, "name": "A"}], **WORDS,
                                        "left_out": [{**two, "reason": "Not needed here."}]}},
            headers=s.headers,
        )  # fmt: skip
        assert alone.status_code == 422, alone.text
        assert alone.json()["error"]["code"] == "STUDIES_NOT_WRITABLE" and not started
