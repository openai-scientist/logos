"""A Writing Workspace through the API: the package Execution made reaches it by an approved link
and no other way, and the paper is written from that very version."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import openai
import pytest
from agents.testing import ModelStep, ScriptedModel, assistant_message
from logos_agent import Role
from logos_paper import prompts, render

from management.datasets.models import Dataset, DatasetVersion
from management.datasets.personal_columns import decide
from management.workspace import continuity, objects
from management.workspace.models import Workspace
from management.workspace.record import hub_of, study_writes
from management.workspace.writing import engine, service
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.db.test_postgres_invariants import postgres_harness  # noqa: F401
from tests.integration.workspace.helpers import agent_session, records, study, workspace

FIXTURES = Path(__file__).parents[5] / "packages" / "paper" / "tests" / "fixtures"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def _data(harness: Harness, s) -> DatasetVersion:
    """The published version the package was made from."""
    user = UUID(s.session["user"]["id"])
    async with harness.factory() as db:
        dataset = Dataset(id=uuid4(), project_id=UUID(s.project["id"]), name="Bank",
                          created_by_user_id=user)  # fmt: skip
        about = dict(dataset_id=dataset.id, version_number=1, original_filename="bank.csv",
                     size_bytes=1, sha256="a" * 64, row_count=2000,
                     column_names=["city", "age", "income"], created_by_user_id=user)  # fmt: skip
        first = DatasetVersion(id=uuid4(), storage_key=str(uuid4()), **about)
        made = DatasetVersion(id=uuid4(), storage_key=str(uuid4()), kind="published",
                              parent_version_id=first.id, **about)  # fmt: skip
        for row in (dataset, first, made):
            db.add(row)
            await db.flush()
        await decide(db, dataset.id, {"city": False, "age": False, "income": False}, user)
        await db.commit()
        return made


async def _package(harness, client, s, source: dict, data=None, *, name="contents", object_id=None,
                   change=None):  # fmt: skip
    """A Run of Execution that made a research package, finished: ``(run, record)``."""
    base = f"{s.base}/{source['id']}/runs"
    run = (await client.post(base, json={"title": "Runs"}, headers=s.headers)).json()["data"]
    contents = json.loads((FIXTURES / f"{name}.json").read_text("utf-8"))
    if change is not None:
        change(contents)
    products = [] if data is None else [
        {"stage": "data", "ref": {"publication_id": str(data.id)}}]  # fmt: skip
    files = {"contents.json": json.dumps(contents), "products.json": json.dumps(products)}
    files["SHA256SUMS"] = "".join(f"{_sha(b)}  {n}\n" for n, b in sorted(files.items()))
    async with study_writes(harness.app.state, UUID(source["id"])) as db:
        made = await objects.create_object(
            db, await db.get(Workspace, UUID(source["id"])), object_kind="execution.package",
            status="committed", actor_kind="user", actor_user_id=UUID(s.session["user"]["id"]),
            object_id=object_id,
            data={"title": "Campaign family", "stale": [], "files": files,
                  "sha256": _sha(files["SHA256SUMS"])},
        )  # fmt: skip
    done = await client.post(f"{base}/{run['id']}/finish", json={"status": "completed"},
                             headers=s.headers)  # fmt: skip
    assert done.status_code == 200, done.text
    return run, made


async def _link(client, s, source, target, run, *, until="accept"):
    """The link of ``run`` to ``target``, taken as far as ``until``."""
    links = f"{s.base[: -len('/workspaces')]}/links"
    asked = await client.post(links, headers=s.headers, json={
        "source_workspace_id": source["id"], "target_workspace_id": target["id"],
        "run_id": run["id"], "message": "Write it up"})  # fmt: skip
    assert asked.status_code == 201, asked.text
    link = asked.json()["data"]
    if until == "ask":
        return link
    decided = await client.post(
        f"{links}/{link['id']}/decision", headers=s.headers,
        json={"version": 1, "decision": "reject"} if until == "reject" else
        {"version": 1, "decision": "approve", "conditions": ["Name the city only as a region"]},
    )  # fmt: skip
    assert decided.status_code == 200, decided.text
    if until in ("reject", "approve"):
        return decided.json()["data"]
    answered = await client.post(
        f"{links}/{link['id']}/response", headers=s.headers,
        json={"accept": True},
    )  # fmt: skip
    assert answered.status_code == 200, answered.text
    if until == "accept":  # "answer": accepted, and no Run started on it
        await _open(client, s, target, link)
    return answered.json()["data"]


async def _open(client, s, target, link) -> dict:
    """The Run a paper is written in, started on the package of an accepted link. The one before
    is over first: the tests read the state of the one Run open."""
    runs = f"{s.base}/{target['id']}/runs"
    for run in (await client.get(runs)).json()["data"]:
        if run["status"] == "running":
            ended = await client.post(
                f"{runs}/{run['id']}/finish", headers=s.headers,
                json={"status": "stopped", "reason": "a newer package"})  # fmt: skip
            assert ended.status_code == 200, ended.text
    made = await client.post(runs, headers=s.headers,
                             json={"title": "Paper", "handoff_link_id": link["id"]})  # fmt: skip
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _both(harness, client):
    s = await study(harness, client)
    source = await workspace(client, s, kind="execution", name="Execution")
    target = await workspace(client, s, kind="writing", name="Writing")
    return s, source, target, f"{s.base}/{target['id']}/writing"


async def _read(client, base) -> dict:
    found = await client.get(base)
    assert found.status_code == 200, found.text
    return found.json()["data"]


async def test_only_an_approved_link_hands_a_package_to_writing(harness: Harness):
    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        run, made = await _package(harness, client, s, source)
        # a pin made by hand says somebody wants to read it, not that a manager approved it
        pinned = await client.post(f"{s.base}/{target['id']}/inputs", headers=s.headers,
                                   json={"object_id": made.object_id, "version": 1})  # fmt: skip
        assert pinned.status_code == 201, pinned.text
        assert (await _read(client, base))["package"] is None
        await _link(client, s, source, target, run, until="reject")
        assert (await _read(client, base))["package"] is None
        link = await _link(client, s, source, target, run, until="approve")
        brief = link["items"][0]["preview"]["brief"]
        assert "Campaign family" in brief["decides"] and "H1" in brief["reading"]
        assert brief["limitations"]["count"] > 0
        assert (await _read(client, base))["package"] is None  # approved, not accepted yet

        links = f"{s.base[: -len('/workspaces')]}/links"
        accepted = await client.post(f"{links}/{link['id']}/response", headers=s.headers,
                                     json={"accept": True})  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        assert (await _read(client, base))["package"] is None  # no Run is started on it yet
        await _open(client, s, target, link)
        package = (await _read(client, base))["package"]
        assert (package["object_id"], package["version"]) == (made.object_id, 1)
        assert package["sha256"] == made.payload["data"]["sha256"]
        assert package["link_id"] == link["id"] and package["withdrawn"] is None
        # whoever takes the approved input away takes the right to write from it
        for pin in (await client.get(f"{s.base}/graph")).json()["data"]["inputs"]:
            await client.delete(f"{s.base}/{target['id']}/inputs/{pin['id']}", headers=s.headers)
        assert (await _read(client, base))["package"] is None


async def test_a_newer_package_takes_the_place_only_once_accepted(harness: Harness):
    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        run, made = await _package(harness, client, s, source)
        await _link(client, s, source, target, run)
        run, second = await _package(harness, client, s, source, object_id=made.object_id)
        view = await _read(client, base)
        assert view["package"]["version"] == 1 and view["package"]["newer_version"] == 2
        await _link(client, s, source, target, run, until="approve")
        assert (await _read(client, base))["package"]["version"] == 1
        links = f"{s.base[: -len('/workspaces')]}/links"
        link = next(x for x in (await client.get(links)).json()["data"]
                    if x["status"] == "approved")  # fmt: skip
        accepted = await client.post(f"{links}/{link['id']}/response", headers=s.headers, json={
            "accept": True})  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        assert (await _read(client, base))["package"]["version"] == 1  # this Run keeps its own
        await _open(client, s, target, link)
        view = await _read(client, base)
        assert view["package"]["version"] == 2 and view["package"]["newer_version"] is None
        runs = (await client.get(f"{s.base}/{target['id']}/runs")).json()["data"]
        assert sorted(r["status"] for r in runs) == ["running", "stopped"]


async def test_a_run_with_no_link_named_writes_from_the_one_accepted_last(harness: Harness):
    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        run, _ = await _package(harness, client, s, source)
        await _link(client, s, source, target, run)
        other = await workspace(client, s, kind="execution", name="Another")
        run, second = await _package(harness, client, s, other, name="family")
        await _link(client, s, other, target, run)
        assert (await _read(client, base))["package"]["object_id"] == second.object_id
        runs = f"{s.base}/{target['id']}/runs"
        now = next(r for r in (await client.get(runs)).json()["data"] if r["status"] == "running")
        for url, body in ((f"{runs}/{now['id']}/finish", {"status": "stopped", "reason": "later"}),
                          (runs, {"title": "By hand"})):  # fmt: skip
            assert (await client.post(url, json=body, headers=s.headers)).is_success
        assert (await _read(client, base))["package"]["object_id"] == second.object_id


async def test_withdrawn_data_and_personal_columns_are_read_as_they_stand_now(harness: Harness):
    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        data = await _data(harness, s)
        run, made = await _package(harness, client, s, source, data)
        await _link(client, s, source, target, run)

        async def held() -> tuple[set, list]:
            async with harness.factory() as db:
                found = await service.package_at(db, UUID(s.project["id"]), made.object_id, 1)
            rows = [r for t in found["contents"]["tables"] for r in t["rows"]]
            return {r.get("column") for r in rows}, found["personal"]

        async def mark(**columns) -> None:
            async with harness.factory() as db:
                await decide(db, data.dataset_id, columns, UUID(s.session["user"]["id"]))
                await db.commit()

        assert {"city", "income"} <= (await held())[0]
        told = {
            "data": {
                "cleaning": [
                    {"columns": ["income"], "params": {"values": [9]}},
                    {"columns": ["age"]},
                ]
            },
            "explorations": {"analyses": [{"purpose": "by income"}, {"purpose": "by age"}]},
        }
        told |= {
            "limitations": [{"columns": ["income"], "text": "Code MX-701 was there twice."},
                            {"columns": ["age"], "text": "Ages are rounded."}],
            "conclusions": {"H1": "Those of income MX-703 gained."},
            "tables": [{"key": "robustness", "rows": [
                {"analysis": "main", "estimate": 0.1},
                {"by": "assistant", "label": "income = MX-702", "estimate": 0.2},
                {"by": "assistant", "label": "the group MX-704", "estimate": 0.3}]}],
        }  # fmt: skip
        told["explorations"]["analyses"][0]["items"] = [{"label": "the group MX-704"}]
        left = service._without(told, frozenset({"income"}))
        assert "MX-" not in json.dumps(left) and len(left["limitations"]) == 2
        assert left["limitations"][1] == told["limitations"][1]
        assert left["tables"][0]["rows"] == [{"analysis": "main", "estimate": 0.1}]
        assert left["data"]["cleaning"] == [{"columns": ["age"]}]
        assert left["explorations"]["analyses"] == [{"purpose": "by age"}]
        # wherever it stands and however it is written, and a like label of another analysis stays
        told = {"data": {"context": {"notes": "Seen by staff member MX-712."},
                         "columns": [{"name": x} for x in ("x1", "x2", "staff")]},
                "question": {"question": {"text": "Can x1 and x2 predict staff turnover?"}},
                "designs": [{"question": "Do those of staff MX-714 come back?", "rivals": [
                    {"statement": "Staff ID 79 saw the hard ones."}, {"statement": "Age."}],
                    "subgroups": {"subgroups": [{"column": "staff_id", "reason": "MX-711 left"},
                                                {"column": "age", "reason": "older"}]}}],
                "conclusions": {"H1": "Staff_ID 79462501 was duplicated."},
                "explorations": {"analyses": [
                    {"purpose": "by staff id", "fork": "a", "items": [{"label": "estimate"}]},
                    {"purpose": "again", "fork": "b", "items": [{"label": "estimate"}]}]},
                "tables": [{"rows": [{"by": "assistant", "analysis": x, "label": "estimate"}
                                     for x in "ab"]}]}  # fmt: skip
        left = service._without(told, frozenset({"staff_id", "staff"}))
        said = json.dumps(left)
        assert "MX-" not in said and "79" not in said
        assert left["question"] == told["question"]  # it names what is asked of, and no value
        assert left["designs"][0]["rivals"][1] == {"statement": "Age."}
        (kept,) = left["designs"][0]["subgroups"]["subgroups"]
        assert kept == {"column": "age", "reason": "older"}
        assert [r["analysis"] for r in left["tables"][0]["rows"]] == ["b"]
        # a name is a value too, and what other studies say tells none of these data
        told = {
            "question": {
                "hypotheses": [
                    {
                        "statement": "Staff turnover raises readmission.",
                        "reasoning": ["Staff member Mira Lark took them all."],
                        "mechanism": "Tired staff in the ICU miss signs.",
                    }
                ],
                "papers": [{"quote": "Staff in Norway left early."}],
            },
            "designs": [
                {
                    "question": "Did staff member Ada Finch predict readmission?",
                    "rivals": [{"statement": "The staff member saw the hard ones."}],
                }
            ],
        }
        left = service._without(told, frozenset({"staff"}))
        said = json.dumps(left)
        assert not any(x in said for x in ("Lark", "Finch", "hard ones"))
        assert left["question"]["hypotheses"][0] == told["question"]["hypotheses"][0] | {
            "reasoning": [service.WITHHELD]}  # fmt: skip
        assert left["question"]["papers"] == told["question"]["papers"]
        asked = {"designs": [{"question": "Can x1 predict patient readmission?", "outcome": "y"}]}
        assert service._rests_on(asked, frozenset({"patient", "rows"})) == []
        await mark(income=True)  # a column that only describes the rows: they are left out
        columns, personal = await held()
        assert "income" not in columns and "city" in columns and personal == []
        # H2 compares by city: its values name the groups in every result, so nothing is sent
        await mark(city=True)
        assert (await _read(client, base))["package"]["personal"] == ["city"]
        refused = await client.post(f"{base}/start", headers=s.headers)
        assert refused.json()["error"]["code"] == "PERSONAL_COLUMN"
        # the same where only a check that answered otherwise names its values
        one = {"answers": [{"otherwise": [{"rows": "city == Hanoi"}]}]}
        assert service._rests_on(one, frozenset({"city"})) == ["city"]
        await mark(city=False)
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, data.id)
            version.status, version.status_reason = "withdrawn", "wrong unit"
            await db.commit()
        refused = await client.post(f"{base}/start", headers=s.headers)
        assert refused.json()["error"]["code"] == "HANDOFF_STALE"
        assert "wrong unit" in (await _read(client, base))["package"]["withdrawn"]


async def test_a_package_stays_in_its_project_and_a_changed_one_is_not_read(harness: Harness):
    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        run, made = await _package(harness, client, s, source)
        other = await create_project(client, s.session, name="Another study")
        crossed = await client.get(f"{PROJECTS}/{other['id']}/workspaces/{target['id']}/writing")
        assert crossed.status_code == 404
        wrong = await client.get(f"{s.base}/{source['id']}/writing")
        assert wrong.json()["error"]["code"] == "WRONG_WORKSPACE_KIND"
        elsewhere = SimpleNamespace(**{**vars(s), "base": f"{PROJECTS}/{other['id']}/workspaces"})
        far = await workspace(client, elsewhere, kind="writing", name="Far")
        links = f"{s.base[: -len('/workspaces')]}/links"
        refused = await client.post(links, headers=s.headers, json={
            "source_workspace_id": source["id"], "target_workspace_id": far["id"],
            "run_id": run["id"]})  # fmt: skip
        assert refused.status_code == 404, refused.text
        await _link(client, s, source, target, run)
        # products.json names the data, and so what may be read of it
        for name, body in (("products.json", "[{}]"), ("contents.json", '{"results": []}')):
            async with harness.factory() as db:
                row = await objects.creation(db, UUID(s.project["id"]), made.object_id, 1)
                was = row.payload
                payload = json.loads(json.dumps(was))
                payload["data"]["files"][name] = body
                row.payload = payload
                await db.commit()
            view = await _read(client, base)
            assert view["package"] is None, name
            assert "no longer matches its hash" in view["package_problem"]
            async with harness.factory() as db:
                (await objects.creation(db, UUID(s.project["id"]), made.object_id, 1)).payload = was
                await db.commit()


# ---- the writing -------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(continuity, "DELAYS", (0.0, 0.0, 0.0))


CLAIMS = "H1 was practically equivalent. H2 was practically equivalent."


class Author(ScriptedModel):
    """The provider's edge: it answers each call by what it was asked, so the order of calls made
    at once does not matter. ``change`` gives another answer, or an error, to a call it names."""

    def __init__(self, model: str, change=None) -> None:
        super().__init__([ModelStep.respond(self._answer)] * 200)
        self.model, self.change = model, change or (lambda name, nth: None)
        self.asked: list[str] = []

    async def _answer(self, call):
        text = str(call.input)
        name = next(n for n, begins in {
            "outline": prompts.OUTLINE, "editor": prompts.EDITOR, "review": prompts.REVIEWER,
            "read": prompts.READER,
            "humanize": prompts.HUMANIZER, "write": prompts.STYLE,
        }.items() if str(call.system_instructions).find(begins[:60]) >= 0)  # fmt: skip
        if name == "write":
            name = next(
                n
                for n, said in {
                    "section": "Write the ",
                    "revise": "Revise the ",
                    "fix": "These sentences",
                }.items()
                if said in text
            )
        self.asked.append(name)
        other = self.change(name, self.asked.count(name))
        if inspect.isawaitable(other):
            other = await other
        if isinstance(other, Exception):
            return other
        if other is None:
            other = self._said(name, f"{call.system_instructions}\n{text}")
        return [assistant_message(other)]

    def _said(self, name: str, text: str) -> str:
        if name == "outline":
            return json.dumps({
                "title": "Two campaign hypotheses", "warrants": {"H1": "Inside the margin."},
                "thesis": "The two shares are close.",
                "exhibits": {"Figure 2": "The two shares by group", "Figure 99": "None",
                             "Figure 1": "A gap of 0.777 between them"},
                "sections": {"Results": ["H1 result R2 (Figure 2)"]}})  # fmt: skip
        if name == "editor":
            return f"## Results\n\n<<<\n{CLAIMS}\n===\n{CLAIMS} See Figure 2.\n>>>"
        if name == "review":
            return json.dumps({"points": [
                {"section": "Discussion", "problem": "No rival.", "fix": "Name it."}]})  # fmt: skip
        if name == "read":
            return '{"sentences": []}'
        if name == "fix":
            return json.dumps({"sentences": {"1": "The gap was 0.988."}})  # still not a value
        if name == "humanize" and "The section is the Results." in text:
            return f"{CLAIMS} See Figure 2. The gap was 0.987."
        said = any(f"the {n} section" in text or f"The section is the {n}." in text
                   for n in ("Abstract", "Results"))  # fmt: skip
        return CLAIMS if said else "A paragraph."


def _models(harness, writer, critic) -> None:
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else writer


async def _ready(harness, client, change=None, with_data=False):
    """A Writing Workspace with an accepted package and two models."""
    s, source, target, base = await _both(harness, client)
    s.data = await _data(harness, s) if with_data else None
    run, made = await _package(harness, client, s, source, s.data)
    await _link(client, s, source, target, run)
    s.writer, s.critic = Author("writer-1", change), Author("critic-1", change)
    _models(harness, s.writer, s.critic)
    s.source, s.target, s.made = source, target, made
    return s, base


async def _post(client, s, url: str, body=None, *, code=202) -> dict:
    said = await client.post(url, json=body, headers=s.headers)
    assert said.status_code == code, said.text
    await engine.settle()
    return said.json()


async def written_from(harness, client, s, source: dict, run: dict) -> tuple[dict, str]:
    """The paper of the package a finished Run of Execution holds, through a link: the state of
    the Writing Workspace and the paper in LaTeX."""
    target = await workspace(client, s, kind="writing", name="Writing")
    base = f"{s.base}/{target['id']}/writing"
    await _link(client, s, source, target, run)
    _models(harness, Author("writer-1"), Author("critic-1"))
    await _post(client, s, f"{base}/start")
    attempt = (await _read(client, base))["outline"]["attempt_id"]
    await _post(client, s, f"{base}/outline", {"attempt_id": attempt})
    return await _read(client, base), (await client.get(f"{base}/paper.tex")).text


async def _outlined(harness, client, change=None, with_data=False):
    s, base = await _ready(harness, client, change, with_data)
    await _post(client, s, f"{base}/start")
    return s, base, (await _read(client, base))["outline"]["attempt_id"]


async def _written(harness, client, change=None):
    s, base, attempt = await _outlined(harness, client, change)
    await _post(client, s, f"{base}/outline", {"attempt_id": attempt, "title": "Shares"})
    return s, base


async def test_a_paper_is_written_reviewed_and_revised_from_the_approved_package(harness):
    async with harness.client() as client:
        # the eighth call of the humanizer is for the section the person asked to change
        s, base, attempt = await _outlined(
            harness, client,
            lambda name, nth: "Read the records." if (name, nth) == ("humanize", 8) else None,
        )  # fmt: skip
        view = await _read(client, base)
        assert [x["step"] for x in view["steps"]] == ["facts", "outline"] and not view["paper"]
        h1 = next(c for c in view["outline"]["cards"] if c["id"] == "H1")
        assert h1["warrant"] and h1["claim"]["conclusion"] == "equivalent"
        # a caption with a number nobody measured is left out, and so is an unknown exhibit
        assert view["outline"]["exhibits"] == {"Figure 2": "The two shares by group",
                                               "Figure 1": ""}  # fmt: skip
        await _post(client, s, f"{base}/outline", {"attempt_id": "older"}, code=409)
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt, "title": "Shares"})
        view = await _read(client, base)
        assert view["failed"] is None and view["running"] is None, view["failed"]
        assert [x["step"] for x in view["steps"]] == [
            "facts", "outline", "sections", "review", "humanizer", "editor", "checks", "paper"
        ]  # fmt: skip
        sent = {n: str(c.input) for c in s.writer.calls for n in prompts.SECTIONS
                if f"Write the {n} section" in str(c.input)}  # fmt: skip
        assert "## Results" in sent["Discussion"] and "## Results" not in sent["Methods"]
        assert all(f"## {n}" in sent["Abstract"] for g in prompts.ORDER[:-1] for n in g)
        assert s.writer.asked.count("section") == 7 and s.writer.asked.count("revise") == 1
        assert s.critic.asked == ["review", "read", "read"]  # the last one: what the fix changed
        assert "The two shares are close." in sent["Methods"]
        assert "- Figure 2: The two shares by group" in sent["Methods"]
        assert all("**Figure 2.** The two shares by group" in str(c.input)
                   for c in s.critic.calls[1:])  # fmt: skip
        # the conditions of the approval bind every call, the reviewer's too
        for call in (*s.writer.calls, *s.critic.calls):
            assert "Name the city only as a region" in call.system_instructions
        paper = view["paper"]
        # the reviewer read the draft: what was rewritten after it is told
        assert paper["review"]["changed_since"] == ["Results"]
        assert paper["title"] == "Shares" and paper["review"]["state"] == "done"
        assert paper["package"]["sha256"] == s.made.payload["data"]["sha256"]
        assert ["0.988" in f["why"] for f in paper["checks"]] == [True]  # told, not hidden
        assert "See Figure 2. The gap was 0.988." in paper["sections"]["Results"]

        asked = {"version": 1, "section": "Discussion", "text": "Say what would settle it."}
        stale = await _post(client, s, f"{base}/feedback", {**asked, "version": 2}, code=409)
        assert stale["error"]["code"] == "STALE"
        await _post(client, s, f"{base}/feedback", asked)
        view = await _read(client, base)
        assert view["paper"]["version"] == 2 and view["paper"]["from_version"] == 1
        assert view["paper"]["review"]["changed_since"] == ["Results", "Discussion"]
        rows = await records(harness, s.target["id"])
        kept = [r for r in rows if r.object_kind == service.PAPER and r.kind == "object.committed"]
        assert {"kind": "execution.package", "id": s.made.object_id, "version": 1}.items() <= (
            kept[-1].based_on[0].items()
        )
        assert len({r.payload["run_id"] for r in rows if r.kind == service.STARTED}) == 1


@pytest.mark.parametrize("critic", ["same", "missing", "unreadable", "not_points"])
async def test_a_review_that_was_not_one_is_a_limitation(harness, critic):
    def change(name, nth):
        said = {"unreadable": "I like it.", "not_points": '{"points": ["Too strong"]}'}
        return said.get(critic) if name == "review" else None

    async with harness.client() as client:
        s, base = await _ready(harness, client, change)
        _models(harness, s.writer, {"same": s.writer, "missing": None}.get(critic, s.critic))
        await _post(client, s, f"{base}/start")
        attempt = (await _read(client, base))["outline"]["attempt_id"]
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt})
        view = await _read(client, base)
        review, unread = view["paper"]["review"], critic in ("unreadable", "not_points")
        assert review["state"] == ("failed" if unread else "not_independent")
        assert review["limitation"] and review["points"] == []
        assert ("review" in s.critic.asked) is unread
        assert "review" not in s.writer.asked


async def test_the_last_reading_finds_what_code_cannot_and_it_is_mended_or_told(harness):
    """A sentence that breaks a condition of the approval, or misreads the package."""

    def change(name, nth):
        if name == "read" and nth == 1:
            return json.dumps({"sentences": [
                {"section": "Discussion", "sentence": "A  paragraph.", "why": "names the city"},
                {"section": "Methods", "sentence": "Nobody wrote this one here.", "why": "wrong"},
                {"section": "Elsewhere", "sentence": "What?", "why": "no such section"},
            ]})  # fmt: skip
        if name == "read" and nth == 3:
            return "not JSON"
        if name == "fix":
            return '{"sentences": {"1": "The region did as well."}}'
        return "All is well." if name == "humanize" and nth == 8 else None

    async with harness.client() as client:
        s, base = await _written(harness, client, change)
        paper = (await _read(client, base))["paper"]
        asked, again = [c for c in s.critic.calls
                        if "check a finished" in str(c.system_instructions)]  # fmt: skip
        assert "The region did as well." in str(again.input) and "**Figure 2.**" in str(asked.input)
        assert "- Name the city only as a region" in str(asked.system_instructions)
        assert paper["reading"]["state"] == "done"
        assert paper["sections"]["Discussion"] == "The region did as well."
        told = [(f["section"], f["why"]) for f in paper["checks"] if f["check"] == "reading"]
        assert told == [("Methods", "wrong"), ("the paper", "no such section")]
        # a change of one section keeps what was questioned in the others, and says it was not read
        await _post(client, s, f"{base}/feedback",
                    {"version": 1, "section": "Discussion", "text": "More."})  # fmt: skip
        md = (await client.get(f"{base}/paper.md")).text
        assert "The independent reader still questions Methods" in md
        assert "No independent reader compared the final text" in md and "nobody checked it" in md


async def test_the_end_of_a_failed_writing_is_recorded_when_the_database_comes_back(
    harness, monkeypatch
):
    async with harness.client() as client:
        s, base = await _ready(harness, client, lambda name, nth: "no outline")
        append, lost = engine.Writer._append, []

        async def flaky(self, db, kind, payload):
            if kind == service.FAILED and len(lost) < 2:
                lost.append(kind)
                raise ConnectionError("the database is away")
            await append(self, db, kind, payload)

        monkeypatch.setattr(engine.Writer, "_append", flaky)
        await _post(client, s, f"{base}/start")
        view = await _read(client, base)
        assert len(lost) == 2 and view["running"] is None and view["failed"]


async def test_the_calls_of_all_papers_together_have_a_limit(harness, monkeypatch):
    monkeypatch.setattr(engine, "CALLS_AT_ONCE", 3)
    now, most = 0, 0

    async def count():
        nonlocal now, most
        now += 1
        most = max(most, now)
        await asyncio.sleep(0.3)
        now -= 1

    async with harness.client() as client:
        _, base = await _written(
            harness, client, lambda name, nth: count() if name == "humanize" else None
        )
        assert (await _read(client, base))["paper"]["version"] == 1 and most == 3


async def test_two_requests_at_once_write_once(harness):
    async with harness.client() as client:
        s, base = await _ready(harness, client)
        both = await asyncio.gather(
            *(client.post(f"{base}/start", headers=s.headers) for _ in range(2))
        )
        await engine.settle()
        assert sorted(r.status_code for r in both) == [202, 409]
        assert s.writer.asked == ["outline"]
        body = {"attempt_id": (await _read(client, base))["outline"]["attempt_id"]}
        both = await asyncio.gather(
            *(client.post(f"{base}/outline", json=body, headers=s.headers) for _ in range(2))
        )
        await engine.settle()
        assert sorted(r.status_code for r in both) == [202, 409]
        assert (await _read(client, base))["paper"]["version"] == 1
        asked = list(s.writer.asked)
        await _post(client, s, f"{base}/outline", body)  # written already: nothing is asked again
        assert s.writer.asked == asked and (await _read(client, base))["paper"]["version"] == 1


async def test_two_processes_asked_at_once_write_once(postgres_harness):  # noqa: F811
    """Each process has its own lock in memory: only the row of the database is shared."""
    harness = postgres_harness
    hub_of(harness.app.state).lock_of = lambda _: asyncio.Lock()
    async with harness.client() as client:
        s, base = await _ready(harness, client)
        both = await asyncio.gather(*(client.post(f"{base}/start", headers=s.headers)
                                      for _ in range(4)))  # fmt: skip
        assert sorted(r.status_code for r in both) == [202, 409, 409, 409], [r.text for r in both]
        await engine.settle()
        rows = await records(harness, s.target["id"])
        assert sum(r.kind == service.STARTED for r in rows) == 1


async def _paused(harness, client, with_data=False):
    """A paper whose writing waits for the model, its first sections asked."""
    reached, release = asyncio.Event(), asyncio.Event()

    async def wait(nth):
        if nth % len(prompts.ORDER[0]) == 0:
            reached.set()
        await release.wait()

    s, base, attempt = await _outlined(
        harness, client, lambda n, nth: wait(nth) if n == "section" else None, with_data
    )
    said = await client.post(f"{base}/outline", json={"attempt_id": attempt}, headers=s.headers)
    assert said.status_code == 202, said.text
    await asyncio.wait_for(reached.wait(), 20)
    s.reached = reached
    return s, base, attempt, release


async def test_a_stop_of_the_assistant_ends_the_review_and_not_the_writing(harness):
    reading, never = asyncio.Event(), asyncio.Event()

    async def wait():
        reading.set()
        await never.wait()

    async with harness.client() as client:
        s, base, attempt = await _outlined(
            harness, client, lambda name, nth: wait() if name == "review" else None
        )
        beside = await agent_session(client, s, s.target["id"])
        said = await client.post(f"{base}/outline", json={"attempt_id": attempt}, headers=s.headers)
        assert said.status_code == 202, said.text
        await asyncio.wait_for(reading.wait(), 20)
        sessions = f"{s.base}/{s.target['id']}/sessions"
        stopped = await client.post(f"{sessions}/{beside['id']}/cancel", headers=s.headers)
        assert stopped.status_code == 200, stopped.text
        await asyncio.wait_for(engine.settle(), 20)
        view = await _read(client, base)
        assert view["running"] is None and view["failed"] is None and view["paper"]["version"] == 1
        assert view["paper"]["review"]["state"] == "failed"
        assert "it was stopped" in view["paper"]["review"]["limitation"]


async def test_a_warrant_the_person_clears_stays_cleared(harness):
    async with harness.client() as client:
        s, base, attempt = await _outlined(harness, client)
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt, "warrants": {"H1": ""}})
        cards = {c["id"]: c for c in (await _read(client, base))["paper"]["cards"]}
        assert cards["H1"]["warrant"] is None


def test_the_ids_of_limitations_never_reach_the_paper():
    said = ("Prices were not verified (LIM3, LIM4). It held (R12; LIM5, Table 2) [S1, LIM30]. "
            "As (H1).")  # fmt: skip
    # L1 and L2 are penalties of a model, and no id
    penalties = "We used ridge (L2) and lasso (L1)."
    assert engine._clean(f"As LIM4 shows, it held (see LIM5). {penalties}") == (
        f"As the limitation shows, it held. {penalties}"
    )
    assert engine._clean("## Methods\n\n### Data\nRows.") == "### Data\nRows."
    assert engine._clean("### Methods\nRows.") == "Rows."
    assert engine._clean(said) == "Prices were not verified. It held (R12; Table 2) [S1]. As (H1)."


async def test_a_person_stops_the_writing_and_asks_for_it_again(harness):
    async with harness.client() as client:
        s, base, attempt, release = await _paused(harness, client)
        runs = f"{s.base}/{s.target['id']}/runs"
        (run,) = (await client.get(runs)).json()["data"]
        done = await client.post(f"{runs}/{run['id']}/finish", headers=s.headers,
                                 json={"status": "stopped", "reason": "enough"})  # fmt: skip
        assert done.status_code == 200, done.text
        release.set()
        await engine.settle()
        view = await _read(client, f"{base}?run_id={run['id']}")
        assert view["running"] is None and view["failed"] and not view["paper"]
        assert "editor" not in s.writer.asked  # nothing more is asked of a model


async def test_a_restart_goes_on_once_with_the_writing_it_cut_off(harness):
    async with harness.client() as client:
        s, base, attempt, release = await _paused(harness, client)
        for lost in range(2):  # the process dies: its tasks end and nothing is recorded
            held = [t for t in engine._tasks.values() if t is not None]
            for task in held:
                task.cancel()
            await asyncio.gather(*held, return_exceptions=True)
            assert (await _read(client, base))["running"] is not None
            s.reached.clear()
            await continuity.recover(harness.app.state)
            if not lost:  # it is cut off again while it waits for the model
                await asyncio.wait_for(s.reached.wait(), 20)
        release.set()
        await engine.settle()
        rows = await records(harness, s.target["id"])
        starts = [r.payload for r in rows if r.kind == service.STARTED]
        assert [bool(p.get("again")) for p in starts] == [False, False, True]
        view = await _read(client, base)
        assert view["running"] is None and view["failed"] and not view["paper"]
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt})  # a person may
        assert (await _read(client, base))["paper"]["version"] == 1


async def test_a_restart_sends_nothing_of_a_column_marked_meanwhile(harness):
    async with harness.client() as client:
        s, base, _, release = await _paused(harness, client, with_data=True)
        held = [t for t in engine._tasks.values() if t is not None]
        for task in held:
            task.cancel()
        await asyncio.gather(*held, return_exceptions=True)
        async with harness.factory() as db:
            await decide(db, s.data.dataset_id, {"income": True}, UUID(s.session["user"]["id"]))
            await db.commit()
        asked = len(s.writer.asked)
        release.set()
        await continuity.recover(harness.app.state)
        await engine.settle()
        assert len(s.writer.asked) == asked
        assert (await _read(client, base))["failed"]["code"] == "SOURCE_CHANGED"


async def test_a_newer_package_is_written_in_a_run_of_its_own(harness):
    async with harness.client() as client:
        s, base = await _written(harness, client)
        run, _ = await _package(harness, client, s, s.source, object_id=s.made.object_id)
        link = await _link(client, s, s.source, s.target, run, until="answer")
        view = await _read(client, base)
        assert view["paper"]["package"]["version"] == 1 and view["package"]["newer_version"] == 2
        assert view["package"]["version"] == 1 and not view["source_changed"]
        # what is written goes on from what it was written from
        asked = {"version": 1, "section": "Discussion", "text": "More."}
        await _post(client, s, f"{base}/feedback", asked)
        assert (await _read(client, base))["paper"]["version"] == 2
        before = (await client.get(f"{s.base}/{s.target['id']}/runs")).json()["data"][0]["id"]
        await _open(client, s, s.target, link)
        view = await _read(client, base)
        assert view["package"]["version"] == 2 and view["paper"] is None
        await _post(client, s, f"{base}/start")
        view = await _read(client, base)
        assert view["outline"]["package"]["version"] == 2
        await _post(client, s, f"{base}/outline", {"attempt_id": view["outline"]["attempt_id"]})
        view = await _read(client, base)
        assert view["paper"]["version"] == 1 and view["versions"] == [1]
        view = await _read(client, f"{base}?run_id={before}")
        assert view["paper"]["version"] == 2 and view["package"]["version"] == 1


async def test_a_newer_package_accepted_while_writing_leaves_that_writing_alone(harness):
    async with harness.client() as client:
        s, base, _attempt, release = await _paused(harness, client)
        run, _ = await _package(harness, client, s, s.source, object_id=s.made.object_id)
        await _link(client, s, s.source, s.target, run, until="answer")
        release.set()
        await engine.settle()
        view = await _read(client, base)
        assert view["running"] is None and view["failed"] is None
        assert view["paper"]["package"]["version"] == 1 and not view["source_changed"]


@pytest.mark.parametrize("limit", ["short", "long"])
async def test_a_provider_that_asks_to_wait_is_waited_for(harness, monkeypatch, limit):
    monkeypatch.setattr(continuity, "LIMIT_LONGEST", 5.0)

    def change(name, nth):
        if name != "outline" or (limit == "short" and nth > 1):
            return None
        request = httpx.Request("POST", "http://router.test/v1/responses")
        headers = {"retry-after": "0" if limit == "short" else "3600"}
        return openai.RateLimitError(
            "limit", response=httpx.Response(429, request=request, headers=headers), body=None
        )

    async with harness.client() as client:
        s, base = await _ready(harness, client, change)
        await _post(client, s, f"{base}/start")
        view = await _read(client, base)
        assert bool(view["outline"]) is (limit == "short")
        assert view["running"] is None and bool(view["failed"]) is (limit == "long")


async def test_a_stop_ends_the_wait_for_the_provider(harness, monkeypatch):
    monkeypatch.setattr(engine, "LOOK_AGAIN", 0.05)
    limited = asyncio.Event()

    def change(name, nth):
        limited.set()
        request = httpx.Request("POST", "http://router.test/v1/responses")
        answer = httpx.Response(429, request=request, headers={"retry-after": "10800"})
        return openai.RateLimitError("limit", response=answer, body=None)

    async with harness.client() as client:
        s, base = await _ready(harness, client, change)
        assert (await client.post(f"{base}/start", headers=s.headers)).status_code == 202
        await asyncio.wait_for(limited.wait(), 20)
        runs = f"{s.base}/{s.target['id']}/runs"
        (run,) = (await client.get(runs)).json()["data"]
        body = {"status": "stopped", "reason": "enough"}
        done = await client.post(f"{runs}/{run['id']}/finish", json=body, headers=s.headers)
        assert done.status_code == 200, done.text
        await asyncio.wait_for(engine.settle(), 20)
        assert (await _read(client, base))["running"] is None


async def test_data_withdrawn_while_writing_ends_the_writing(harness):
    async with harness.client() as client:
        s, base, attempt, release = await _paused(harness, client, with_data=True)
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, s.data.id)
            version.status, version.status_reason = "withdrawn", "wrong unit"
            await db.commit()
        release.set()
        await engine.settle()
        view = await _read(client, base)
        assert view["failed"]["code"] == "HANDOFF_STALE" and not view["paper"]
        assert "editor" not in s.writer.asked


async def test_a_mark_taken_back_and_set_again_sends_nothing(harness):
    """What is sent is what the package held when it was read, not when the job was asked for."""
    async with harness.client() as client:
        s, base = await _ready(harness, client, with_data=True)

        async def mark(on: bool) -> None:
            async with harness.factory() as db:
                await decide(db, s.data.dataset_id, {"income": on},
                             UUID(s.session["user"]["id"]))  # fmt: skip
                await db.commit()

        await mark(True)
        slots = harness.app.state.writing_calls = asyncio.Semaphore(0)
        said = await client.post(f"{base}/start", headers=s.headers)
        assert said.status_code == 202, said.text
        await mark(False)  # before the job reads the package
        for _ in range(500):
            if slots._waiters:
                break
            await asyncio.sleep(0.01)
        await mark(True)
        for _ in range(8):
            slots.release()
        await engine.settle()
        view = await _read(client, base)
        held = str([c.input for c in s.writer.calls])
        assert "1805.31" not in held, "the values of a marked column were sent"
        assert view["outline"] or view["failed"]["code"] == "SOURCE_CHANGED"


@pytest.mark.parametrize("what", ["marked", "unpinned"])
async def test_what_may_be_read_is_asked_again_before_each_call(harness, what):
    """All that was made so far may quote a column a person marks as personal meanwhile."""
    async with harness.client() as client:
        s, base, attempt, release = await _paused(harness, client, with_data=True)
        if what == "marked":
            async with harness.factory() as db:
                await decide(db, s.data.dataset_id, {"income": True},
                             UUID(s.session["user"]["id"]))  # fmt: skip
                await db.commit()
        else:
            for pin in (await client.get(f"{s.base}/graph")).json()["data"]["inputs"]:
                await client.delete(f"{s.base}/{s.target['id']}/inputs/{pin['id']}",
                                    headers=s.headers)  # fmt: skip
        release.set()
        await engine.settle()
        view = await _read(client, base)
        code = {"marked": "SOURCE_CHANGED", "unpinned": "NO_PACKAGE"}[what]
        assert view["failed"]["code"] == code and not view["paper"], view["failed"]
        assert "editor" not in s.writer.asked and s.critic.asked == []
        # its outline may quote the column too: the person starts a new one
        again = await _post(client, s, f"{base}/outline", {"attempt_id": attempt}, code=409)
        assert again["error"]["code"] == code
        if what == "marked":
            assert view["source_changed"] and "income" in view["failed"]["message"]
            await _post(client, s, f"{base}/start")
            assert "1805.31" not in str(s.writer.calls[-1].input)
            assert "1805.31" in str(s.writer.calls[0].input)


@pytest.mark.parametrize("last", ["outline", "read"])
async def test_what_a_mark_reaches_while_the_last_call_is_out_is_not_kept(harness, last):
    reached, release = asyncio.Event(), asyncio.Event()

    async def wait():
        reached.set()
        await release.wait()

    async with harness.client() as client:
        s, base = await _ready(
            harness, client, lambda n, _: wait() if n == last else None, with_data=True
        )
        url, body = f"{base}/start", None
        if last == "read":
            await _post(client, s, url)
            attempt = (await _read(client, base))["outline"]["attempt_id"]
            url, body = f"{base}/outline", {"attempt_id": attempt}
        said = await client.post(url, json=body, headers=s.headers)
        assert said.status_code == 202, said.text
        await asyncio.wait_for(reached.wait(), 20)
        async with harness.factory() as db:
            await decide(db, s.data.dataset_id, {"income": True}, UUID(s.session["user"]["id"]))
            await db.commit()
        release.set()
        await engine.settle()
        view = await _read(client, base)
        assert view["failed"]["code"] == "SOURCE_CHANGED"
        assert not view["outline" if last == "outline" else "paper"]


async def test_a_doubt_about_no_section_is_told_of_the_paper(harness):
    """The sentence stands in several sections: none of them is chosen for the reader."""

    def change(name, nth):
        if name == "read":
            return '{"sentences": [{"sentence": "A paragraph.", "why": "breaks a condition"}]}'
        return None

    async with harness.client() as client:
        _, base = await _written(harness, client, change)
        paper = (await _read(client, base))["paper"]
        told = [f for f in paper["checks"] if f["check"] == "reading"]
        assert [(f["section"], f["why"]) for f in told] == [("the paper", "breaks a condition")]


async def test_a_caption_the_reader_finds_wrong_gives_way_to_the_title_of_the_exhibit(harness):
    def change(name, nth):
        if name == "read" and nth == 1:
            return json.dumps({"sentences": [{"section": "Exhibits", "why": "it shows no group",
                                              "sentence": "The two shares by group"}]})  # fmt: skip
        return None

    async with harness.client() as client:
        _, base = await _written(harness, client, change)
        paper = (await _read(client, base))["paper"]
        assert not [f for f in paper["checks"] if f["check"] == "reading"]
        md = (await client.get(f"{base}/paper.md")).text
        assert "**Figure 1.**" in md and "The two shares by group" not in md


async def test_an_answer_without_text_never_empties_a_section(harness):
    def change(name, nth):
        return "### Background" if name in ("feedback", "revise") else None

    async with harness.client() as client:
        s, base = await _written(harness, client, change)
        before = (await _read(client, base))["paper"]
        assert before["sections"]["Discussion"] == "A paragraph."  # the revision was empty
        await _post(client, s, f"{base}/feedback",
                    {"version": 1, "section": "Discussion", "text": "More."})  # fmt: skip
        view = await _read(client, base)
        assert view["failed"]["code"] == "AGENT_UNAVAILABLE" and view["paper"]["version"] == 1


@pytest.mark.parametrize("again", [True, False])
async def test_a_pdf_that_lacks_letters_says_so_or_is_not_given(harness, monkeypatch, again):
    lost, tried = "no letter for U+4E2D", []

    def compiled(source):
        tried.append(source)
        if len(tried) == 1:
            return b"%PDF 1", [lost]
        return (b"%PDF 2", [lost]) if again else (None, ["tectonic took longer than 60 s"])

    monkeypatch.setattr("management.workspace.writing.exports.compile_pdf", compiled)
    async with harness.client() as client:
        _, base = await _written(harness, client)
        said = await client.get(f"{base}/paper.pdf")
        assert lost not in tried[0] and "no letter for U+4E2D" in tried[1].replace("$", "")
        assert (said.status_code, said.content == b"%PDF 2") == ((200, True) if again else
                                                                 (503, False))  # fmt: skip
        assert again or lost in said.text


async def test_a_stop_reaches_the_calls_that_wait_their_turn(harness):
    async with harness.client() as client:
        s, base, attempt = await _outlined(harness, client)
        slots = harness.app.state.writing_calls = asyncio.Semaphore(0)
        said = await client.post(f"{base}/outline", json={"attempt_id": attempt}, headers=s.headers)
        assert said.status_code == 202, said.text
        for _ in range(500):
            if len(slots._waiters or []) == len(prompts.ORDER[0]):
                break
            await asyncio.sleep(0.01)
        runs = f"{s.base}/{s.target['id']}/runs"
        (run,) = (await client.get(runs)).json()["data"]
        body = {"status": "stopped", "reason": "enough"}
        done = await client.post(f"{runs}/{run['id']}/finish", json=body, headers=s.headers)
        assert done.status_code == 200, done.text
        for _ in range(8):
            slots.release()
        await engine.settle()
        # the calls ended beside the first one may take the one connection of SQLite in memory with
        # them, so nothing is read of the database after it
        assert s.writer.asked == ["outline"]


async def test_feedback_changes_its_section_alone_and_says_what_was_read(harness):
    def change(name, nth):
        if name == "read" and nth == 1:
            return "not JSON"
        if name == "read":  # it names no section: the one that holds the sentence is meant
            return '{"sentences": [{"sentence": "A paragraph.", "why": "breaks a condition"}]}'
        if name == "fix" and nth > 1:
            return '{"sentences": {"1": "Another sentence."}}'

    async with harness.client() as client:
        s, base = await _written(harness, client, change)
        first = (await _read(client, base))["paper"]
        assert first["reading"]["state"] == "failed"
        await _post(client, s, f"{base}/feedback",
                    {"version": 1, "section": "Discussion", "text": "More."})  # fmt: skip
        paper = (await _read(client, base))["paper"]
        assert paper["reading"]["state"] == "done"
        # nobody had read the other sections: "read" is said of the paper once they were too
        assert "## Results" in str(s.critic.calls[-1].input)
        assert {n for n, x in paper["sections"].items() if x != first["sections"][n]} <= {
            "Discussion"}  # fmt: skip
        assert any(f["why"] == "breaks a condition" for f in paper["checks"])
        # each version stays the one it was
        for version, held in ((1, first), (2, paper)):
            md = (await client.get(f"{base}/paper.md?version={version}")).text
            assert held["sections"]["Discussion"] in md
        assert ("the final text" in (await client.get(f"{base}/paper.md?version=1")).text) and (
            "the final text" not in md)  # fmt: skip


@pytest.mark.parametrize("problem", [True, " "])
async def test_a_point_that_says_nothing_is_no_review(harness, problem):
    said = json.dumps({"points": [{"section": "Results", "problem": problem}]})
    async with harness.client() as client:
        _, base = await _written(harness, client, lambda n, _: said if n == "review" else None)
        assert (await _read(client, base))["paper"]["review"]["state"] == "failed"


async def test_a_mend_nobody_read_is_told_and_a_doubt_stays_until_it_is_read_again(harness):
    def change(name, nth):
        if name == "read" and nth == 1:
            return json.dumps(
                {
                    "sentences": [
                        {
                            "section": "Discussion",
                            "sentence": "A paragraph.",
                            "why": "names the city",
                        },
                        {
                            "section": "Methods",
                            "sentence": "Not in it.",
                            "why": "breaks a condition",
                        },
                    ]
                }
            )
        if name == "read" and nth in (2, 3, 4):
            return "not JSON"
        if name == "fix":
            return '{"sentences": {"1": "Hanoi clients said yes most often."}}'

    async with harness.client() as client:
        s, base = await _written(harness, client, change)
        paper = (await _read(client, base))["paper"]
        assert paper["reading"]["state"] == "done"
        assert "Discussion" in paper["reading"]["changed_since"]
        md = (await client.get(f"{base}/paper.md")).text
        assert "Nobody read them again" in md and "before the last mends of" in md
        for version in (1, 2, 3):  # two readings that fail, and one that reads the whole paper
            await _post(client, s, f"{base}/feedback",
                        {"version": version, "section": "Discussion", "text": "More."})  # fmt: skip
            paper = (await _read(client, base))["paper"]
            doubts = [f["why"] for f in paper["checks"] if f["check"] == "reading"]
            assert ("breaks a condition" in doubts) is (version < 3), (version, doubts)
        assert paper["reading"]["state"] == "done" and "## Methods" in str(s.critic.calls[-1].input)


async def test_a_mark_takes_the_numbers_of_its_text_and_leaves_what_it_does_not_touch(harness):
    def change(contents):
        contents["conclusions"]["H1"] = "The highest income was 87654.32."
        contents["numbers_not_in_results"] = {"H1": ["87654.32"]}
        contents["data"]["columns"].append({"name": "email", "role": None})

    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        s.target, data = target, await _data(harness, s)
        run, _ = await _package(harness, client, s, source, data, change=change)
        await _link(client, s, source, target, run)
        writer = Author("writer-1")
        _models(harness, writer, Author("critic-1"))
        await _post(client, s, f"{base}/start")
        assert "87654.32" in str(writer.calls[-1].input)

        async def mark(*names):
            async with harness.factory() as db:
                await decide(db, data.dataset_id, dict.fromkeys(names, True),
                             UUID(s.session["user"]["id"]))  # fmt: skip
                await db.commit()

        # "level" is a word of the platform too, and "email" is only listed
        await mark("email", "level")
        view = await _read(client, base)
        assert not view["source_changed"] and view["package"]["withheld"] == []
        assert not view["package"]["personal"]
        await mark("income")
        view = await _read(client, base)
        assert view["source_changed"] and view["package"]["withheld"] == ["income"]
        await _post(client, s, f"{base}/start")
        assert "87654.32" not in str(writer.calls[-1].input)


async def test_a_spent_budget_ends_the_writing_and_says_so(harness, monkeypatch):
    async with harness.client() as client:
        s, base, attempt = await _outlined(harness, client)

        def spent(_context):
            async def over() -> bool:
                return "section" in s.writer.asked

            return over

        monkeypatch.setattr(engine, "budget_of", spent)
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt})
        view = await _read(client, base)
        assert view["failed"]["code"] == "BUDGET_SPENT" and not view["paper"]
        assert "editor" not in s.writer.asked


# ---- the paper as a file -----------------------------------------------------------------------


async def test_a_paper_is_downloaded_with_its_figures_and_what_to_know_of_it(harness, monkeypatch):
    async with harness.client() as client:
        s, base = await _written(harness, client)
        before = [(r.id, r.payload) for r in await records(harness, s.source["id"])]
        md = await client.get(f"{base}/paper.md")
        assert md.status_code == 200 and "attachment" in md.headers["content-disposition"]
        assert "## Results" in md.text and "**Figure 1.**" in md.text
        assert "Notes on this version" in md.text and "0.988 is not a value" in md.text
        assert "“Name the city only as a region”: an independent model read" in md.text
        tex = await client.get(f"{base}/paper.tex")
        assert r"\begin{tikzpicture}" in tex.text and r"\includegraphics" not in tex.text
        monkeypatch.setattr("management.workspace.design.exports.shutil.which", lambda _: None)
        pdf = await client.get(f"{base}/paper.pdf")
        assert pdf.status_code == 503 and pdf.json()["error"]["code"] == "PDF_UNAVAILABLE"
        assert (await client.get(f"{base}/paper.docx")).status_code == 422
        assert (await client.get(f"{base}/paper.md?version=9")).status_code == 404
        # a version written from a package another replaced is still downloaded, from that package
        run, _ = await _package(harness, client, s, s.source, object_id=s.made.object_id,
                                name="family")  # fmt: skip
        old = (await client.get(f"{s.base}/{s.target['id']}/runs")).json()["data"][0]["id"]
        await _link(client, s, s.source, s.target, run)
        again = await client.get(f"{base}/paper.md?version=1&run_id={old}")
        assert again.text == md.text
        after = [(r.id, r.payload) for r in await records(harness, s.source["id"])]
        assert after[: len(before)] == before  # writing changed nothing of Execution


async def test_a_table_keeps_its_number_and_data_corrected_since_is_told(harness):
    def first_of_income(contents):
        table = contents["tables"][0]
        table["rows"] = [r for r in table["rows"] if r.get("column") == "income"]

    async with harness.client() as client:
        s, source, target, base = await _both(harness, client)
        data = await _data(harness, s)
        run, _ = await _package(harness, client, s, source, data, change=first_of_income)
        await _link(client, s, source, target, run)
        cites = lambda n, _: f"See Table 1 and Table 2. {CLAIMS}" if n == "humanize" else None  # noqa: E731
        _models(harness, Author("writer-1", cites), Author("critic-1"))
        s.target = target
        await _post(client, s, f"{base}/start")
        attempt = (await _read(client, base))["outline"]["attempt_id"]
        await _post(client, s, f"{base}/outline", {"attempt_id": attempt})

        async def second() -> tuple[str, str]:
            md = (await client.get(f"{base}/paper.md?version=1")).text
            return next(x for x in md.splitlines() if x.startswith("**Table 2.")), md

        before, md = await second()
        assert "replaced by a corrected one" not in md
        async with harness.factory() as db:
            await decide(db, data.dataset_id, {"income": True}, UUID(s.session["user"]["id"]))
            old = await db.get(DatasetVersion, data.id)
            db.add(DatasetVersion(
                id=uuid4(), storage_key=str(uuid4()), kind="published", sha256="b" * 64,
                dataset_id=old.dataset_id, parent_version_id=old.parent_version_id,
                version_number=2, original_filename="bank.csv", size_bytes=1, row_count=2000,
                column_names=old.column_names,
                created_by_user_id=old.created_by_user_id))  # fmt: skip
            old.status = "superseded"
            await db.commit()
        # what is left is numbered as a reader meets it, and what is gone is told
        after = (md := (await client.get(f"{base}/paper.md?version=1")).text).splitlines()
        assert before.replace("Table 2", "Table 1") in after and "**Table 2.**" not in md
        assert "Table 1 of the package is cited but not printed: its rows describe a col" in md
        assert "replaced by a corrected one" in md
        view = await _read(client, base)
        assert view["package"]["replaced"]
        async with harness.factory() as db:
            pack = await service.package_at(db, UUID(s.project["id"]),
                                            view["package"]["object_id"], 1)  # fmt: skip
        assert "corrected" in pack["contents"]["limitations"][-1]["text"]


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic is not installed")
def test_a_letter_the_font_lacks_is_told():
    from management.workspace.design.exports import compile_pdf

    pdf, told = compile_pdf(render.latex("T", {"Results": "中文 and Tiếng Việt."}, {}))
    assert pdf and "U+4E2D, U+6587" in told[0]


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic is not installed")
async def test_the_paper_compiles_to_a_pdf(harness):
    async with harness.client() as client:
        _, base = await _written(harness, client)
        pdf = await client.get(f"{base}/paper.pdf")
        assert pdf.status_code == 200, pdf.text
        assert pdf.content.startswith(b"%PDF") and len(pdf.content) > 5000
