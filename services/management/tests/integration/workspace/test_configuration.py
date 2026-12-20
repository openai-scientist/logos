"""The configuration of a Workspace: three scopes, the nearest choice wins, every version kept;
what says how a study is done is fixed when a Run opens; and each setting changes what the agent
can do or is told, not only what is stored."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from logos_agent import Refused

from management.configuration import store
from management.configuration.resolve import CHOSEN
from management.research.platform_settings import PlatformSettings, save_platform_settings
from management.workspace.configuration import EXPLAIN
from management.workspace.models import AgentSession, Workspace
from management.workspace.question.agent import question_toolkit
from management.workspace.question.critic import _BlindNotes
from management.workspace.turns import WorkspaceContext, make_runtime
from tests.helpers.harness import Harness
from tests.helpers.projects import add_member
from tests.integration.workspace.helpers import agent_session, login, study, workspace
from tests.integration.workspace.test_workspace_question_agent import Literature

DEPTH = "question.full_texts"


async def _save(client, s, url, version, set_=None, unset=()):
    response = await client.patch(
        url, json={"version": version, "set": set_ or {}, "unset": list(unset)}, headers=s.headers
    )
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _setting(view: dict, key: str) -> dict:
    return next(x for x in view["settings"] if x["key"] == key)


def _context(harness, s, ws, role="assistant"):
    return WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(ws["id"]), study_id=UUID(s.project["id"]),
        user_id=UUID(s.session["user"]["id"]), kind="question", role=role, model="test",
    )  # fmt: skip


async def _run(client, s, ws, title="Review"):
    made = await client.post(
        f"{s.base}/{ws['id']}/runs", headers=s.headers,
        json={"title": title, "question_intake": {"mode": "literature_only"}},
    )  # fmt: skip
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def test_question_run_applies_mode_before_the_agent_starts(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        root = f"{s.base}/{ws['id']}"

        async def start(title, **extra):
            response = await client.post(
                f"{root}/runs", headers=s.headers,
                json={"title": title, "question_intake": {"mode": "literature_only"}, **extra},
            )
            assert response.status_code == 201, response.text
            assert response.json()["data"]["work"]["session_id"] is None
            return response.json()["data"]["id"]

        # An explicit choice works without `until`, even with other runs open.
        first = await start("First", mode="guided")
        config = (await client.get(f"{root}/configuration", params={"run_id": first})).json()[
            "data"
        ]
        assert _setting(config, "agent.mode")["value"] == "guided"
        second = await start("Second", mode="auto")
        config = (await client.get(f"{root}/configuration", params={"run_id": second})).json()[
            "data"
        ]
        assert _setting(config, "agent.mode")["value"] == "auto"
        unscoped = await client.get(f"{root}/configuration")
        assert unscoped.status_code == 200, unscoped.text
        assert _setting(unscoped.json()["data"], "agent.mode")["value"] == "auto"
        # Omitting the mode continues to inherit the workspace setting.
        third = await start("Third")
        config = (await client.get(f"{root}/configuration", params={"run_id": third})).json()[
            "data"
        ]
        assert _setting(config, "agent.mode")["value"] == "auto"


async def test_the_nearest_scope_wins_and_a_choice_given_back_is_the_wider_scopes(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        project = f"{s.base.removesuffix('/workspaces')}/configuration"
        own = f"{s.base}/{ws['id']}/configuration"
        fresh = (await client.get(own)).json()["data"]
        assert fresh["version"] == 0
        assert all(x["origin"] == "default" for x in fresh["settings"])

        await _save(client, s, project, 0, {DEPTH: 8, "agent.mode": "guided"})
        here = _setting((await client.get(own)).json()["data"], DEPTH)
        assert (here["value"], here["origin"], here["set_here"]) == (8, "project", False)
        # a choice equal to the default is still a choice
        view = await _save(client, s, own, 0, {DEPTH: 3, "agent.mode": "together"})
        assert (_setting(view, DEPTH)["value"], _setting(view, DEPTH)["inherited"]) == (3, 8)
        assert _setting(view, "agent.mode")["origin"] == "workspace"
        view = await _save(client, s, own, 1, unset=[DEPTH])
        assert (_setting(view, DEPTH)["value"], _setting(view, DEPTH)["origin"]) == (8, "project")

        versions = (await client.get(f"{own}/versions")).json()["data"]
        assert [v["version"] for v in versions] == [2, 1]
        assert versions[0]["changes"] == {DEPTH: {"from": 3, "to": None}}
        back = await client.post(
            f"{own}/rollback", json={"version": 2, "to_version": 1}, headers=s.headers
        )
        assert _setting(back.json()["data"], DEPTH)["value"] == 3
        assert back.json()["data"]["version"] == 3

        stale = await client.patch(own, json={"version": 1, "set": {DEPTH: 4}}, headers=s.headers)
        assert stale.status_code == 409
        for wrong in (
            {DEPTH: 0}, {"literature.sources": ["pubmed"]}, {"no.such": 1},
            {"agent.allowed_models": ["x"]}, {"literature.sources": []},
        ):  # fmt: skip
            bad = await client.patch(own, json={"version": 3, "set": wrong}, headers=s.headers)
            assert bad.status_code == 422 and "INVALID_SETTING" in bad.text, wrong
        # a Workspace of another kind is not offered a setting that means nothing there
        data = await workspace(client, s, kind="data")
        offered = (await client.get(f"{s.base}/{data['id']}/configuration")).json()["data"]
        assert DEPTH not in {x["key"] for x in offered["settings"]}


async def test_who_may_set_which_scope(harness: Harness):
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        project = f"{s.base.removesuffix('/workspaces')}/configuration"
        member = await login(harness, other, uid="ann", email="ann@example.com")
        await add_member(client, s.session, s.project["id"], "ann@example.com", "researcher")
        headers = {**s.headers, "X-CSRF-Token": member["csrf_token"]}
        body = {"version": 0, "set": {DEPTH: 5}}
        assert (await other.patch(project, json=body, headers=headers)).status_code == 403
        own = await other.patch(f"{s.base}/{ws['id']}/configuration", json=body, headers=headers)
        assert own.status_code == 200, own.text
        assert (await client.get("/api/v1/admin/configuration")).status_code == 403


async def test_a_run_keeps_the_sources_and_years_it_opened_with(harness: Harness):
    literature = harness.app.state.question_literature = Literature()
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        url = f"{s.base}/{ws['id']}/configuration"
        chosen = {"literature.sources": ["arxiv"], "literature.recent_years": 5}
        await _save(client, s, url, 0, chosen)
        run = await _run(client, s, ws)
        assert run["configuration"]["values"]["literature.sources"] == ["arxiv"]
        assert run["configuration"]["from"]["literature.sources"] == "workspace"
        view = await _save(client, s, url, 1, {"literature.sources": ["crossref"]})
        assert [r["number"] for r in view["open_runs"]] == [1]

        tools = {t.name: t.fn for t in question_toolkit(_context(harness, s, ws))}
        first_year = datetime.now(UTC).year - 5
        await tools["question_search_literature"](["work grades"])
        assert literature.sources[-1] == {"work grades": {"arxiv"}}
        assert literature.years[-1] == first_year
        # the agent may ask for a narrower window, never a wider one
        await tools["question_search_literature"](["work grades"], year_min=first_year + 2)
        await tools["question_search_literature"](["work grades"], year_min=1990)
        assert literature.years[-2:] == [first_year + 2, first_year]
        await tools["question_lookup_papers"](["10.1/open"])
        assert literature.only[-1] == {"arxiv"}
        # the reviewer is held to the same sources
        async with harness.factory() as db:
            from management.workspace.question import store as question_store

            record = await question_store.load(db, await db.get(Workspace, UUID(ws["id"])))
        blind = _BlindNotes(record, "test").tools(harness.app.state, UUID(ws["id"]))
        await {t.name: t.fn for t in blind}["critic_search_literature"](["grades"])
        assert literature.sources[-1] == {"grades": {"arxiv"}}

        ended = await client.post(
            f"{s.base}/{ws['id']}/runs/{run['id']}/finish", headers=s.headers,
            json={"status": "stopped", "reason": "other sources"},
        )  # fmt: skip
        assert ended.status_code == 200, ended.text
        await _run(client, s, ws, "Again")
        await tools["question_search_literature"](["work grades"])
        assert literature.sources[-1] == {"work grades": {"crossref"}}


async def _told(harness, client, s, ws) -> str:
    sess = await agent_session(client, s, ws["id"])
    async with harness.factory() as db:
        row = await db.get(AgentSession, UUID(sess["id"]))
        held = await db.get(Workspace, UUID(ws["id"]))
    return (await make_runtime(harness.app.state, held, row, row.created_by)).instructions


async def test_explanation_and_mode_hold_at_once_inside_an_open_run(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        await _run(client, s, ws)
        assert EXPLAIN["teaching"] not in await _told(harness, client, s, ws)
        url = f"{s.base}/{ws['id']}/configuration"
        await _save(client, s, url, 0, {"agent.explanation": "teaching", "agent.mode": "guided"})
        assert EXPLAIN["teaching"] in await _told(harness, client, s, ws)
        opened = await client.post(f"{s.base}/{ws['id']}/sessions", json={}, headers=s.headers)
        assert opened.json()["data"]["mode"] == "guided"


async def test_what_was_expected_is_told_counted_and_explained_and_stops_nothing(harness: Harness):
    harness.app.state.question_literature = Literature()
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        plain = await _run(client, s, ws, "Free")
        assert "explain_expectation" not in (await _told(harness, client, s, ws)).split("##")[-1]
        runs = f"{s.base}/{ws['id']}/runs"
        await client.post(f"{runs}/{plain['id']}/finish", headers=s.headers,
                          json={"status": "stopped", "reason": "set amounts"})  # fmt: skip
        wanted = {"question.counterevidence": 1, DEPTH: 4}
        await _save(client, s, f"{s.base}/{ws['id']}/configuration", 0, wanted)
        run = await _run(client, s, ws)
        told = await _told(harness, client, s, ws)
        assert f"Kept studies to read in full: 4 ({DEPTH})" in told

        tools = {t.name: t.fn for t in question_toolkit(_context(harness, s, ws))}
        await tools["question_search_literature"](
            ["work grades"], purpose="counterevidence", target="work lowers grades"
        )
        with pytest.raises(Refused, match="named no such amount"):
            await tools["explain_expectation"]("question.directions", "none fits")
        said = await tools["explain_expectation"](DEPTH, "No kept study has an open copy.")
        assert said.data == {"setting": DEPTH, "expected": 4, "done": 0}
        live = (await client.get(f"{runs}/{run['id']}")).json()["data"]["requested"]
        assert {r["setting"]: (r["expected"], r["done"], r["met"], r["reason"]) for r in live} == {
            DEPTH: (4, 0, False, "No kept study has an open copy."),
            "question.counterevidence": (1, 1, True, None),
        }
        ended = await client.post(f"{runs}/{run['id']}/finish", headers=s.headers,
                                  json={"status": "stopped", "reason": "enough"})  # fmt: skip
        assert ended.status_code == 200, ended.text
        assert ended.json()["data"]["requested"] == live


async def test_saving_the_platforms_limits_keeps_what_the_catalogue_holds(harness: Harness):
    from management.configuration import resolve

    async with harness.factory() as db:
        await resolve.publish(
            db, "platform", "platform", parent_version=0,
            set_={"agent.mode": "auto"}, unset=[], user_id=None,
        )  # fmt: skip
        await save_platform_settings(db, PlatformSettings(max_rounds=5), None)
        head = await store.head(db, "platform", "platform")
        assert (head.values["max_rounds"], head.values[CHOSEN]) == (5, {"agent.mode": "auto"})


def test_the_migration_moves_only_what_a_project_had_changed():
    path = Path(__file__).parents[3] / "alembic/versions/20261215_0138_workspace_configuration.py"
    spec = importlib.util.spec_from_file_location("workspace_configuration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    defaults = {"arxiv": True, "semantic": True, "openalex": True, "crossref": False, "years": "10"}
    assert migration.moved({"literature": defaults, "models": {"effort": "medium"}}) == {}
    assert migration.moved(
        {"literature": {**defaults, "arxiv": False, "years": "5"}, "models": {"effort": "high"}}
    ) == {
        "literature.sources": ["openalex", "semantic_scholar"],
        "literature.recent_years": 5,
        "agent.effort": "high",
    }


async def test_the_agent_proposes_a_change_on_a_card_and_only_a_chosen_value_is_published(
    harness: Harness,
):
    from agents.testing import ScriptedModel, assistant_message, function_call

    from tests.integration.workspace.helpers import records, settle, turn
    from tests.integration.workspace.test_workspace_data_agent import sent

    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        await _run(client, s, ws)
        own = f"{s.base}/{ws['id']}/configuration"
        options = [
            {"label": "Keep 2", "value": None, "consequence": "as now", "recommended": False},
            {"label": "Read 6", "value": 6, "consequence": "more open copies are read",
             "recommended": True},
        ]  # fmt: skip
        proposal = {
            "setting": DEPTH, "reason": "the kept studies disagree on the effect",
            "evidence": "2 of 9 kept studies were read in full", "applies": "next_run",
            "options": options,
        }  # fmt: skip
        elsewhere = {**proposal, "setting": "execution.run_minutes_limit"}
        s.model = ScriptedModel([
            [function_call("propose_setting", elsewhere, call_id="wrong")],
            [function_call("propose_setting", proposal, call_id="p")],
            [assistant_message("Waiting for the researcher.")],
            [function_call("propose_setting", proposal, call_id="p2")],
            [assistant_message("Noted.")],
        ])  # fmt: skip
        harness.app.state.workspace_models = lambda role: s.model
        sess = await agent_session(client, s, ws["id"])
        approvals = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        await turn(harness, client, s, ws["id"], sess["id"])
        await settle(harness)
        # a setting no Workspace sets is refused at once; the proposal waits on its card
        assert "not a setting of this Workspace" in sent(s.model, "wrong")
        assert (await client.get(own)).json()["data"]["version"] == 0

        choose = {"call_id": "p", "approve": True, "response": "choose", "answer": "Read 6"}
        decided = await client.post(approvals, headers=s.headers, json={"decisions": [choose]})
        assert decided.status_code == 202, decided.text
        await settle(harness)
        held = (await client.get(own)).json()["data"]
        assert (held["version"], _setting(held, DEPTH)["value"]) == (1, 6)
        assert "from the next Run" in sent(s.model, "p")

        # the researcher's own words change nothing
        await turn(harness, client, s, ws["id"], sess["id"])
        await settle(harness)
        decided = await client.post(approvals, headers=s.headers, json={"decisions": [
            {"call_id": "p2", "approve": True, "response": "answer",
             "answer": "keep it until the next search"}]})  # fmt: skip
        assert decided.status_code == 202, decided.text
        await settle(harness)
        assert (await client.get(own)).json()["data"]["version"] == 1
        made = [r.payload for r in await records(harness, ws["id"])
                if r.kind == "configuration.proposed"]  # fmt: skip
        assert [(m["response"], m.get("chosen")) for m in made] == [
            ("choose", "Read 6"),
            ("answer", None),
        ]
        assert made[0]["evidence"] == "2 of 9 kept studies were read in full"


async def test_giving_back_a_setting_that_does_not_exist_is_refused(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        project = f"{s.base.removesuffix('/workspaces')}/configuration"
        refused = await client.patch(
            project, json={"version": 0, "unset": ["agent.modle"]}, headers=s.headers
        )
        assert refused.status_code == 422 and "agent.modle" in refused.text


async def test_one_mode_for_the_workspace_and_what_starts_by_itself_waits_in_guided_mode(
    harness: Harness, monkeypatch
):
    from management.workspace import ready
    from management.workspace.data import phase_hooks as data_hooks
    from management.workspace.question import phase_hooks as question_hooks
    from tests.integration.workspace.helpers import records, settle

    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        own = f"{s.base}/{ws['id']}/configuration"
        # a session opened in a mode makes it the Workspace's, and every session works in it
        first = await agent_session(client, s, ws["id"], mode="guided")
        assert _setting((await client.get(own)).json()["data"], "agent.mode")["value"] == "guided"
        second = await agent_session(client, s, ws["id"])
        assert (first["mode"], second["mode"]) == ("guided", "guided")
        moved = await client.post(
            f"{s.base}/{ws['id']}/sessions/{second['id']}/mode", headers=s.headers,
            json={"mode": "together", "reason": "faster"},
        )  # fmt: skip
        assert moved.status_code == 200, moved.text
        again = await client.get(f"{s.base}/{ws['id']}/sessions/{first['id']}")
        assert again.json()["data"]["mode"] == "together"
        await client.post(
            f"{s.base}/{ws['id']}/sessions/{first['id']}/mode", headers=s.headers,
            json={"mode": "guided"},
        )  # fmt: skip

        # the independent review the last phase starts is held, and the go-on starts it
        reviewed: list = []

        async def review(app_state, workspace_id, user_id):
            reviewed.append(workspace_id)

        monkeypatch.setattr(question_hooks, "_review", review)
        user = UUID(s.session["user"]["id"])
        question_hooks.entered(harness.app.state, UUID(ws["id"]), user, "critique")
        await settle(harness)
        from management.workspace import final_review

        await final_review.background_of(harness.app.state).settle()
        assert reviewed == []
        listed = (await client.get(f"{s.base}/{ws['id']}/ready")).json()["data"]
        assert list(listed) == ["question.review"]
        wrong = await client.post(
            f"{s.base}/{ws['id']}/continue", json={"key": "data.critique"}, headers=s.headers
        )
        assert wrong.status_code == 409 and wrong.json()["error"]["code"] == "NOTHING_READY"
        went = await client.post(
            f"{s.base}/{ws['id']}/continue", json={"key": "question.review"}, headers=s.headers
        )
        assert went.status_code == 202, went.text
        await final_review.background_of(harness.app.state).settle()
        assert reviewed == [UUID(ws["id"])]
        assert await ready.pending(harness.app.state, UUID(ws["id"])) == {}
        assert [r.kind for r in await records(harness, ws["id"])
                if r.kind.startswith("workspace.")][-2:] == [ready.READY, ready.TAKEN]  # fmt: skip

        # in another mode it starts at once
        critiqued: list = []

        async def critique(app_state, workspace_id, user_id, argument):
            critiqued.append(workspace_id)

        monkeypatch.setattr(data_hooks, "start_critique", critique)
        await data_hooks.entered(harness.app.state, UUID(ws["id"]), user, "explore")
        assert critiqued == [] and "data.critique" in await ready.pending(
            harness.app.state, UUID(ws["id"])
        )
        await _save(client, s, own, (await client.get(own)).json()["data"]["version"],
                    {"agent.mode": "auto"})  # fmt: skip
        await data_hooks.entered(harness.app.state, UUID(ws["id"]), user, "explore")
        assert critiqued == [UUID(ws["id"])]


def test_the_migration_keeps_a_workspaces_mode_only_where_it_differs():
    path = Path(__file__).parents[3] / "alembic/versions/20261215_0139_one_mode_per_workspace.py"
    spec = importlib.util.spec_from_file_location("one_mode", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert migration.kept("together", [None, None, None]) is None
    assert migration.kept("guided", [None, None, None]) == "guided"
    assert migration.kept("guided", [None, {"agent.mode": "guided"}, None]) is None
    assert (
        migration.kept("auto", [{"agent.mode": "guided"}, {"agent.mode": "auto"}, None]) == "auto"
    )
