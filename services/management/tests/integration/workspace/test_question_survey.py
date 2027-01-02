"""The literature survey of a question Workspace: it starts by itself with the first question, is
on the record as the study's evidence, and the assistant's tool waits for it and returns it."""

import asyncio
import dataclasses
import json
from uuid import UUID

import pytest
from logos_agent import Refused
from logos_agent.ask import NoAnswer
from logos_question import studies
from logos_question.literature import survey
from logos_question.literature.note import PaperFinding
from logos_question.objects import EvidenceFinding, Question, SearchRun, Survey

from management.workspace import runs
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.question.agent import question_toolkit
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.run_scope import requested_run
from management.workspace.turns import WorkspaceContext
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import PROJECTS, study, workspace
from tests.integration.workspace.test_workspace_question_agent import OPEN, Literature

OTHER = dataclasses.replace(OPEN, paper_id="p9", title="Jobs held in term time", doi="10.1/other")
QUOTE = "Working students had grades 0.3 points lower."
ANSWERS = {
    "Terms": survey.Terms(question="Does work lower grades?", practice="work while studying",
                          names=["term-time employment"], origin="", queries=["student work"]),
    "Seen": survey.Seen(papers=[]),
    "Marks": survey.Marks(papers=[survey.Mark(n=1, part="same", worth=9)]),
    "Picks": survey.Picks(papers=[survey.Picked(n=1, why="the same comparison")]),
    "Reading": survey.Reading(is_it="the work itself", keep=True, reason="the same comparison",
        findings=[PaperFinding(quote=QUOTE, claim="Work lowers grades", direction="supports",
                               effect="0.3 points lower", answers=["size"])]),
    "Weighed": survey.Weighed(closest="F1", settled="Work goes with lower grades.", unsettled="",
        expected=survey.Expected(unit="grade points", left_out=[], against_what_matters="near it",
            trust="fair", why="one study", steps=[
                survey.SizeStep(finding="F1", low="0.3", high="0.3", how="the same scale")]),
        openings=[]),
    "Missing": survey.Missing(papers=[]),
    "Documents": survey.Documents(documents=[
        survey.Document(n=1, is_study=True, title=OPEN.title, year=2021)]),
}  # fmt: skip


class Index(Literature):
    """An index whose report says what each query gave, as the platform's own does."""

    async def search(self, queries, *, limit, year_min=0, sources=None):
        report = await super().search(queries, limit=limit, year_min=year_min, sources=sources)
        report.per_query = {q: {"openalex": len(report.papers)} for q in queries}
        return report


async def opened(harness: Harness, client, *, policy: str = "search_allowed"):
    s = await study(harness, client)
    ws = await workspace(client, s, kind="question", name="Survey")
    run = await client.post(
        f"{s.base}/{ws['id']}/runs", headers=s.headers,
        json={"title": "Study", "question_intake": {"mode": "literature_only",
                                                    "public_sources": policy}},
    )  # fmt: skip
    assert run.status_code == 201, run.text
    context = WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(ws["id"]), study_id=UUID(s.project["id"]),
        user_id=UUID(run.json()["data"]["started_by"]), kind="question", role="assistant",
        model="test",
    )  # fmt: skip
    client.headers.update(s.headers)
    # a turn works in the Run it was started in (``turns``)
    requested_run.set((context.workspace_id, run.json()["data"]["id"]))
    return context, {t.name: t.fn for t in question_toolkit(context)}


async def record_of(context):
    async with study_reads(context.app_state, context.workspace_id) as db:
        return await store.load(db, await db.get(Workspace, context.workspace_id))


def scripted(harness: Harness, asked: list) -> None:
    async def ask(prompt, shape, *, effort="low", web=False, outside=""):
        asked.append((shape.__name__, f"{prompt}\n{outside}"))
        return ANSWERS[shape.__name__]

    async def fetch(url):
        return f"{OPEN.title}. " + f"Methods. {QUOTE} " * 40

    index = harness.app.state.question_literature = Index()
    index.found = [OPEN]
    harness.app.state.question_survey_ask = ask
    harness.app.state.question_fulltext = fetch


async def propose(tools):
    return await tools["question_propose"](
        text="Does paid work lower first-year grades?", kind="explain", family="associate",
        why_it_matters="plan student support", done_when="the difference with its uncertainty",
        drawn="as they came",
    )  # fmt: skip


async def test_the_survey_starts_with_the_first_question_and_its_tool_returns_it(harness: Harness):
    asked: list = []
    scripted(harness, asked)
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        with pytest.raises(Refused, match="propose one"):
            await tools["question_survey"]()
        await propose(tools)
        await harness.app.state.question_surveys.wait(context.workspace_id)
        told = (await tools["question_survey"]()).data
        assert told["expected_size"]["from"][0]["low"] == 0.3
        # the assistant's own ideas are asked for here, where there is evidence to draw them from
        assert "question_propose_hypothesis_candidates" in told["next"]
        record = await record_of(context)
        (made,), (found,) = record.items(Survey), record.items(EvidenceFinding)
        assert made.closest == found.id == told["closest"] and found.evidence_depth == "full_text"
        assert studies.owed(record) == [] and "paid work" in asked[0][1]
        told = json.dumps(told)
        assert found.id in told and "Work goes with lower grades" in told
        # who chose from the list, before it ended, reads of it on the next card they are shown
        (asked_for,) = record.items(Question)
        chosen = await client.post(
            f"{PROJECTS}/{context.study_id}/workspaces/{context.workspace_id}/question/questions/"
            f"{asked_for.id}/choose", json={"reason": "It is ours"},
        )  # fmt: skip
        assert chosen.status_code == 201, chosen.text
        (change,) = [t for t in question_toolkit(context) if t.name == "question_request_change"]
        card = (await change.preview(reason="too wide", text="Do paid hours lower grades?")).data
        assert "Work goes with lower grades" in json.dumps(card["brief"]["what_is_known"])
        # a question asked again does not read everything again
        before = len(asked)
        await tools["question_survey"](again=True)
        assert len(asked) == before


async def test_a_turn_stopped_while_it_waits_leaves_the_survey_running(harness: Harness):
    scripted(harness, [])
    gate = asyncio.Event()
    answer = harness.app.state.question_survey_ask

    async def slow(prompt, shape, *, effort="low", web=False, outside=""):
        await gate.wait()
        return await answer(prompt, shape)

    harness.app.state.question_survey_ask = slow
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        await propose(tools)
        waiting = asyncio.create_task(tools["question_survey"]())
        await asyncio.sleep(0.2)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        gate.set()
        await harness.app.state.question_surveys.wait(context.workspace_id)
        assert studies.survey_of(await record_of(context)) is not None


async def test_a_persons_stop_ends_the_survey_and_the_tool_that_waits_for_it(harness: Harness):
    """The stop waited for the tool, the tool for the survey, and nothing ended the survey: three
    stops in a live run each hung for ten minutes."""
    scripted(harness, [])
    asked: list = []

    async def never(prompt, shape, *, effort="low", web=False, outside=""):
        asked.append(shape)
        await asyncio.Event().wait()

    harness.app.state.question_survey_ask = never
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        await propose(tools)
        waiting = asyncio.create_task(tools["question_survey"]())
        async with asyncio.timeout(5):
            while not asked:
                await asyncio.sleep(0.01)
        at = f"{PROJECTS}/{context.study_id}/workspaces/{context.workspace_id}/sessions"
        session = (await client.post(at, json={})).json()["data"]
        stopped = await asyncio.wait_for(client.post(f"{at}/{session['id']}/cancel"), 5)
        assert stopped.status_code == 200, stopped.text
        await asyncio.wait_for(asyncio.gather(waiting, return_exceptions=True), 5)
        # it is not begun again behind their back
        assert not harness.app.state.question_surveys.running(context.workspace_id)
        assert len(asked) == 1


async def test_a_survey_that_fails_still_says_what_to_look_for_in_the_rows(harness: Harness):
    scripted(harness, [])

    async def down(*_args, **_kwargs):
        raise NoAnswer("the service is not answering")

    harness.app.state.question_survey_ask = down
    async with harness.client() as client:
        _, tools = await opened(harness, client)
        await propose(tools)
        with pytest.raises(Refused, match="did not end: search and read yourself.*for whom it"):
            await tools["question_survey"]()


async def test_the_card_of_the_choice_waits_for_the_survey_under_way(harness: Harness):
    scripted(harness, [])
    gate = asyncio.Event()
    answer = harness.app.state.question_survey_ask

    async def slow(prompt, shape, *, effort="low", web=False, outside=""):
        await gate.wait()
        return await answer(prompt, shape)

    harness.app.state.question_survey_ask = slow
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        assert "question_survey" in (await propose(tools)).data["next"]
        (asked_for,) = (await record_of(context)).items(Question)
        (choose,) = [t for t in question_toolkit(context) if t.name == "question_request_choose"]
        card = asyncio.create_task(choose.preview(question_id=asked_for.id, reason="Ours"))
        await asyncio.sleep(0.2)
        assert not card.done()
        gate.set()
        known = (await card).data["brief"]["what_is_known"]
        assert "Work goes with lower grades" in json.dumps(known)


async def test_the_survey_is_of_the_question_the_researcher_is_asked_to_take(harness: Harness):
    asked: list = []
    scripted(harness, asked)
    gate, answer = asyncio.Event(), harness.app.state.question_survey_ask

    async def first_is_slow(prompt, shape, *, effort="low", web=False, outside=""):
        if "paid work" in f"{prompt}{outside}":
            await gate.wait()
        return await answer(prompt, shape, outside=outside)

    harness.app.state.question_survey_ask = first_is_slow
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        await propose(tools)
        await asyncio.sleep(0.2)
        other = (await tools["question_propose"](
            text="Do evening classes raise attendance?", kind="explain", family="associate",
            why_it_matters="plan the timetable", done_when="the difference with its uncertainty",
            drawn="as they came")).data["question"]  # fmt: skip
        # the first question's survey is still reading: it gives way to the one recommended
        (choose,) = [t for t in question_toolkit(context) if t.name == "question_request_choose"]
        card = (await choose.preview(question_id=other, reason="Ours")).data["brief"]
        assert "Work goes with lower grades" in json.dumps(card["what_is_known"])
        (made,) = (await record_of(context)).items(Survey)
        assert made.asked == "Do evening classes raise attendance?"
        # it stays the study's survey, and is not made again
        before = len(asked)
        assert (await tools["question_survey"]()).data["for"] == made.asked
        assert len(asked) == before


async def test_a_paper_added_to_the_question_is_read_when_surveyed_again(harness: Harness):
    asked: list = []
    scripted(harness, asked)

    async def walled(url):
        return None

    harness.app.state.question_fulltext = walled
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        await propose(tools)
        told = (await tools["question_survey"]()).data
        assert OPEN.title in told["nobody_could_open"][0]
        text = f"{OPEN.title}. " + f"Methods. {QUOTE} " * 40
        sent = await client.post(
            f"{PROJECTS}/{context.study_id}/files",
            files={"file": ("a paper.txt", text.encode(), "text/plain")},
        )
        assert sent.status_code == 201, sent.text
        added = await client.post(
            f"{PROJECTS}/{context.study_id}/workspaces/{context.workspace_id}/question/documents",
            json={"file_ids": [sent.json()["data"]["id"]]},
        )
        assert added.status_code == 201, added.text
        harness.app.state.question_literature.found = [OTHER]  # the search misses it this time
        told = (await tools["question_survey"](again=True)).data
        assert not any(OPEN.title in x for x in told["nobody_could_open"])
        assert told["studies"][0]["read"] == "full_text"
        listed = await client.get(added.request.url)
        assert [d["status"] for d in listed.json()["data"]] == ["quoted"]


async def test_a_survey_whose_model_stopped_answering_is_made_again(harness: Harness):
    scripted(harness, [])
    answer = harness.app.state.question_survey_ask

    async def out_of_quota(prompt, shape, *, effort="low", web=False, outside=""):
        if shape is survey.Weighed:
            raise NoAnswer("HTTP 503")
        return await answer(prompt, shape)

    harness.app.state.question_survey_ask = out_of_quota
    async with harness.client() as client:
        _, tools = await opened(harness, client)
        await propose(tools)
        told = (await tools["question_survey"]()).data
        assert "not weighed" in " ".join(told["limits"]) and not told["settled"]
        harness.app.state.question_survey_ask = answer
        assert (await tools["question_survey"](again=True)).data["settled"]


async def test_a_survey_writes_nothing_into_a_run_that_ended(harness: Harness):
    scripted(harness, [])
    gate, answer = asyncio.Event(), harness.app.state.question_survey_ask

    async def slow(prompt, shape, *, effort="low", web=False, outside=""):
        await gate.wait()
        return await answer(prompt, shape)

    harness.app.state.question_survey_ask = slow
    async with harness.client() as client:
        context, tools = await opened(harness, client)
        await propose(tools)
        async with study_writes(harness.app.state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            (run,) = await runs.runs_of(db, workspace.id)
            await append_record(
                db, workspace.id, kind="run.finished", object_id=run.id, object_kind=runs.RUN,
                status="cancelled", payload={"data": {}}, actor_kind="user",
                actor_user_id=context.user_id)  # fmt: skip
        requested_run.set(None)  # read from outside the Run, as after it
        gate.set()
        await harness.app.state.question_surveys.settle()
        record = await record_of(context)
        assert not list(record.items(Survey)) and not list(record.items(SearchRun))


async def test_papers_are_asked_for_first_where_the_researcher_approves_them(harness: Harness):
    asked: list = []
    scripted(harness, asked)
    async with harness.client() as client:
        context, tools = await opened(harness, client, policy="propose_first")
        await propose(tools)
        told = (await tools["question_survey"]()).data
        assert told["status"] == "awaiting_approval" and len(told["papers"]) == 1
        assert not list((await record_of(context)).items(SearchRun))
        assert "Reading" not in {name for name, _ in asked}
        await tools["question_approve_sources"](told["proposal"], [told["papers"][0]["id"]])
        told = (await tools["question_survey"]()).data
        assert told["settled"] and [name for name, _ in asked].count("Terms") == 1


async def test_a_run_of_selected_sources_is_not_searched_for(harness: Harness):
    asked: list = []
    scripted(harness, asked)
    async with harness.client() as client:
        _, tools = await opened(harness, client, policy="selected_only")
        await propose(tools)
        with pytest.raises(Refused, match="its researcher selected"):
            await tools["question_survey"]()
        assert asked == []
