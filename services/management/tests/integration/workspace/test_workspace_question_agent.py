"""The question agent through a turn: it reads the data stage, searches the literature, screens a
paper into a card whose quote code checks, names a gap that card grounds and proposes a question;
code sets the ceiling, refuses an ungrounded gap; the person's choice keeps the agent's words."""

import json

from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_question.cards import card
from logos_question.literature.models import Paper, SearchReport
from logos_question.objects import Question

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)

ABSTRACT = "Students who work long hours report lower grades in their first year."
PAPER = Paper(paper_id="p1", title="Work and grades", year=2020, doi="10.1/x", abstract=ABSTRACT)
BY = "agent:assistant"


class Literature:
    def __init__(self) -> None:
        self.asked: list[list[str]] = []

    async def search(self, queries, *, limit, year_min=0, sources=None):
        self.asked.append(list(queries))
        return SearchReport(papers=[PAPER])

    async def lookup(self, dois):
        return SearchReport()


def call(name: str, call_id: str, **arguments):
    return function_call(name, arguments, call_id=call_id)


async def test_the_agent_screens_grounds_a_gap_and_proposes_a_question(harness: Harness):
    asked = Question(
        text="How many students work?", source="agent", kind="describe", family="describe",
        ceiling="describe", proposed_by=BY, sources=["purpose"],
    )  # fmt: skip
    made = card(PAPER, included=True, reason="on topic", by=BY, quote="lower grades",
                criterion="students who work")  # fmt: skip
    steps = [
        [call("question_read_data", "c1")],
        [call("question_search_literature", "c2", queries=["student work grades"])],
        [call("question_add_source", "c0", paper_id="p1", included=True, reason="too early",
              criterion="students who work")],
        [call("question_write_protocol", "p0", include=["students who work"],
              exclude=["no grade outcome"], queries=["student work grades"])],
        [call("question_add_source", "c3", paper_id="p1", included=True, reason="on topic",
              criterion="students who work", quote="lower grades")],
        [call("question_appraise_source", "a1", card=made.id, design="cohort",
              risk_of_bias="some concerns", applies="partly", reason="another country")],
        [call("question_add_gap", "c4", kind="context", text="No study of Vietnam.",
              sources=["sourcecard-unknown"])],
        [call("question_add_gap", "c5", kind="context", text="No study of Vietnam.",
              sources=[made.id])],
        [call("question_propose", "c6", text="How many students work?", kind="describe",
              family="describe", sources=["purpose"])],
        [call("question_propose_hypothesis", "c7", question_id=asked.id, form="effect",
              statement="Most students work.", refuted_if="Under half work.")],
        [assistant_message("proposed")],
    ]  # fmt: skip
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None  # the platform's own toolkits
        literature = harness.app.state.question_literature = Literature()
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

        assert literature.asked == [["student work grades"]]
        rows = await records(harness, ws["id"])
        kinds = [r.object_kind for r in rows if r.kind == "object.committed"]
        # every result reaches the model: the record's ids, words and counts are no data row
        assert not [
            r.payload
            for r in rows
            if r.payload.get("status") in ("withheld", "failed")
            and r.payload.get("reason") != "invalid_arguments"
        ]
        assert kinds == [
            "question.purpose",  # the handoff form's, written when it was accepted
            "question.searchrun",
            "question.protocol",
            "question.sourcecard",
            "question.appraisal",
            "question.gap",
            "question.question",
        ]
        flow = (await client.get(f"{s.base}/{ws['id']}/question/progress")).json()["data"]
        literature = next(p for p in flow["phases"] if p["key"] == "literature")
        assert literature["prisma"]["searches"] == 1 and literature["prisma"]["included"] == 1
        assert literature["unappraised"] == [made.id]  # proposed by the agent, not yet confirmed
        drawn = (await client.get(f"{s.base}/{ws['id']}/question/canvas")).json()["data"]
        assert {n["type"] for n in drawn["nodes"]} >= {"claim", "gap", "question"}
        assert len(drawn["pieces"]) == 9
        source = next(r for r in rows if r.object_kind == "question.sourcecard")
        assert source.payload["data"]["quote_checked"] is True
        question = next(r for r in rows if r.object_kind == "question.question").payload["data"]
        assert question["source"] == "agent" and question["ceiling"] == "describe"
        assert question["proposed_by"] == BY and question["id"] == asked.id
        # a describe question takes no hypothesis: the tool refuses, nothing is written
        refused = [r for r in rows if r.kind.startswith("tool.") and "sourcecard-unknown" in
                   json.dumps(r.payload, ensure_ascii=False)]  # fmt: skip
        assert refused
        early = [r for r in rows if r.kind.startswith("tool.") and "too early" in
                 json.dumps(r.payload, ensure_ascii=False)]  # fmt: skip
        # the screening before the criteria were written was called and refused: one card only
        assert early and kinds.count("question.sourcecard") == 1

        full = await client.post(
            f"{s.base}/{ws['id']}/question/sources/{source.payload['data']['id']}/text",
            json={"text": "In our sample the effect was small.", "quote": "the effect was small"},
            headers=s.headers,
        )
        assert full.status_code == 201, full.text
        assert full.json()["data"]["quote_checked"] and full.json()["data"]["version"] == 2

        chosen = await client.post(
            f"{s.base}/{ws['id']}/question/questions/{question['id']}/choose",
            json={"reason": "the goal"},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["data"]["source"] == "proposal_kept"


async def test_an_independent_critic_objects_and_changes_nothing(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        proposed = await client.post(
            f"{base}/questions",
            json={"text": "How many clients subscribe?", "kind": "describe", "family": "describe"},
            headers=s.headers,
        )
        question = proposed.json()["data"]
        critic = ScriptedModel(
            [
                [call("question_critic_read", "k1")],
                [call("question_critic_object", "k2", subject="question-unknown", text="x")],
                [call("question_critic_object", "k3", subject=question["id"], check="feasible",
                      text="No population is named: clients of which campaign?")],
                [assistant_message("one objection")],
            ]
        )  # fmt: skip
        critic.model = "critic-model"
        assistant = s.model
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else assistant
        )
        done = await client.post(f"{base}/critique", headers=s.headers)
        assert done.status_code == 201, done.text
        critique = done.json()["data"]
        assert critique["state"] == "done" and critique["model"] == "critic-model"
        assert critique["objections"] == [
            {
                "subject": question["id"],
                "check": "feasible",
                "text": "No population is named: clients of which campaign?",
            }
        ]
        progress = (await client.get(f"{base}/progress")).json()["data"]["phases"]
        check = next(p for p in progress if p["key"] == "check")
        assert check["critique"] == "done" and len(check["objections"]) == 1
    kinds = [r.object_kind for r in await records(harness, ws["id"]) if r.object_kind]
    assert kinds.count("question.question") == 1  # the critic changed nothing


async def test_the_agent_asks_the_domain_and_the_answer_is_a_decision(harness: Harness):
    asked = {
        "stop": "domain",
        "subject": "data",
        "question": "What is this data about?",
        "kind": "fact",
        "context": {"seen": "the data stage left the domain uncertain", "refs": []},
        "options": [
            {
                "label": "a bank's campaign",
                "consequence": "questions about calls",
                "recommended": True,
            },
            {"label": "something else", "consequence": "tell me", "recommended": False},
        ],
        "explanation": "only you know what the data is about",
        "safe_default": "describe and explore only",
    }
    steps = [[function_call("ask_researcher", asked, call_id="q")], [assistant_message("thanks")]]
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "q", "approve": True, "response": "answer",
                                 "answer": "a bank's phone campaign"}]},
            headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 202, decided.text
        await settle(harness)
    rows = await records(harness, ws["id"])
    assert not [
        r.payload
        for r in rows
        if r.payload.get("status") in ("withheld", "failed")
        and r.payload.get("reason") != "invalid_arguments"
    ]
    decisions = [r.payload["data"] for r in rows if r.object_kind == "question.decision"]
    assert decisions == [
        {**decisions[0], "stop": "domain", "choice": "a bank's phone campaign", "known": True}
    ]


async def test_the_agent_stops_the_stage_once_the_researcher_approves(harness: Harness):
    why, needs = "no outcome column is confirmed", ["confirm the outcome column"]
    steps = [
        [function_call("question_stop", {"reason": why, "needs": needs}, call_id="s")],
        [assistant_message("stopped")],
    ]
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        rows = await records(harness, ws["id"])
        assert not [r for r in rows if r.object_kind == "question.stopped"]  # waits for a person
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "s", "approve": True}]},
            headers=s.headers,
        )
        assert decided.status_code == 202, decided.text
        await settle(harness)
        handed = await client.post(f"{s.base}/{ws['id']}/question/handoff", headers=s.headers)
    rows = await records(harness, ws["id"])
    stopped = [r.payload["data"] for r in rows if r.object_kind == "question.stopped"]
    assert stopped and stopped[0]["why"] == why and stopped[0]["needs"] == needs
    assert handed.status_code == 201, handed.text
    assert handed.json()["data"]["document"]["outcome"] == "stopped"


async def test_the_agent_revises_a_question_to_aim_at_the_gap_as_a_new_version(harness: Harness):
    asked = Question(
        text="How many students work?", source="agent", kind="describe", family="describe",
        ceiling="describe", proposed_by=BY, sources=["purpose"],
    )  # fmt: skip
    steps = [
        [call("question_propose", "c1", text="How many students work?", kind="describe",
              family="describe", sources=["purpose"])],
        [call("question_revise", "c2", question_id=asked.id, aims_at="nothing changes")],
        [call("question_revise", "c3", question_id=asked.id, population="Vietnamese students",
              aims_at="context gap: no study of Vietnamese students")],
        [assistant_message("revised")],
    ]  # fmt: skip
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

        rows = await records(harness, ws["id"])
        made = [r.payload["data"] for r in rows if r.object_kind == "question.question"]
        # the call with nothing to change is refused; the revision is a version of the draft
        assert len(made) == 2
        draft, revised = made
        assert revised["based_on"] == [draft["id"]] and revised["version"] == 2
        assert revised["population"] == "Vietnamese students"
        assert revised["why_it_matters"].startswith("context gap")
        assert revised["ceiling"] == "describe"


async def test_the_agent_asks_which_gap_only_with_sources_on_the_record(harness: Harness):
    asked = {
        "stop": "gap",
        "subject": "gap",
        "question": "Which gap is worth the study?",
        "kind": "value",
        "context": {"seen": "two gaps", "refs": []},
        "options": [
            {"label": "Vietnam", "consequence": "a context study", "recommended": True},
            {"label": "measurement", "consequence": "a better measure", "recommended": False},
        ],
        "explanation": "only you know what matters to you",
        "safe_default": "the context gap",
    }
    steps = [
        [function_call("ask_researcher", asked, call_id="none")],
        [function_call("ask_researcher", {**asked, "sources": ["gap:made-up"]}, call_id="fake")],
        [assistant_message("no source")],
    ]
    async with harness.client() as client:
        s = await study(harness, client, steps=steps)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        told = str(s.model.calls[-1].input)  # what the refusals told the agent
    rows = [r.payload for r in await records(harness, ws["id"])]
    refused = [p["call_id"] for p in rows if p.get("type") == "tool.finished"
               and p.get("status") == "refused"]  # fmt: skip
    assert refused == ["none", "fake"]
    assert "at the gap stop names where its options come from" in told
    assert "no such gap on the record" in told
    saved = await records(harness, ws["id"])
    assert "question.decision" not in [r.object_kind for r in saved]
    assert "question.questioninteraction" not in [r.object_kind for r in saved]
