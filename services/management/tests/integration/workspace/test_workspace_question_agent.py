"""The question agent through a turn: it reads the data stage, searches the literature, screens a
paper into a card whose quote code checks, names a gap that card grounds and proposes a question;
code sets the ceiling, refuses an ungrounded gap; the person's choice keeps the agent's words."""

import json

from agents.testing import assistant_message, function_call
from logos_question.cards import card
from logos_question.literature.models import Paper, SearchReport
from logos_question.objects import Question

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    records,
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
        ceiling="describe", proposed_by=BY,
    )  # fmt: skip
    made = card(PAPER, included=True, reason="on topic", by=BY, quote="lower grades")
    steps = [
        [call("question_read_data", "c1")],
        [call("question_search_literature", "c2", queries=["student work grades"])],
        [call("question_add_source", "c3", paper_id="p1", included=True, reason="on topic",
              quote="lower grades")],
        [call("question_add_gap", "c4", kind="context", text="No study of Vietnam.",
              sources=["sourcecard-unknown"])],
        [call("question_add_gap", "c5", kind="context", text="No study of Vietnam.",
              sources=[made.id])],
        [call("question_propose", "c6", text="How many students work?", kind="describe",
              family="describe")],
        [call("question_propose_hypothesis", "c7", question_id=asked.id, form="level",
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
        assert kinds == ["question.sourcecard", "question.gap", "question.question"]
        source = next(r for r in rows if r.object_kind == "question.sourcecard")
        assert source.payload["data"]["quote_checked"] is True
        question = next(r for r in rows if r.object_kind == "question.question").payload["data"]
        assert question["source"] == "agent" and question["ceiling"] == "describe"
        assert question["proposed_by"] == BY and question["id"] == asked.id
        # a describe question takes no hypothesis: the tool refuses, nothing is written
        refused = [r for r in rows if r.kind.startswith("tool.") and "sourcecard-unknown" in
                   json.dumps(r.payload, ensure_ascii=False)]  # fmt: skip
        assert refused

        chosen = await client.post(
            f"{s.base}/{ws['id']}/question/questions/{question['id']}/choose",
            json={"reason": "the goal"},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["data"]["source"] == "proposal_kept"
