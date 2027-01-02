"""A question the agent puts with ask_researcher reaches the researcher only when every number in
its words is in a record it names (S1)."""

from types import SimpleNamespace

import pytest
from logos_contract.actions import ActionGroup, ActionType, PermissionPolicy, Presence, Preset
from logos_contract.base import InteractionMode

from logos_engine.context import Answer
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.agent_question import AGENT_QUESTIONS, question_tool
from logos_engine.harness.loop import bound_workspace
from logos_engine.testing.gate import answered

ACTION = ActionType(name="toy.ask_researcher", group=ActionGroup.read_compute)


class Researcher:
    engine_key = "toy"
    language = "en"
    settings = SimpleNamespace(ask_limit=3)
    request = SimpleNamespace(
        permission_policy=PermissionPolicy(
            presets={"toy": Preset.co_work}, presence=Presence.present
        ),
        interaction_mode=InteractionMode.light,
        stage_key="toy",
    )

    def __init__(self) -> None:
        self.asked: list[str] = []

    def write(self, name, value) -> None:
        pass

    def ask(self, question, options, recommended, why, **kwargs) -> Answer:
        # The engine's own bound on a question's options (``RunContext.ask_async``).
        ids = [o.id for o in options]
        if not 2 <= len(ids) <= 3 or len(set(ids)) != len(ids) or "other" in ids:
            raise ValueError(f"options out of the engine's bound: {ids}")
        if recommended not in ids:
            raise ValueError("recommended must be the id of one of the options")
        self.asked.append(question)
        return answered(
            self, option_id=options[0].id, label=options[0].label, text="", by="researcher"
        )


def _args(question: str, evidence: list[str]) -> dict:
    return {
        "decision": "which rows count as adults in the analysis",
        "question": question,
        "header": "Adults",
        "options": [
            {"id": "all", "label": "All rows", "does": "I keep every row in the analysis."},
            {"id": "adult", "label": "Adults only", "does": "I keep only the adult rows."},
        ],
        "recommended": "adult",
        "why_researcher": "only you know whom the question is about",
        "evidence": evidence,
    }


@pytest.mark.parametrize(
    ("question", "evidence", "asked"),
    [
        ("Do the 649 rows all describe adults?", ["profile"], True),  # positive control
        ("Do the 700 rows all describe adults?", ["profile"], False),  # 700 is in no record
        ("Do the 649 rows all describe adults?", [], False),  # the record is not named
        ("Do the 649 rows all describe adults?", ["missing"], False),  # not an object
        # a number of a source of the run, a made-up source, and a mark of general knowledge
        ("Do the rows all describe adults? A study found 0.42 {{cite:card-7}}.", ["profile"], True),
        (
            "Do the rows all describe adults? A study found 0.42 {{cite:card-99}}.",
            ["profile"],
            False,
        ),
        ("Do the rows describe adults, {{knowledge:aged 18 or over}}?", ["profile"], True),
    ],
)
def test_a_number_the_agent_writes_must_be_in_a_record_it_names(question, evidence, asked):
    ctx = Researcher()
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("profile", {"rows": 649}, Actor.code)
    ws.put("cards", [{"card_id": "card-7"}], Actor.code)
    tool = question_tool(["toy_tool"], {ACTION.name: ACTION}, ACTION.name).tool
    with bound_workspace(ws):
        result = tool.run(ctx, tool.args(**_args(question, evidence)))
    assert bool(ctx.asked) is asked
    assert ("error" in result) is (not asked)
    assert bool(ws.get(AGENT_QUESTIONS)) is asked


def test_an_open_question_reaches_the_researcher_with_two_answers():
    ctx = Researcher()
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("profile", {"rows": 649}, Actor.code)
    tool = question_tool(["toy_tool"], {ACTION.name: ACTION}, ACTION.name).tool
    args = {**_args("Do the 649 rows all describe adults?", ["profile"]), "options": []}
    args["recommended"] = ""
    with bound_workspace(ws):
        result = tool.run(ctx, tool.args(**args))
    assert "error" not in result and len(ctx.asked) == 1
