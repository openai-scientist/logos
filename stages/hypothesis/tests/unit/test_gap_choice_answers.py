"""The researcher's choice of gaps: any number of the listed gaps is a choice; the gap of the
student's claim is kept by code, so naming it is never refused; words that name gaps of the list
are a choice of those gaps; the example names gaps the researcher can pick."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_contract.base import InteractionMode
from logos_engine.context import Answer

from logos_hypothesis import gap_choice, gaps

RANKED = [{"id": "G1", "student": True}] + [{"id": f"G{i}", "student": False} for i in range(2, 9)]
ASKED = ["G1", "G3", "G4", "G5", "G6", "G7"]
FOUND = {"ranked": RANKED, "left_out": []}


@pytest.fixture
def lines(monkeypatch):
    monkeypatch.setattr(gaps, "line", lambda g: f"- {g['id']}")


def test_no_count_of_gaps_is_refused_only_unknown_or_repeated_ids():
    assert gaps.pick_refusal(["G3", "G4", "G5", "G6", "G7"], RANKED) is None
    assert gaps.pick_refusal(["G2", "G3", "G4", "G5", "G6", "G7", "G8"], RANKED) is None
    assert "G9" in gaps.pick_refusal(["G2", "G9"], RANKED)
    assert gaps.pick_refusal(["G2", "G2"], RANKED)


def test_naming_the_gap_of_the_students_claim_is_never_refused():
    assert gaps.pick_refusal(["G1", "G3"], RANKED) is None
    assert gaps.picked_ids(["G1", "G3"], RANKED) == ["G3"]


def test_the_example_names_gaps_the_researcher_can_pick(lines):
    assert gaps.example_ids(RANKED) == "G2 and G3"
    said = gap_choice.question(FOUND, asked=ASKED)
    assert "for example G2 and G3" in said and "G1 and G2" not in said


class _Ctx:
    def __init__(self, *answers: Answer):
        self.answers = list(answers)
        self.asked: list[str] = []
        self.language = "en"
        self.request = SimpleNamespace(
            permission_policy=None, interaction_mode=InteractionMode.light, stage_key="hypothesis"
        )

    async def ask_async(self, question, options, recommended, why, counted=False):
        self.asked.append(question)
        return self.answers.pop(0)


def _answer(option_id: str, text: str = "", **params) -> Answer:
    return Answer(option_id=option_id, label="", text=text, by="researcher", params=params)


async def test_typed_words_that_name_gaps_are_a_choice_of_those_gaps(lines):
    ctx = _Ctx(_answer("other", "Work on the six first-semester gaps: G1, G3, G4, G5, G6 and G7."))
    picked, confirmed, by = await gap_choice._decide(ctx, FOUND, asked=ASKED)
    assert picked == ["G3", "G4", "G5", "G6", "G7"] and confirmed and by == "researcher"


async def test_typed_words_with_no_gap_are_asked_again_with_the_reason(lines):
    ctx = _Ctx(_answer("other", "why these?"), _answer("choose", ids=["G3"]))
    picked, _, _ = await gap_choice._decide(ctx, FOUND, asked=ASKED)
    assert picked == ["G3"]
    assert "or type the ids of the gaps you want" in ctx.asked[1]


class _Ws:
    def __init__(self) -> None:
        self.decided: list[str] = []

    def note_decided(self, line: str) -> None:
        self.decided.append(line)


async def test_a_light_run_does_not_ask_the_gaps_the_agent_proposes_and_says_so(lines):
    """Gaps are no fact only the researcher knows: under milestones the agent's proposal stands as
    the agent's, with its reason in the decided lines; a co-work run keeps asking."""
    ctx, ws = _Ctx(), _Ws()
    picked, confirmed, by = await gap_choice._decide(
        ctx, FOUND, asked=ASKED, ws=ws, proposal=(["G3", "G4"], "they hold the question")
    )
    assert (picked, confirmed, by, ctx.asked) == (["G3", "G4"], False, "code", [])
    assert (
        len(ws.decided) == 1 and "G3, G4" in ws.decided[0] and "hold the question" in ws.decided[0]
    )

    asking = _Ctx(_answer("proposal"))
    asking.request = SimpleNamespace(
        permission_policy=PermissionPolicy(
            presets={"hypothesis": Preset.co_work}, presence=Presence.present
        ),
        interaction_mode=InteractionMode.light,
        stage_key="hypothesis",
    )
    picked, confirmed, by = await gap_choice._decide(
        asking, FOUND, asked=ASKED, ws=_Ws(), proposal=(["G3", "G4"], "they hold the question")
    )
    assert (picked, confirmed, by, len(asking.asked)) == (["G3", "G4"], True, "researcher", 1)
