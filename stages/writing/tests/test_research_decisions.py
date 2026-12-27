"""Each stage of the paper takes its scientific decisions as a researcher would: in a guided run
the researcher is asked, in a light run the assistant takes the recommended way with its reason,
and a decision only the researcher may take (sending the study back) is asked in a light run too.
Every decision is recorded: the question, the ways offered, the way taken, by whom and why."""

from __future__ import annotations

from types import SimpleNamespace

from logos_contract import InteractionMode
from logos_engine import Answer, AskOption

from logos_writing.steps.common import research_decision
from logos_writing.steps.contracts import Planner

OPTIONS = [AskOption(id="a", label="A way"), AskOption(id="b", label="Another way")]


class Ctx:
    def __init__(self, mode, stage_reviews=False, answer="b"):
        self.mode = mode
        self.settings = SimpleNamespace(stage_reviews=stage_reviews)
        self.asked: list[str] = []
        self.answer = answer
        self.files: dict = {}

    def ask(self, question, options, recommended, why, counted=True):
        self.asked.append(question)
        return Answer(option_id=self.answer, label="", text="my reason", by="researcher")

    def exists(self, step, name):
        return (step, name) in self.files

    def read_json(self, step, name):
        return self.files[(step, name)]


def test_a_light_run_takes_the_recommended_way_with_its_reason():
    ctx = Ctx(InteractionMode.light)
    found = research_decision(ctx, "D-x", "Which way?", OPTIONS, "a", "it rests on A1")
    assert ctx.asked == [] and found["answer"] == "a" and found["by"] == "agent"
    assert found["why"] == "it rests on A1" and found["options"][1]["label"] == "Another way"


def test_a_guided_run_asks_the_researcher_and_keeps_their_reason():
    ctx = Ctx(InteractionMode.light, stage_reviews=True)
    found = research_decision(ctx, "D-x", "Which way?", OPTIONS, "a", "it rests on A1")
    assert ctx.asked == ["Which way?"] and found["answer"] == "b"
    assert found["by"] == "researcher" and found["why"] == "my reason"


def test_a_decision_only_the_researcher_may_take_is_asked_in_a_light_run_never_in_auto():
    light = Ctx(InteractionMode.light)
    research_decision(light, "D-x", "Send it back?", OPTIONS, "a", "w", researchers_own=True)
    assert light.asked == ["Send it back?"]
    auto = Ctx(InteractionMode.auto)
    research_decision(auto, "D-x", "Send it back?", OPTIONS, "a", "w", researchers_own=True)
    assert auto.asked == []


def _planner(ctx) -> Planner:
    planner = object.__new__(Planner)
    planner.ctx, planner.decisions, planner._limit_order = ctx, [], None
    return planner


def test_the_limitations_take_the_gravest_limit_first():
    from logos_writing.steps.axis import THREAT_TABLE

    ctx = Ctx(InteractionMode.light)
    ctx.files[("axis", THREAT_TABLE)] = {
        "threats": [
            {"threat": "vt.ambiguous-temporal-precedence", "applies": "yes", "coverage": "none"},
            {"threat": "vt.confounding", "applies": "yes", "coverage": "partial"},
            {"threat": "vt.multiple-comparisons", "applies": "yes", "coverage": "full"},
        ]
    }
    planner = _planner(ctx)
    plan = [
        "LIM-condition-1",
        "LIM-claim-H1",
        "LIM-threat-confounding",
        "LIM-threat-ambiguous-temporal-precedence",
    ]
    # nothing checks the first; a check tests the second in part
    assert planner.limit_order(plan) == [
        "LIM-threat-ambiguous-temporal-precedence",
        "LIM-threat-confounding",
        "LIM-claim-H1",
        "LIM-condition-1",
    ]
    assert planner.decisions[0]["stop"] == "D-limits" and planner.decisions[0]["by"] == "agent"


def test_limits_already_in_order_ask_nothing():
    planner = _planner(Ctx(InteractionMode.light))
    assert planner.limit_order(["LIM-claim-H1", "LIM-condition-1"]) == []
    assert planner.decisions == []


def test_a_prediction_question_nothing_measures_asks_to_send_the_study_back():
    from logos_writing.steps.data_report import scope_decision

    from .test_question_scope import _pkg, _read

    light = Ctx(InteractionMode.light, answer="send_back")
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    found = scope_decision(light, pkg, _read(pkg))
    assert light.asked and found["recommended"] == "send_back" and found["answer"] == "send_back"


def test_a_prediction_measured_after_the_lock_is_written_as_exploratory_without_asking():
    from logos_writing.steps.data_report import scope_decision

    from .test_question_scope import ASKED, _pkg, _read

    light = Ctx(InteractionMode.light)
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=True)
    found = scope_decision(light, pkg, _read(pkg))
    assert light.asked == [] and found["answer"] == "write" and found["by"] == "agent"
    assert ASKED in found["question"]  # the question's own words
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    assert scope_decision(light, pkg, _read(pkg)) is None


def test_an_unchecked_threat_that_applies_stays_in_the_limitations_unless_weighed():
    from logos_writing.steps.axis import THREAT_TABLE

    ctx = Ctx(InteractionMode.light)
    ctx.files[("axis", THREAT_TABLE)] = {
        "threats": [
            {
                "threat": "vt.ambiguous-temporal-precedence",
                "name": "Order",
                "mechanism": "m.",
                "applies": "yes",
                "coverage": "none",
            },
            {
                "threat": "vt.confounding",
                "name": "Confounding",
                "mechanism": "c.",
                "applies": "unclear",
                "coverage": "none",
            },
        ]
    }
    planner = _planner(ctx)
    planner._alternatives = None
    planner.frame = SimpleNamespace(statements={"LIM-threat-ambiguous-temporal-precedence": 1})
    found = planner.alternatives()
    # said once, in the Limitations: the recommended way of a light run
    assert found == []
    decided = planner.decisions[0]
    assert decided["stop"] == "D-explain" and decided["answer"] == "limits_only"


def test_set_beside_takes_no_stance_and_keeps_each_direction():
    from logos_writing.steps.contracts import stance_decision
    from logos_writing.synthesis import Comparison, SynthesisPlan

    plan = SynthesisPlan.model_construct(
        comparisons=[
            Comparison.model_construct(
                card_id="k1",
                hypothesis_id="H1",
                direction="same",
                relation="additional_support",
                warrant="none",
                comparability="direction",
            )
        ]
    )
    kept, decided = stance_decision(Ctx(InteractionMode.light), plan)
    assert (
        decided["answer"] == "as_planned" and kept.comparisons[0].relation == "additional_support"
    )
    guided = Ctx(InteractionMode.light, stage_reviews=True, answer="beside")
    beside, _ = stance_decision(guided, plan)
    assert beside.comparisons[0].relation == "perspective"
    assert beside.comparisons[0].direction == "same"


def test_every_decision_is_shown_with_the_package_with_what_each_way_rests_on():
    from logos_writing.steps.common import DECISIONS
    from logos_writing.steps.draft import step_of
    from logos_writing.steps.evaluate import LIMIT_PLAN
    from logos_writing.steps.export import research_decisions, research_decisions_markdown

    ctx = Ctx(InteractionMode.light)
    ways = [
        AskOption(id="a", label="A way", description="what follows", source_refs=["H1-main"]),
        AskOption(id="b", label="Another way"),
    ]
    scope = research_decision(ctx, "D-scope", "Write or send back?", ways, "a", "rests on X1")
    place = research_decision(ctx, "D-limits-place", "Which limits?", OPTIONS, "b", "w")
    ctx.files[("data_report", DECISIONS)] = {"decisions": [scope, {"stop": "R", "answer": "x"}]}
    ctx.files[("evaluate", LIMIT_PLAN)] = {"decision": place}
    ctx.files[(step_of("conclusion"), DECISIONS)] = {"decisions": []}
    taken = research_decisions(ctx)
    assert [d["stop"] for d in taken] == ["D-scope", "D-limits-place"]
    assert taken[0]["options"][0] == {
        "id": "a",
        "label": "A way",
        "consequence": "what follows",
        "rests_on": ["H1-main"],
    }
    text = research_decisions_markdown(taken)
    assert "Decided by the assistant: A way." in text and "Why: rests on X1" in text
    assert "- A way (taken). What follows: what follows. Rests on: H1-main" in text


def test_each_way_offered_carries_the_figures_code_computed_and_the_package_shows_them():
    from logos_engine.context import OptionFact

    from logos_writing.steps.data_report import scope_decision
    from logos_writing.steps.export import research_decisions_markdown

    from .test_question_scope import _pkg, _read

    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=True)
    found = scope_decision(Ctx(InteractionMode.light), pkg, _read(pkg))
    facts = {f["name"]: f for f in found["options"][0]["facts"]}
    assert facts["parts of the question no confirmatory analysis answers"]["value"] == 1
    assert facts["analyses added after the lock that address them"]["value"] >= 1
    assert found["options"][1]["facts"] == found["options"][0]["facts"]
    way = AskOption(id="a", label="A", facts=[OptionFact(name="limits in all", value=3, ref="x")])
    taken = research_decision(Ctx(InteractionMode.light), "D-limits", "Order?", [way], "a", "w")
    text = research_decisions_markdown([taken])
    assert "as code computed them:" in text and "- limits in all: 3 (x)" in text
