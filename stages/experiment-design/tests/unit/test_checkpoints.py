from dataclasses import fields

from logos_experiment_design.checkpoints import CHECKPOINTS
from logos_experiment_design.tools import ACTIONS
from logos_experiment_design.tools import design_tools as _tools


def _asked() -> set[str]:
    """Every action name the stage runs through the action log."""
    return {ht.action if isinstance(ht.action, str) else ht.action.name for ht in _tools()} | set(
        ACTIONS
    )


def _missing(checkpoints) -> list[str]:
    return sorted(name for name in _asked() if name not in checkpoints)


def test_every_action_the_stage_asks_about_has_a_checkpoint():
    assert _missing(CHECKPOINTS) == []


def test_a_missing_checkpoint_is_found():
    without = {k: v for k, v in CHECKPOINTS.items() if k != sorted(_asked())[0]}
    assert _missing(without) == [sorted(_asked())[0]]


def test_each_checkpoint_has_four_plain_parts():
    for name, checkpoint in CHECKPOINTS.items():
        for part in fields(checkpoint):
            if part.name in ("idea", "otherwise"):
                continue  # checked in its own test: it names a source with a year
            if part.name == "header":
                continue  # optional; the frame of a question is checked in the engine
            text = getattr(checkpoint, part.name)
            assert text.strip(), f"{name}: {part.name} is empty"
            assert not any(c.isdigit() for c in text), f"{name}: {part.name} states a number"
            assert "_" not in text and "{" not in text, f"{name}: {part.name} shows code"


def test_every_checkpoint_names_an_action_of_the_stage():
    assert set(CHECKPOINTS) <= _asked()


def test_each_named_question_holds_its_idea_with_a_source():
    for name in [
        "experiment_design.define_estimand",
        "experiment_design.set_decision_rule",
        "experiment_design.record_prior_knowledge",
        "experiment_design.lock_plan",
    ]:
        idea = CHECKPOINTS[name].idea
        assert idea.strip(), f"{name} has no idea"
        assert len(idea.split(". ")) <= 3, f"{name}: more than three sentences"
        assert any(
            source in idea
            for source in [
                "Lundberg, Johnson and Stewart, 2021",
                "Lakens, 2017",
                "Kerr, 1998",
                "Nosek et al., 2018",
            ]
        ), f"{name}: no source"
        assert chr(0x2014) not in idea


def test_a_question_without_an_idea_renders_without_the_line():
    from logos_engine.harness.checkpoint import render

    plain = [c for c in CHECKPOINTS.values() if not c.idea][0]
    assert "The idea:" not in render(plain, "content")
    named = CHECKPOINTS["experiment_design.define_estimand"]
    assert f"The idea: {named.idea}" in render(named, "content")


def test_every_question_renders_as_the_frame_of_a_decision():
    from logos_engine.harness.checkpoint import FRAME_LABELS, render

    for name, checkpoint in CHECKPOINTS.items():
        lines = render(checkpoint, "the content").split("\n")
        labels = [line.split(": ", 1)[0] for line in lines]
        assert labels[: len(FRAME_LABELS)] == list(FRAME_LABELS), name
        assert lines[0] == f"Decision: {checkpoint.decides}", name
