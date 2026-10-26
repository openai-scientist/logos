from __future__ import annotations

from pathlib import Path

import pytest

from logos_hypothesis.prompts import PromptError, PromptLoader
from logos_hypothesis.prompts.loader import _validate_entry

STAGE_VARIABLES = {
    "topic_init": dict(
        topic="t", domains="d", constraints="c", feedback="", dataset_block="", case_block=""
    ),
    "topic_evaluation": dict(topic="t", goal_json="{}"),
    "problem_decompose": dict(topic="t", goal_json="{}", feedback=""),
    "search_strategy": dict(
        topic="t", problem_tree_json="{}", feedback="", year_hint="", case_block=""
    ),
    "literature_screen": dict(
        topic="t",
        domains="d",
        case_block="",
        min_relevance=0.7,
        min_quality=0.5,
        dataset_rubric="",
        candidates_json="[]",
    ),
    "search_requery": dict(topic="t", queries_json="[]", papers_json="[]"),
    "knowledge_extract": dict(topic="t", paper_json="{}"),
    "synthesis": dict(topic="t", problem_tree_json="{}", cards_json="[]"),
    "hypothesis_gen": dict(
        topic="t",
        case_block="",
        constraints="c",
        valid_refs="r",
        valid_gaps="g",
        synthesis_json="{}",
        perspectives="p",
        feedback="",
        min_hypotheses="3",
        max_hypotheses="6",
        dataset_block="",
        dataset_schema="",
    ),
    "literature_scout": dict(
        topic="t", sub_questions_json="[]", queries_json="[]", papers_json="[]", max_add=40
    ),
    "novelty_probe": dict(topic="t", hypothesis_json="{}", papers_json="[]"),
    "hypothesis_review": dict(
        topic="t",
        constraints="c",
        goal_json="{}",
        hypotheses_json="{}",
        novelty_json="none",
        cards_json="[]",
        categories="c",
        previous_json="none",
        dataset_block="",
    ),
}
ROLE_VARIABLES = dict(
    topic="t",
    case_block="",
    constraints="c",
    feedback="",
    synthesis_json="{}",
    valid_refs="r",
    valid_gaps="g",
    dataset_block="",
    dataset_schema="",
)


def test_assets_load_from_the_installed_package_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    loader = PromptLoader()
    assert set(STAGE_VARIABLES) <= set(loader.keys())
    assert loader.role_names() == ["innovator", "pragmatist", "contrarian"]


def test_every_prompt_renders() -> None:
    loader = PromptLoader()
    for key, variables in STAGE_VARIABLES.items():
        rendered = loader.render(key, **variables)
        assert rendered.user and rendered.system
        assert "{{" not in rendered.user + rendered.system, key
    for role in loader.role_names():
        rendered = loader.render_role(role, **ROLE_VARIABLES)
        assert rendered.json_mode and "{{" not in rendered.user


def test_every_stage_prompt_requests_a_single_json_object() -> None:
    loader = PromptLoader()
    for key in (
        "topic_init",
        "problem_decompose",
        "search_strategy",
        "literature_screen",
        "knowledge_extract",
        "synthesis",
        "hypothesis_gen",
        "topic_evaluation",
    ):
        rendered = loader.render(key, **STAGE_VARIABLES[key])
        assert rendered.json_mode, key
        assert "ONE JSON object" in rendered.user, key


def test_missing_variable_is_an_error_naming_it() -> None:
    loader = PromptLoader()
    with pytest.raises(PromptError, match="missing template variables.*topic"):
        loader.render("topic_evaluation", goal_json="{}")


def test_unknown_key() -> None:
    with pytest.raises(PromptError, match="unknown prompt key"):
        PromptLoader().render("experiment_design")


def test_reliability_rules_are_in_the_prompts() -> None:
    loader = PromptLoader()
    topic = loader.render("topic_init", **STAGE_VARIABLES["topic_init"])
    assert "researchable" in topic.user and "Wi-Fi" in topic.system  # out-of-scope guard
    screen = loader.render("literature_screen", **STAGE_VARIABLES["literature_screen"])
    assert "false_friend" in screen.user
    assert "at most 12 words" in screen.user
    assert "staleness" in screen.system  # polysemy example
    hyp = loader.render("hypothesis_gen", **STAGE_VARIABLES["hypothesis_gen"])
    for needle in ("FALSIFIABLE", "EVIDENCE-LED DIRECTION", "DISTINCT MECHANISMS", "TRACEABLE"):
        assert needle in hyp.user
    assert "falsification_criteria" in hyp.user and "estimand" in hyp.user
    assert '"from": ["innovator-1"' in hyp.user and "never empty" in hyp.user
    # The set's direction and surprise follow the evidence; nothing forces either.
    assert "DIRECTIONALLY DIVERSE" not in hyp.user and "SURPRISING" not in hyp.system
    card = loader.render("knowledge_extract", **STAGE_VARIABLES["knowledge_extract"])
    assert "quotes" in card.user and "clearly implies" not in card.user


def test_the_agent_prompts_state_the_rules_their_finish_checks_enforce() -> None:
    loader = PromptLoader()
    scout = loader.render(
        "literature_scout", **{**STAGE_VARIABLES["literature_scout"], "max_add": 7}
    )
    assert "at most 7 papers" in scout.user
    assert "returned in this run" in scout.user and "Add each paper once" in scout.user
    assert '"why"' in scout.user
    probe = loader.render("novelty_probe", **STAGE_VARIABLES["novelty_probe"])
    for verdict in ("tested", "related", "new"):
        assert f'"{verdict}"' in probe.user
    assert "returned by a tool in this run" in probe.user and '"paper_ids" is []' in probe.user


def test_unknown_block_is_reported() -> None:
    loader = PromptLoader()
    loader._prompts["topic_evaluation"]["user"] = "Hi {{> nowhere}} {{topic}}"
    with pytest.raises(PromptError, match="unknown prompt block"):
        loader.render("topic_evaluation", topic="t", goal_json="{}")


def test_extracting_and_judging_prompts_run_at_temperature_zero() -> None:
    loader = PromptLoader()
    for key in (
        "topic_init", "topic_evaluation", "problem_decompose", "search_strategy",
        "literature_screen", "knowledge_extract", "synthesis", "argument_map",
    ):  # fmt: skip
        variables = STAGE_VARIABLES.get(key) or dict(
            topic="t", claims_json="[]", hypotheses_json="[]"
        )
        assert loader.render(key, **variables).temperature == 0, key
    # Proposing ideas keeps the configured temperature.
    assert loader.render("hypothesis_gen", **STAGE_VARIABLES["hypothesis_gen"]).temperature is None
    role = loader.role_names()[0]
    assert loader.render_role(role, **ROLE_VARIABLES).temperature is None


def test_a_prompt_temperature_outside_zero_to_one_is_rejected() -> None:
    with pytest.raises(PromptError, match="temperature"):
        _validate_entry("synthesis", {"temperature": 1.5}, "test")
    loader = PromptLoader()
    loader._prompts["synthesis"].update(_validate_entry("synthesis", {"temperature": 0.2}, "test"))
    assert loader.render("synthesis", **STAGE_VARIABLES["synthesis"]).temperature == 0.2


def test_hypothesis_schema_fixes_the_estimand_orientation() -> None:
    schema = PromptLoader()._blocks["hypothesis_schema"]
    assert "exposure condition minus comparator condition" in schema
    assert "'retrieval reduces error rate' is '< 0'" in schema


def test_roles_keep_the_output_contract() -> None:
    loader = PromptLoader()
    for role in loader.role_names():
        user = loader.render_role(role, **ROLE_VARIABLES).user
        assert user.endswith('Return {"hypotheses": [ ... ]}')


@pytest.mark.parametrize("key", ["topic_init", "hypothesis_gen", "hypothesis_review"])
def test_dataset_placeholders_leave_the_literature_prompts_unchanged(key: str) -> None:
    """Without a dataset the placeholders render to nothing: the prompt equals the template with
    the placeholders deleted, which is the text these prompts had before dataset runs."""
    loader = PromptLoader()
    variables = {**STAGE_VARIABLES[key], **loader.dataset_variables(None)}
    rendered = loader.render(key, **variables)
    old = PromptLoader()
    for field in ("system", "user"):
        text = old._prompts[key][field]
        old._prompts[key][field] = text.replace("{{dataset_block}}", "").replace(
            "{{dataset_schema}}", ""
        )
    assert old.render(key, **variables) == rendered
    assert "DATASET" not in rendered.user and '"variables"' not in rendered.user


def test_dataset_prompts_show_the_block_and_state_the_variables_rule() -> None:
    loader = PromptLoader()
    shown = loader.dataset_variables("Dataset: Survey (10 rows)")
    topic = loader.render("topic_init", **{**STAGE_VARIABLES["topic_init"], **shown})
    assert "DATASET (the only variables you may use):\nDataset: Survey (10 rows)" in topic.user
    gen = loader.render("hypothesis_gen", **{**STAGE_VARIABLES["hypothesis_gen"], **shown})
    assert "Dataset: Survey (10 rows)" in gen.user
    # the schema text states every hard and soft rule that check_hypotheses enforces
    for rule in (
        '"variables": {"outcome": ["exact variable name"]',
        "copy every name exactly",
        "never share a name",
        "at least one name",
        "uses a variable of it",
        "Hard rules",
        "Soft rules",
    ):
        assert rule in gen.user, rule


def test_dataset_placeholders_leave_the_role_prompts_unchanged() -> None:
    loader = PromptLoader()
    variables = {**ROLE_VARIABLES, **loader.dataset_variables(None)}
    old = PromptLoader()
    for role in loader.role_names():
        old._roles[role]["user"] = (
            old._roles[role]["user"]
            .replace("{{dataset_block}}", "")
            .replace("{{dataset_schema}}", "")
        )
        assert old.render_role(role, **variables) == loader.render_role(role, **variables)
        assert "DATASET" not in loader.render_role(role, **variables).user


def test_every_prompt_that_writes_or_reviews_a_hypothesis_gets_the_dataset() -> None:
    """A perspective and the reviewer see the variables and the schema with ``variables``."""
    loader = PromptLoader()
    shown = loader.dataset_variables("Dataset: Survey (10 rows)")
    for role in loader.role_names():
        user = loader.render_role(role, **{**ROLE_VARIABLES, **shown}).user
        assert "Dataset: Survey (10 rows)" in user, role
        assert '"variables": {"outcome"' in user, role
    review = loader.render(
        "hypothesis_review",
        **{**STAGE_VARIABLES["hypothesis_review"], "dataset_block": shown["dataset_block"]},
    )
    assert "Dataset: Survey (10 rows)" in review.user


def test_dataset_rubric_replaces_the_relevance_scale_only_in_dataset_runs() -> None:
    """Live: the screen judged papers against a survey question itself and kept 0 of 315; a
    dataset run scores relevance by the question's constructs instead."""
    loader = PromptLoader()
    plain = loader.render("literature_screen", **STAGE_VARIABLES["literature_screen"])
    assert loader.dataset_rubric(None) == "" and "dataset run" not in plain.user
    rubric = loader.dataset_rubric("Dataset: Survey\n  outcome: job satisfaction")
    shown = loader.render(
        "literature_screen", **{**STAGE_VARIABLES["literature_screen"], "dataset_rubric": rubric}
    )
    assert "studies the same constructs" in shown.user
    assert "replaces the one above" in shown.user and "rejected under rule 3" in shown.user
    assert "Never reject a paper, and never lower its score" in shown.user
    assert "  outcome: job satisfaction\nquality_score" in shown.user
