"""Role detection, ground and the prompts of the data role "analysis"."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_engine import StepError, TokenBudget, UsageMeter

from logos_experiment_design.agents.prompts import prompt
from logos_experiment_design.config import ExperimentDesignSettings
from logos_experiment_design.contracts import Profile
from logos_experiment_design.data_card import DATA_CARD_SOURCE, brief_text, read_card, render_card
from logos_experiment_design.engine import build_spec
from logos_experiment_design.packs import load_pack
from logos_experiment_design.steps import ground, understand
from logos_experiment_design.workflow.plan_rules import uncovered_validity_lenses
from logos_experiment_design.workspace import Workspaces
from tests.support.data_card import card_body, make_card
from tests.support.stores import store_for
from tests.unit.steps.test_inputs import HYPOTHESES, _ctx

BRIEF = {
    "data_card_sha256": "b" * 64,
    "questions": [
        {
            "id": "Q1",
            "text": "Is satisfaction different between office and remote staff?",
            "variables": ["satisfaction", "group"],
            "rationale": "Both variables are complete.",
        }
    ],
    "chosen": {
        "question_id": "Q1",
        "text": "Is satisfaction different between office and remote staff?",
        "source": "proposed",
    },
}
WITH_CARD = [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (DATASET_DATA_CARD, card_body())]


def run_ctx(tmp_path, documents):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx = _ctx(tmp_path, documents)
    ctx.run_id = "run-1"
    ctx.settings = ExperimentDesignSettings()
    ctx.limits = SimpleNamespace(max_auto_revisions=2)
    ctx.budget = TokenBudget(100_000, name="stage")
    ctx.usage = UsageMeter()
    ctx.profile = Profile()
    return ctx


def open_run(tmp_path, documents):
    ctx = run_ctx(tmp_path / "in", documents)
    return ctx, Workspaces(tmp_path / "ws").open(ctx, create=True, listen=False)


def test_a_data_card_makes_the_role_analysis_and_adds_the_card_as_a_source(tmp_path):
    _, run = open_run(tmp_path, WITH_CARD)
    assert run.store.state.role == "analysis"
    assert run.store.sources()[DATA_CARD_SOURCE].replace(chr(13), "") == render_card(make_card())
    # the validators read the typed card from the workspace
    assert (run.store.path / "data_card.json").is_file()


def test_the_card_source_details_only_the_variables_the_hypotheses_name(tmp_path):
    """A survey of 172 columns put the whole card in every design prompt and spent the
    specialist's token ceiling in three turns; other variables now take one line each."""
    named = {
        "hypotheses": [
            {
                "id": "H1",
                "statement": "Remote staff are more satisfied",
                "variables": {"outcome": ["satisfaction"], "exposure": ["group"]},
                "prediction": "> 0",
                "falsify": {"text": "No gain", "zone": [None, 0], "unit": "points"},
            }
        ]
    }
    _, run = open_run(tmp_path, [(HYPOTHESIS_HYPOTHESES, named), (DATASET_DATA_CARD, card_body())])
    text = run.store.sources()[DATA_CARD_SOURCE]
    assert "### satisfaction" in text and "### group" in text and "### contract" not in text
    assert "## Other variables" in text and "- contract: " in text
    assert "permanent: 70" not in text  # levels of an unnamed variable stay out
    full = render_card(make_card())
    assert full.count("### ") == len(make_card().variables)


def test_without_a_data_card_the_role_is_benchmark(tmp_path):
    _, run = open_run(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)])
    assert run.store.state.role == "benchmark"
    assert DATA_CARD_SOURCE not in run.store.sources()
    assert not (run.store.path / "data_card.json").exists()


def test_a_malformed_data_card_is_a_validation_error(tmp_path):
    bad = card_body() | {"n_columns": 99}
    ctx = run_ctx(tmp_path / "in", [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (DATASET_DATA_CARD, bad)])
    with pytest.raises(StepError) as raised:
        read_card(ctx)
    assert raised.value.code == "VALIDATION_ERROR"
    with pytest.raises(StepError):
        Workspaces(tmp_path / "ws").open(ctx, create=True, listen=False)


def test_the_brief_adds_its_chosen_question_to_the_hypothesis_source(tmp_path):
    _, run = open_run(tmp_path, [*WITH_CARD, (DATASET_BRIEF, BRIEF)])
    text = run.store.read(1, "hypothesis.md")
    assert "Chosen question Q1" in text and "Variables: satisfaction, group" in text
    assert "Objective" not in text and "superseded" not in text


def test_a_brief_without_a_chosen_question_adds_nothing(tmp_path):
    ctx = run_ctx(tmp_path, [*WITH_CARD, (DATASET_BRIEF, {**BRIEF, "chosen": None})])
    assert brief_text(ctx) == ""


def test_a_malformed_brief_is_skipped(tmp_path):
    _, run = open_run(tmp_path, [*WITH_CARD, (DATASET_BRIEF, {"objective": "short"})])
    assert "Dataset brief" not in run.store.read(1, "hypothesis.md")


def test_the_rendered_card_shows_the_facts_the_plan_may_quote():
    text = render_card(make_card())
    assert "survey.csv" in text and "a" * 64 in text and "CC-BY-4.0" in text
    assert "42 exploration rows" in text and "42 confirmation rows" in text
    assert "llm saw rows none: variable descriptions" in text
    assert "n_valid: 80; n_missing: 4" in text
    assert "casual: <min_cell" in text and "Missing codes: NA" in text
    assert "permanent: 70" in text and "Measure: ordinal; kind: single" in text


def test_ground_in_the_analysis_role_never_calls_the_hub(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("no Hub, scout or survey call in the analysis role")

    for name in ("HFClient", "GitHubClient", "ZenodoClient", "PyPIClient", "run_resources"):
        monkeypatch.setattr(ground, name, boom)
    _, run = open_run(tmp_path, WITH_CARD)
    result = ground._body(run)
    doc = json.loads(result.outputs["resources.json"])
    (resource,) = doc["resources"]
    assert resource["resource_id"] == "D1" and resource["kind"] == "dataset"
    assert resource["name"] == "Remote work survey" and resource["origin"] == "researcher"
    assert resource["sha256"] == "a" * 64 and resource["size_bytes"] == 4096
    assert resource["license"] == "CC-BY-4.0" and resource["status"] == "verified"
    assert resource["hypothesis_ids"] == ["H1", "H2"]
    assert doc["minimums"] == {"benchmark": 0, "baseline": 0} and doc["shortfalls"] == []
    assert "D1" in result.outputs["resources.md"]


def test_the_resources_gate_opens_only_in_the_benchmark_role(tmp_path):
    gate = next(g for g in build_spec(tmp_path).gates if g.key == "resources_review")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = _ctx(tmp_path / "a", [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)])
    card = _ctx(tmp_path / "b", WITH_CARD)
    plain.exists = card.exists = lambda step, name: True
    assert gate.when(plain) is True
    assert gate.when(card) is False


def test_understand_does_not_infer_a_research_type_in_the_analysis_role(tmp_path):
    class NoModel:
        def __getattr__(self, name):
            raise AssertionError("the research type must not be inferred")

    store = store_for(tmp_path)
    store.update(role="analysis", profile=Profile())
    understand._infer_profile(SimpleNamespace(store=store, llm=NoModel(), cfg=None), None)


# sha256 of the benchmark indexer prompt before the analysis role existed
INDEXER_SHA256 = "28bf4e0b1726b04c3268a6a5f86af5c477fa095fff42638832395f6190294def"


def test_the_benchmark_indexer_prompt_is_unchanged():
    text = prompt("indexer")
    assert hashlib.sha256(text.encode()).hexdigest() == INDEXER_SHA256
    assert prompt("indexer", analysis=False) == text


def test_the_analysis_prompts_drop_the_benchmark_demands():
    pack = load_pack(None, role="analysis")
    indexer = prompt("indexer", analysis=True)
    assert indexer.startswith(prompt("indexer")) and "type 'analysis'" in indexer
    assert "set reference_level to the level the effect is measured against" in indexer
    assert "Copy level values exactly as the data card lists them." in indexer
    for role in ("design", "methodologist", "skeptic", "final_check"):
        text = prompt(role, pack)
        assert "four validity lenses" not in text
        assert "(benchmark choice, data leakage, metric validity" not in text
    assert "confounding, selection and non-response, measurement validity" in prompt("design", pack)
    assert "five threats" in prompt("skeptic", pack)
    assert "Write a statistical analysis plan for the dataset D1" in prompt("design", pack)
    # the benchmark prompts keep their lenses
    assert "four validity lenses" in prompt("skeptic", load_pack(Profile(domain="ml")))


def test_the_analysis_indexer_states_the_bounds_the_index_schema_enforces():
    indexer = prompt("indexer", analysis=True)
    assert "a number above 0 and below 1" in indexer  # alpha
    assert "as a positive number without its sign" in indexer  # sesoi
    assert "fallbacks, at most three" in indexer
    assert "When no family in this list fits the analysis, leave family empty" in indexer


def test_the_five_threats_are_checked_in_the_analysis_role():
    plan = "# P\n\n## Threats to validity\nConfounding and measurement are discussed."
    assert uncovered_validity_lenses(plan, analysis=True) == [
        "selection and non-response",
        "small cells",
        "selective reporting",
    ]
    full = plan + " Selection bias, small cells merged, post-hoc choices avoided."
    assert uncovered_validity_lenses(full, analysis=True) == []
    assert uncovered_validity_lenses(full)[0] == "benchmark choice"


def test_the_rendered_card_shows_the_researchers_decisions_and_blank_meanings():
    body = card_body()
    body["variables"][0]["blank_means"] = "0"
    decision = {
        "question": "Does a blank satisfaction mean zero?",
        "variables": ["satisfaction"],
        "option": "zero",
        "label": "Blank = 0",
        "by": "researcher",
    }
    text = render_card(make_card(variables=body["variables"], decisions=[decision]))
    assert "## Decisions" in text
    assert "Does a blank satisfaction mean zero? → Blank = 0 (by researcher" in text
    assert "A blank answer means 0 (not missing)" in text
    assert "## Decisions" not in render_card(make_card())
