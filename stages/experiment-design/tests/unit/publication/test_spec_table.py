"""The analysis specification table: written once into the plan, replaced on re-indexing, and
bound to the final plan bytes."""

import hashlib
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentIndex

from logos_experiment_design.config import RunConfig
from logos_experiment_design.publication.spec_table import VERDICT_RULE, with_spec_table
from logos_experiment_design.steps.common import index_plan
from tests.support.providers import ToolProvider
from tests.support.stores import store_for

PLAN = "# Plan\n\n## Experiment E1\ntext\n"


def row(**changes) -> dict:
    values = {
        "experiment_id": "A1",
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "outcome": ["satisfaction"],
        "exposure": ["group"],
        "covariates": ["rank"],
        "rows": "confirmation",
        "plan_section": "## Experiment E1",
        "role": "primary",
        "family": "mean_difference",
        "transforms": [{"kind": "collapse", "variables": ["rank"], "levels": ["a", "b"]}],
        "fallbacks": [{"when": "not_converged", "use": "rank_difference"}],
    }
    return values | changes


def index_of(*rows: dict) -> ExperimentIndex:
    return ExperimentIndex.model_validate({"plan_sha256": "0" * 64, "experiments": list(rows)})


def test_spec_table_is_appended_once_and_replaced_on_reindex():
    once = with_spec_table(PLAN, index_of(row()))
    twice = with_spec_table(once, index_of(row(family="rank_difference")))
    assert twice.count("## Analysis specification") == 1
    assert "rank_difference" in twice and "| mean_difference |" not in twice
    assert twice.startswith(PLAN)
    assert twice.count(VERDICT_RULE) == 1
    # the same index gives the same bytes
    assert with_spec_table(once, index_of(row())) == once


def test_the_table_lists_every_column_of_an_analysis_row():
    text = with_spec_table(PLAN, index_of(row()))
    header = next(line for line in text.splitlines() if line.startswith("| Analysis"))
    assert header.split(" | ")[0] == "| Analysis" and header.endswith("| Fallbacks |")
    line = next(line for line in text.splitlines() if line.startswith("| A1 "))
    head = "| H1 | primary | mean_difference | satisfaction | group | - | - | rank | confirmation |"
    assert head in line
    assert "collapse(rank; levels a, b)" in line and "not_converged -> rank_difference" in line


def test_the_table_shows_the_reference_and_event_levels():
    text = with_spec_table(PLAN, index_of(row(reference_level="office", event_level="remote")))
    line = next(line for line in text.splitlines() if line.startswith("| A1 "))
    assert "| group | office | remote | rank |" in line


def test_a_section_in_the_middle_is_replaced_and_the_rest_is_kept():
    plan = PLAN + "\n## Analysis specification\n\nold\n\n## Threats to validity\nKept.\n"
    text = with_spec_table(plan, index_of(row()))
    assert "old" not in text and text.count("## Analysis specification") == 1
    assert text.endswith("\n\n## Threats to validity\nKept.\n")


def test_without_analysis_rows_the_plan_is_unchanged():
    benchmark = row(type="base", role=None, family=None)
    assert with_spec_table(PLAN, index_of(benchmark)) == PLAN


def test_index_hash_names_the_stored_plan(tmp_path):
    store = store_for(tmp_path)
    store.update(role="analysis")
    store.write(1, "hypothesis.md", "## H1\nclaim\n")
    body = {"plan_sha256": "x", "experiments": [row()]}
    run = SimpleNamespace(
        store=store, llm=ToolProvider([("submit", body)]), cfg=RunConfig(), ctx=None
    )
    final = index_plan(run, 3, PLAN)
    index = ExperimentIndex.model_validate_json(store.read(3, "index.json"))
    assert "## Analysis specification" in final and final != PLAN
    assert index.plan_sha256 == hashlib.sha256(final.encode()).hexdigest()


def test_index_plan_leaves_a_benchmark_plan_untouched(tmp_path):
    store = store_for(tmp_path)
    store.write(1, "hypothesis.md", "## H1\nclaim\n")
    benchmark = {
        "plan_sha256": "x",
        "experiments": [row(type="base", role=None, family=None, plan_section="## Experiment E1")],
    }
    run = SimpleNamespace(
        store=store, llm=ToolProvider([("submit", benchmark)]), cfg=RunConfig(), ctx=None
    )
    assert index_plan(run, 3, PLAN) == PLAN


def test_spec_table_has_sesoi_column_and_three_zones():
    text = with_spec_table(
        PLAN, index_of(row(sesoi=0.2, sesoi_source="pilot study"), row(experiment_id="A2"))
    )
    header = next(line for line in text.splitlines() if line.startswith("| Analysis"))
    columns = [c.strip() for c in header.strip("|").split(" | ")]
    assert columns[columns.index("Alpha") + 1] == "SESOI"
    with_sesoi = next(line for line in text.splitlines() if line.startswith("| A1 "))
    without = next(line for line in text.splitlines() if line.startswith("| A2 "))
    assert "| 0.05 | 0.2 (pilot study) |" in with_sesoi and "| 0.05 | - |" in without
    for zone in ("Supported:", "Trivial:", "falsification zone is not supported"):
        assert zone in text


def test_an_agent_row_shows_its_method_and_metric_where_the_family_goes():
    agent = row(family=None, method="A trajectory model", metric="slope")
    table = with_spec_table(PLAN, index_of(agent))
    assert "| agent: A trajectory model (metric: slope) |" in table
