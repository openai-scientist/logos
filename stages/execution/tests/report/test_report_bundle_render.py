import json
import re

from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import EvidenceBundle, content_hash

from logos_execution.report.render import fmt, results_md
from tests.report import scenario
from tests.report import support as s

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\w])")


def bundle_numbers(bundle: EvidenceBundle) -> set[str]:
    found: set[str] = set()

    def walk(value):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int):
            found.add(str(value))
        elif isinstance(value, float):
            found.update({fmt(value), format(value, ".3g"), str(value)})
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(json.loads(bundle.model_dump_json(by_alias=True)))
    return found


def test_the_bundle_validates_and_fills_every_field():
    bundle, p = scenario.bundle()
    EvidenceBundle.model_validate(bundle.model_dump(by_alias=True, mode="json"))
    assert [r["experiment_id"] for r in bundle.confirmatory_results] == [
        "H1-main",
        "H2-main",
        "H3-main",
    ]
    assert [v["hypothesis_id"] for v in bundle.verdicts][:3] == ["H1", "H2", "H3"]
    assert set(bundle.grade) == {"H1", "H2", "H3"}
    assert bundle.grade["H1"] == p["grades"]["H1-main"]
    kinds = [r["kind"] for r in bundle.robustness]
    assert {"fork", "validation", "negative_control", "confounding_evalue", "post_hoc"} <= set(
        kinds
    )
    assert "missing_data" in kinds
    assert [c.claim_key for c in bundle.candidates] == [c.claim_key for c in p["candidates"]]
    assert len(bundle.tables_and_figures) == len(s.plan().figure_slots)
    assert bundle.replication_package["lock"]["id"] == s.lock().id
    assert bundle.replicator_report["all_equal"] is True
    assert bundle.envelope_log == [{"event": "unseal", "approved_by": "auto"}]
    assert bundle.tried_ledger[0]["procedure"] == "subgroup_scan"
    assert bundle.diagnostics == []


def test_pinned_holds_the_content_hashes_of_snapshot_plan_and_lock():
    bundle, _ = scenario.bundle()
    assert bundle.pinned == {
        s.snapshot().id: content_hash(s.snapshot()),
        s.plan().id: content_hash(s.plan()),
        s.lock().id: content_hash(s.lock()),
    }


def test_the_content_hash_is_stable_for_equal_inputs_and_changes_with_them():
    first, _ = scenario.bundle()
    second, _ = scenario.bundle()
    assert content_hash(first) == content_hash(second)
    third, _ = scenario.bundle(version=2)
    assert content_hash(third) != content_hash(first)


def test_every_number_in_the_report_is_a_number_of_the_bundle_or_the_plan():
    bundle, _ = scenario.bundle()
    plan = s.plan()
    text = results_md(bundle, plan)
    # the confidence level of the registry, printed in the interval headers; the margins and the
    # size of the family, which the plan fixed before any result
    margins = {fmt(h["decision_rule"].get("sesoi")) for h in plan.hypotheses}
    family = {fmt(len(plan.family_structure.get("order") or []))}
    allowed = bundle_numbers(bundle) | {f"{CI_LEVEL * 100:.0f}", "90"} | margins | family
    stray = [n for n in NUMBER.findall(text) if n not in allowed]
    assert stray == []
    assert NUMBER.findall(text)  # the check saw numbers


def test_sensitivity_checks_of_the_search_that_failed_are_stated_when_no_fork_ran():
    """S6: a robustness-stage node that failed or computed nothing is never reported as no
    attempt: the record names how many were tried and why they failed."""
    from logos_contract.tree import ResearchTree, TreeNode

    bundle, _ = scenario.bundle()
    nodes = [
        TreeNode(
            node_id=f"n{i}",
            stage="robust",
            kind="robustness",
            hypothesis_id="H1",
            status="buggy",
            reason_code="no_runner",
        )
        for i in range(3)
    ]
    kept = bundle.model_copy(
        update={
            "robustness": [],
            "research_tree": ResearchTree(nodes=nodes, counts={"tried": 3, "buggy": 3}),
        }
    )
    text = results_md(kept, s.plan())
    assert "no_runner x3" in text
    assert "no_runner" not in results_md(bundle.model_copy(update={"robustness": []}), s.plan())
