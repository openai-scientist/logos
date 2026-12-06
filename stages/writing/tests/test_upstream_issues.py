"""Writing never fixes the record: each issue it finds names the stage that made what it is about,
and the package lists them by stage for that stage to resolve."""

from __future__ import annotations

from logos_writing.steps.export import upstream_issues
from logos_writing.steps.intake import owner_stage

from .test_research_decisions import Ctx


def test_each_issue_names_the_stage_that_must_resolve_it():
    assert owner_stage("deferred_hypothesis") == "hypothesis"
    assert owner_stage("source_data_conflict") == "execution"
    assert owner_stage("source_quarantined") == "hypothesis"
    assert owner_stage("cite_only") is None


def test_the_package_lists_the_issues_by_stage():
    from logos_contract import InteractionMode

    from logos_writing.steps.common import INTAKE_ISSUES

    ctx = Ctx(InteractionMode.light)
    ctx.files[("intake", INTAKE_ISSUES)] = {
        "issues": [
            {"kind": "missing_item", "id": "seed", "why": "w", "stage": "execution"},
            {"kind": "cite_only", "id": "k", "why": "w"},
        ]
    }
    assert upstream_issues(ctx) == {
        "execution": [{"kind": "missing_item", "id": "seed", "why": "w"}]
    }
