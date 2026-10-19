"""Algorithm baselines with a software implementation are pinned from the PyPI JSON API."""

from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from logos_experiment_design.agents.resources.acquire import acquire
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.models import Resource
from logos_experiment_design.agents.resources.pypi import PyPIClient, parse_package
from logos_experiment_design.agents.resources.survey import survey
from logos_experiment_design.agents.resources.validate import check_minimums, validate
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack
from logos_experiment_design.workflow.plan_rules import unapproved_resources
from tests.support.providers import ToolProvider
from tests.unit.resources.test_survey_select import _store

NOW = datetime(2026, 10, 15, 1, 2, 3, tzinfo=UTC)
BODY = {
    "info": {
        "name": "rank-bm25",
        "version": "0.2.2",
        "license": "Apache-2.0",
        "package_url": "https://pypi.org/project/rank-bm25/",
        "project_urls": {"Homepage": "https://github.com/dorianbrown/rank_bm25"},
    }
}


def _baseline(package: str | None = "rank_bm25") -> Resource:
    return Resource(
        resource_id="baseline:bm25",
        kind="baseline",
        name="BM25",
        origin="evidence_card",
        package=package,
    )


def _index(*baselines: str):
    return SimpleNamespace(experiments=[SimpleNamespace(datasets=[], baselines=list(baselines))])


def _run(resource: Resource, handler) -> Resource:
    pypi = PyPIClient(transport=httpx.MockTransport(handler))
    hf = HFClient(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    try:
        return validate(acquire(resource, hf, lambda: NOW, pypi=pypi))
    finally:
        pypi.close()
        hf.close()


def test_package_spec_is_parsed_and_unsafe_names_are_refused():
    assert parse_package("rank_bm25") == ("rank_bm25", None)
    assert parse_package(" pyserini==0.44.0 ") == ("pyserini", "0.44.0")
    assert parse_package("../etc/passwd") is None
    assert parse_package("a b") is None
    assert parse_package(None) is None


def test_latest_version_license_and_url_are_recorded():
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json=BODY)

    out = _run(_baseline(), handler)
    assert paths == ["/pypi/rank_bm25/json"]
    assert (out.status, out.revision, out.license) == ("verified", "0.2.2", "Apache-2.0")
    assert out.source_url == "https://github.com/dorianbrown/rank_bm25"
    assert out.package == "rank-bm25"
    assert out.retrieved_at == "2026-10-15T01:02:03Z"


def test_a_named_version_is_looked_up_exactly():
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json=BODY)

    _run(_baseline("rank_bm25==0.2.2"), handler)
    assert paths == ["/pypi/rank_bm25/0.2.2/json"]


def test_unknown_package_is_not_found_with_a_needs_evidence_note():
    out = _run(_baseline("no-such-pkg"), lambda request: httpx.Response(404))
    assert out.status == "not_found"
    assert out.revision is None
    assert any("needs evidence" in reason for reason in out.reasons)


def test_network_failure_is_a_gap_never_a_crash():
    out = _run(_baseline(), lambda request: httpx.Response(503))
    assert out.status == "unknown"
    assert any("PyPI unavailable" in reason for reason in out.reasons)

    def boom(request):
        raise httpx.ConnectError("down")

    assert _run(_baseline(), boom).status == "unknown"


def test_a_verified_package_baseline_counts_toward_the_minimum():
    pack = load_pack(Profile(domain="ml"))
    out = _run(_baseline(), lambda request: httpx.Response(200, json=BODY))
    other = out.model_copy(update={"resource_id": "baseline:other"})
    assert not [s for s in check_minimums([out, other], pack) if "baseline" in s]


def test_the_plan_may_name_a_baseline_by_its_package():
    out = _run(_baseline(), lambda request: httpx.Response(200, json=BODY))
    assert unapproved_resources(_index("rank_bm25"), {"resources": [out.model_dump()]}) == []


def test_a_not_found_package_does_not_approve_the_baseline():
    out = _run(_baseline("no-such-pkg"), lambda request: httpx.Response(404))
    assert unapproved_resources(_index("BM25"), {"resources": [out.model_dump()]}) == ["BM25"]


def test_survey_carries_the_package_of_a_baseline_mention(tmp_path):
    plan = {
        "queries": [],
        "tasks": [],
        "mentions": [
            {"name": "BM25", "kind": "baseline", "package": "rank_bm25"},
            {"name": "SomeSet", "kind": "dataset", "package": "ignored"},
        ],
    }
    hf = HFClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[])))
    found = survey(
        _store(tmp_path),
        ToolProvider([("submit", plan)]),
        RunConfig(),
        load_pack(Profile(domain="ml")),
        hf,
        "Brief",
        "## H1\n",
        [],
    )
    by_name = {r.name: r for r in found}
    assert by_name["BM25"].package == "rank_bm25"
    assert by_name["SomeSet"].package is None
