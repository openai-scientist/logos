"""The register carries what the designer freezes: metric packages, licenses and usage notes."""

import base64
from datetime import UTC, datetime

import httpx
import pytest

from logos_experiment_design.agents.resources.acquire import acquire
from logos_experiment_design.agents.resources.github import GitHubClient
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc
from logos_experiment_design.agents.resources.pypi import PyPIClient
from logos_experiment_design.agents.resources.step import render
from logos_experiment_design.agents.resources.validate import validate

NOW = datetime(2026, 10, 20, 1, 2, 3, tzinfo=UTC)
LINK = "https://github.com/facebookresearch/contriever"
README = f"""---
tags: []
---
# Contriever

See {LINK} for the code.

## Usage

Mean pooling over tokens:

```python
# not a heading
embeddings = mean_pool(outputs)
```

## License
Other text.
"""


def _model(**kwargs) -> Resource:
    base = {
        "resource_id": "baseline:contriever",
        "kind": "baseline",
        "name": "Contriever",
        "origin": "evidence_card",
        "hf_repo_id": "facebook/contriever",
    }
    return Resource(**{**base, **kwargs})


def _run(resource, info, readme, repo=None, license_file=None):
    def hub(request):
        if request.url.path.endswith("/README.md"):
            assert request.url.path == "/facebook/contriever/raw/abc/README.md"
            return httpx.Response(200, text=readme) if readme is not None else httpx.Response(404)
        return httpx.Response(200, json={"sha": "abc", **info})

    def gh(request):
        if request.url.path.endswith("/license"):
            return httpx.Response(200, json=license_file) if license_file else httpx.Response(404)
        assert request.url.path == "/repos/facebookresearch/contriever"
        return httpx.Response(200, json=repo or {"license": {"spdx_id": "CC-BY-NC-4.0"}})

    hf = HFClient(transport=httpx.MockTransport(hub))
    github = GitHubClient(transport=httpx.MockTransport(gh))
    try:
        return validate(acquire(resource, hf, lambda: NOW, github))
    finally:
        hf.close()
        github.close()


def test_metric_package_is_verified_on_pypi():
    body = {"info": {"name": "pytrec_eval", "version": "0.5", "license": "MIT"}}
    pypi = PyPIClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    hf = HFClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    metric = Resource(
        resource_id="metric:ndcg",
        kind="metric",
        name="nDCG@10",
        origin="evidence_card",
        package="pytrec_eval",
    )
    out = validate(acquire(metric, hf, lambda: NOW, pypi=pypi))
    assert (out.status, out.package, out.revision, out.license) == (
        "verified",
        "pytrec_eval",
        "0.5",
        "MIT",
    )
    doc = ResourcesDoc(resources=[out], minimums={}, shortfalls=[])
    assert "| 0.5 | MIT |" in render(doc)


def test_license_comes_from_the_single_linked_github_repo():
    out = _run(_model(), {}, README)
    assert out.license == "CC-BY-NC-4.0"
    assert "license taken from GitHub facebookresearch/contriever" in out.reasons


@pytest.mark.parametrize(
    "readme",
    ["# Contriever\nno links\n", f"{LINK}\nhttps://github.com/other/repo\n", None],
)
def test_no_single_github_link_leaves_the_license_unknown(readme):
    out = _run(_model(), {}, readme)
    assert out.license is None
    assert out.status == "verified"


def test_github_without_a_license_leaves_it_unknown():
    out = _run(_model(), {}, README, repo={"license": {"spdx_id": "NOASSERTION"}})
    assert out.license is None


def test_a_license_without_spdx_id_is_named_by_its_file():
    text = "Attribution-NonCommercial 4.0 International\n=====\nCreative Commons ..."
    out = _run(
        _model(),
        {},
        README,
        repo={"license": {"key": "other", "spdx_id": "NOASSERTION"}},
        license_file={"content": base64.b64encode(text.encode()).decode()},
    )
    assert out.license == "Attribution-NonCommercial 4.0 International"
    assert out.reasons[-1] == (
        "license taken from the LICENSE file of GitHub facebookresearch/contriever"
    )


def test_license_tag_is_used_before_the_readme():
    out = _run(_model(), {"cardData": None, "tags": ["pytorch", "license:apache-2.0"]}, README)
    assert out.license == "apache-2.0"
    assert not any("GitHub" in reason for reason in out.reasons)


def test_usage_excerpt_is_captured_ignoring_code_comments_and_rendered():
    out = _run(_model(), {}, README)
    assert out.usage == (
        "Mean pooling over tokens:\n\n```python\n# not a heading\n"
        "embeddings = mean_pool(outputs)\n```"
    )
    text = render(ResourcesDoc(resources=[out], minimums={}, shortfalls=[]))
    assert "## Usage notes\n\n### baseline:contriever (Contriever)\n\nMean pooling" in text


def test_usage_excerpt_is_capped():
    out = _run(_model(), {}, "## Usage\n" + "x" * 5000)
    assert out.usage == "x" * 2000
