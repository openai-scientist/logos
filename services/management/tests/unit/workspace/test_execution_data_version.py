"""A number's chain reaches the data only by the hash Dataset knows the version by."""

from types import SimpleNamespace

from management.workspace import research
from management.workspace.execution.service import data_versions


def _plan(source):
    return SimpleNamespace(
        data=SimpleNamespace(
            clean_version_id="v1",
            clean_sha256="published",
            source_clean_sha256=source,
            data_version_id="original",
        )
    )


def _made(read):
    return {
        "execution": {"overview": {"headline": {"data_version": read}}},
        "data": {
            "overview": {
                "headline": {"rows": 10},
                "comparisons": {"clean_versions": [{"id": "c1", "tier2_sha256": "clean"}]},
            }
        },
    }


def test_the_version_read_is_named_by_datasets_own_hash_once():
    found = data_versions([_plan("clean"), _plan("clean")])
    assert [v["dataset_sha256"] for v in found] == ["clean"]
    assert data_versions([_plan(None)])[0]["dataset_sha256"] == "published"


def test_the_link_is_proven_by_the_hash_and_never_by_the_row_count():
    assert research._version_link(_made("clean"), {"version_rows": 10})[0] is True
    assert research._version_link(_made("other"), {"version_rows": 10})[0] is False
    proven, said = research._version_link(_made(None), {"version_rows": 10})
    assert proven is False and "does not prove it" in said["why"]
