"""A number's chain reaches the data only by the hash Dataset knows the version by."""

from management.workspace import research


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


def test_the_link_is_proven_by_the_hash_and_never_by_the_row_count():
    assert research._version_link(_made("clean"), {"version_rows": 10})[0] is True
    assert research._version_link(_made("other"), {"version_rows": 10})[0] is False
    proven, said = research._version_link(_made(None), {"version_rows": 10})
    assert proven is False and "does not prove it" in said["why"]
