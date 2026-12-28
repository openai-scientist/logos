"""The relations suggested for a package are kept until what they were read from changes."""

from types import SimpleNamespace
from uuid import uuid4

from management.datasets import relations as rel
from management.datasets.relations import (
    cached_relations,
    relations_cache_envelope,
)


def _fake_resource(**overrides):
    defaults = {
        "name": "main",
        "path": "resources/main.csv",
        "format": "csv",
        "mediatype": "text/csv",
        "bytes": 100,
        "sha256": "a" * 64,
        "md5": "b" * 32,
        "row_count": 10,
        "column_names": ["id", "x"],
        "schema_": {
            "fields": [{"name": "id", "type": "integer"}, {"name": "x", "type": "integer"}]
        },
        "role": "primary",
        "key": None,
        "position": 0,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_cached_relations_hits_across_role_changes_and_invalidates_on_input_changes(monkeypatch):
    version_id = uuid4()
    res_a = _fake_resource(name="main", sha256="1" * 64, role="primary", position=0)
    res_b = _fake_resource(
        name="lookup",
        sha256="2" * 64,
        role="lookup",
        key="id",
        position=1,
        column_names=["id", "y"],
    )
    suggestion = {"primary": "main", "resources": [], "stacks": [], "sampled": False}
    envelope = relations_cache_envelope(version_id, [res_a, res_b], suggestion)
    version = SimpleNamespace(id=version_id, relation_suggestions=envelope)

    assert cached_relations(version, [res_a, res_b]) == suggestion

    # Role, key, and position edits (PATCH) do not invalidate the suggestion cache.
    res_b.role = "aside"
    res_b.key = None
    res_b.position = 0
    res_a.position = 1
    assert cached_relations(version, [res_b, res_a]) == suggestion

    # Version mismatch invalidates.
    other_version = SimpleNamespace(id=uuid4(), relation_suggestions=envelope)
    assert cached_relations(other_version, [res_a, res_b]) is None

    # Changed resource content digest invalidates.
    changed_sha = _fake_resource(
        name="lookup", sha256="3" * 64, role="aside", position=1, column_names=["id", "y"]
    )
    assert cached_relations(version, [res_a, changed_sha]) is None

    # Changed sampling budget invalidates.
    monkeypatch.setattr(rel, "MAX_KEY_CELLS", 16)
    assert cached_relations(version, [res_a, res_b]) is None
