"""Unit tests for persisted relation suggestions, key spilling, and zero-store detail reads."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pandas as pd
import pytest

from management.datasets import relations as rel
from management.datasets.relations import (
    BoundedKeySet,
    KeyIndexPool,
    cached_relations,
    relations_cache_envelope,
)
from management.datasets.router import _package_view


class _NoReadStore:
    """Fake FileStore that fails if any method is touched during cached reads."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def open(self, key: str):
        self.calls.append(("open", key))
        raise AssertionError(f"FileStore.open should not be called: {key}")

    async def exists(self, key: str) -> bool:
        self.calls.append(("exists", key))
        raise AssertionError(f"FileStore.exists should not be called: {key}")

    async def put(self, key: str, chunks):
        self.calls.append(("put", key))
        raise AssertionError(f"FileStore.put should not be called: {key}")

    async def delete(self, key: str) -> None:
        self.calls.append(("delete", key))
        raise AssertionError(f"FileStore.delete should not be called: {key}")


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


def test_bounded_key_set_spills_to_sqlite_preserving_uniqueness_and_coverage():
    with KeyIndexPool(max_inmem_keys=3) as pool:
        unique_set = BoundedKeySet(pool)
        for value in ["1", "2", "3", "4", "5"]:
            unique_set.add(value)
        assert unique_set._values is None  # spilled to SQLite

        is_unique, coverage = unique_set.stats(False, pd.Series(["1", "5", "9"], dtype="string"))
        assert is_unique is True
        assert coverage == pytest.approx(2 / 3)

        num_unique, num_cov = unique_set.stats(True, pd.Series([1.0, 4.0, 9.0], dtype="Float64"))
        assert num_unique is True
        assert num_cov == pytest.approx(2 / 3)

        # Adding a numeric alias ("01") makes numeric mode non-unique while strings remain unique.
        alias_set = BoundedKeySet(pool)
        for value in ["1", "2", "3", "01"]:
            alias_set.add(value)
        assert alias_set.stats(False, pd.Series(["1", "01"], dtype="string")) == (True, 1.0)
        assert alias_set.stats(True, pd.Series([1.0, 2.0], dtype="Float64")) == (False, 1.0)

        dup_set = BoundedKeySet(pool)
        for value in ["a", "b", "c", "d", "a"]:
            dup_set.add(value)
        assert dup_set.stats(False, pd.Series(["a", "z"], dtype="string")) == (False, 0.5)


@pytest.mark.asyncio
async def test_package_view_uses_stored_combine_without_touching_file_store():
    from datetime import UTC, datetime

    stored_combine = {
        "status": "ok",
        "primary": {"label": "main", "rows": 10},
        "parts": [],
        "rows": 10,
        "columns": ["id", "x"],
    }
    version = SimpleNamespace(
        id=uuid4(),
        dataset_id=uuid4(),
        version_number=1,
        layout="package",
        descriptor={"resources": [{"name": "main"}]},
        package_sha256="c" * 64,
        original_filename="datapackage.json",
        name_suggestion=None,
        size_bytes=50,
        sha256="c" * 64,
        row_count=10,
        column_names=["id", "x"],
        source_type="upload",
        source_details=None,
        storage="platform",
        disclosure="standard",
        runner_id=None,
        created_by_user_id=uuid4(),
        created_at=datetime.now(UTC),
        kind="raw",
        parent_version_id=None,
        status="active",
        status_reason=None,
        recipe_sha256=None,
        output_sha256=None,
        checks_version=None,
        quality_label=None,
        combine_summary=stored_combine,
    )
    store = _NoReadStore()
    db = AsyncMock()
    resources = [_fake_resource()]

    view = await _package_view(db, store, version, resources=resources)

    assert view["combine"] == stored_combine
    assert len(view["resources"]) == 1
    assert view["resources"][0]["name"] == "main"
    assert store.calls == []
    db.commit.assert_not_called()
