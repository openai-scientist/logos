import hashlib
import json
from types import SimpleNamespace

import pytest
from logos_dataset.rebuild import table_from_bytes

from management.core.errors import APIError
from management.workspace.data import tables


@pytest.mark.asyncio
async def test_collection_uses_saved_roles_and_checks_integrity(monkeypatch):
    files = {"a": b"id,value\n1,5\n", "b": b"id,extra\n1,yes\n", "c": b"ignored"}
    resources = []
    for position, (name, role, key) in enumerate(
        (("a", "primary", None), ("b", "lookup", "id"), ("c", "aside", None))
    ):
        content = files[name]
        resources.append(
            SimpleNamespace(
                name=name,
                path=name + ".csv",
                format="csv",
                role=role,
                key=key,
                position=position,
                row_count=1,
                storage_key=name,
                sha256=hashlib.sha256(content).hexdigest(),
                md5=hashlib.md5(content).hexdigest(),
            )
        )
    descriptor = {
        "resources": [
            {
                "name": r.name,
                "path": r.path,
                "format": r.format,
                "sha256": r.sha256,
                "md5": r.md5,
                "logos:role": r.role,
                "logos:key": r.key,
            }
            for r in resources
        ]
    }
    raw = json.dumps(descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    files["descriptor"] = raw
    version = SimpleNamespace(
        id=1,
        layout="package",
        descriptor=descriptor,
        descriptor_key="descriptor",
        package_sha256=hashlib.sha256(raw).hexdigest(),
    )

    class Store:
        async def open(self, key):
            yield files[key]

    async def get_resources(db, version_id):
        return resources

    monkeypatch.setattr(tables, "package_resources", get_resources)
    data, report = await tables.collection_table(None, Store(), version)
    assert table_from_bytes(data).to_dict("records") == [{"id": 1, "value": 5, "extra": "yes"}]
    assert report["parts"][0]["matched_rows"] == 1
    files["b"] = b"altered"
    with pytest.raises(APIError, match="checksum"):
        await tables.collection_table(None, Store(), version)
