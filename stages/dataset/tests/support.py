"""Helpers that tests of several files share."""

import hashlib

from logos_contract.artifacts import DataSource

from tests.fakes import case_params


def dataset_params(content: bytes, **extra) -> dict:
    return {
        **case_params(),
        "dataset": {
            "original_filename": "so.zip",
            "name": "SO survey",
            "description": "A survey of developers.",
            "dataset_version_id": "dv-1",
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        },
        **extra,
    }


def published(h, schema_id: str) -> bytes:
    """The last upload of this schema: a gate uploads its drafts earlier."""
    return [c for m, c in h.platform.artifacts.values() if m.schema_id == schema_id][-1]


def source_frame():
    return DataSource(filename="t.csv", format="csv", sha256="0" * 64)
