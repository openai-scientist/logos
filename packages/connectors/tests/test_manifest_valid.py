"""Every kind the registry offers writes a manifest that a Data Package reader accepts.

The list is taken from the registry rather than written out, so a kind added later is held to this
without anyone remembering to add it. A kind that writes a manifest nothing else can read fails
here, which is the point: the manifest is how a snapshot explains itself to tools nobody here
wrote, long after the run that made it.
"""

import hashlib
from datetime import UTC, datetime

import pytest
from fake_repositories import BODY, RECORD_ID, source_for
from logos_contract.connectors import SnapshotManifest
from pydantic import ValidationError

from logos_connectors import manifest
from logos_connectors.kinds import RecordRef
from logos_connectors.registry import KINDS

frictionless = pytest.importorskip("frictionless")

ROWS = b"name,note\nada,one\ngrace,two\n"
NOW = datetime(2026, 11, 11, tzinfo=UTC)


def _validate(path) -> None:
    report = frictionless.Package(str(path)).validate()
    assert report.valid, report.flatten(["rowNumber", "fieldNumber", "type", "note"])


@pytest.mark.parametrize("key", sorted(KINDS))
def test_a_manifest_of_every_registered_kind_validates(key, tmp_path):
    """Built straight from the kind, so a kind with no implementation yet is still covered: the
    manifest shape is the core's, not each connector's."""
    data = tmp_path / "snapshot.csv"
    data.write_bytes(ROWS)
    built = manifest.build(
        filename="snapshot.csv",
        path=data,
        format="csv",
        size_bytes=len(ROWS),
        sha256=hashlib.sha256(ROWS).hexdigest(),
        source_kind=key,
        checksum_state="unverifiable",
        title=f"A snapshot from {key}",
        record_id="r1",
        licence="CC-BY-4.0",
        licence_class="attribution",
    )
    assert built.source_kind == key
    _validate(manifest.write(built, data))


@pytest.mark.parametrize("key", sorted(RECORD_ID))
async def test_the_manifest_a_real_fetch_leaves_behind_validates(key, tmp_path):
    """Not a manifest built for the test: the one the connector itself wrote beside the file it
    had just stored."""
    destination = tmp_path / "wages.csv"
    async with source_for(key).fetch(RecordRef(record_id=RECORD_ID[key]), destination):
        pass
    assert destination.read_bytes() == BODY
    _validate(tmp_path / "datapackage.json")


def test_a_manifest_pointing_at_a_file_that_is_not_there_is_refused(tmp_path):
    """The control. It is deliberately a missing file rather than an empty package, because an
    empty package validates: a reader with nothing to read reports nothing wrong, so a manifest
    naming no resource would have made every assertion above pass for the wrong reason."""
    broken = tmp_path / "datapackage.json"
    broken.write_text(
        '{"profile": "data-package", "name": "x", "resources":'
        ' [{"name": "gone", "path": "gone.csv", "format": "csv"}]}'
    )
    report = frictionless.Package(str(broken)).validate()
    assert not report.valid


def test_an_empty_package_validates_which_is_why_the_contract_requires_a_resource(tmp_path):
    """Recorded so the reason the manifest model demands at least one resource is not lost: a
    manifest with none would pass validation and prove nothing about the snapshot."""
    empty = tmp_path / "datapackage.json"
    empty.write_text('{"profile": "data-package", "name": "x", "resources": []}')
    assert frictionless.Package(str(empty)).validate().valid
    with pytest.raises(ValidationError):
        SnapshotManifest(name="x", resources=[], checksum_state="unverifiable", as_of=NOW)
