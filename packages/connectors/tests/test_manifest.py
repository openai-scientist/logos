"""The manifest is a Data Package, and it holds no query text."""

import hashlib
import json
from pathlib import Path

import pytest

from logos_connectors import manifest


def _built(**overrides):
    arguments = {
        "filename": "Survey Data 2024.csv",
        "path": Path("/snap/survey.csv"),
        "format": "csv",
        "size_bytes": 1024,
        "sha256": "a" * 64,
        "source_kind": "zenodo",
        "checksum_state": "verified",
        "title": "Workplace survey 2024",
        "record_id": "1234567",
        "source_url": "https://zenodo.org/records/1234567",
        "licence": "CC-BY-4.0",
        "licence_class": "attribution",
        "published_sha256": "a" * 64,
    }
    return manifest.build(**(arguments | overrides))


def test_it_carries_the_data_package_shape():
    built = _built()
    assert built.profile == "data-package"
    assert built.resources[0].path == "survey.csv"
    assert built.resources[0].size_bytes == 1024
    assert built.resources[0].hash == "sha256:" + "a" * 64
    assert built.licenses[0].name == "CC-BY-4.0"
    assert built.sources[0].path == "https://zenodo.org/records/1234567"


def test_a_resource_name_survives_a_filename_with_spaces_and_case():
    assert _built().name == "survey-data-2024"
    assert manifest.resource_name("....csv") == "resource"


def test_a_query_is_recorded_by_its_digest_only():
    """A query holds the values it filters on, and a filter value is a cell value by another
    name, so the text never reaches the manifest."""
    query = "SELECT * FROM patients WHERE national_id = '0123456789'"
    built = _built(query=query)
    written = built.model_dump_json()
    assert "0123456789" not in written
    assert "SELECT" not in written
    assert built.query_digest == manifest.query_digest(query)
    # The digest is stable, so two fetches of the same query are recognisable as such.
    assert manifest.query_digest(query) == manifest.query_digest(f"  {query}  ")


def test_it_is_written_beside_the_file_it_describes(tmp_path):
    data = tmp_path / "survey.csv"
    data.write_bytes(b"a,b\n1,2\n")
    written = manifest.write(_built(path=data), data)
    assert written.name == "datapackage.json"
    assert written.parent == tmp_path
    assert json.loads(written.read_text())["profile"] == "data-package"


def test_the_exported_json_uses_the_data_package_field_names():
    """``bytes`` and ``hash`` are what a Data Package reader looks for, so the export has to use
    those names rather than the Python ones."""
    resource = json.loads(_built().model_dump_json(by_alias=True, exclude_none=True))
    assert set(resource["resources"][0]) == {"name", "path", "format", "bytes", "hash"}


def test_a_real_data_package_reader_accepts_what_we_write(tmp_path):
    """The point of the Data Package shape is that tools nobody here wrote can read it. Asserting
    our own fields would prove only that we are consistent with ourselves."""
    frictionless = pytest.importorskip("frictionless")
    data = tmp_path / "survey.csv"
    data.write_bytes(b"name,note\nada,first\ngrace,second\n")
    built = _built(
        filename="survey.csv",
        path=data,
        size_bytes=data.stat().st_size,
        sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
    )
    report = frictionless.Package(str(manifest.write(built, data))).validate()
    assert report.valid, [error.message for error in report.errors]
