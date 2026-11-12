"""The describe card is a whitelist, and every new hash field says whose value it is."""

import pytest
from pydantic import ValidationError

from logos_contract import (
    DatasetImport,
    DescribeCard,
    DescribeColumn,
    DescribeFile,
    DescribeTable,
    SnapshotManifest,
    SourceKind,
)
from logos_contract.artifacts.discovery import CandidateFile

CARD = {"source_kind": "zenodo", "as_of": "2026-11-11T00:00:00Z"}


def test_a_card_rejects_a_field_it_does_not_name():
    """The point of the whitelist: a source that starts returning something new fails loudly
    instead of carrying the new thing into the Platform."""
    with pytest.raises(ValidationError):
        DescribeCard(**CARD, sample_rows=[["secret-cell-value"]])


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (DescribeColumn, {"name": "age"}),
        (DescribeTable, {"name": "responses"}),
        (DescribeFile, {"filename": "survey.csv", "format": "csv"}),
        (
            SnapshotManifest,
            {
                "name": "snap",
                "resources": [
                    {
                        "name": "survey",
                        "path": "survey.csv",
                        "format": "csv",
                        "bytes": 1,
                        "hash": "sha256:" + "a" * 64,
                    }
                ],
                "source_kind": "zenodo",
                "checksum_state": "unverifiable",
                "as_of": "2026-11-11T00:00:00Z",
            },
        ),
        (
            SourceKind,
            {
                "key": "zenodo",
                "family": "repository",
                "runs_on": "platform",
                "needs_credential": False,
                "checksum": "md5",
            },
        ),
    ],
)
def test_every_nested_model_forbids_extras_too(model, data):
    """A leak would come through a nested model, so the rule cannot stop at the card."""
    model(**data)  # the data itself is valid
    with pytest.raises(ValidationError):
        model(**data, value_sample="leak")


def test_a_card_names_no_value_field():
    """No sample, no example row, no range: a reader of the card learns the shape of the data and
    never one of its cells."""
    banned = (
        "sample",
        "example",
        "value",
        "values",
        "data",
        "rows",
        "head",
        "preview",
        "min",
        "max",
        "mode",
        "top",
    )
    for model in (DescribeCard, DescribeColumn, DescribeTable, DescribeFile):
        for name in model.model_fields:
            assert name not in banned, f"{model.__name__}.{name} could carry a cell value"


def test_a_card_caps_the_text_a_source_wrote():
    with pytest.raises(ValidationError):
        DescribeCard(**CARD, description="x" * 10_000)


def test_an_unread_licence_is_unknown_rather_than_absent():
    assert DescribeCard(**CARD).licence_class == "unknown"


def test_a_manifest_carries_no_query_text():
    assert "query" not in SnapshotManifest.model_fields
    assert "query_digest" in SnapshotManifest.model_fields


def test_a_published_digest_reaches_the_platform_through_the_import():
    """The engine holds the digest on the candidate file it chose and POSTs a DatasetImport, so
    the import model has to carry it or the value stops at the engine."""
    assert "published_sha256" in CandidateFile.model_fields
    assert "published_sha256" in DatasetImport.model_fields


def test_no_new_hash_field_is_named_plainly_sha256():
    """Two hashes already exist with other meanings, so a third unqualified one would invite the
    wrong comparison."""
    for model in (CandidateFile, DescribeFile, SnapshotManifest):
        assert "sha256" not in model.model_fields


def test_a_digest_has_to_look_like_one():
    with pytest.raises(ValidationError):
        CandidateFile(url="u", filename="f.csv", format="csv", published_sha256="not-a-digest")


def test_an_ordinary_import_asks_for_no_licence_confirmation():
    """The confirmation defaults to off, so nothing existing has to start sending it."""
    assert DatasetImport.model_fields["licence_confirmed"].default is False
