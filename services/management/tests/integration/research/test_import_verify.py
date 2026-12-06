"""What an import is held to before anything is stored: the digest the repository published, and
the terms of the data.

A refusal here must leave no dataset, no version and no stored object, so every refusing test
asserts the absence rather than only the status code.
"""

import hashlib
from pathlib import Path

import httpx
import pytest
from logos_contract import DatasetImport, paths
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from tests.fakes.public_files import FakePublicFiles
from tests.helpers.research import open_pipeline

KEY = {"X-Service-Key": "test-service-key"}
CSV = b"id,score\n1,10\n2,20\n"
CSV_SHA256 = hashlib.sha256(CSV).hexdigest()
CSV_MD5 = hashlib.md5(CSV).hexdigest()  # noqa: S324 - the digest a repository publishes
#: The digest a repository publishes, by its field, with the file's own value and a wrong one.
DIGESTS = [
    ("published_sha256", CSV_SHA256, "b" * 64),
    ("published_md5", CSV_MD5, "b" * 32),
]
FILE_URL = "https://zenodo.org/records/1/files/scores.csv?download=1"


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


def _body(**more) -> dict:
    return (
        DatasetImport(
            source="zenodo",
            record_id="1",
            file_url=FILE_URL,
            filename="scores.csv",
            title="Exam scores 2020",
            license="cc-by-4.0",
            source_url="https://zenodo.org/records/1",
        ).model_dump()
        | more
    )


def _url(stage) -> str:
    base = paths.PLATFORM_ENGINE_RUN_BASE.format(engine_key=stage.engine_key, stage_run_id=stage.id)
    return "/api/v1" + base + paths.CALLBACK_DATASET_IMPORT


def _serve(harness, content: bytes = CSV) -> FakePublicFiles:
    files = FakePublicFiles(lambda request: httpx.Response(200, content=content))
    harness.app.state.public_download_transport = files.transport
    return files


async def _post(harness, stage, **more) -> httpx.Response:
    async with harness.client() as client:
        return await client.post(_url(stage), json=_body(**more), headers=KEY)


def _stored_files(harness) -> list[str]:
    """Every file the Platform's own storage holds. A refusal that left bytes behind would be a
    copy of data nobody agreed to keep, which no row in the database would reveal."""
    root = Path(harness.settings.storage_local_root)
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


async def _nothing_was_created(db, run, harness=None) -> None:
    await db.refresh(run)
    assert run.dataset_version_id is None
    assert (await db.scalars(select(Dataset.id))).all() == []
    assert (await db.scalars(select(DatasetVersion.id))).all() == []
    if harness is not None:
        assert _stored_files(harness) == []


async def _version(db):
    return await db.scalar(select(DatasetVersion))


# --- the digest the repository published ------------------------------------------------------


@pytest.mark.parametrize(("field", "right", "wrong"), DIGESTS)
async def test_a_matching_digest_is_recorded_as_verified(pipeline, field, right, wrong):
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage, **{field: right})

    assert response.status_code == 200, response.text
    version = await _version(db)
    assert version.source_details["checksum_state"] == "verified"
    assert version.source_details[field] == right


@pytest.mark.parametrize(("field", "right", "wrong"), DIGESTS)
async def test_a_disagreeing_digest_stores_nothing_at_all(pipeline, field, right, wrong):
    harness, db, run, stage, _ = pipeline
    files = _serve(harness)

    response = await _post(harness, stage, **{field: wrong})

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_CHECKSUM_MISMATCH"
    assert len(files.requests) == 1  # the file was fetched, then thrown away
    await _nothing_was_created(db, run, harness)


async def test_a_repository_publishing_no_digest_imports_and_says_so(pipeline):
    """Most repositories publish nothing to compare against. Their data is still usable, so the
    state is recorded rather than the import refused."""
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage)

    assert response.status_code == 200, response.text
    assert (await _version(db)).source_details["checksum_state"] == "unverifiable"


async def test_the_published_digest_and_the_stored_object_digest_stay_apart(pipeline):
    """They answer different questions: one is what the repository says the file is, the other is
    the identity of what this Platform stored."""
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    await _post(harness, stage, published_sha256=CSV_SHA256)

    version = await _version(db)
    assert version.sha256 == CSV_SHA256  # a CSV is stored as it arrived, so here they agree
    assert version.source_details["published_sha256"] == CSV_SHA256
    assert "published_sha256" not in {column.name for column in version.__table__.columns}


async def test_a_workbook_is_verified_against_the_bytes_that_arrived(pipeline):
    """An Excel workbook is stored as the CSV of its first sheet, so the stored object's own hash
    describes converted content and could never equal what the repository published. The digest
    therefore has to be taken while the download streams, not from the stored file."""
    harness, db, run, stage, _ = pipeline
    workbook = _xlsx()
    _serve(harness, workbook)

    response = await _post(
        harness,
        stage,
        filename="scores.xlsx",
        published_sha256=hashlib.sha256(workbook).hexdigest(),
    )

    assert response.status_code == 200, response.text
    version = await _version(db)
    assert version.source_details["checksum_state"] == "verified"
    # Proof the two are genuinely different values, so the test would catch a hash of the stored
    # object being compared by mistake.
    assert version.sha256 != version.source_details["published_sha256"]


def _xlsx() -> bytes:
    """The smallest real workbook: one sheet, the same two rows as the CSV."""
    from io import BytesIO

    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    for row in (["id", "score"], [1, 10], [2, 20]):
        sheet.append(row)
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


# --- the terms of the data --------------------------------------------------------------------


async def test_terms_that_forbid_redistribution_are_refused_before_anything_is_fetched(pipeline):
    harness, db, run, stage, _ = pipeline
    files = _serve(harness)

    response = await _post(harness, stage, license="CC-BY-NC-4.0")

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_LICENCE_NOT_REDISTRIBUTABLE"
    assert files.requests == []  # refused before the download, so it costs nothing
    await _nothing_was_created(db, run, harness)


async def test_that_refusal_holds_even_when_the_request_says_it_is_confirmed(pipeline):
    """The asymmetry, asserted from the side that would be tempting to make consistent. A
    confirmation asserts a fact about unrecorded terms; there is no fact left to assert about terms
    that already forbid this, and the researcher cannot waive someone else's terms. A later change
    making both classes overridable fails here rather than in production."""
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage, license="CC-BY-NC-4.0", licence_confirmed=True)

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_LICENCE_NOT_REDISTRIBUTABLE"
    await _nothing_was_created(db, run, harness)


async def test_a_refusal_says_where_the_work_can_continue(pipeline):
    """A dead end with no next step is how someone is pushed into looking for a workaround."""
    harness, _, _, stage, _ = pipeline
    _serve(harness)

    forbidden = await _post(harness, stage, license="CC-BY-NC-4.0")
    unrecorded = await _post(harness, stage, license=None)

    for response in (forbidden, unrecorded):
        assert "local runner" in response.json()["message"]


async def test_unrecorded_terms_are_refused_until_the_researcher_confirms_them(pipeline):
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage, license="Licence of the Institute of Things")

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_LICENCE_UNCONFIRMED"
    await _nothing_was_created(db, run, harness)


async def test_an_absent_confirmation_counts_as_no_confirmation(pipeline):
    """Omitting the field is not consent. A caller that never heard of the gate is refused rather
    than waved through."""
    harness, db, run, stage, _ = pipeline
    _serve(harness)
    body = _body(license=None)
    del body["licence_confirmed"]

    async with harness.client() as client:
        response = await client.post(_url(stage), json=body, headers=KEY)

    assert response.status_code == 422
    assert response.json()["code"] == "IMPORT_LICENCE_UNCONFIRMED"
    await _nothing_was_created(db, run, harness)


async def test_a_confirmation_admits_the_dataset_and_is_recorded_against_it(pipeline):
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage, license=None, licence_confirmed=True)

    assert response.status_code == 200, response.text
    details = (await _version(db)).source_details
    assert details["licence_class"] == "unknown"
    assert details["licence_confirmed_by"] == str(run.created_by_user_id)
    assert details["licence_confirmed_at"]


async def test_redistributable_terms_are_never_asked_about_a_confirmation(pipeline):
    harness, db, run, stage, _ = pipeline
    _serve(harness)

    response = await _post(harness, stage, license="CC0-1.0")

    assert response.status_code == 200, response.text
    details = (await _version(db)).source_details
    assert details["licence_class"] == "open"
    # Nothing was confirmed because there was nothing to confirm.
    assert "licence_confirmed_by" not in details
