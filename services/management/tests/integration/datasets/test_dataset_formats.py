import hashlib
import io
import zipfile

import pandas as pd
import pyreadstat
import pytest
from logos_contract.data_content import content_sha256_of_stream
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from tests.helpers.datasets import save, stored_files, upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, code, create_project

FRAME = pd.DataFrame({"age": [21, 34, 29], "score": [1.5, 2.5, 3.5]})
CSV3 = b"a,b\n1,2\n3,4\n5,6\n"


def statistical(writer, suffix: str, tmp_path) -> bytes:
    path = tmp_path / f"t{suffix}"
    writer(FRAME, str(path), column_labels=["Age in years", "Score"])
    return path.read_bytes()


def zipped(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


async def uploaded(harness: Harness, content: bytes, filename: str, types=None):
    async with harness.client() as client:
        session = await login(harness, client, uid="o", email="o@example.com")
        pid = (await create_project(client, session))["id"]
        if types is not None:
            await save(client, session, pid, "data", types=types)
        return await upload_dataset(client, session, pid, content=content, filename=filename)


@pytest.mark.parametrize(
    ("writer", "suffix"), [(pyreadstat.write_sav, ".sav"), (pyreadstat.write_dta, ".dta")]
)
async def test_statistical_file_is_stored_as_uploaded(harness: Harness, tmp_path, writer, suffix):
    content = statistical(writer, suffix, tmp_path)
    response = await uploaded(harness, content, "survey" + suffix.upper())
    assert response.status_code == 201, response.text
    version = response.json()["data"]["latest_version"]
    assert version["row_count"] == 3
    assert version["column_names"] == ["age", "score"]
    assert version["sha256"] == hashlib.sha256(content).hexdigest()
    stored = [path for path in stored_files(tmp_path) if path.name.startswith("original")]
    assert [path.name for path in stored] == ["original" + suffix]
    assert stored[0].read_bytes() == content


async def test_tsv_is_counted_with_tabs(harness: Harness, tmp_path):
    response = await uploaded(harness, b"a\tb\n1\t2\n3\t4\n", "t.tsv")
    assert response.status_code == 201, response.text
    version = response.json()["data"]["latest_version"]
    assert (version["row_count"], version["column_names"]) == (2, ["a", "b"])
    assert stored_files(tmp_path)[0].name == "original.tsv"


async def test_unreadable_statistical_file_is_refused(harness: Harness, tmp_path):
    response = await uploaded(harness, b"not an spss file", "x.sav")
    assert code(response) == (422, "INVALID_DATASET")
    assert stored_files(tmp_path) == []


async def test_zip_takes_shape_from_its_data_member(harness: Harness, tmp_path):
    content = zipped({"codebook.csv": b"x,y\n1,2\n", "data.csv": CSV3})
    response = await uploaded(harness, content, "bundle.zip")
    assert response.status_code == 201, response.text
    version = response.json()["data"]["latest_version"]
    assert (version["row_count"], version["column_names"]) == (3, ["a", "b"])
    (stored,) = stored_files(tmp_path)
    assert stored.name == "original.zip" and stored.read_bytes() == content


@pytest.mark.parametrize(
    "members",
    [
        {"notes.txt": b"hello"},
        {"../x.csv": CSV3},
        {f"f{i}.csv": CSV3 for i in range(21)},
    ],
    ids=["no-data-member", "path-escape", "too-many-members"],
)
async def test_zip_refusals(harness: Harness, tmp_path, members):
    response = await uploaded(harness, zipped(members), "bundle.zip")
    assert code(response) == (422, "INVALID_DATASET")
    assert stored_files(tmp_path) == []


async def test_file_type_setting_covers_new_formats(harness: Harness, tmp_path):
    content = statistical(pyreadstat.write_sav, ".sav", tmp_path)
    refused = await uploaded(harness, content, "s.sav", types=["CSV"])
    assert code(refused) == (422, "DATASET_FILE_TYPE_NOT_ALLOWED")
    zip_refused = await uploaded(harness, zipped({"d.csv": CSV3}), "z.zip", types=["Stata"])
    assert code(zip_refused) == (422, "DATASET_FILE_TYPE_NOT_ALLOWED")


async def test_unknown_extension_lists_accepted_ones(harness: Harness):
    response = await uploaded(harness, b"x", "a.parquet")
    assert response.status_code == 415
    assert ".dta" in response.json()["message"] and ".zip" in response.json()["message"]


async def test_user_download_uses_the_file_media_type(harness: Harness, tmp_path):
    content = statistical(pyreadstat.write_dta, ".dta", tmp_path)
    async with harness.client() as client:
        session = await login(harness, client, uid="o", email="o@example.com")
        pid = (await create_project(client, session))["id"]
        dataset = (
            await upload_dataset(client, session, pid, content=content, filename="s.dta")
        ).json()["data"]
        version = dataset["latest_version"]
        url = f"{PROJECTS}/{pid}/datasets/{dataset['id']}/versions/{version['id']}/download"
        download = await client.get(url)
        assert download.content == content
        assert download.headers["content-type"] == "application/x-stata-dta"
        assert "s.dta" in download.headers["content-disposition"]


async def test_an_uploaded_csv_stores_the_content_hash_and_a_workbook_or_archive_none(
    harness: Harness, tmp_path
):
    response = await uploaded(harness, CSV3, "t.csv")
    assert response.status_code == 201, response.text
    async with harness.factory() as db:
        (version,) = (await db.scalars(select(DatasetVersion))).all()
    assert version.content_sha256 == content_sha256_of_stream(io.BytesIO(CSV3), "t.csv")
    assert version.content_sha256 != version.sha256
    assert content_sha256_of_stream(io.BytesIO(CSV3), "t.zip") is None
