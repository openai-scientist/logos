"""The columns the Platform stores for a delimited text upload are the columns of its delimiter
(``logos_dataset.layers.delimiter_of``), the one the Intake reads the file with."""

import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, create_project

COLUMNS = ["Study_Hours", "Sleep_Hours", "Exam_Score"]
BOM = b"\xef\xbb\xbf"


@pytest.mark.parametrize(
    ("filename", "content", "columns"),
    [
        ("scores.csv", b"Study_Hours,Sleep_Hours,Exam_Score\n3,7,70\n5,6,81\n", COLUMNS),
        # Many repositories publish semicolon files under .csv (a decimal comma is a cell's text).
        ("scores.csv", b"Study_Hours;Sleep_Hours;Exam_Score\n3,5;7;70\n5;6;81\n", COLUMNS),
        ("scores.csv", BOM + b"Study_Hours;Sleep_Hours;Exam_Score\n3;7;70\n5;6;81\n", COLUMNS),
        (
            "scores.csv",
            "Tên;Tuổi;Điểm\r\nAn;7,5;70,1\r\nBình;6,5;81,2\r\n".encode("utf-16"),
            ["Tên", "Tuổi", "Điểm"],
        ),
        ("scores.tsv", b"Study_Hours\tSleep_Hours\tExam_Score\n3\t7\t70\n5\t6\t81\n", COLUMNS),
        # A tie is a comma: one semicolon inside a name does not split it.
        ("scores.csv", b"hours;week,score\n3,70\n5,81\n", ["hours;week", "score"]),
    ],
)
@pytest.mark.asyncio
async def test_an_upload_is_stored_and_previewed_with_the_columns_of_its_delimiter(
    harness: Harness, filename, content, columns
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = await upload_dataset(
            client, session, project["id"], filename=filename, content=content
        )
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]
        version = dataset["latest_version"]
        assert (version["column_names"], version["row_count"]) == (columns, 2)
        preview = await client.get(
            f"{PROJECTS}/{project['id']}/datasets/{dataset['id']}/versions/{version['id']}/preview"
        )
        assert preview.status_code == 200, preview.text
        shown = preview.json()["data"]
        assert shown["columns"] == columns
        assert all(len(row) == len(columns) for row in shown["rows"])
