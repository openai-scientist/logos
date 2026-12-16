"""The other sheets of a workbook reach the data agent as text, to be read as documents."""

import asyncio
from types import SimpleNamespace

from management.workspace.data.agent import _sheet_documents
from tests.integration.datasets.test_datasets_api import xlsx


class Store:
    def __init__(self, data: bytes) -> None:
        self.data = data

    async def open(self, key: str):
        yield self.data


def test_a_notes_sheet_is_given_as_text_beside_the_open_table():
    book = xlsx(
        [["id", "score"], [1, 90], [2, 75]],
        [["This file was collected in 2020."], ["Scores are out of 100."]],
    )
    original = SimpleNamespace(storage_key="projects/p/datasets/d/v/scores.xlsx")
    found = asyncio.run(_sheet_documents(Store(book), original, "Sheet0"))
    assert [d["sheet"] for d in found] == ["Sheet1"]
    assert found[0]["lines"] == 2 and "collected in 2020" in found[0]["text"]
    # a file that is no workbook has no other sheets
    assert asyncio.run(_sheet_documents(Store(b"a,b\n1,2\n"), original, "")) == []
