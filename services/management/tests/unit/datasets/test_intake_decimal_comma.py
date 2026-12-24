"""A ``;`` file whose numbers have decimal commas gets numeric columns at intake, and an Intake
recorded before such columns were read as numbers still loads."""

from types import SimpleNamespace

import pytest
from logos_dataset.intake import build_intake

from management.datasets.intake import HEADER, _build, load_intake
from management.infra.file_store import LocalFileStore

WINE = (
    b"fixed acidity;volatile acidity;alcohol;quality\n"
    b"7,4;0,7;9,4;5\n"
    b"7,8;0,88;9,8;5\n"
    b"11,2;0,28;9,8;6\n"
    b"6,3;0,045;12,5;7\n"
)


def test_decimal_comma_columns_are_numbers_and_their_text_is_in_the_ledger():
    result = _build(WINE, "wine.csv", "0" * 64)
    assert set(result.details["types"].values()) == {"float", "integer"}
    assert result.details["unreadable_cells"] == 0
    assert result.details["rewritten_cells"] == 12


@pytest.mark.asyncio
async def test_an_intake_recorded_with_decimal_commas_as_text_still_loads(tmp_path):
    store = LocalFileStore(tmp_path)

    async def chunks():
        yield WINE

    await store.put("raw/wine.csv", chunks())
    earlier = build_intake(WINE, "wine.csv", header=HEADER, decimal_comma=False)
    original = SimpleNamespace(storage_key="raw/wine.csv")
    recorded = SimpleNamespace(sheet="", output_sha256=earlier.output_sha256)
    loaded = await load_intake(store, original, recorded)  # type: ignore[arg-type]
    assert loaded.output_sha256 == earlier.output_sha256
    assert loaded.types["alcohol"] == "text"


def test_an_intake_says_how_it_read_decimal_commas_and_one_recorded_before_did_not():
    from management.datasets.intake import decimal_comma_of

    assert _build(WINE, "wine.csv", "0" * 64).details["decimal_comma"] is True
    assert decimal_comma_of(SimpleNamespace(source_details={"types": {}})) is False
    assert decimal_comma_of(SimpleNamespace(source_details={"decimal_comma": True})) is True


#: A column of whole numbers with one decimal comma: read as floats since the rule changed, as
#: text in a column of integers by an Intake recorded before.
SULFUR = b"free sulfur;quality\n11;5\n25;5\n48,5;6\n17;7\n13;6\n"


@pytest.mark.asyncio
async def test_an_intake_recorded_before_whole_number_columns_read_decimal_commas_still_loads(
    tmp_path,
):
    store = LocalFileStore(tmp_path)

    async def chunks():
        yield SULFUR

    await store.put("raw/sulfur.csv", chunks())
    earlier = build_intake(SULFUR, "sulfur.csv", header=HEADER, int_decimal_comma=False)
    now = _build(SULFUR, "sulfur.csv", "0" * 64)
    assert now.output_sha256 != earlier.output_sha256
    assert now.details["int_decimal_comma"] is True
    original = SimpleNamespace(storage_key="raw/sulfur.csv")
    for details, made in (({"decimal_comma": True}, earlier), (now.details, now)):
        recorded = SimpleNamespace(
            sheet="", source_details=details, output_sha256=made.output_sha256
        )
        loaded = await load_intake(store, original, recorded)  # type: ignore[arg-type]
        assert loaded.output_sha256 == made.output_sha256
    assert earlier.types["free sulfur"] == "integer"


def test_an_intake_says_how_it_read_whole_number_columns_and_one_recorded_before_did_not():
    from management.datasets.intake import int_decimal_comma_of

    assert int_decimal_comma_of(SimpleNamespace(source_details={"decimal_comma": True})) is False
    assert int_decimal_comma_of(SimpleNamespace(source_details={"int_decimal_comma": True})) is True
