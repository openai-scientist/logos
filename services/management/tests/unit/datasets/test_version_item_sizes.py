"""A package version says the bytes and columns of its data, not of its descriptor or primary."""

from types import SimpleNamespace

from management.datasets.service import _data_bytes, _table_columns


def _version(**fields):
    base = {
        "layout": "file",
        "size_bytes": 100,
        "descriptor": None,
        "combine_summary": None,
        "column_names": ["a", "b"],
    }
    return SimpleNamespace(**{**base, **fields})


def test_a_file_keeps_its_size_and_columns():
    version = _version()

    assert _data_bytes(version) == 100
    assert _table_columns(version) == 2


def test_a_package_sums_its_resource_files():
    version = _version(
        layout="package",
        size_bytes=2_600,
        descriptor={
            "resources": [{"name": "orders", "bytes": 1_000}, {"name": "items", "bytes": 500}]
        },
    )

    assert _data_bytes(version) == 1_500


def test_a_package_without_sizes_falls_back_to_its_stored_size():
    version = _version(
        layout="package", size_bytes=2_600, descriptor={"resources": [{"name": "x"}]}
    )

    assert _data_bytes(version) == 2_600


def test_a_combined_package_counts_the_combined_table():
    version = _version(
        layout="package",
        column_names=["order_id", "customer_id"],
        combine_summary={"status": "ok", "columns": ["order_id", "customer_id", "city", "state"]},
    )

    assert _table_columns(version) == 4


def test_a_package_that_does_not_combine_counts_its_primary():
    version = _version(
        layout="package",
        column_names=["order_id", "customer_id"],
        combine_summary={"status": "refused"},
    )

    assert _table_columns(version) == 2
