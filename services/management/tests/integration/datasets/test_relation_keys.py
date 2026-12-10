from types import SimpleNamespace

import pandas as pd
import pytest

from management.datasets.relations import suggest_files


@pytest.mark.parametrize("extension", ["csv", "xlsx", "dta", "sav"])
def test_sampled_source_matches_full_lookup_and_checks_full_uniqueness(
    tmp_path, monkeypatch, extension
):
    monkeypatch.setattr("management.datasets.relations.MAX_KEY_CELLS", 20)
    main = pd.DataFrame({"product_id": [90, 91] * 100, "amount": range(200)})
    lookup = pd.DataFrame({"product_id": range(100), "name": [f"p{i}" for i in range(100)]})
    files = []
    for name, frame in (("main", main), ("products", lookup)):
        path = tmp_path / f"{name}.{extension}"
        write_frame(frame, path)
        files.append(
            (SimpleNamespace(name=name, row_count=len(frame), column_names=list(frame)), path)
        )
    result = suggest_files(files)
    entry = next(r for r in result["resources"] if r["name"] == "products")
    assert (entry["role"], entry["coverage"], entry["confidence"]) == ("lookup", 1.0, "high")

    lookup.loc[99, "product_id"] = 90
    write_frame(lookup, files[1][1])
    entry = next(r for r in suggest_files(files)["resources"] if r["name"] == "products")
    assert entry["role"] == "aside"
    assert "repeats" in entry["reason"]


def write_frame(frame, path):
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    elif path.suffix == ".xlsx":
        frame.to_excel(path, index=False)
    elif path.suffix == ".dta":
        frame.to_stata(path, write_index=False)
    else:
        import pyreadstat

        pyreadstat.write_sav(frame, str(path))
