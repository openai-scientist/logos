"""Run with: uv run --package management python scripts/check_olist_relations.py ZIP."""

import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from management.datasets.relations import suggest_files


def main():
    with (
        tempfile.TemporaryDirectory(prefix="logos-olist-") as directory,
        ZipFile(sys.argv[1]) as archive,
    ):
        files = []
        for member in archive.infolist():
            if not member.filename.lower().endswith(".csv"):
                continue
            path = Path(directory) / Path(member.filename).name
            with archive.open(member) as source, path.open("wb") as target:
                import shutil

                shutil.copyfileobj(source, target)
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.reader(source)
                columns = next(reader)
                rows = sum(1 for _ in reader)
            files.append(
                (SimpleNamespace(name=path.stem, row_count=rows, column_names=columns), path)
            )
        result = suggest_files(files)
        for entry in result["resources"]:
            print(
                " | ".join(
                    str(entry[k]) for k in ("name", "role", "key", "via", "confidence", "reason")
                )
            )


if __name__ == "__main__":
    main()
