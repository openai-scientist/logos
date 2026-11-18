"""Build the research package of a saved run from its folder.

    uv run python scripts/research_package_from_folder.py <run folder> <out folder>

Reads ``objects/*.json`` and the report files of ``files/`` and writes ``research_package.json``
and ``research_report.md`` with the same module the Platform routes use.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

from management.research.package import manifest, report_md

REPORT_SCHEMAS = {"records.json": "evidence.records/v1", "story.json": "stage.story/v1"}
OBJECT_NAME = re.compile(r"^(?P<name>.+)\.v(?P<version>\d+)\.json$")


def member(path: Path, relative: str, schema: str | None) -> dict:
    data = path.read_bytes()
    media = "application/json" if path.suffix == ".json" else "text/markdown"
    return {
        "path": relative,
        "schema": schema,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "media_type": media,
    }


def main(folder: Path, out: Path) -> None:
    objects: dict[str, dict] = {}
    files: list[dict] = []
    for path in sorted((folder / "objects").glob("*.json")):
        found = OBJECT_NAME.match(path.name)
        if found is None:
            continue
        schema = f"{found['name']}/v{found['version']}"
        objects[schema] = json.loads(path.read_text("utf-8"))
        files.append(member(path, f"objects/{path.name}", schema))
    for path in sorted((folder / "files").glob("*")) if (folder / "files").is_dir() else []:
        files.append(member(path, f"files/{path.name}", REPORT_SCHEMAS.get(path.name)))
    built = manifest(objects, files)
    out.mkdir(parents=True, exist_ok=True)
    (out / "research_package.json").write_text(
        json.dumps(built, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "research_report.md").write_text(
        report_md(objects, built), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
