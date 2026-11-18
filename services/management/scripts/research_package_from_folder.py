"""Build the research package of a saved run from its folder.

    uv run python scripts/research_package_from_folder.py <run folder> <out folder>

Reads ``objects/*.json`` and the report files of ``files/`` and writes ``research_package.json``,
``research_report.md``, ``report.html``, ``references.bib`` and ``figures/*.svg`` with the same
module the Platform routes use. The researcher's answers come from the ``answers`` list of
``run.json`` in the run folder when it holds one.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

from management.research.package import (
    figure_files,
    manifest,
    references_bib,
    report_html,
    report_md,
)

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


def answer_words(answer: dict) -> str | None:
    said = answer.get("text") or answer.get("option_id")
    params = answer.get("params")
    given = (
        [f"{k}={v}" for k, v in params.items() if isinstance(v, str) and v.strip()]
        if isinstance(params, dict)
        else []
    )
    parts = [said.strip()] if isinstance(said, str) and said.strip() else []
    return ", ".join([*parts, *given]) or None


def saved_answers(folder: Path) -> list[dict]:
    """The answers of ``run.json`` as the plain rows the report takes: the stage, the question
    (the first line of the prompt), what the answer said, and the rule that gave it when the run
    recorded one."""
    path = folder / "run.json"
    if not path.is_file():
        return []
    found = json.loads(path.read_text("utf-8")).get("answers")
    rows = []
    for item in found if isinstance(found, list) else []:
        if not isinstance(item, dict):
            continue
        lines = str(item.get("prompt") or "").strip().splitlines()
        question = lines[0].removeprefix("Decision: ").strip() if lines else None
        rows.append(
            {
                "stage": item.get("stage"),
                "actor": "user",
                "question": question[:160] if question else None,
                "answer": answer_words(item.get("answer") or {}),
                "by_rule": item.get("rule"),
            }
        )
    return rows


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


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
    answers = saved_answers(folder)
    write(out / "research_package.json", json.dumps(built, ensure_ascii=False, indent=2) + "\n")
    write(out / "research_report.md", report_md(objects, built, answers))
    write(out / "report.html", report_html(objects, built, answers))
    write(out / "references.bib", references_bib(objects))
    for relative, drawing in figure_files(objects, built, answers).items():
        write(out / relative, drawing)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
