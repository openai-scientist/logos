"""Build the research package of a saved run from its folder.

    uv run python scripts/research_package_from_folder.py <run folder> <out folder>

Reads ``objects/*.json`` and the report files of ``files/`` and writes ``research_package.json``,
``research_report.md``, ``report.html``, ``references.bib`` and ``figures/*.svg`` with the same
module the Platform routes use. The researcher's answers come from the ``answers`` list of
``run.json`` in the run folder when it holds one. A bundle saved before findings existed gets
them from ``logos_analysis.finding``, the builder the execution stage calls.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

from logos_analysis.finding import build_findings, records_of
from logos_contract.handoff_finding import FindingReview

from management.research.package import (
    BUNDLE,
    LOCK,
    PLAN,
    SNAPSHOT,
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


def saved_reviews(folder: Path) -> list[FindingReview]:
    """What each stage's reviewer raised, from ``reports/<stage>/review_findings.json``. The saved
    file says whether a finding stayed open; what was done about a closed one is not saved."""
    notes = []
    for path in sorted(folder.glob("reports/*/review_findings.json")):
        for raw in json.loads(path.read_text("utf-8")).get("findings") or []:
            still = bool(raw.get("open"))
            notes.append(
                FindingReview(
                    stage=path.parent.name,
                    finding_id=str(raw.get("finding_id") or ""),
                    severity=str(raw.get("severity") or ""),
                    issue=str(raw.get("issue") or ""),
                    outcome="open" if still else "not_recorded",
                    action="left open"
                    if still
                    else "closed in its review round; what was done is not saved",
                )
            )
    return notes


def with_findings(objects: dict[str, dict], folder: Path) -> dict[str, dict]:
    """The objects with the bundle's findings built, when a bundle saved before findings existed
    holds none, by the same builder the execution stage calls. The claim of each finding is the
    assessment the bundle stored: the rule is not run again here."""
    plan, bundle = objects.get(PLAN), objects.get(BUNDLE)
    if not plan or not bundle or bundle.get("findings"):
        return objects
    findings = build_findings(
        plan,
        bundle,
        snapshot=objects.get(SNAPSHOT),
        lock=objects.get(LOCK),
        reviews=saved_reviews(folder),
        records=records_of([plan, bundle]),
    )
    built = [f.model_dump(mode="json", exclude_defaults=True) for f in findings]
    return {**objects, BUNDLE: {**bundle, "findings": built}}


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
    objects = with_findings(objects, folder)
    answers = saved_answers(folder)
    built = manifest(objects, files, answers=answers)
    write(out / "research_package.json", json.dumps(built, ensure_ascii=False, indent=2) + "\n")
    write(out / "research_report.md", report_md(objects, built, answers))
    write(out / "report.html", report_html(objects, built, answers))
    write(out / "references.bib", references_bib(objects))
    for relative, drawing in figure_files(objects, built, answers).items():
        write(out / relative, drawing)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
