"""How the platform reads the results of an Execution Workspace, and the files to take away."""

from __future__ import annotations

import asyncio
import json
import logging
from functools import partial
from typing import IO, Any

from sqlalchemy import select

from management.workspace import drawn, result_files
from management.workspace.drawn import rows as _rows
from management.workspace.execution import results, service
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, record_item, study_reads

logger = logging.getLogger("management.workspace.execution")


async def _contents(app_state, workspace: Workspace) -> tuple[dict | None, dict, list, Any]:
    async with study_reads(app_state, workspace.id) as db:
        state = await service.state_of(db, workspace)
        found = None
        if state.family is not None:
            found = await service.contents_of(db, workspace, state, workspace.name)
        rows = [record_item(r) for r in await db.scalars(
            select(StudyRecord).where(StudyRecord.workspace_id == workspace.id)
            .order_by(StudyRecord.seq))]  # fmt: skip
    extra = {
        "seal_warnings": state.seal_warnings(),
        "running": [{"design": d, "part": p} for d, p in state.running],
        "interrupted": [{"design": d, "part": p} for d, p in state.interrupted],
        "package": None if state.package is None else {
            k: state.package.get(k) for k in ("object_id", "version", "sha256", "stale")},
    }  # fmt: skip
    return found, extra, rows, state


async def gathered(
    app_state, workspace: Workspace, actor: Actor, wait: float | None = None
) -> dict[str, Any]:
    """``{phases, overview}``: read from what the record holds, so ``wait`` is not needed."""
    found, extra, rows, _ = await _contents(app_state, workspace)
    return await asyncio.to_thread(results.results, found, rows, extra)


analysed = partial(drawn.analysed, gathered)


def _results_csv(made: dict[str, Any]) -> bytes:
    p: dict[str, dict[str, Any]] = {}
    for r in _rows(made, "p_values"):
        p.setdefault(r["result"], {})[f"p_{r['test']}"] = r["p"]
        p[r["result"]][f"p_adjusted_{r['test']}"] = r["p_adjusted"]
    return result_files.table([{**r, **p.get(r["result"], {})} for r in _rows(made, "effect")])


def _md(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[str]:
    """Rows as a Markdown table, every row."""
    if not rows:
        return ["(none)"]

    def cell(v: Any) -> str:
        text = json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else str(v)
        return text.replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    return out + ["| " + " | ".join(cell(r.get(f)) for f in fields) + " |" for r in rows]


def _report(made: dict[str, Any]) -> bytes:
    o = made["overview"] or {}
    answers = [f"- {a['hypothesis']}: {a['in_words']} (level: {a['level']})"
               for a in _rows(made, "answers")]  # fmt: skip
    effect = _md(
        _rows(made, "effect"),
        ("result", "metric", "estimate", "low", "high", "size_that_matters", "conclusion", "level"),
    )
    folds = _md([r for r in _rows(made, "folds") if r.get("analysis") == "main"],
                ("result", "fold", "difference", "other_side",
                 "share_of_the_summed_absolute_differences"))  # fmt: skip
    sensitivity = _md(
        _rows(made, "sensitivity"),
        (
            "result",
            "size_that_matters",
            "expected_se",
            "measured_se",
            "se_ratio",
            "expected_power",
            "measured_power",
            "df",
            "exaggeration",
        ),
    )
    forks = _md(
        _rows(made, "forks"),
        ("analysis", "name", "status", "estimate", "low", "high", "conclusion", "change"),
    )
    points = [f"- {p['point']} [{p['stands']}] {p['text']}"
              for p in _rows(made, "reviews")]  # fmt: skip
    nxt = [f"- {x['hypothesis']}: {json.dumps(x['draft'], ensure_ascii=False)}"
           for x in (o.get("next") or {}).get("round_two") or []]  # fmt: skip
    limits = [f"- ({x.get('source')}) {x.get('text')}" for x in _rows(made, "limitations")]
    return result_files.report_md(
        made,
        ("The answers", answers),
        ("Each result against the size that matters", effect),
        ("Fold by fold", folds),
        ("Was the study as sensitive as planned", sensitivity),
        ("The alternatives the plan named", forks),
        ("The independent review", points),
        ("A second round", nxt),
        ("Limits of the study", limits),
    )


MAKERS = {
    "report.md": _report,
    "analyses.xlsx": result_files.analyses_xlsx,
    "results.csv": _results_csv,
    "folds.csv": lambda m: result_files.table(_rows(m, "folds")),
    "scores_by_fold.csv": lambda m: result_files.table(_rows(m, "scores_by_fold")),
    "reviews.csv": lambda m: result_files.table(_rows(m, "reviews")),
    "timeline.csv": result_files.timeline_csv,
    "results.json": result_files.json_bytes,
}
#: the files that are text: one that fails is a text that says so
TEXT = ("report.md", "results.csv", "folds.csv", "scores_by_fold.csv", "reviews.csv",
        "timeline.csv", "results.json", "contents.json")  # fmt: skip


def _made(name: str, made: dict[str, Any]) -> bytes | None:
    """One file; one that fails says so in its place (a text) or is not given (a binary)."""
    try:
        return MAKERS[name](made)
    except Exception as error:  # noqa: BLE001 - one file never takes the others down
        logger.exception("the file %s could not be made", name)
        return (
            f"This file could not be made: {type(error).__name__}: {error}\n".encode()
            if name in TEXT
            else None
        )


def _package(made: dict[str, Any], contents: bytes) -> bytes:
    kept, failed = {}, []
    for name in MAKERS:
        try:
            kept[name] = MAKERS[name](made)
        except Exception as error:  # noqa: BLE001 - one file never takes the package down
            logger.exception("the file %s could not be made", name)
            failed.append(f"{name}: {type(error).__name__}: {error}")
    written = {"contents.json": contents, **kept}
    if failed:
        written["errors.txt"] = ("\n".join(failed) + "\n").encode()
    return result_files.package(made, {}, written)


async def filed(
    app_state, workspace: Workspace, actor: Actor, name: str, made: dict[str, Any]
) -> bytes | IO[bytes] | None:
    if name not in results.FILES or not made.get("overview"):
        return None
    if name in MAKERS:
        return await asyncio.to_thread(_made, name, made)
    # the package these results name: a later Run in the same Workspace makes its own
    at = made["overview"]["use"]["package"]
    async with study_reads(app_state, workspace.id) as db:
        package = at and await service.package_of(
            db, workspace, lambda r: (r.object_id, r.version) == (at["object_id"], at["version"])
        )
        withdrawn = package and await service.withdrawn_note(db, package)
    if name == "research-package.zip":
        # none before it is assembled (``take_away`` says how to assemble it)
        return package and await service.zipped(app_state.file_store, package, withdrawn)
    found, _, _, state = await _contents(app_state, workspace)
    plan = made["overview"]["headline"].get("plan")
    if plan and state.family is not None and plan != state.family.ref:
        found = package and json.loads(package["files"]["contents.json"])
    if found is None:
        return None
    contents = result_files.json_bytes(found)
    if name == "contents.json":
        return contents
    return await asyncio.to_thread(_package, made, contents)
