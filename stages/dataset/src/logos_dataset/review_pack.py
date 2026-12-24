"""What a student hands over to be questioned on: the Methods paragraph, the questions of a defence
with where each is answered, and the zip an instructor reviews. All of it is written at export from
the study record (``Study`` and the records given); every sentence points to the record it rests
on."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from typing import Any

from logos_dataset import notebook
from logos_dataset.notebook import Study, effect, step_words, who_approved


@dataclass
class Records:
    """What the study record holds besides the recipe. Each entry carries its ``ref``."""

    #: code and text of each limit of the revision, and what was not checked
    limitations: list[dict[str, Any]] = field(default_factory=list)
    #: columns known only after the outcome: columns and reason
    forbidden: list[dict[str, Any]] = field(default_factory=list)
    #: reads of the outcome: check, columns, rows_read, comparisons
    looks: list[dict[str, Any]] = field(default_factory=list)
    #: questions answered "I don't know" or left to the system: question and safe_default
    unknown_questions: list[dict[str, Any]] = field(default_factory=list)
    #: approvals given faster than the threshold, as the assistant's nudge recorded them
    fast_approvals: list[dict[str, Any]] = field(default_factory=list)
    #: records that say how much the numbers move under another way of cleaning
    alternatives: list[dict[str, Any]] = field(default_factory=list)


def _sentence(text: str, *refs: dict[str, Any]) -> dict[str, Any]:
    return {"text": text, "refs": list(refs)}


def methods(study: Study, records: Records) -> list[dict[str, Any]]:
    """The Methods paragraph, one sentence at a time, each with the records it rests on."""
    o = study.origin
    current = study.stages[-1].ref
    out = [
        _sentence(
            f"The data ({o.file_name}, {o.version}) was {o.how}, chosen by {o.chosen_by}; the "
            f"sha256 of the raw file is {o.raw_sha256}.",
            *o.refs,
        )
    ]
    for part in study.parts:
        joined = f", joined by {part.key}" if part.key else ""
        out.append(
            _sentence(
                f"It was combined with {part.file_name} ({part.label}, {part.role}{joined}); "
                f"the sha256 of that file is {part.file_sha256}.",
                *o.refs,
            )
        )
    if study.row.statement:
        out.append(_sentence(study.row.statement, *study.row.refs))
    else:
        out.append(_sentence(f"What one row is has not been stated. {study.row.missing}", *o.refs))
    for stage in study.stages:
        for step in stage.steps:
            out.append(
                _sentence(
                    f"{step_words(step)} in {', '.join(step['columns'])}, because: "
                    f"{step['reason']} ({who_approved(step)}; {effect(step)}).",
                    stage.ref,
                )
            )
    if not any(stage.steps for stage in study.stages):
        out.append(_sentence("No cleaning step was applied to the data.", current))
    for entry in records.forbidden:
        out.append(
            _sentence(
                f"{', '.join(entry['columns'])} may not be used as a predictor: {entry['reason']}",
                entry["ref"],
            )
        )
    for fold in study.folds:
        out.append(
            _sentence(
                f"{fold['step']} on {', '.join(fold['columns'])} is to be fitted inside each fold.",
                fold["ref"],
            )
        )
    if records.looks:
        out.append(
            _sentence(
                f"The outcome was read {len(records.looks)} times.",
                *(look["ref"] for look in records.looks),
            )
        )
    for limit in records.limitations:
        out.append(_sentence(f"Limitation ({limit['code']}): {limit['text']}.", limit["ref"]))
    return out


def methods_text(study: Study, records: Records) -> str:
    """The Methods paragraph as a file, each sentence with the records it rests on."""
    text = "\n".join(
        f"{s['text']} [{', '.join(str(r['id']) for r in s['refs'])}]"
        for s in methods(study, records)
    )
    return f"# Methods\n\n{text}\n"


def _question(
    question: str, answer: str | None, refs: list[dict[str, Any]], missing: str
) -> dict[str, Any]:
    return {
        "question": question,
        "answer": answer,
        "refs": refs if answer else [],
        "missing": None if answer else missing,
    }


def defence_questions(study: Study, records: Records) -> list[dict[str, Any]]:
    """What the student must be able to explain, with the record that answers it, or why nothing
    answers it yet."""
    o = study.origin
    steps = [(stage, step) for stage in study.stages for step in stage.steps]
    step_refs = [stage.ref for stage in study.stages if stage.steps]
    approved = [(s, step) for s, step in steps if step["state"] == "approved"]
    waiting = len(steps) - len(approved)
    return [
        _question(
            "Where did the data come from, which version, and who chose it?",
            f"{o.how}; {o.file_name}, {o.version}; chosen by {o.chosen_by}",
            o.refs,
            "",
        ),
        _question("What is one row?", study.row.statement, study.row.refs, study.row.missing or ""),
        _question(
            "Why is each step there?",
            "; ".join(f"{step_words(s)}: {s['reason']}" for _, s in steps) or None,
            step_refs,
            "no step was applied",
        ),
        _question(
            "What has not been checked?",
            "; ".join(limit["text"] for limit in records.limitations) or None,
            [limit["ref"] for limit in records.limitations],
            "no limitation is recorded, which does not mean everything was checked",
        ),
        _question(
            "How much would the numbers change with another way of cleaning?",
            f"{len(records.alternatives)} records measure another way: read them or compare two "
            "revisions"
            if records.alternatives
            else None,
            [entry["ref"] for entry in records.alternatives],
            "no other way of cleaning has been measured: make another revision or a branch",
        ),
        _question(
            "Who approved which step?",
            "; ".join(f"{step_words(s)}: {who_approved(s)}" for _, s in steps) or None,
            step_refs,
            "no step was applied" if not waiting else f"{waiting} steps wait for approval",
        ),
        _question(
            "How is the table built again from the raw file?",
            "Run the exported notebook beside the raw file; its last cell checks the hash.",
            [*o.refs, study.stages[-1].ref],
            "",
        ),
    ]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, default=str)


def pack(
    study: Study,
    records: Records,
    handoff: dict[str, Any] | None,
    handoff_missing: str | None = None,
) -> bytes:
    """The instructor's zip."""
    files = {
        "notebook.ipynb": _json(notebook.build(study)),
        "handoff.json": _json(
            {
                "handoff": handoff,
                "handoff_missing": handoff_missing,
                "defence_questions": defence_questions(study, records),
            }
        ),
        "methods.md": methods_text(study, records),
        "limitations.json": _json(records.limitations),
        "questions_for_instructor.json": _json(records.unknown_questions),
        "fast_approvals.json": _json(records.fast_approvals),
        "looks.json": _json(records.looks),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        for name, content in files.items():
            out.writestr(name, content)
    return buffer.getvalue()
