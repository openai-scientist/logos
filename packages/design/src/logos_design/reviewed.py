"""What an independent review of a plan stands on, and what changed since.

A review holds while what makes the main number is the same: the data version, the outcome, the
groups, the population, the columns held equal, the method and its code, the validation, the rule,
the size, the level, the assignment and the seal. A change of one of these is read by the reviewer
again, as a difference made by code. Any other change keeps the review and is told to the researcher
at the lock as one the reviewer has not read. A check beside the main number (a rival's, a way of
the study's own) may still change how the answer is taken: asked again, the reviewer reads it; a
change of words alone starts no reading."""

from __future__ import annotations

import json
from typing import Any

from logos_design import own
from logos_design.brief import label
from logos_design.check import sha256
from logos_design.critique import CHANGED_AFTER
from logos_design.model import Protocol

#: columns the main number does not read
NOT_READ = ("excluded", "unused")


def main_part(p: Protocol) -> dict[str, Any]:
    """What makes the main number, by the words a reader knows each part by."""
    body = p.model_dump(mode="json")
    d, data, estimand = body["decisions"], body["data"], body.get("estimand") or {}
    used = {v.column: v for v in p.variables if v.use not in NOT_READ}
    used_names = {*used, *p.features, *p.adjust_for}
    written = own.estimator(p.decisions)
    in_matrix = {*own.names(p), p.analysis.primary_metric}  # names of the methods, unprefixed
    analysis = {k: v for k, v in body["analysis"].items() if k not in ("sensitivity", "rule")}
    return {
        "question": {k: body["question"][k] for k in ("object_id", "version", "text")},
        "question type": p.question_type,
        "data version": {
            k: data[k] for k in ("data_version_id", "clean_version_id", "rows", "positive_class")
        },
        "sealed rows": data.get("sealed"),
        "outcome": [d.get("outcome") or data["outcome"], data["outcome_kind"]],
        "groups": d.get("groups"),
        "population": [d.get("population"), estimand.get("population"), estimand.get("unit")],
        "comparison": [estimand.get(k) for k in ("exposure", "contrast", "measure")],
        "events after the start": d.get("intercurrent"),
        "columns read": sorted(p.features),
        "columns held equal": sorted(p.adjust_for),
        "what is known of those columns": sorted(
            (
                [
                    c.name,
                    c.role,
                    c.forbidden,
                    c.measured_after_outcome,
                    c.timing_open,
                    used[c.name].use if c.name in used else None,
                    used[c.name].timing if c.name in used else None,
                ]
                for c in p.data.columns
                if c.name in used_names
            ),
            key=lambda row: row[0],
        ),  # fmt: skip
        "models compared": body["matrix"],
        "main method": own.sent(written) if written else (body.get("estimator") or {}).get("name"),
        "methods written for the models": [
            m for m in d.get("own_methods", []) if m["id"] in in_matrix
        ],
        "code of the run": p.run_function_sha256,
        "missing values": (body.get("missing") or {}).get("primary"),
        "validation": {k: v for k, v in body["validation"].items() if k != "locked_out"},
        "rows read": [(body.get("strategy") or {}).get(k) for k in ("part", "rows_used")],
        "analysis": analysis,
        "rule": body["analysis"]["rule"],
        "level of each test": [p.alpha, p.family.alpha if p.family else None],
        "size": [d.get("sesoi"), d.get("sesoi_unknown"), d.get("target"), d.get("horizon")],
        "level": p.level,
        "assignment": d.get("assignment"),
    }


def beside(p: Protocol) -> dict[str, Any]:
    """Everything a person or the assistant chose in the plan: the rest is computed from it."""
    chosen = p.decisions.model_dump(mode="json")
    ways = {f"own method: {m['label']}": m for m in chosen.pop("own_methods", [])}
    if p.family is not None:
        chosen["how the family is read"] = [p.family.combine, p.family.reason]
    return {
        **chosen,
        **ways,
        "deviations": [x.model_dump(mode="json") for x in p.deviations],
        "looks at the outcome": [
            x.model_dump(mode="json") for x in p.data.looks if x.part != "exploration"
        ],
    }


def checks(p: Protocol) -> dict[str, Any]:
    """What is computed beside the main number, by what it does: never by why it is there. One
    that is all in its words (a standard check, another outcome) is there or not."""
    ways = {m.id: m for m in p.decisions.own_methods}
    code = {f"own method: {m.label}": m.code for m in ways.values() if m.beside}
    plain = (f for f in p.forks if f.kept and not f.id.startswith(own.PREFIX))
    return {**{f.change: f.check or True for f in plain}, **code}


def digest(part: dict[str, Any]) -> str:
    return sha256(json.dumps(part, sort_keys=True, separators=(",", ":"), default=str))


def reading(p: Protocol) -> dict[str, Any]:
    """What a review keeps of the plan it read. It is written beside what the review said, whose
    ``checks`` are the reviewer's word on each point."""
    main = main_part(p)
    return {"main": main, "main_sha256": digest(main), "beside": beside(p),
            "checks_read": checks(p)}  # fmt: skip


def difference(before: dict[str, Any], now: dict[str, Any]) -> list[dict[str, Any]]:
    """Each part that differs, as it was and as it is."""
    # what was read back from the record is JSON: compare in that form
    now = json.loads(json.dumps(now, default=str))
    return [
        {"part": k, "before": before.get(k), "now": now.get(k)}
        for k in dict.fromkeys([*before, *now])
        if (before.get(k) or None) != (now.get(k) or None)
    ]


def changed_after(before: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """The parts beside the main one that changed, each said once in the researcher's words."""
    out = []
    for x in difference(before, now):
        name = x["part"].removeprefix("own method: ")
        how = "added" if not x["before"] else "taken out" if not x["now"] else "changed"
        out.append(f"{name if name != x['part'] else label(name)} ({how})")
    return out


def told(changes: list[str]) -> str:
    """The limitation that lists them for the person who locks the plan."""
    return f"{CHANGED_AFTER} {'; '.join(changes)}. The reviewer has not read this."
