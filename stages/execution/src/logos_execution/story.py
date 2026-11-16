"""The story of the stage: the verdict of each hypothesis with its estimate, its grade, the
certainty word of the grade, the reasons for the grade and its notes, the certainty cell, Table 1
and the candidates with their tier. Code builds it from the objects the judging steps saved.
Before the unseal there is no verdict and no estimate in the workspace, so the story then holds
the decisions and nothing else."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import StageStory, Validity
from logos_contract.artifacts.evidence import CERTAINTY_OF_GRADE
from logos_engine.harness import StoryBuilder, Workspace

from logos_execution import handoff
from logos_execution.names import ENGINE_KEY
from logos_execution.workspace import listing, mapping, plan_of

#: The kind of validity a reason of the grade limits, by the words the reason starts with. A reason
#: that starts with none of them limits the statistical conclusion.
_REASON_KIND = (
    ("observational data", Validity.internal),
    ("unconfirmed timing label", Validity.internal),
    ("inconsistent", Validity.internal),
    ("missing-data sensitivity", Validity.internal),
    ("the negative control", Validity.internal),
)
_ESTIMATE_FIELDS = ("value", "ci_low", "ci_high", "p_value", "n_used")


def _kind(reason: str) -> Validity:
    return next(
        (kind for start, kind in _REASON_KIND if reason.startswith(start)),
        Validity.statistical_conclusion,
    )


def _verdict(b: StoryBuilder, verdict: dict[str, Any], grade: dict[str, Any], result: dict) -> None:
    hid = verdict["hypothesis_id"]
    source = f"verdict:{verdict['experiment_id']}"
    p = f"v.{hid}"
    name = b.fact(f"{p}.id", hid, f"hypothesis:{hid}")
    b.fact(f"{p}.verdict", verdict["verdict"], source)
    if cell := verdict.get("certainty_cell"):
        b.fact(f"{p}.certainty_cell", cell, source)
    if grade:
        b.fact(f"{p}.certainty", CERTAINTY_OF_GRADE[grade["grade"]], source)
    if estimate := result.get("estimate"):
        for field in _ESTIMATE_FIELDS:
            b.fact(f"{p}.{field}", estimate.get(field), source)
    if grade:
        b.fact(f"{p}.grade", grade["grade"], source)
        b.fact(f"{p}.points", grade["points"], source, unit="points")
        for i, reason in enumerate(grade["reasons"]):
            mark = b.fact(f"{p}.grade_reason.r{i}", reason, source)
            b.limitation(_kind(reason), f"The grade of {name} lost a point: {mark}", source)
        for i, note in enumerate(grade.get("notes") or []):
            mark = b.fact(f"{p}.grade_note.n{i}", note, source)
            b.limitation(_kind(note), f"A limit of {name} that costs no point: {mark}", source)


def _table_one(b: StoryBuilder, record: dict[str, Any]) -> None:
    for hid, table in sorted((record.get("hypotheses") or {}).items()):
        source = f"table_one:{hid}"
        name = b.fact(f"v.{hid}.id", hid, f"hypothesis:{hid}")
        for i, group in enumerate(table.get("groups") or []):
            b.fact(f"table_one.{hid}.g{i}.n", group["n"], source, unit="rows")
        b.fact(f"table_one.{hid}.suppressed", table.get("suppressed"), source, unit="groups")
        b.figure(
            "table_one",
            {"hypothesis": hid, **table},
            f"Description of the rows analysed for {name}, by exposure group",
        )


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws)
    plan = plan_of(ws)
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    grades, results = mapping(ws, "grades"), handoff.all_results(ws)
    for verdict in listing(ws, "verdicts"):
        if verdict["experiment_id"] in mains:
            _verdict(
                b,
                verdict,
                grades.get(verdict["experiment_id"], {}),
                results.get(verdict["experiment_id"]) or {},
            )

    if record := ws.get("table_one"):
        _table_one(b, record)
        for i, gap in enumerate(record.get("gaps") or []):
            mark = b.fact(f"table_one.gap.g{i}", gap, "table_one")
            b.limitation(Validity.external, f"Table 1 is missing a part: {mark}", "table_one")

    found, _ = handoff.candidates_of(ws)
    rows = []
    for i, candidate in enumerate(found):
        source = f"candidate:{candidate.details['experiment_id']}"
        b.fact(f"candidate.c{i}.id", candidate.details["experiment_id"], source)
        b.fact(f"candidate.c{i}.tier", candidate.confirmation_tier.value, source)
        b.fact(f"candidate.c{i}.p_adjusted", candidate.details["p_adjusted"], source)
        rows.append(
            {
                "id": candidate.details["experiment_id"],
                "hypothesis_id": candidate.details["hypothesis_id"],
                "claim_key": candidate.claim_key,
                "tier": candidate.confirmation_tier.value,
                "estimate": candidate.details["result"]["estimate"],
                "p_adjusted": candidate.details["p_adjusted"],
            }
        )
    if rows:
        b.figure(
            "candidates",
            {"candidates": rows},
            "Candidates found after the unseal, with the tier each one earned",
        )
    return b.build()
