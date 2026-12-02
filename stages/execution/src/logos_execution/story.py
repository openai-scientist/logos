"""The story of the stage: the verdict of each hypothesis with its estimate, its grade, its
computation, the limits that bear on its claim and the notes that do not, the certainty cell, the
numbers of every other specification of each hypothesis and the margin its plan set, Table 1 and
the candidates with their tier. Code builds it from the objects the judging steps saved.
Before the unseal there is no verdict and no estimate in the workspace, so the story then holds
the decisions and nothing else."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.artifacts import StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace

from logos_execution import handoff
from logos_execution.names import ENGINE_KEY
from logos_execution.workspace import listing, mapping, plan_of, sealed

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


_SCALED = frozenset({"value", "ci_low", "ci_high", "ci90_low", "ci90_high", "se"})


def _unit(estimate: dict[str, Any], field: str) -> str:
    """The scale of an estimate's number, as the result states it (``log_odds_ratio``, ...), so a
    reading cannot pass a coefficient off as a change in the outcome itself."""
    return str(estimate.get("metric") or "") if field in _SCALED else ""


def _marginal_unit(marginal: dict[str, Any], field: str) -> str:
    if field not in _SCALED:
        return ""
    return f"average marginal effect ({marginal.get('kind') or 'change'}), on the probability scale"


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
    if estimate := result.get("estimate"):
        for field in _ESTIMATE_FIELDS:
            b.fact(f"{p}.{field}", estimate.get(field), source, unit=_unit(estimate, field))
    if grade:
        b.fact(f"{p}.grade", grade["grade"], source)
        if computation := grade.get("computation"):
            b.fact(f"{p}.computation", computation, source)
        for i, reason in enumerate(grade["reasons"]):
            mark = b.fact(f"{p}.grade_reason.r{i}", reason, source)
            b.limitation(
                _kind(reason), f"A limit that bears on the claim of {name}: {mark}", source
            )
        for i, note in enumerate(grade.get("notes") or []):
            mark = b.fact(f"{p}.grade_note.n{i}", note, source)
            b.limitation(_kind(note), f"A limit of {name} that leaves its claim: {mark}", source)


#: Parts of a result that are not numbers a reader quotes: the second computation repeats the
#: estimate, the diagnostics are checks, ``planned`` repeats the main result.
_NOT_QUOTED = frozenset({"second_path", "diagnostics", "planned", "program", "rival", "fields"})
_KEY_PART = re.compile(r"[A-Za-z0-9_:-]+")
_DEPTH = 3


def _numbers(value: dict[str, Any], depth: int = _DEPTH):
    """Each number of ``value`` with its dotted path, through nested objects (not lists), so a fact
    a result gains later is quotable without this code naming it."""
    for key, item in value.items():
        if key in _NOT_QUOTED or not _KEY_PART.fullmatch(str(key)):
            continue
        if isinstance(item, bool):
            continue
        if isinstance(item, int | float):
            yield str(key), item
        elif isinstance(item, dict) and depth > 1:
            for path, number in _numbers(item, depth - 1):
                yield f"{key}.{path}", number


def _specifications(b: StoryBuilder, ws: Workspace, main_ids: set[str]) -> None:
    """The numbers of every specification of a hypothesis, under ``v.<hid>.r.<id>``: its forks,
    sensitivity analyses, replications and the tests run after the unseal, and every number of
    the main result beyond its estimate, which ``_verdict`` names already. A text after the
    unseal quotes them by their marks; the margin the plan set is ``v.<hid>.margin``."""
    for hypothesis in plan_of(ws).hypotheses:
        rule = hypothesis.get("decision_rule") or {}
        if isinstance(rule.get("sesoi"), int | float):
            b.fact(
                f"v.{hypothesis['id']}.margin",
                rule["sesoi"],
                f"plan:{hypothesis['id']}",
                unit=str(rule.get("sesoi_unit") or ""),
            )
    tests = [*listing(ws, "rival_tests"), *listing(ws, "post_hoc")]
    entries = [*handoff.all_results(ws).values(), *tests]
    for entry in entries:
        hid, rid = entry.get("hypothesis_id"), entry.get("id") or entry.get("experiment_id")
        if not hid or not rid or not _KEY_PART.fullmatch(str(rid).replace(".", "")):
            continue
        own = {k: v for k, v in entry.items() if not (rid in main_ids and k == "estimate")}
        for path, number in _numbers(own):
            head, _, field = path.rpartition(".")
            unit = ""
            if head == "estimate" and isinstance(entry.get("estimate"), dict):
                unit = _unit(entry["estimate"], field)
            elif head == "marginal_effect" and isinstance(entry.get("marginal_effect"), dict):
                unit = _marginal_unit(entry["marginal_effect"], field)
            b.fact(f"v.{hid}.r.{rid}.{path}", number, f"result:{rid}", unit=unit)
        # the refit without each covariate is a list, which ``_numbers`` leaves out
        without = (entry.get("unmeasured_confounding") or {}).get("without") or {}
        for i, fit in enumerate(without.get("fits") or []):
            for field in ("value", "ci_low", "ci_high"):
                if isinstance(fit, dict) and isinstance(fit.get(field), int | float):
                    unit = _unit(entry.get("estimate") or {}, field)
                    key = f"v.{hid}.r.{rid}.without.w{i}.{field}"
                    b.fact(key, fit[field], f"result:{rid}", unit=unit)
    for hid, found in mapping(ws, "evalues").items():
        if isinstance(found, dict):
            for path, number in _numbers(found):
                b.fact(f"v.{hid}.evalue.{path}", number, f"evalue:{hid}")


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
    if not sealed(ws):
        _specifications(b, ws, mains)

    if record := ws.get("table_one"):
        _table_one(b, record)
        for i, gap in enumerate(record.get("gaps") or []):
            mark = b.fact(f"table_one.gap.g{i}", gap, "table_one")
            b.limitation(
                Validity.external,
                f"The table of the sample's characteristics is missing a part: {mark}",
                "table_one",
            )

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
