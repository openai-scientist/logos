"""The artifacts the stage publishes, built from the workspace.

The builders read the workspace loosely: the hand-off is built even when contract items are still
open, and the run's gaps say what is missing. The data card stays the primary artifact; the runner
and the later stages read it. The brief names the exact bytes of the card by their hash."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import (
    AccessRecord,
    Chosen,
    DataCard,
    DatasetBrief,
    Question,
    SurveyDesign,
)
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine import StepError
from logos_engine.harness import Workspace
from logos_engine.store import encode, sha256

from logos_dataset.brief import render_brief
from logos_dataset.card import render_markdown
from logos_dataset.derived import pair_fitness_of, sensitivity_requests, timeline_of, verdict
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.screen import published_skipped
from logos_dataset.sensitive import marks_of
from logos_dataset.tools.fitness import signal_not_fit
from logos_dataset.workspace import (
    DESIGN_FLAGS,
    PRIMARY,
    anomalies_of,
    dictionary_of,
    dispositions_of,
    findings_of,
    is_exploring,
    limits_of,
    outcome_column,
    question_rows,
    sources_of,
    survey_answers,
    survey_design,
)

SNAPSHOT_ID = "dataset-snapshot"
_CARD_ROLE = {"outcome": "target", "exposure": "input", "covariate": "input", "filter": "input"}
#: Counts that can be small. The snapshot shows none of them between 1 and ``min_cell - 1``.
_SMALL = ("failing", "below", "above", "n_missing", "n_changed", "rows_checked")


# -- data_card.json and data_card.md ----------------------------------------------------------


NO_DATASET_CHOSEN = "NO_DATASET_CHOSEN"


def validation_licence_gaps(ws: Workspace) -> list[str]:
    """One gap per validation source with no recorded licence. The Platform sends the file of a
    validation source without one and the source is never joined, so the work goes on."""
    return [
        f"source {s['id']}: the licence of this validation source is not recorded"
        for s in sources_of(ws)
        if s["role"] == "validation" and not s.get("licence")
    ]


def _card(ws: Workspace) -> DataCard:
    if ws.get("data_card") is None:
        # The run came without data and imported none: there is nothing to hand off.
        searched = bool((ws.get("public_data") or {}).get("searches"))
        raise StepError(
            NO_DATASET_CHOSEN,
            "No dataset was imported. "
            + (
                "The public datasets found are listed in candidates.md: request access to one, "
                "or upload your own dataset, then start a new run."
                if searched
                else "Upload a dataset, then start a new run."
            ),
        )
    card = DataCard.model_validate(ws.get("data_card"))
    rows = {r["column"]: r for r in dictionary_of(ws)}
    for v in card.variables:
        row = rows.get(v.name)
        if row is None:
            continue
        v.role = _CARD_ROLE.get(row.get("role"), "none" if row.get("role") == "key" else v.role)
        if (
            row.get("source_marks", {}).get("meaning") in ("model", "researcher")
            and not v.description
        ):
            v.description = row.get("meaning")
    gaps = [
        f"dictionary: {r['column']}: time axis unknown"
        for r in rows.values()
        if r.get("role") != "key" and r.get("time_axis") == "unknown"
    ]
    gaps += validation_licence_gaps(ws)
    gaps += [f"plan: {p['what']}: {p['reason']}" for p in ws.get("plan_requirements") or []]
    gaps += [f"{f['column']}: {f['flag']}" for f in (ws.get("leakage") or {}).get("flags", [])]
    if (attributes := ws.get("source_attributes")) and not attributes.get("confirmed"):
        gaps.append(
            "source attributes: measurement, design, sampling, the larger set and whether the "
            "sample represents it are the agent's reading; the researcher has not confirmed them"
        )
    answers = survey_answers(ws)
    for v in card.variables:
        roles = [DESIGN_FLAGS[f].replace("strata", "stratum") for f in v.flags if f in DESIGN_FLAGS]
        if roles and v.name not in answers:
            gaps.append(
                f"survey design: {v.name} may be a {' or '.join(roles)} of the sample and the "
                "researcher has not said; analyses assume a simple random sample"
            )
    if design := survey_design(ws):
        card.design = SurveyDesign(**design)
    card.sensitive = marks_of(ws)
    card.gaps = list(dict.fromkeys([*card.gaps, *gaps]))
    for record in (ws.get("questions") or {}).get("access", []):
        access = AccessRecord.model_validate(record)
        if access not in card.access:
            card.access.append(access)
    return card


def build_data_card(ws: Workspace) -> dict[str, Any]:
    return to_jsonable(_card(ws).model_dump(mode="json"))


def build_final_card(ws: Workspace) -> dict[str, Any]:
    """The hand-off at the end of the run. A not_fit verdict raises its signal here, so it
    reaches the published metadata even when the agent never accepted the verdict."""
    signal_not_fit(ws)
    return build_data_card(ws)


def build_data_card_markdown(ws: Workspace) -> str:
    stored = ws.get("fitness")
    shown = (
        (Fitness(stored["verdict"]), stored["reasons"], stored["rules"])
        if stored is not None
        else verdict(ws)
    )
    return render_markdown(
        _card(ws),
        fitness=shown,
        accepted=bool(stored and stored.get("accepted")),
        attributes=ws.get("source_attributes") or {},
    )


# -- dataset_snapshot.json --------------------------------------------------------------------


def _scrub(node: Any, min_cell: int) -> Any:
    """``node`` with every small count in ``_SMALL`` replaced by None."""
    if isinstance(node, dict):
        return {
            k: None
            if k in _SMALL and isinstance(v, int) and not isinstance(v, bool) and 0 < v < min_cell
            else _scrub(v, min_cell)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_scrub(v, min_cell) for v in node]
    return node


def _fitness(ws: Workspace) -> tuple[Fitness, list[str], list[str]]:
    stored = ws.get("fitness")
    if stored is not None:
        return Fitness(stored["verdict"]), stored["reasons"], stored["rules"]
    computed = verdict(ws)
    if computed is not None:
        return computed
    missing = (
        "the verdict was not computed: the question map, split or source attributes are missing"
    )
    return Fitness.not_fit, [missing], []


def _data_checks(ws: Workspace) -> list[dict]:
    stored = ws.get("data_checks") or {"checks": [], "runs": {}}
    listed: list[dict[str, Any]] = [
        {**c, "run": stored["runs"].get(c["id"])} for c in stored["checks"]
    ]
    listed += [
        {
            "id": f"{w['kind']}:{'+'.join(w['columns'])}",
            "kind": w["kind"],
            "columns": w["columns"],
            "reason": w["reason"],
        }
        for w in ws.get("check_waivers") or []
    ]
    listed += [
        {
            "id": f"leakage:{f['column']}",
            "kind": "leakage_flag",
            "columns": [f["column"]],
            "flag": f["flag"],
        }
        for f in (ws.get("leakage") or {}).get("flags", [])
    ]
    return listed


def build_snapshot(ws: Workspace) -> DatasetSnapshot:
    min_cell = limits_of(ws).min_cell
    kind, reasons, rules = _fitness(ws)
    outcome = outcome_column(ws)
    attributes = ws.get("source_attributes")
    # The later stages map the validation source's columns through its harmonisation pairs.
    harmonisation = ws.get("harmonisation")
    pairs_of = (
        {harmonisation["source_id"]: {k: harmonisation[k] for k in ("pairs", "absent")}}
        if harmonisation
        else {}
    )
    sources = [
        {
            **s,
            **({"attributes": attributes} if attributes and s["id"] == PRIMARY else {}),
            **({"harmonisation": pairs_of[s["id"]]} if s["id"] in pairs_of else {}),
        }
        for s in sources_of(ws)
    ]
    rows = [
        {
            **r,
            **(
                {"defined_outcome": True}
                if r["kind"] == "outcome" and r.get("column") == outcome
                else {}
            ),
        }
        for r in question_rows(ws)
    ]
    snapshot = {
        "id": SNAPSHOT_ID,
        "version": 1,
        "sources": sources,
        "table_model": ws.get("table_model") or {},
        "profile": {"quality": ws.get("profile") or {}, "anomalies": anomalies_of(ws)},
        "dictionary": dictionary_of(ws),
        "cleaning_recipe": {
            **(ws.get("cleaning_recipe") or {}),
            "plan_requirements": ws.get("plan_requirements") or [],
        },
        "question_map": rows,
        "split": ws.get("split") or {},
        "source_roles": {s["id"]: s["role"] for s in sources_of(ws)},
        "fitness": kind,
        "fitness_reasons": reasons,
        "fitness_rules": rules,
        "data_checks": _data_checks(ws),
        "sensitive_columns": {m.column: m.kind for m in marks_of(ws)},
        "findings": findings_of(ws),
        "dispositions": dispositions_of(ws),
        "sensitivity_requests": [r.model_dump(mode="json") for r in sensitivity_requests(ws)],
        "pair_fitness": [p.model_dump(mode="json") for p in pair_fitness_of(ws)],
        "skipped_checks": published_skipped(ws),
        "timeline": timeline.model_dump(mode="json") if (timeline := timeline_of(ws)) else None,
    }
    return DatasetSnapshot.model_validate(_scrub(to_jsonable(snapshot), min_cell))


# -- brief.json and brief.md ------------------------------------------------------------------


def _brief(ws: Workspace) -> DatasetBrief | None:
    """The brief of an explore_dataset run whose question is chosen; no other run has one."""
    outcome, doc = ws.get("outcome"), ws.get("questions")
    if not is_exploring(ws) or not outcome or not doc:
        return None
    chosen = next((q for q in doc["questions"] if q["id"] == outcome.get("question_id")), None)
    if chosen is None:
        return None
    return DatasetBrief(
        data_card_sha256=sha256(encode(build_data_card(ws))),
        questions=[Question.model_validate(q) for q in doc["questions"]],
        chosen=Chosen(question_id=chosen["id"], text=chosen["text"], source="proposed"),
        domains=list((ws.get("intent") or {}).get("domains", [])),
    )


def build_brief(ws: Workspace) -> dict[str, Any] | None:
    brief = _brief(ws)
    return None if brief is None else to_jsonable(brief.model_dump(mode="json"))


def build_brief_markdown(ws: Workspace) -> str | None:
    brief = _brief(ws)
    return None if brief is None else render_brief(brief, _card(ws))
