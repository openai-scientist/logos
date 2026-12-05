"""The code that runs before the agent: the two inputs, read and checked, and the objects the
tools and checks work from. A model sees nothing yet.

The hypotheses get the ids ``H1``, ``H2``... in the order of the set. The family structure is the
only draft code pre-fills; it needs no judgment, so the plan builder derives it on demand."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import DatasetSnapshot, HypothesisSet, content_hash
from logos_contract.handoff_dataset import SCALE_SHIFT, UNIT_BREAK
from logos_engine import RunContext, StepError, research_ledger
from logos_engine.harness import Actor, Workspace, load_views
from pydantic import ValidationError

from logos_experiment_design import families, ledger, names
from logos_experiment_design.collinearity import prelude_collinearity, prelude_exposure_copies
from logos_experiment_design.covariates import prelude_covariates
from logos_experiment_design.speaks_for import QUESTION_POPULATION
from logos_experiment_design.workspace import (
    CLAIM_TYPES,
    CONFIRM,
    EXPLORE,
    LIMIT_FIELDS,
    ROUND,
    chosen_findings,
    findings_of,
    put,
)

INVALID_PARAMS = "INVALID_PARAMS"
_HYPOTHESIS_FIELDS = (
    "statement",
    "claim_key",
    "claim_type",
    "primary",
    "exposure",
    "outcome",
    "covariates",
    "prediction",
    "draft_estimand",
    "confounders",
    "sesoi_suggestion",
    "evidence_trail",
    "prior_effect_range",
    "falsification",
    "origin",
)
#: What the hypothesis stage adds to an entry when it has it: ``inquiry`` (the rivals, each a named
#: alternative explanation, and the stakes), ``exploration`` (the scan trace of an
#: exploration-derived hypothesis), ``population`` (who it is about, the question map's population
#: rows) and ``construct_fit`` (how each concept is measured). Kept as given when present, left
#: out when absent.
_HYPOTHESIS_WHEN_PRESENT = (
    "inquiry",
    "exploration",
    "population",
    "construct_fit",
    "intent",
    "approved_by",
    "stratifiers",
)


def _read[M: (DatasetSnapshot, HypothesisSet)](
    ctx: RunContext, schema: str, model: type[M], what: str, stage: str
) -> M:
    file = ctx.input(schema)
    if file is None:
        raise StepError(
            INVALID_PARAMS,
            f"The run needs {what} as an input ({schema}). Run the {stage} stage first, or "
            "finish it if it ended without this object.",
        )
    try:
        return model.model_validate(json.loads(file.path.read_bytes()))
    except (ValueError, ValidationError) as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(
            INVALID_PARAMS, f"{what} (artifact {file.ref.artifact_id}) is not valid: {exc}"
        ) from exc


def _hypothesis(position: int, entry: dict[str, Any]) -> dict[str, Any]:
    hid = entry.get("id") or f"H{position}"
    if entry["claim_type"] not in CLAIM_TYPES:
        raise StepError(
            INVALID_PARAMS,
            f"{hid} has claim type {entry['claim_type']!r}; "
            f"the plan knows {', '.join(CLAIM_TYPES)}.",
        )
    return {
        "id": hid,
        **{field: entry[field] for field in _HYPOTHESIS_FIELDS},
        "contribution_type": entry["contribution_type"],
        **{field: entry[field] for field in _HYPOTHESIS_WHEN_PRESENT if entry.get(field)},
        # absent when no card covers the claim
        **({"prior_art_summary": found} if (found := entry.get("prior_art_summary")) else {}),
    }


def _testable(
    ws: Workspace, hypothesis_set: HypothesisSet, artifact: str, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The hypotheses of the set the plan can design, with ids by position in the set. A
    secondary one that names no exposure or no outcome variable cannot be designed: it is left out
    and the plan says so (a decision the researcher can reverse by sending the set back). The
    primary is the researcher's choice, so when it names none the stage stops, naming the set, and
    the hypothesis stage is sent back to fill it."""
    built = [_hypothesis(i, e) for i, e in enumerate(entries, start=1)]
    usable = [h for h in built if h["exposure"] and h["outcome"]]
    broken = [h["id"] for h in built if h.get("primary") and h not in usable]
    if broken or not usable:
        raise StepError(
            INVALID_PARAMS,
            f"The set {hypothesis_set.id} (artifact {artifact}) gives "
            + (f"its primary hypothesis {', '.join(broken)}" if broken else "no hypothesis")
            + " no exposure or no outcome variable, so there is nothing to design. "
            "Run the hypothesis stage again to fill them.",
        )
    for h in built:
        if h not in usable:
            missing = " and ".join(f for f in ("exposure", "outcome") if not h[f])
            ws.note_decided(
                f"{h['id']} is left out of the plan: the hypothesis set "
                f"{hypothesis_set.id} (artifact {artifact}) gives it no {missing} variable. "
                "To reverse: run the hypothesis stage again so it names its columns."
            )
    return usable


def _tried(ctx: RunContext) -> int | None:
    """How many directions the experiment tree tried on the exploration rows, when the execution
    stage sent the tree back; None when it did not, so no count is ever invented."""
    file = ctx.input(names.RESEARCH_TREE)
    if file is None:
        return None
    try:
        tried = json.loads(file.path.read_bytes()).get("counts", {}).get("tried")
    except (OSError, ValueError, AttributeError):
        return None
    return tried if isinstance(tried, int) and tried > 0 else None


def _round(
    ctx: RunContext, ws: Workspace, hypotheses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Fix the round of the stage and, in the second round, keep only the hypotheses of the
    findings the researcher chose. With no chosen finding this is the first experiment brief:
    the plan reads the exploration rows only and nothing is confirmed."""
    chosen = chosen_findings(ctx.request)
    ids = {str(c.get("hypothesis_id")) for c in chosen}
    kept = [h for h in hypotheses if h["id"] in ids]
    if chosen and not kept:
        raise StepError(
            INVALID_PARAMS,
            "The chosen findings name hypotheses the set does not hold: "
            + ", ".join(sorted(ids))
            + ". Send the findings back from the execution stage again.",
        )
    put(
        ws,
        ROUND,
        {
            "row_mode": CONFIRM if chosen else EXPLORE,
            "chosen": chosen,
            "tried": _tried(ctx) if chosen else None,
        },
        Actor.code,
    )
    return kept or hypotheses


def _missing_code_answers(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The codes the researcher read as missing at the data step, by column: the numbers of a
    ``suspect_code`` answer marked ``missing``. A ``keep`` answer and no answer give nothing."""
    found = []
    for c in body.get("confirmations") or []:
        if c["kind"] != "suspect_code":
            continue
        codes = []
        for value, said in ((c.get("answer") or {}).get("values") or {}).items():
            try:
                number = float(value)
            except ValueError:
                continue
            if said == "missing" and number not in codes:
                codes.append(number)
        if codes:
            found.append({"column": c["column"], "codes": sorted(codes)})
    return found


def prelude_inputs(ctx: RunContext, ws: Workspace) -> None:
    """Read the snapshot and the hypothesis set; write the objects built from them."""
    snapshot = _read(ctx, names.SNAPSHOT, DatasetSnapshot, "the dataset snapshot", "dataset")
    hypothesis_set = _read(
        ctx, names.HYPOTHESIS_SET, HypothesisSet, "the hypothesis set", "hypothesis"
    )
    body = snapshot.model_dump(mode="json")
    entries = [h.model_dump(mode="json") for h in hypothesis_set.hypotheses]
    held = ctx.input(names.HYPOTHESIS_SET)
    hypotheses = _testable(ws, hypothesis_set, held.ref.artifact_id if held else "", entries)
    hypotheses = _round(ctx, ws, hypotheses)
    rows = {r["column"]: r for r in body["dictionary"]}
    unknown = sorted(
        {
            v
            for h in hypotheses
            for v in (*h["exposure"], *h["outcome"], *h["covariates"])
            if v not in rows
        }
    )
    if unknown:
        raise StepError(
            INVALID_PARAMS,
            "The hypotheses name variables the dataset snapshot does not describe: "
            + ", ".join(unknown),
        )
    put(
        ws,
        "inputs",
        {
            "snapshot": {
                "id": snapshot.id,
                "version": snapshot.version,
                "hash": content_hash(snapshot),
            },
            "set": {
                "id": hypothesis_set.id,
                "version": hypothesis_set.version,
                "hash": content_hash(hypothesis_set),
                "sections": [
                    s.model_dump(mode="json", exclude={"content"})
                    for s in hypothesis_set.erp_sections
                ],
            },
        },
        Actor.code,
    )
    put(ws, "snapshot", body, Actor.code)
    put(ws, "not_studied", hypothesis_set.not_studied, Actor.code)
    ledger.seed(ws, hypothesis_set.decisions, ledger.earlier_answers(ctx, hypotheses))
    research_ledger.seed(
        ws,
        hypothesis_set.ledger,
        ledger.earlier_entries(ctx),
        research_ledger.asked_of(load_views(ctx), "experiment_design"),
    )
    if hypothesis_set.evidence_cards:
        put(ws, "evidence_cards", hypothesis_set.evidence_cards, Actor.code)
    put(ws, "hypotheses", hypotheses, Actor.code)
    ledger.imply_orders(ws)
    put(ws, "variables", body["dictionary"], Actor.code)
    named = {
        v
        for h in hypotheses
        for v in (*h["exposure"], *h["outcome"], *h["covariates"], *h.get("stratifiers", []))
    }
    put(
        ws,
        "hypothesis_variables",
        {
            "rows": [r for r in body["dictionary"] if r["column"] in named],
            "other_columns": sorted(set(rows) - named),
        },
        Actor.code,
    )
    put(
        ws,
        "families",
        {
            h["id"]: (
                families.fitting(rows.get(h["outcome"][0]), rows.get(h["exposure"][0]))
                if len(h["outcome"]) == len(h["exposure"]) == 1
                else sorted(f.value for f in families.registered())
            )
            for h in hypotheses
        },
        Actor.code,
    )
    put(
        ws,
        "measures",
        {
            h["id"]: families.measures(rows.get(h["outcome"][0]), rows.get(h["exposure"][0]))
            for h in hypotheses
            if len(h["outcome"]) == len(h["exposure"]) == 1
        },
        Actor.code,
    )
    put(ws, "limits", {name: getattr(ctx.settings, name) for name in LIMIT_FIELDS}, Actor.code)
    if ctx.settings.outcome_tasks:
        put(ws, "design_outcome_task", True, Actor.code)
    put(
        ws,
        "prior_unseals",
        [p.model_dump(mode="json") for p in ctx.request.inputs.prior_unseals],
        Actor.code,
    )
    split = dict(body["split"] or {})
    put(
        ws,
        "split",
        {
            k: split.get(k)
            for k in (
                "kind",
                "fractions",
                "sizes",
                "parts",
                "n_rows",
                "n_complete",
                "mask_digest",
                "method",
            )
        }
        | {
            "required_n": split.get("required_n"),
            "unit_column": split.get("unit_column"),
            "copy_rule": split.get("copy_rule"),
            "analysis_unit": split.get("analysis_unit"),
            "outcomes": split.get("outcomes") or [],
        },
        Actor.code,
    )
    # In a confirmation round the researcher meets the state of the confirmation rows before any
    # question: the agent reads it here, and the lock question offers the plan on every row.
    from logos_experiment_design.tools.lock import partition_facts  # noqa: PLC0415

    if (facts := partition_facts(ws)) is not None:
        put(ws, "partition", facts, Actor.code)
    put(
        ws,
        "validation_sources",
        [s for s in body["sources"] if s.get("role") == "validation"],
        Actor.code,
    )
    put(
        ws,
        "plan_requirements",
        (body["cleaning_recipe"] or {}).get("plan_requirements") or [],
        Actor.code,
    )
    put(ws, "findings", body.get("findings") or [], Actor.code)
    put(ws, "sensitivity_requests", body.get("sensitivity_requests") or [], Actor.code)
    # the outcomes whose 0s the researcher answered for at the data step, with the columns measured
    # earlier and the answer: "exclude" sets a rule, "keep" sets none unless they type one
    put(
        ws,
        "outcome_floors",
        [
            {
                "column": c["column"],
                "earlier": list(c["answer"]["earlier"]),
                "status": c["answer"]["status"],
            }
            for c in body.get("confirmations") or []
            if c["kind"] == "outcome_floor"
            and c["answer"].get("status") in ("exclude", "keep")
            and c["answer"].get("earlier")
        ],
        Actor.code,
    )
    # the codes the researcher read as missing at the data step, by column: only an answer of
    # "missing" is kept, so a "keep" answer and no answer change nothing
    put(ws, "missing_code_answers", _missing_code_answers(body), Actor.code)
    # A scale_shift finding lists the column first, then the column whose levels mark the rows.
    put(
        ws,
        "unit_shifts",
        [
            {"column": f.columns[0], "by": f.columns[1], "levels": list(f.levels)}
            for f in findings_of(ws)
            if f.check_id == SCALE_SHIFT and len(f.columns) == 2
        ],
        Actor.code,
    )
    # A unit_break finding lists the column first, then the column whose value marks the cut.
    put(
        ws,
        "unit_breaks",
        [
            {"column": f.columns[0], "by": f.columns[1], "cut": f.cut}
            for f in findings_of(ws)
            if f.check_id == UNIT_BREAK and len(f.columns) == 2 and f.cut is not None
        ],
        Actor.code,
    )
    # A column with no levels (an identifier, a measured number) cannot name a population by a
    # filter: the requirement becomes a limitation that the plan states. So does a row the
    # researcher did not approve (coverage_by is anything but researcher): a model's reading of the
    # population is no reason to drop rows, and the plan says it limits the claim.
    no_levels = {
        row["column"]
        for row in body["dictionary"] or []
        if row.get("measure") in NUMERIC_MEASURES or row.get("role") == "key"
    }
    required, limited, asked = [], [], []
    for row in body["question_map"] or []:
        if row.get("kind") != "population" or not row.get("column"):
            continue
        entry = {"column": row["column"], "requirement": row["requirement"]}
        asked.append(
            {
                **entry,
                "levels": list(row.get("levels") or []),
                "confirmed": row.get("coverage_by") == "researcher",
                "no_levels": row["column"] in no_levels,
            }
        )
        if row["column"] in no_levels:
            limited.append(entry)
        elif row.get("coverage_by") != "researcher":
            limited.append({**entry, "why": "unconfirmed"})
        else:
            required.append(entry)
    put(ws, "population_requirements", required, Actor.code)
    put(ws, "population_limitations", limited, Actor.code)
    # who the question is about, as the question map names it: what the rows run are compared with
    put(ws, QUESTION_POPULATION, asked, Actor.code)


#: The copies of an exposure are found before the default covariates, which leave them out.
def prelude_bank_design(ctx: RunContext, ws: Workspace) -> None:
    """The Writing Bank's designs and their threats, from the run's frame when it reached the
    stage: what the agent chooses the study's design among, and reads each threat of."""
    from logos_contract import ResearchCase  # noqa: PLC0415
    from logos_contract.artifacts.writing_bank import WritingBankFrame  # noqa: PLC0415

    from logos_experiment_design.tools.bank_design import (  # noqa: PLC0415
        BANK_DESIGN,
        STUDY_QUESTION,
        bank_design_of,
    )

    try:
        asked = ResearchCase.from_params(ctx.params).problem.text
    except (ValueError, AttributeError):
        asked = ""
    if asked:
        # what the study asks, which the plan's estimands must answer
        put(ws, STUDY_QUESTION, {"text": asked}, Actor.code)
    file = ctx.input(names.BANK_FRAME)
    if file is None:
        return
    try:
        frame = WritingBankFrame.model_validate_json(file.path.read_bytes())
    except (OSError, ValueError):
        return
    found = bank_design_of(frame)
    if found is not None:
        put(ws, BANK_DESIGN, found, Actor.code)


PRELUDE = [
    prelude_inputs,
    prelude_bank_design,
    prelude_exposure_copies,
    prelude_covariates,
    prelude_collinearity,
]
