"""The code steps that run before the Scribe: read the inputs and check that they belong together,
build the facts, claims and limitations, resolve the references, draw the figures and render the
first formats."""

from __future__ import annotations

import json
from collections.abc import Callable

from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HandoffObject,
    LiteratureBase,
    Lock,
    content_hash,
)
from logos_engine import RunContext, StepError
from logos_engine.harness import Workspace
from pydantic import ValidationError

from logos_paper import names
from logos_paper.facts import build_facts, known_years
from logos_paper.figures import draw_figures
from logos_paper.lexicon import build_claims
from logos_paper.limitations import build_limitations
from logos_paper.literature import Resolver, build_references
from logos_paper.pack import refresh_formats
from logos_paper.settings import PaperSettings
from logos_paper.workspace import claims_json, inputs_of, limits_of, put

INVALID_PARAMS = "INVALID_PARAMS"
_INPUTS = (
    ("bundle", names.BUNDLE, EvidenceBundle, "the evidence bundle", "execution"),
    ("plan", names.PLAN, AnalysisPlan, "the analysis plan", "experiment design"),
    ("lock", names.LOCK, Lock, "the lock", "experiment design"),
    ("snapshot", names.SNAPSHOT, DatasetSnapshot, "the dataset snapshot", "dataset"),
    ("literature", names.LITERATURE, LiteratureBase, "the literature base", "hypothesis"),
)


def _read[M: HandoffObject](
    ctx: RunContext, schema: str, model: type[M], what: str, stage: str
) -> M:
    file = ctx.input(schema)
    if file is None:
        raise StepError(
            INVALID_PARAMS,
            f"The run needs {what} as an input ({schema}). Run the {stage} stage first.",
        )
    try:
        return model.model_validate(json.loads(file.path.read_bytes()))
    except (ValueError, ValidationError) as exc:
        raise StepError(INVALID_PARAMS, f"{what} is not valid: {exc}") from exc


def provenance_problems(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    lock: Lock,
    snapshot: DatasetSnapshot,
    base: LiteratureBase,
) -> list[str]:
    """Why the inputs are not one study: the bundle must pin the plan, the lock and the snapshot
    it was computed from, the lock must lock this plan, and the literature base must be built
    on this snapshot when it pins one."""
    problems = []
    for what, obj in (("plan", plan), ("lock", lock), ("snapshot", snapshot)):
        pinned = bundle.pinned.get(obj.id)
        if pinned is None:
            problems.append(f"the evidence bundle does not pin the {what} {obj.id}")
        elif pinned != content_hash(obj):
            problems.append(
                f"the evidence bundle was computed from another version of the {what} {obj.id}"
            )
    if lock.spec_hash != content_hash(plan):
        problems.append("the lock locks another version of the analysis plan")
    pinned = base.pinned.get(snapshot.id)
    if pinned is not None and pinned != content_hash(snapshot):
        problems.append("the literature base was built on another version of the snapshot")
    return problems


def prelude_inputs(ctx: RunContext, ws: Workspace) -> None:
    """Read the five inputs and refuse a set that is not one study."""
    read = {
        key: _read(ctx, schema, model, what, stage) for key, schema, model, what, stage in _INPUTS
    }
    if not read["plan"].hypotheses:
        raise StepError(INVALID_PARAMS, "The analysis plan names no hypothesis.")
    problems = provenance_problems(
        read["bundle"], read["plan"], read["lock"], read["snapshot"], read["literature"]
    )
    if problems:
        raise StepError(
            INVALID_PARAMS,
            "The inputs are not one study: "
            + "; ".join(problems)
            + ". Send the plan, lock, snapshot and literature base the bundle was built on.",
        )
    for key, value in read.items():
        put(ws, key, value.model_dump(mode="json"))
    put(ws, "limits", {name: getattr(ctx.settings, name) for name in PaperSettings.model_fields})


def models_of(ctx: RunContext) -> dict[str, str]:
    """The model name of each role of this run (names only, never a key)."""
    models = ctx.request.models
    found = {"stage": models.stage.model, "review": models.review.model}
    if models.vision is not None:
        found["vision"] = models.vision.model
    return found


def prelude_facts(ctx: RunContext, ws: Workspace) -> None:
    """The facts table, the claims and the limitations: code reads them from the inputs."""
    inputs = inputs_of(ws)
    facts = build_facts(
        inputs.bundle,
        inputs.plan,
        inputs.snapshot,
        inputs.base,
        inputs.lock.locked_at,
        models_of(ctx),
    )
    put(ws, "facts", {k: v.model_dump(mode="json") for k, v in facts.items()})
    put(ws, "years", known_years(*(ws.get(key) for key in ("plan", "snapshot", "literature"))))
    put(ws, "claims", claims_json(build_claims(inputs.bundle, inputs.plan, inputs.snapshot)))
    limitations = build_limitations(
        inputs.bundle, inputs.plan, inputs.snapshot, limits_of(ws).low_power
    )
    put(ws, "limitations", [limitation.model_dump(mode="json") for limitation in limitations])


def prelude_references(resolve: Resolver) -> Callable[[RunContext, Workspace], None]:
    def step(ctx: RunContext, ws: Workspace) -> None:
        """The references: one per evidence card, citable only when doi.org resolves its DOI."""
        references, problems = build_references(
            inputs_of(ws).base, resolve, limits_of(ws).doi_timeout_seconds
        )
        put(ws, "references", [r.model_dump(mode="json") for r in references])
        put(ws, "reference_problems", problems)

    return step


def prelude_figures(ctx: RunContext, ws: Workspace) -> None:
    """Every plan figure slot drawn through the chart registry and checked against its records."""
    inputs = inputs_of(ws)
    drawn = draw_figures(inputs.bundle, inputs.plan)
    put(ws, "figures", [f.model_dump(mode="json") for f in drawn.figures])
    put(ws, "figure_problems", drawn.problems)


def prelude_formats(ctx: RunContext, ws: Workspace) -> None:
    refresh_formats(ws)
