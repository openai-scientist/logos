"""Step ``s2b_resources``: survey, select, acquire, validate and count minimums."""

from collections.abc import Callable
from datetime import datetime

from logos_engine import OpenAIClient, RunContext

from logos_experiment_design.agents.resources.acquire import acquire
from logos_experiment_design.agents.resources.github import GitHubClient
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc
from logos_experiment_design.agents.resources.pypi import PyPIClient
from logos_experiment_design.agents.resources.scout import scout_resources
from logos_experiment_design.agents.resources.select import select
from logos_experiment_design.agents.resources.survey import researcher_resources, survey
from logos_experiment_design.agents.resources.validate import check_minimums, validate
from logos_experiment_design.agents.resources.zenodo import ZenodoClient
from logos_experiment_design.config import RunConfig
from logos_experiment_design.packs import Pack
from logos_experiment_design.persistence.store import RunStore

STEP_KEY = "s2b_resources"


def _cell(value: object) -> str:
    return str(value if value not in (None, "") else "-").replace("|", r"\|").replace("\n", " ")


def render(doc: ResourcesDoc) -> str:
    lines = [
        "# Resources",
        "",
        "| Id | Kind | Name | Origin | Status | Revision | License | Contamination | Source |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in doc.resources:
        lines.append(
            "| "
            + " | ".join(
                _cell(v)
                for v in (
                    r.resource_id,
                    r.kind,
                    r.name,
                    r.origin,
                    r.status,
                    r.revision,
                    r.license,
                    r.contamination_risk,
                    r.source_url,
                )
            )
            + " |"
        )
    notes = [f"- {r.name}: {reason}" for r in doc.resources for reason in r.reasons]
    if notes:
        lines += ["", "## Notes", *notes]
    usage = [r for r in doc.resources if r.usage]
    if usage:
        lines += ["", "## Usage notes"]
        for r in usage:
            lines += ["", f"### {r.resource_id} ({r.name})", "", r.usage or ""]
    if doc.shortfalls:
        lines += ["", "## Limitations", *(f"- {item}" for item in doc.shortfalls)]
    return "\n".join(lines) + "\n"


def run_resources(
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    pack: Pack,
    hf: HFClient,
    *,
    github: GitHubClient | None = None,
    zenodo: ZenodoClient | None = None,
    pypi: PyPIClient | None = None,
    comments: str = "",
    now: Callable[[], datetime] = datetime.now,
    scout_ctx: RunContext | None = None,
    scout_max: int = 25,
    ctx: RunContext | None = None,
) -> ResourcesDoc:
    """``scout_ctx`` set: the resource scout surveys; the survey chain runs when it cannot."""
    brief = store.read(2, "research_brief.md")
    hypotheses = store.read(1, "hypothesis.md")

    def announce(kind: str, actor: str, items: list[Resource]) -> None:
        store.activity(
            f"experiment_design.resources.{kind}",
            actor=actor,
            summary=f"{actor} processed {len(items)} resources",
            step_key=STEP_KEY,
            payload={"count": len(items)},
        )

    researcher = researcher_resources(store.sources())
    scouted = (
        scout_resources(
            scout_ctx,
            store,
            llm,
            cfg,
            pack,
            hf,
            brief,
            hypotheses,
            researcher,
            github=github,
            pypi=pypi,
            limit=scout_max,
        )
        if scout_ctx is not None
        else None
    )
    if scouted is not None:
        candidates, gaps = scouted
    else:
        candidates, gaps = (
            survey(store, llm, cfg, pack, hf, brief, hypotheses, researcher, ctx=ctx),
            [],
        )
    announce("surveyed", "surveyor", candidates)
    chosen = select(store, llm, cfg, pack, candidates, brief, comments, hypotheses, ctx=ctx)
    announce("selected", "selector", chosen)
    fetched = [acquire(resource, hf, now, github, zenodo, pypi) for resource in chosen]
    announce("acquired", "acquirer", fetched)
    checked = [validate(resource) for resource in fetched]
    announce("validated", "validator", checked)
    doc = ResourcesDoc(
        resources=checked,
        minimums={"benchmark": pack.min_benchmarks, "baseline": pack.min_baselines},
        shortfalls=[*check_minimums(checked, pack), *(f"resource scout: {gap}" for gap in gaps)],
    )
    store.write(3, "resources.json", doc.model_dump_json(by_alias=True, indent=2))
    store.write(3, "resources.md", render(doc))
    return doc
