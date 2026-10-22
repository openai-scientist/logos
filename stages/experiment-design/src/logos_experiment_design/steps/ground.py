"""Ground: datasets, benchmarks, baselines and public code, each with a verified source.

Runs on every run. The surveyor starts from what the input evidence names; the pack of the
profile adds its registry (the base pack has none).
"""

from logos_engine import RunContext, StepResult

from logos_experiment_design.agents.resources.github import GitHubClient
from logos_experiment_design.agents.resources.hf import HFClient
from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc
from logos_experiment_design.agents.resources.pypi import PyPIClient
from logos_experiment_design.agents.resources.step import render, run_resources
from logos_experiment_design.agents.resources.zenodo import ZenodoClient
from logos_experiment_design.data_card import stored_card
from logos_experiment_design.inputs import selected_ids
from logos_experiment_design.packs import load_pack
from logos_experiment_design.steps.guard import guarded
from logos_experiment_design.workspace import Run, Workspaces


def pending_comment(run: Run) -> str | None:
    """The latest researcher comment on the resources that no regeneration has answered."""
    events = run.store.events()
    comments = [e["data"]["text"] for e in events if e["kind"] == "resources.comment"]
    regenerated = sum(1 for e in events if e["kind"] == "resources.regenerated")
    return comments[-1] if len(comments) > regenerated else None


def _uploaded_dataset(run: Run) -> None:
    """Data role "analysis": the one resource is the dataset the researcher uploaded, as the
    data card describes it. No survey, no scout, no Hub call."""
    store = run.store
    store.update(stage=2)
    card = stored_card(store.path)
    source = card.source
    dataset = Resource(
        resource_id=card.dataset_id,
        kind="dataset",
        name=card.title,
        origin="researcher",
        sha256=source.sha256,
        size_bytes=source.size_bytes,
        license=source.license,
        status="verified",
        reasons=["uploaded by the researcher; described by the data card"],
        hypothesis_ids=selected_ids(run.ctx),
    )
    doc = ResourcesDoc(resources=[dataset], minimums={"benchmark": 0, "baseline": 0}, shortfalls=[])
    store.write(3, "resources.json", doc.model_dump_json(by_alias=True, indent=2))
    store.write(3, "resources.md", render(doc))


def _body(run: Run) -> StepResult:
    store = run.store
    if store.state.role == "analysis":
        if not (store.path / "stage-03" / "resources.json").is_file():
            _uploaded_dataset(run)
        return StepResult(outputs=run.files(3, "resources.json", "resources.md"))
    comment = pending_comment(run)
    if not (store.path / "stage-03" / "resources.json").is_file() or comment is not None:
        # Same stage number as framing, so a rerun keeps its agent task names.
        store.update(stage=2)
        settings = run.ctx.settings
        token = run.ctx.integrations.get("huggingface")
        hf = HFClient(token=token.get_secret_value() if token else None)
        github = GitHubClient()
        zenodo = ZenodoClient()
        pypi = PyPIClient()
        try:
            run_resources(
                store,
                run.llm,
                run.cfg,
                load_pack(store.state.profile),
                hf,
                github=github,
                zenodo=zenodo,
                pypi=pypi,
                comments=comment or "",
                scout_ctx=run.ctx if settings.resource_scout else None,
                scout_max=settings.resource_scout_max,
                ctx=run.ctx,
            )
        finally:
            hf.close()
            github.close()
            zenodo.close()
            pypi.close()
        if comment is not None:
            store.event("resources.regenerated", {"comment": comment})
    return StepResult(outputs=run.files(3, "resources.json", "resources.md"))


def run(spaces: Workspaces, ctx: RunContext) -> StepResult:
    return guarded(spaces, ctx, _body)
