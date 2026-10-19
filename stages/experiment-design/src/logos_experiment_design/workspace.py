"""The science workspace of one run.

The agents, calculators and publication rules work on a filesystem ``RunStore`` (stage folders,
checksummed manifests, an event journal). Each engine step opens the workspace of its run, does
its part of the science there and returns the files it made as step outputs. The engine owns the
run loop, gates, events to the Platform and recovery; the workspace owns the science state.
"""

import hashlib
import tempfile
from collections.abc import Callable
from pathlib import Path

from logos_engine import RunContext, StepError, StepResult

from logos_experiment_design.activity import activity_of
from logos_experiment_design.agents.prompts import snapshot
from logos_experiment_design.budget import Budget
from logos_experiment_design.client import JudgeFactory
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Profile, WorkflowError
from logos_experiment_design.inputs import write_hypotheses
from logos_experiment_design.persistence.store import RunStore, StoreChange
from logos_experiment_design.runtime.jev import Judge


def set_plan(store: RunStore, stage: int, name: str) -> None:
    """Make a document the current plan: unreviewed and not approved until a check says so."""
    text = store.read(stage, name)
    store.update(
        plan_stage=stage,
        plan_name=name,
        plan_hash=hashlib.sha256(text.encode()).hexdigest(),
        review_complete=False,
        approval="pending",
    )


def keep_best_plan(store: RunStore) -> bool:
    """True when a readable plan whose hash still matches is current; else fall back to S3."""
    state = store.state
    if state.plan_stage is not None and state.plan_name and state.plan_hash:
        try:
            text = store.read(state.plan_stage, state.plan_name)
            if hashlib.sha256(text.encode()).hexdigest() == state.plan_hash:
                return True
        except (OSError, WorkflowError):
            pass
    if store.valid(3):
        set_plan(store, 3, "draft_plan.md")
        return True
    return False


class Run:
    """One step's view of the run: the context, the workspace store, models and limits."""

    def __init__(
        self,
        ctx: RunContext,
        store: RunStore,
        cfg: RunConfig,
        judge_factory: JudgeFactory,
    ):
        self.ctx = ctx
        self.store = store
        self.cfg = cfg
        self._judge_factory = judge_factory
        self._judge: Judge | None = None

    @property
    def llm(self):
        return self.ctx.llm("stage")

    @property
    def review_llm(self):
        return self.ctx.llm("review")

    @property
    def judge(self) -> Judge:
        if self._judge is None:
            secret = self.ctx.integrations.get("typesafe")
            if secret is None or not secret.get_secret_value():
                raise StepError("INTEGRATION_MISSING", "the typesafe integration key is missing")
            self._judge = self._judge_factory(
                secret.get_secret_value(), self.ctx.settings.jev_model
            )
        return self._judge

    @property
    def stopped(self) -> bool:
        """An earlier step ended the science early (R1); later steps only hand on."""
        return self.store.state.stopped

    def files(self, stage: int, *names: str) -> dict[str, str]:
        """The named files of a stage folder that exist, as step outputs."""
        found = {}
        for name in names:
            try:
                found[name] = self.store.read(stage, name)
            except (FileNotFoundError, WorkflowError):
                continue
        return found

    def stop(self, reason: str, outputs: dict[str, str] | None = None) -> StepResult:
        """R1: a limit or a workflow error ends the run on its best plan, unreviewed.

        Without any plan the run fails (``no_plan``).
        """
        store = self.store
        store.event("workflow.stop", {"reason": reason})
        if not keep_best_plan(store):
            raise StepError("no_plan", f"The run ended before any plan existed: {reason}")
        store.update(stopped=True, review_complete=False)
        return StepResult(outputs=outputs or {}, review_complete=False, gaps=[reason])


class Workspaces:
    """Where the workspaces live and how a step opens one."""

    def __init__(self, root: Path, judge_factory: JudgeFactory):
        self.root = Path(root)
        self.judge_factory = judge_factory

    def home(self, ctx: RunContext) -> Path:
        return self.root / ctx.run_id / "workspace"

    def open(self, ctx: RunContext, *, create: bool = False, listen: bool = True) -> Run:
        """Open the workspace of the run. ``listen`` forwards its activity to the Platform;
        gate callbacks turn it off because they run outside a step."""
        home = self.home(ctx)
        if not (home / ctx.run_id / "checkpoint.json").is_file():
            if not create:
                raise StepError("WORKSPACE_MISSING", "the run workspace does not exist")
            self._create(ctx, home)
        store = RunStore(home / ctx.run_id)
        if listen:
            store.subscribe(_bridge(ctx))
        requests = sum(
            1
            for e in store.events()
            if e["kind"] == "researcher.response" and e["data"].get("action") == "REQUEST_CHANGES"
        )
        cfg = _run_config(ctx, max_refinements=ctx.limits.max_auto_revisions + requests)
        return Run(ctx, store, cfg, self.judge_factory)

    def _create(self, ctx: RunContext, home: Path) -> None:
        cfg = _run_config(ctx)
        with tempfile.TemporaryDirectory() as tmp:
            source = write_hypotheses(ctx, Path(tmp))
            try:
                store = RunStore.create(
                    home,
                    [source],
                    {"run": cfg.model_dump(mode="json")},
                    snapshot(),
                    run_id=ctx.run_id,
                )
            except WorkflowError as exc:
                raise StepError("VALIDATION_ERROR", str(exc)) from None
        store.update(
            # Every run has a profile; an empty one runs the base pack.
            profile=Profile(**ctx.profile.model_dump()),
        )


def _run_config(ctx: RunContext, **extra) -> RunConfig:
    """Science limits of this run: the run's settings plus the engine's token cap."""
    s = ctx.settings
    return RunConfig(
        jev_max_calls=s.jev_max_calls,
        task_max_turns=s.task_max_turns,
        task_max_tokens=s.task_max_tokens,
        budget=Budget(ctx.limits.llm_token_cap, ctx.usage),
        **extra,
    )


def _bridge(ctx: RunContext) -> Callable[[StoreChange], None]:
    """Forward the workspace's activity to the Platform through the engine's event log."""

    def listener(change: StoreChange) -> None:
        if change[0] != "event":
            return
        activity = activity_of(change[1], change[2])
        if activity is not None:
            ctx.emit(
                activity["type"],
                {**activity.get("payload", {}), "actor": activity["actor"]},
                summary=activity["summary"],
            )

    return listener
