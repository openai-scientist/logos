"""The bridge between the engine's step API and the stage-numbered science code.

The science functions read and write ``stage-NN/<file>`` through an :class:`ArtifactStore`. A
step opens a :class:`Workspace`: a temporary directory filled with the files of every earlier
step (read through ``ctx.read_bytes``, so the engine knows what the step depends on). The
files the step writes come back to the engine as flat outputs, named ``sNN.<path with __>``,
when the step finishes. Partial results and the model call log are different: they are saved at
once (``ctx.write``), so a paused or crashed step finds them again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from logos_contract import Finding
from logos_engine import AgentResult, RunContext, StepError, StepResult, run_agent
from logos_engine.store import write_atomic

from logos_hypothesis import names
from logos_hypothesis.kit import Job, Kit, LazyLiterature, read_job
from logos_hypothesis.llm.models import (
    LLMConfigError,
    LLMError,
    LLMRateLimited,
    LLMTimeout,
)
from logos_hypothesis.pipeline.contracts import CONTRACTS, missing_inputs, validate_stage
from logos_hypothesis.pipeline.gates import apply_screen_drops, quality_advisories
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.science.base import StageFailure
from logos_hypothesis.steps import upstream
from logos_hypothesis.storage.artifacts import ArtifactStore
from logos_hypothesis.timeline import STEP_STAGES, Timeline

logger = logging.getLogger(__name__)

FILES_INDEX = "files.json"  # names of the stage files this step wrote
SIDE_INDEX = "side.json"  # names of the partial results and call logs saved while it ran
PATH_SEP = "__"
STAGE_COUNT = 9

StageFn = Callable[[StageContext], Awaitable[list[str]]]
SCREEN_DECISION = "decision.json"  # papers dropped at the shortlist gate (a file of ``screen``)
FEEDBACK = "feedback.json"  # written by a gate that sends a step back; read by the rerun


def feedback_findings(findings: Iterable[Finding]) -> list[dict[str, Any]]:
    """Researcher findings in the shape ``revision_feedback`` reads (and a gate sends back)."""
    return [
        {
            "finding_id": f.finding_id,
            "locator": f.anchor.locator,
            "issue": f.issue,
            "suggestion": f.suggestion,
        }
        for f in findings
    ]


def gate_feedback(ctx: RunContext, source_step: str) -> dict[str, Any]:
    """What the gate after ``source_step`` sent back in the pass before this one, else ``{}``."""
    if not ctx.exists(source_step, FEEDBACK):
        return {}
    doc = ctx.read_json(source_step, FEEDBACK)
    return doc if doc.get("attempt") == ctx.attempt - 1 else {}


async def replay(ctx: RunContext, kit: Kit, step_key: str) -> None:
    """The content of a step the runner skips (resumed, or reused from a prior run)."""
    with Workspace(ctx, kit, step_key, (*upstream(step_key), step_key)) as ws:
        timeline = Timeline(ctx, ws.art, step_key=step_key)
        for stage in STEP_STAGES.get(step_key, ()):
            timeline.done(stage)


def file_name(stage: int, relpath: str) -> str:
    """The flat output name of ``stage-NN/<relpath>``."""
    return f"s{int(stage):02d}.{relpath.replace('/', PATH_SEP)}"


def split_file_name(name: str) -> tuple[int, str]:
    return int(name[1:3]), name[4:].replace(PATH_SEP, "/")


def read_doc(ctx: RunContext, step: str, stage: int, relpath: str) -> Any:
    """A JSON file of an earlier step, by its stage path."""
    return ctx.read_json(step, file_name(stage, relpath))


def read_rows(ctx: RunContext, step: str, stage: int, relpath: str) -> list[dict[str, Any]]:
    """The rows of a JSONL file of an earlier step."""
    text = ctx.read_text(step, file_name(stage, relpath))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def llm_code(exc: LLMError) -> str:
    if isinstance(exc, LLMConfigError):
        return "LLM_CONFIG"
    if isinstance(exc, LLMTimeout):
        return "LLM_TIMEOUT"
    if isinstance(exc, LLMRateLimited):
        return "LLM_RATE_LIMITED"
    return "LLM_ERROR"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MirroredArtifacts(ArtifactStore):
    """An ArtifactStore that also saves partial results and call logs to the step at once."""

    def __init__(self, run_dir: Path, mirror: Callable[[str, bytes], None]) -> None:
        super().__init__(run_dir)
        self._mirror = mirror

    def write_partial(self, stage: int, attempt: int, name: str, obj: Any) -> None:
        super().write_partial(stage, attempt, name, obj)
        path = self._partial_path(stage, attempt, name)
        self._mirror(f"p.{stage}.{attempt}.{name}", path.read_bytes())

    def write_llm_call(self, stage: int, attempt: int, label: str, record: Any) -> str:
        relpath = super().write_llm_call(stage, attempt, label, record)
        path = self.run_dir / relpath
        self._mirror(f"c.{stage}.{attempt}.{path.name}", path.read_bytes())
        return relpath

    def restore_side(self, name: str, data: bytes) -> None:
        kind, stage, attempt, rest = name.split(".", 3)
        if kind == "p":
            target = self._partial_path(int(stage), int(attempt), rest)
        else:
            target = self.llm_log_dir(int(stage), int(attempt)) / rest
        write_atomic(target, data)


class Workspace:
    """The files of the run as the science code sees them, for the duration of one step.

    ``upstream`` lists the earlier steps whose files are loaded, in order (a later step's file
    replaces an earlier one's). ``revises`` also loads this step's own output of the previous
    pass, where the revision logic of ``science.hypothesis_gen`` looks for it.
    """

    def __init__(
        self,
        ctx: RunContext,
        kit: Kit,
        step_key: str,
        upstream: tuple[str, ...],
        *,
        revises: bool = False,
    ) -> None:
        self.ctx = ctx
        self.kit = kit
        self.step_key = step_key
        self.warnings: list[tuple[int, str]] = []
        try:
            self.job: Job = read_job(ctx)
        except LLMError as exc:
            raise StepError(llm_code(exc), str(exc)) from exc
        self._tmp = tempfile.TemporaryDirectory(prefix="hypothesis-")
        self._side: list[str] = []
        self.art = MirroredArtifacts(Path(self._tmp.name), self._save_side)
        #: Sends what the stages find as content events (it only reads the stage files).
        self.timeline = Timeline(ctx, self.art)
        self._load(upstream)
        self._baseline = self._snapshot()
        if revises:
            self._load_previous_round()

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *exc: object) -> None:
        try:
            if exc_type is not None and issubclass(exc_type, StepError):
                self._report_warnings()  # a failed stage still says what it warned about
        finally:
            self._tmp.cleanup()

    # -- loading ------------------------------------------------------------------------

    def _load(self, upstream: tuple[str, ...]) -> None:
        ctx = self.ctx
        for key in upstream:
            if not ctx.exists(key, FILES_INDEX):
                continue
            for name in ctx.read_json(key, FILES_INDEX):
                stage, relpath = split_file_name(name)
                write_atomic(self.art.path(stage, relpath), ctx.read_bytes(key, name))
        self._apply_screen_decision()
        if ctx.exists(self.step_key, SIDE_INDEX):  # a try that was paused or interrupted
            self._side = list(ctx.read_json(self.step_key, SIDE_INDEX))
            for name in self._side:
                self.art.restore_side(name, ctx.read_bytes(self.step_key, name))

    def _apply_screen_decision(self) -> None:
        """Papers the researcher dropped at the screening gate leave the shortlist."""
        ctx = self.ctx
        if not (ctx.exists("screen", SCREEN_DECISION) and self.art.exists(5, "shortlist.jsonl")):
            return
        dropped = tuple(ctx.read_json("screen", SCREEN_DECISION).get("dropped") or ())
        if dropped:
            apply_screen_drops(self.art, dropped=dropped, note="dropped at the screening gate")

    def _load_previous_round(self) -> None:
        ctx = self.ctx
        if ctx.attempt < 2 or not ctx.exists(self.step_key, FILES_INDEX):
            return
        for name in ctx.read_json(self.step_key, FILES_INDEX):
            stage, relpath = split_file_name(name)
            target = (
                self.art.run_dir / "attempts" / str(ctx.attempt - 1)
                / f"stage-{stage:02d}" / relpath
            )  # fmt: skip
            write_atomic(target, ctx.read_bytes(self.step_key, name))
        # The first pass of this step wrote no set of its own: the one it loaded is the previous.
        fallback = self.art.path(8, "hypotheses.json")
        target = self.art.run_dir / "attempts" / str(ctx.attempt - 1) / "stage-08/hypotheses.json"
        if fallback.is_file() and not target.exists():
            write_atomic(target, fallback.read_bytes())

    def _snapshot(self) -> dict[tuple[int, str], str]:
        return {
            (n, rel): _sha(self.art.path(n, rel).read_bytes())
            for n in range(1, STAGE_COUNT + 1)
            for rel in self.art.list_files(n)
        }

    # -- side files ---------------------------------------------------------------------

    def _save_side(self, name: str, data: bytes) -> None:
        self.ctx.write(name, data)
        if name not in self._side:
            self._side.append(name)
        self.ctx.write(SIDE_INDEX, self._side)

    # -- running stages -----------------------------------------------------------------

    def stage_context(self, stage: Step, feedback: str = "") -> StageContext:
        ctx, kit, job = self.ctx, self.kit, self.job
        llm, reviewer = ctx.llm("stage"), ctx.llm("review")

        async def checkpoint() -> None:
            ctx.checkpoint()

        async def report(kind: str, data: dict[str, Any]) -> None:
            ctx.emit(
                names.PROGRESS,
                {"kind": kind, "stage": int(stage), **data},
                summary=f"{stage.name.lower()}: {kind}",
            )
            self.timeline.progress(int(stage), kind, data)

        async def agent(name: str, **kwargs: Any) -> AgentResult[Any]:
            limits = kwargs.get("limits")
            if limits is not None:  # the agent's cap, under the stage budget
                kwargs.setdefault("budget", ctx.budget.child(name, limits.max_tokens))
            return await run_agent(ctx, name, role="stage", **kwargs)

        return StageContext(
            run_id=ctx.run_id,
            attempt=ctx.attempt,
            stage=stage,
            topic=job.topic,
            domains=job.domains,
            constraints=job.constraints,
            settings=ctx.settings,
            llm=llm,
            literature=LazyLiterature(lambda: kit.literature(ctx, ctx.settings)),
            prompts=job.prompts,
            artifacts=self.art,
            reviewer=reviewer,
            reviewer_model=ctx.request.models.review.model,
            feedback=feedback,
            checkpoint=checkpoint,
            sleep=kit.sleep,
            report=report,
            review_phase=True,
            agent=agent,
            dataset=job.dataset,
        )

    async def run_stage(
        self, stage: Step, fn: StageFn, *, feedback: str = "", reset: bool = True
    ) -> list[str]:
        """Run one science function: inputs checked, bounded retries, output contract checked.

        A failure ends the step with the stage's error code; nothing is made up in its place.
        """
        missing = missing_inputs(stage, self.art)
        if missing:
            raise StepError("MISSING_INPUT", f"missing upstream artifacts: {', '.join(missing)}")
        sctx = self.stage_context(stage, feedback)
        # Said before the model is called: a stage that shows its result in one piece is not
        # silent until then.
        await sctx.progress("started")
        settings = self.ctx.settings
        attempts = 1 + settings.stage_max_retries
        warnings: list[str] = []
        for attempt in range(attempts):
            if reset:
                self.art.reset_stage(int(stage))
                self.timeline.reset(int(stage))
            sctx.try_index = attempt
            if attempt:
                await sctx.progress("restart")
            try:
                warnings = await fn(sctx)
                break
            except StageFailure as exc:
                self.warn(stage, exc.warnings)
                raise StepError(exc.code, exc.message) from exc
            except LLMError as exc:
                if exc.retryable and attempt + 1 < attempts:
                    logger.warning("stage %s: transient LLM error, retrying: %s", int(stage), exc)
                    await self.kit.sleep(settings.stage_retry_delay_sec * (attempt + 1))
                    continue
                raise StepError(llm_code(exc), str(exc)) from exc
        self.check(stage, warnings)
        return warnings

    async def call(self, sctx: StageContext, fn: Callable[[StageContext], Awaitable[Any]]) -> Any:
        """Run a science function that is not a whole stage (no reset, no contract check)."""
        try:
            return await fn(sctx)
        except StageFailure as exc:
            self.warn(sctx.stage, exc.warnings)
            raise StepError(exc.code, exc.message) from exc
        except LLMError as exc:
            raise StepError(llm_code(exc), str(exc)) from exc

    def check(self, stage: Step, warnings: list[str] | tuple[str, ...] = ()) -> None:
        """The stage's output contract, on what the workspace holds now."""
        findings = validate_stage(stage, self.art, self.job.dataset)
        # Soft problems never fail the stage; the generator already reported them (deduplicated).
        self.warn(stage, list(dict.fromkeys([*warnings, *findings.warnings, *findings.soft])))
        if findings.errors:
            raise StepError(CONTRACTS[stage].error_code, "; ".join(findings.errors[:8]))
        self.timeline.done(int(stage))

    def warn(self, stage: Step | int, warnings: list[str] | tuple[str, ...]) -> None:
        self.warnings.extend((int(stage), w) for w in warnings)

    # -- finishing ----------------------------------------------------------------------

    def collect(self) -> dict[str, bytes]:
        """The stage files this step wrote or changed, as flat outputs."""
        out: dict[str, bytes] = {}
        for stage in range(1, STAGE_COUNT + 1):
            for relpath in self.art.list_files(stage):
                data = self.art.path(stage, relpath).read_bytes()
                if self._baseline.get((stage, relpath)) != _sha(data):
                    out[file_name(stage, relpath)] = data
        return out

    def finish(
        self,
        extra: dict[str, Any] | None = None,
        *,
        next: str | None = None,  # noqa: A002 - the StepResult field
        review_complete: bool | None = None,
        gaps: list[str] | None = None,
    ) -> StepResult:
        """Hand the step's files to the engine and report what the science code warned about."""
        outputs: dict[str, Any] = dict(self.collect())
        outputs[FILES_INDEX] = sorted(outputs)
        for stage in sorted({split_file_name(name)[0] for name in outputs if name != FILES_INDEX}):
            self.timeline.done(stage)  # what changed after its contract check (labels, a review)
        outputs.update(extra or {})
        self._report_warnings()
        return StepResult(
            outputs=outputs, next=next, review_complete=review_complete, gaps=list(gaps or [])
        )

    def _report_warnings(self) -> None:
        warnings, self.warnings = self.warnings, []
        for stage, text in warnings:
            self.ctx.emit(names.WARNING, {"stage": stage, "text": text}, summary=text[:240])

    def advisories(self, stages: tuple[Step, ...]) -> None:
        """Advisory quality checks after the stages of this step, in both modes."""
        for stage in stages:
            for note in quality_advisories(stage, self.art):
                self.ctx.emit(
                    names.ADVISORY, {"stage": int(stage), "text": note}, summary=note[:240]
                )
