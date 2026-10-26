"""``code``: a coding agent writes the analysis of each row the registry has no family for.

The agent works on the synthetic copy only: ``run_on_synthetic`` queues an ``agent_trial`` job and
returns the runner's firewalled estimate or the error type and line. After ``submit`` code
calibrates the bundle (a planted effect, its reverse and a null), and the Platform seals the
bundles that pass. A bundle that fails calibration is not sealed; its row is not tested. Without
an agent row the step writes nothing.
"""

from __future__ import annotations

import hashlib
from typing import Any

from logos_contract import (
    Bundle,
    BundleDigest,
    BundleSeal,
    Calibration,
    JobRequest,
    JobResult,
    Plant,
)
from logos_contract.artifacts import DataCard, Hypothesis
from logos_contract.artifacts.experiment_design import ExperimentIndex, IndexedExperiment
from logos_engine import (
    AgentLimits,
    Finish,
    RunContext,
    StepError,
    StepResult,
    Tool,
    Trace,
    observe,
    run_agent,
)
from logos_engine.publish import PlatformClosed, PlatformError
from pydantic import BaseModel

from logos_execution import calibration, inputs, judge_rules
from logos_execution.steps import prepare

STEP = "code"
CODE = "code.json"
SEAL_REFUSED = "BUNDLE_SEAL_REFUSED"
TRIAL_OK = "trial_ok"

SYSTEM = """You write the analysis code of one research hypothesis before any real result exists.

Bundle contract. The code is one Python module that defines `analyze(frame) -> dict`. The dict
has the keys value, ci_low, ci_high, ci90_low, ci90_high, p_value and n_used: the estimate, its
95% interval, its 90% interval, its two-sided p-value and the number of rows used. The frame is a
pandas DataFrame that holds only the columns the analysis declares (outcome, exposure and
covariates). The code cannot read a file, use the network or touch any other column; reading a
column that is not declared fails the row.

You work on a synthetic copy of the data. It keeps the marginal distribution of each column and
nothing else, so no relation in it is real and its estimate says nothing about the hypothesis.
Use it only to check that your code runs and returns the right keys.

Tools. `write_analysis(code)` replaces the current module. `run_on_synthetic()` runs the current
module on the synthetic copy and returns the estimate, or the error type and line. `submit()`
ends your work; call it only after `run_on_synthetic` succeeded on the current code. Code then
plants a known effect in the synthetic copy, in both directions and not at all, and checks that
your code finds it with the right sign and finds nothing in the null. Write the estimate so that
a positive value means a higher outcome with a higher exposure."""


class WriteArgs(BaseModel):
    code: str


class NoArgs(BaseModel):
    pass


class Submitted(BaseModel):
    summary: str = ""  # one line on what the code does


class _Workspace:
    """The agent's current module for one row, and the trial requests built from it."""

    def __init__(
        self,
        ctx: RunContext,
        base: JobRequest,
        index: ExperimentIndex,
        experiment: IndexedExperiment,
    ) -> None:
        self.ctx = ctx
        self.base = base
        self.index = index
        self.experiment = experiment
        self.code: str | None = None

    def bundle(self) -> Bundle:
        assert self.code is not None
        digest = hashlib.sha256(self.code.encode("utf-8")).hexdigest()
        return Bundle(experiment_id=self.experiment.experiment_id, code=self.code, sha256=digest)

    def trial(self, plant: Plant | None) -> JobRequest:
        """A trial of the current bundle on the synthetic copy of this row alone."""
        base = self.base
        return JobRequest(
            kind="agent_trial",
            dataset_version_id=base.dataset_version_id,
            snapshot_sha256=base.snapshot_sha256,
            seal_id=base.seal_id,
            spec_sha256=base.spec_sha256,
            spec=self.index.model_copy(update={"experiments": [self.experiment]}),
            card=base.card,
            seed=base.seed,
            bundles=[self.bundle()],
            plant=plant,
            limits=base.limits,
        )

    async def run_trial(self, plant: Plant | None) -> JobResult:
        settings = self.ctx.settings
        wait = settings.job_timeout_seconds + settings.job_wait_margin_seconds
        return await self.ctx.run_job(self.trial(plant), timeout_seconds=wait)

    def write_analysis(self, _ctx: RunContext, args: WriteArgs) -> dict[str, Any]:
        self.code = args.code
        return {"written": True, "sha256": self.bundle().sha256}

    async def run_on_synthetic(self, _ctx: RunContext, _args: NoArgs) -> dict[str, Any]:
        if self.code is None:
            return {"error": "no code yet: call write_analysis first"}
        reply = _agent_view(await self.run_trial(None), self.experiment.experiment_id)
        if "estimate" in reply:
            observe(TRIAL_OK, [self.bundle().sha256])
        return reply

    def check_submit(self, _submitted: Submitted, trace: Trace) -> list[str]:
        if self.code is None:
            return ["write the analysis with write_analysis first"]
        if self.bundle().sha256 not in trace.seen(TRIAL_OK):
            return ["run_on_synthetic must succeed on the current code before submit"]
        return []

    def restore(self, trace: Trace) -> None:
        """Rebuild the current module from the logged ``write_analysis`` calls."""
        for call in trace.calls:
            if call.tool == "write_analysis" and call.ok and isinstance(call.args.get("code"), str):
                self.code = call.args["code"]


def _agent_view(result: JobResult, experiment_id: str) -> dict[str, Any]:
    """What the agent may see of a trial: the estimate, or the runner's error type and line."""
    if result.status != "done":
        return {"error": result.error or result.status}
    row = next((r for r in result.rows if r.experiment_id == experiment_id), None)
    if row is None:
        return {"error": "the trial returned no row"}
    if row.status != "computed" or row.estimate is None:
        return {"error": row.reason or "not computed"}
    e = row.estimate
    return {
        "estimate": {
            "value": e.value,
            "ci_low": e.ci_low,
            "ci_high": e.ci_high,
            "p_value": e.p_value,
            "n_used": e.n_used,
        }
    }


def _task(
    experiment: IndexedExperiment, hypothesis: Hypothesis | None, card: DataCard
) -> dict[str, Any]:
    declared = [*experiment.outcome, *experiment.exposure, *experiment.covariates]
    variables = [
        {
            "name": v.name,
            "type": v.type,
            "measure": v.measure,
            "label": v.label,
            "values": {entry.value: entry.label for entry in v.values},
            "missing_values": v.missing_values,
        }
        for v in card.variables
        if v.name in declared
    ]
    return {
        "experiment_id": experiment.experiment_id,
        "method": experiment.method,
        "metric": experiment.metric,
        "outcome": experiment.outcome,
        "exposure": experiment.exposure,
        "covariates": experiment.covariates,
        "alpha": experiment.alpha,
        "hypothesis": (
            {"statement": hypothesis.statement, "prediction": hypothesis.prediction}
            if hypothesis
            else None
        ),
        "variables": variables,
    }


async def _calibrate(work: _Workspace, hypothesis: Hypothesis | None, settings: Any) -> Calibration:
    sign = calibration.predicted_sign(hypothesis)
    seed = work.base.seed
    planted = await work.run_trial(Plant(direction=sign, seed=seed))
    reverse = await work.run_trial(Plant(direction=-sign, seed=seed))
    null = await work.run_trial(Plant(direction=0, seed=seed))
    return calibration.evaluate(
        work.experiment.experiment_id,
        sign,
        work.experiment.alpha,
        planted,
        reverse,
        null,
        settings.negative_control_max_share,
        settings.negative_control_k,
    )


async def _row(
    ctx: RunContext,
    base: JobRequest,
    index: ExperimentIndex,
    experiment: IndexedExperiment,
    hypothesis: Hypothesis | None,
) -> dict[str, Any]:
    """Run the agent for one row and calibrate what it submitted."""
    assert base.card is not None
    settings = ctx.settings
    work = _Workspace(ctx, base, index, experiment)
    result = await run_agent(
        ctx,
        f"code-{experiment.experiment_id}",
        role="stage",
        system=SYSTEM,
        task=_task(experiment, hypothesis, base.card),
        tools=[
            Tool(
                "write_analysis",
                "Replace the analysis module with this code.",
                WriteArgs,
                work.write_analysis,
                mutates=True,
            ),
            Tool(
                "run_on_synthetic",
                "Run the current module on the synthetic copy; returns the estimate or the "
                "error type and line.",
                NoArgs,
                work.run_on_synthetic,
                memo=False,
            ),
        ],
        finish=Finish(Submitted, work.check_submit),
        finish_name="submit",
        limits=AgentLimits(max_turns=settings.code_max_turns, max_tokens=settings.code_max_tokens),
        restore=work.restore,
    )
    row: dict[str, Any] = {
        "experiment_id": experiment.experiment_id,
        "status": "no_code",
        "sha256": None,
        "code": None,
        "calibration": None,
        "reason": result.reason,
    }
    if result.output is None or work.code is None:
        return row
    bundle = work.bundle()
    outcome = await _calibrate(work, hypothesis, settings)
    row.update(
        status="calibrated" if outcome.passed else "calibration_failed",
        sha256=bundle.sha256,
        code=bundle.code,
        calibration=outcome.model_dump(mode="json", by_alias=True),
    )
    return row


async def _seal(ctx: RunContext, passed: list[dict[str, Any]]) -> list[str]:
    seal = BundleSeal(
        bundles=[
            BundleDigest(experiment_id=r["experiment_id"], sha256=r["sha256"]) for r in passed
        ],
        calibrations=[Calibration.model_validate(r["calibration"]) for r in passed],
    )
    try:
        return (await ctx.seal_bundles(seal)).bundle_seal_ids
    except PlatformClosed:
        raise
    except PlatformError as exc:
        raise StepError(
            exc.code or SEAL_REFUSED, f"The Platform refused the bundle seal: {exc}"
        ) from exc


def saved_rows(ctx: RunContext) -> list[dict[str, Any]]:
    """The agent rows ``code`` saved; none when the run has no agent row."""
    return ctx.read_json(STEP, CODE)["rows"] if ctx.exists(STEP, CODE) else []


def unsealed_reasons(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Why each agent row without sealed code has no number."""
    return {
        r["experiment_id"]: (
            "calibration_failed" if r["status"] == "calibration_failed" else "unsupported"
        )
        for r in rows
        if r["status"] != "sealed"
    }


def sealed_bundles(rows: list[dict[str, Any]]) -> list[Bundle]:
    return [
        Bundle(experiment_id=r["experiment_id"], code=r["code"], sha256=r["sha256"])
        for r in rows
        if r["status"] == "sealed"
    ]


async def run(ctx: RunContext) -> StepResult:
    prepared = ctx.read_json(prepare.STEP, prepare.PREPARE)
    if not prepared["sealed"]:
        return StepResult()
    index = inputs.parse_index(inputs.read_index_bytes(ctx))
    agent_rows = [e for e in index.experiments if judge_rules.is_agent_row(e)]
    if not agent_rows:
        return StepResult()
    base = JobRequest.model_validate(ctx.read_json(prepare.STEP, prepare.REQUEST))
    hypotheses = inputs.read_hypotheses(ctx).hypotheses
    rows = [
        await _row(ctx, base, index, e, judge_rules.hypothesis_for(e, hypotheses))
        for e in agent_rows
    ]
    passed = [r for r in rows if r["status"] == "calibrated"]
    seal_ids = await _seal(ctx, passed) if passed else []
    for r in passed:
        r["status"] = "sealed"
    gaps = [
        f"code: {r['experiment_id']} has no sealed code ({r['status']})"
        + (f": {r['reason']}" if r["status"] == "no_code" else "")
        for r in rows
        if r["status"] != "sealed"
    ]
    return StepResult(
        outputs={CODE: {"rows": rows, "bundle_seal_ids": seal_ids, "gaps": gaps}}, gaps=gaps
    )
