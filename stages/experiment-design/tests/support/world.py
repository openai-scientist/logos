"""A small world for the tests: the Stack Overflow hypothesis set of the eval fixtures, a dataset
snapshot in the format the dataset engine writes, and a synthetic table that plays the data host.

``make_frame`` is the table only the data host holds; the engine sees what ``ops.answer_calls``
releases from it."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from logos_contract import PLATFORM_DATASET, Inputs, JobRequest, JobResult, PriorUnseal
from logos_contract.actions import PermissionPolicy, Preset
from logos_contract.artifacts import PROJECT_VIEWS
from logos_contract.base import InteractionMode
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot, HypothesisSet
from logos_contract.runs import ArtifactRef
from logos_contract.tree import ChosenFinding
from logos_engine import Answer, InputFile
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.harness.journal import Journal
from logos_engine.store import encode
from logos_engine.testing.gate import answered
from logos_tables.firewall import answer_gated

from logos_experiment_design import covariates
from logos_experiment_design.prelude import PRELUDE, prelude_covariates, prelude_exposure_copies
from logos_experiment_design.settings import ExperimentDesignSettings
from logos_experiment_design.tools import design_tools
from logos_experiment_design.workspace import mapping, put

FIXTURE = Path(__file__).parents[4] / "eval" / "fixtures" / "so2025" / "hypothesis_set.json"
SNAPSHOT_SCHEMA = HANDOFF_SCHEMAS[DatasetSnapshot]
SET_SCHEMA = HANDOFF_SCHEMAS[HypothesisSet]
FILE_SHA = "ab" * 32
N_ROWS = 3000

#: Settings that keep a diagnosis fast in a test; the thresholds the small run cannot meet are open.
FAST = {
    "power_reps": 12,
    "fpr_low": 0.0,
    "fpr_high": 1.0,
    "coverage_min": 0.0,
    "bias_tolerance": 100.0,
    "big_factor": 3,
    "max_rows": 6000,
    "min_power": 0.01,
}

_COLUMNS = {
    # column: (type, measure, role, unit, time_axis)
    "RemoteWork": ("string", "nominal", "exposure", None, "before"),
    "JobSat": ("numeric", "scale", "outcome", "points", None),
    "WorkExp": ("numeric", "scale", "covariate", "years", "before"),
    "OrgSize": ("string", "nominal", "covariate", None, "before"),
    "Age": ("string", "nominal", "covariate", None, "before"),
    "EdLevel": ("string", "nominal", "covariate", None, "before"),
    "Country": ("string", "nominal", "covariate", None, "before"),
    "ConvertedCompYearly": ("numeric", "scale", "outcome", "USD per year", None),
    "AISelect": ("string", "nominal", "exposure", None, "before"),
}
PAIRED = ("RemoteWork", "JobSat", "WorkExp", "OrgSize", "Age", "ConvertedCompYearly", "AISelect")
REQUIREMENT = {
    "column": "ConvertedCompYearly",
    "what": "yearly pay between 1,000 and 1,000,000",
    "reason": "values outside it are not plausible",
    "anomaly_id": "check:range:ConvertedCompYearly",
}


def confirmed_timeline(columns: dict[str, str] | None = None) -> dict[str, Any]:
    """The timeline of the world: a confirmed tier per column. The background comes before the
    exposures and the outcomes after them; ``columns`` overrides the tier of a column."""
    tiers = {
        name: "concurrent" if role == "exposure" else "after" if role == "outcome" else axis
        for name, (_, _, role, _, axis) in _COLUMNS.items()
    } | (columns or {})
    return {
        "tiers": ["before", "concurrent", "after"],
        "columns": {
            name: {"value": tier, "source": "codebook", "status": "confirmed"}
            if tier
            else {"source": "code", "status": "unknown"}
            for name, tier in tiers.items()
        },
    }


def make_frame(n: int = N_ROWS, seed: int = 11) -> pd.DataFrame:
    """A table with the Stack Overflow column names. Remote work adds a little satisfaction; pay
    is log-normal with a few implausible values. Experience, company size, age, education and
    country all differ between remote and in-person workers (so each is related to the exposure
    of the first two hypotheses); the use of AI tools is unrelated to every other column."""
    rng = np.random.default_rng(seed)
    remote = rng.random(n) < 0.45
    experience = (rng.gamma(4.0, 3.0, n) + 4.0 * remote).round(1)
    satisfaction = np.clip(
        np.round(6 + 0.6 * remote + 0.02 * experience + rng.normal(0, 1.8, n)), 0, 10
    )
    pay = np.exp(rng.normal(11, 0.7, n) + 0.1 * remote)
    pay[rng.random(n) < 0.01] = 5.0
    pay[rng.random(n) < 0.01] = 5e7
    pick = lambda options, weights: rng.choice(options, n, p=weights)  # noqa: E731

    def by_remote(options, remote_weights, other_weights):
        return np.where(remote, pick(options, remote_weights), pick(options, other_weights))

    return pd.DataFrame(
        {
            "RemoteWork": np.where(remote, "Remote", "In-person"),
            "JobSat": satisfaction,
            "WorkExp": experience,
            "OrgSize": by_remote(["Small", "Medium", "Large"], [0.5, 0.3, 0.2], [0.2, 0.4, 0.4]),
            "Age": by_remote(
                ["18-24", "25-34", "35-44", "45+"], [0.1, 0.3, 0.35, 0.25], [0.2, 0.5, 0.25, 0.05]
            ),
            "EdLevel": by_remote(
                ["Secondary", "Bachelor", "Master"], [0.1, 0.4, 0.5], [0.3, 0.5, 0.2]
            ),
            "Country": by_remote(
                ["US", "DE", "IN", "BR"], [0.55, 0.2, 0.1, 0.15], [0.25, 0.2, 0.4, 0.15]
            ),
            "ConvertedCompYearly": pay.round(0),
            "AISelect": pick(["Daily", "Sometimes", "No"], [0.4, 0.3, 0.3]),
        }
    )


def snapshot_dict(
    *,
    validation: bool = True,
    measures: dict[str, str] | None = None,
    split_kind: str = "two_way",
    requirements: bool = True,
    unit_shift: bool = False,
    unit_break: bool = False,
) -> dict[str, Any]:
    """The snapshot of the dataset stage for ``make_frame``'s table."""
    dictionary = [
        {
            "column": name,
            "type": type_,
            "measure": (measures or {}).get(name, measure),
            "role": role,
            "meaning": f"what {name} holds",
            "unit": unit,
        }
        for name, (type_, measure, role, unit, _) in _COLUMNS.items()
    ]
    sources = [
        {
            "id": "primary",
            "role": "primary",
            "filename": "so.csv",
            "sha256": FILE_SHA,
            "dataset_version_id": "dv-1",
            "location": "local",
            "rows": N_ROWS,
        }
    ]
    if validation:
        sources.append(
            {
                "id": "validation",
                "role": "validation",
                "filename": "so_next.csv",
                "sha256": "cd" * 32,
                "location": "platform",
                "licence": "ODbL-1.0",
                "harmonisation": {
                    "pairs": [
                        {
                            "primary_column": c,
                            "validation_column": f"{c}_v2",
                            "value_map": {},
                            "overlap": 1.0,
                        }
                        for c in PAIRED
                    ],
                    "absent": [
                        {"column": "EdLevel", "reason": "not asked in the later survey"},
                        {"column": "Country", "reason": "not asked in the later survey"},
                    ],
                },
            }
        )
    none = split_kind == "none"
    return {
        "id": "dataset-snapshot",
        "version": 1,
        "pinned": {},
        "sources": sources,
        "timeline": confirmed_timeline(),
        "findings": [
            {
                "id": "check:range:ConvertedCompYearly",
                "check_id": "range_violation",
                "category": "conformance",
            },
            *(
                [
                    {
                        "id": "scale:WorkExp:by:Country",
                        "check_id": "scale_shift",
                        "category": "plausibility",
                        "columns": ["WorkExp", "Country"],
                        "levels": ["IN"],
                        "text": "WorkExp looks recorded in another unit where Country is IN",
                    }
                ]
                if unit_shift
                else []
            ),
            *(
                [
                    {
                        "id": "break:WorkExp:by:Country",
                        "check_id": "unit_break",
                        "category": "plausibility",
                        "columns": ["WorkExp", "Country"],
                        "cut": 19.0,
                        "text": "WorkExp changes sharply where Country reaches 19",
                    }
                ]
                if unit_break
                else []
            ),
        ],
        "dictionary": dictionary,
        "cleaning_recipe": {
            "steps": [],
            "hash": "h" * 64,
            "plan_requirements": [REQUIREMENT] if requirements else [],
        },
        "question_map": [],
        "split": {
            "kind": "none" if none else "two_way",
            "fractions": {} if none else {"confirmation": 0.8, "reserve": 0.2},
            "sizes": {} if none else {"confirmation": 2400, "reserve": 600},
            "n_complete": N_ROWS,
            "mask_digest": None if none else "e" * 64,
            "required_n": None if none else 300,
        },
        "source_roles": {s["id"]: s["role"] for s in sources},
        "data_checks": [],
    }


def set_dict() -> dict[str, Any]:
    """The hypothesis set of the Stack Overflow fixture. Only the causal claim is adjusted, so the
    claims that are not causal name no covariate."""
    body = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for h in body["hypotheses"]:
        if h["claim_type"] != "causal":
            h["covariates"] = []
    return body


def host(frame: pd.DataFrame) -> Callable[[JobRequest], JobResult]:
    """A data host that answers table jobs with the code the real runner runs."""

    def answer(request: JobRequest) -> JobResult:
        assert request.kind == "table" and request.table is not None
        table = answer_gated(frame, request.table)
        return JobResult(status="done", table=table, runner_version="test")

    return answer


_runs = itertools.count(1)


class StubCtx:
    """What the prelude, the tools and the checks use of a run context, kept in memory."""

    engine_key = "experiment_design"
    language = "en"

    def __init__(
        self,
        settings: ExperimentDesignSettings,
        params: dict[str, Any],
        inputs,
        prior_unseals: list[PriorUnseal] | None = None,
        chosen: tuple[str, ...] = (),
    ):
        self.run_id = f"stub-run-{next(_runs)}"
        self.request = SimpleNamespace(
            inputs=Inputs(
                prior_unseals=prior_unseals or [],
                chosen_findings=[
                    ChosenFinding(node_id=f"n-{hid}", hypothesis_id=hid, line=f"finding of {hid}")
                    for hid in chosen
                ],
            ),
            permission_policy=PermissionPolicy(presets={self.engine_key: Preset.co_work}),
            interaction_mode=InteractionMode.light,
            stage_key=self.engine_key,
        )
        self.settings = settings
        self.params = params
        self.inputs = inputs
        self.files: dict[str, bytes] = {}
        self.jobs: Callable[[JobRequest], JobResult] | None = None
        self.sent: list[JobRequest] = []
        #: The jobs the prelude sent for the default covariates, kept apart from ``sent``.
        self.screened: list[JobRequest] = []
        #: The jobs the prelude sent for the variance inflation factors.
        self.collinearity: list[JobRequest] = []
        #: The jobs the prelude sent to find the copies of each exposure.
        self.copies: list[JobRequest] = []
        self.asked: list[str] = []
        #: The topic label of each question asked, in the order asked.
        self.headers: list[str] = []
        #: Every part of each question asked, in the order asked.
        self.questions: list[dict[str, Any]] = []
        #: The questions the run did not wait for: ``(question, options, default, reason)``.
        self.assumed: list[tuple[str, list[str], str, str]] = []
        #: The questions asked with the agent's recommendation kept sealed.
        self.sealed: list[str] = []
        #: What the researcher answers a question with: ``by``, the chosen option id, the typed
        #: text and, as an optional fourth item, the params sent with the answer.
        self.reply: tuple[Any, ...] = ("researcher", "approve", "")
        #: The activity events the run emitted: ``(type, payload)``.
        self.events: list[tuple[str, dict[str, Any]]] = []
        #: The artifacts published while the run went: ``(name, schema, body)``.
        self.uploads: list[tuple[str, str, Any]] = []

    def ask(
        self,
        question: str,
        options: list[Any],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
        sealed: bool = False,
        header: str = "",
        action: str = "",
    ) -> Answer:
        self.asked.append(question)
        self.headers.append(header)
        self.questions.append(
            {
                "text": question,
                "options": list(options),
                "recommended": recommended,
                "why": why,
                "sealed": sealed,
                "header": header,
                "action": action,
            }
        )
        if sealed:
            self.sealed.append(question)
        by, option_id, text, *rest = self.reply
        label = next((o.label for o in options if o.id == option_id), "other")
        params = rest[0] if rest else {}
        return answered(
            self,
            option_id=option_id,
            label=label,
            text=text,
            by=by,
            params=params,
            gate_id="g-test",
        )  # type: ignore[arg-type]

    def assume(self, question: str, options: list[str], default: str, reason: str) -> str:
        self.assumed.append((question, options, default, reason))
        return default

    def emit(
        self, activity_type: str, payload: dict[str, Any], summary: str | None = None, **_: Any
    ) -> None:
        self.events.append((activity_type, payload))

    def run_job_blocking(
        self, request: JobRequest, *, timeout_seconds: float, fresh: bool = False
    ) -> JobResult:
        assert self.jobs is not None, "this run has no data host"
        self.sent.append(request)
        return self.jobs(request)

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def write(self, name: str, value: Any) -> None:
        self.files[name] = encode(value)

    def upload_blocking(self, name: str, schema_id: str, body: Any, primary: bool = False) -> str:
        """An artifact the run published while it ran: ``(name, schema, body)``, in order."""
        self.uploads.append((name, schema_id, body))
        return f"artifact-{len(self.uploads)}"

    def checkpoint(self) -> None:
        return None


def input_file(folder: Path, schema: str, name: str, body: dict[str, Any]) -> InputFile:
    content = json.dumps(body).encode()
    path = folder / name
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id=name,
        schema=schema,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://platform.test/a",
    )
    return InputFile(ref=ref, path=path)


def platform_file(folder: Path, frame: pd.DataFrame) -> InputFile:
    """The dataset file the Platform sends with a run: ``frame`` as a CSV input."""
    content = frame.to_csv(index=False).encode()
    path = folder / "so.csv"
    path.write_bytes(content)
    ref = ArtifactRef(
        artifact_id="in-primary",
        schema=PLATFORM_DATASET,
        version=1,
        sha256=hashlib.sha256(content).hexdigest(),
        download_url="http://platform.test/a",
    )
    return InputFile(ref=ref, path=path)


def no_data_host(request: JobRequest) -> JobResult:
    raise AssertionError("the run holds the file, so no runner job is sent")


def world(
    folder: Path,
    *,
    settings: dict[str, Any] | None = None,
    snapshot: dict[str, Any] | None = None,
    hypothesis_set: dict[str, Any] | None = None,
    frame: pd.DataFrame | None = None,
    platform_frame: pd.DataFrame | None = None,
    prior_unseals: list[PriorUnseal] | None = None,
    chosen: tuple[str, ...] = (),
    journal: Journal | None = None,
    jobs: Callable[[JobRequest], JobResult] | None = None,
    keep_defaults: bool = False,
    views: dict[str, Any] | None = None,
    **snapshot_options: Any,
) -> tuple[StubCtx, Workspace]:
    """A workspace after the prelude. With ``platform_frame`` the run holds that table as the
    Platform's dataset file and no runner job may be sent; otherwise a data host answers jobs.
    ``views`` is the project views file the Platform sends a run that has earlier answers. With
    ``chosen`` (hypothesis ids) the run is the confirmation round of those findings; without, it is
    the first round, which reads the exploration rows only.

    Code gives every claim all the columns the timeline orders before its exposure. H3 is an anova,
    which ignores covariates, on an exposure of three levels; with a default its plan states that
    the estimate is unadjusted. The world clears its default unless ``keep_defaults`` is set, as
    when the timeline orders no column before it, so the plan of the other tests keeps its text."""
    snapshot = snapshot or snapshot_dict(**snapshot_options)
    sha256 = FILE_SHA
    files = []
    if platform_frame is not None:
        held = platform_file(folder, platform_frame)
        sha256 = held.ref.sha256
        for source in snapshot["sources"]:
            if source["role"] == "primary":
                source["sha256"] = sha256
        files.append(held)
    files += [
        input_file(folder, SNAPSHOT_SCHEMA, "snapshot.json", snapshot),
        input_file(folder, SET_SCHEMA, "set.json", hypothesis_set or set_dict()),
    ]
    if views is not None:
        files.append(input_file(folder, PROJECT_VIEWS, "views.json", views))
    params = {
        "dataset": {"dataset_version_id": "dv-1", "sha256": sha256, "original_filename": "so.csv"}
    }
    ctx = StubCtx(
        ExperimentDesignSettings(**{**FAST, **(settings or {})}),
        params,
        files,
        prior_unseals,
        chosen,
    )
    ctx.jobs = jobs or (
        no_data_host
        if platform_frame is not None
        else host(frame if frame is not None else make_frame())
    )
    ws = Workspace(ctx, journal)  # type: ignore[arg-type]  # a stub of the parts the code reads
    copies: list[JobRequest] = []
    with bound_workspace(ws):
        for step in PRELUDE if keep_defaults else PRELUDE_WITHOUT_H3_DEFAULT:
            step(ctx, ws)  # type: ignore[arg-type]
            if step is prelude_exposure_copies:  # the same op as the factors of the defaults
                copies, ctx.sent = ctx.sent, []
    ctx.copies = copies
    ctx.screened = [j for j in ctx.sent if j.table.calls[0].op == "covariate_screen"]
    ctx.collinearity = [j for j in ctx.sent if j.table.calls[0].op == "collinearity"]
    ctx.sent = []
    return ctx, ws


def clear_default(ws: Workspace, hid: str) -> None:
    """Leave ``hid`` with no default covariate, as the record of a claim with no column to adjust
    for."""
    record = {**covariates.record_of(ws, hid), "chosen": []}
    put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)
    put(
        ws,
        "hypotheses",
        [
            {**h, "covariates": [] if h["id"] == hid else h["covariates"]}
            for h in ws.get("hypotheses")
        ],
        Actor.code,
    )


def unordered_timeline() -> dict[str, Any]:
    """A timeline that places no column of the world: it orders nothing."""
    return confirmed_timeline(dict.fromkeys(_COLUMNS))


def _reclaim(ws: Workspace, claims: dict[str, dict[str, Any]]) -> None:
    snapshot = ws.get("snapshot")
    columns = {**snapshot["timeline"]["columns"], **claims}
    put(ws, "snapshot", {**snapshot, "timeline": {**snapshot["timeline"], "columns": columns}})


def open_timeline(ws: Workspace, *names: str) -> None:
    """The published timeline no longer places ``names``. A plan written before keeps them in its
    set, so a question can ask about a column the plan adjusts for."""
    _reclaim(ws, dict.fromkeys(names, {"source": "code", "status": "unknown"}))


def judge_unplaced(ws: Workspace, *names: str) -> None:
    """An agent judged each of ``names`` a common cause of every hypothesis's pair that it cannot
    place in time: its order is a premise of each claim, and its own word keeps it out of the
    main program."""
    from logos_contract.handoff_decisions import (  # noqa: PLC0415
        COVARIATE_ROLE,
        RolePart,
        RoleParts,
        TimePart,
        parts_words,
        role_of,
        role_subject,
    )

    from logos_experiment_design import ledger  # noqa: PLC0415
    from logos_experiment_design.workspace import hypotheses_of  # noqa: PLC0415

    yes, no = RolePart(answer="yes", sentence="s"), RolePart(answer="no", sentence="s")
    parts = RoleParts(
        exposure_changes_it=no,
        outcome_changes_it=no,
        it_changes_exposure=yes,
        it_changes_outcome=yes,
        fixed=TimePart(answer="cannot_tell", sentence="s"),
    )
    for hypothesis in hypotheses_of(ws):
        for name in names:
            for e in hypothesis["exposure"]:
                for o in hypothesis["outcome"]:
                    ledger.write(
                        ws,
                        kind=COVARIATE_ROLE,
                        subject=role_subject(e, o, name),
                        value=role_of(parts),
                        by="agent",
                        reason=parts_words(parts),
                        parts=parts,
                    )


def _prelude_covariates_of_the_world(ctx: StubCtx, ws: Workspace) -> None:
    prelude_covariates(ctx, ws)  # type: ignore[arg-type]
    clear_default(ws, "H3")


#: The prelude of the engine with the default of H3 cleared, for a flow over the world.
PRELUDE_WITHOUT_H3_DEFAULT = [
    _prelude_covariates_of_the_world if step is prelude_covariates else step for step in PRELUDE
]


def call(ctx: StubCtx, ws: Workspace, name: str, /, **args: Any) -> Any:
    """Run the tool ``name`` on the workspace, as the agent loop does without the pipeline."""
    held = next(t for t in design_tools() if t.tool.name == name)
    with bound_workspace(ws):
        if name == "set_adjustment" and "roles" not in args:
            args["roles"] = roles_for(ws, args)
        return held.tool.run(ctx, held.tool.args(**args))  # type: ignore[operator, misc]


def roles_for(ws: Workspace, args: dict[str, Any]) -> dict[str, dict[str, str]]:
    """A role and a reason for every candidate column of the set an agent sends: the columns it
    adjusts for are confounders, the others are not related."""
    from logos_experiment_design.tools.workbench_rules import candidates_of  # noqa: PLC0415

    chosen = set(args.get("covariates") or [])
    return {
        c: {
            "role": "confounder" if c in chosen else "not-related",
            "reason": f"{c} is stated by the test as it states its set",
        }
        for c in dict.fromkeys([*candidates_of(ws, args["hypothesis_id"]), *chosen])
    }


# -- the plan an agent would write -------------------------------------------------------------

LEVELS = {"variables": ["RemoteWork", "AISelect"]}
VALIDATION = [
    {
        "hypothesis_id": "H1",
        "source_id": "validation",
        "column_map": {c: f"{c}_v2" for c in ("RemoteWork", "JobSat", "WorkExp", "OrgSize", "Age")},
    },
    {
        "hypothesis_id": "H2",
        "source_id": "validation",
        "column_map": {
            c: f"{c}_v2"
            for c in ("RemoteWork", "ConvertedCompYearly", "WorkExp", "OrgSize", "Age", "AISelect")
        },
    },
    {
        "hypothesis_id": "H3",
        "source_id": "validation",
        "column_map": {c: f"{c}_v2" for c in ("AISelect", "JobSat")},
    },
]


def timing_reply(
    ws: Workspace, flip: bool = False, columns: list[str] | None = None
) -> tuple[Any, ...]:
    """The researcher's answer to the timing question that agrees with the plan on each of
    ``columns`` (every ranked column by default): ``before`` for a column a planned set holds and
    ``changed`` for any other, or, with ``flip``, the word for the other side."""
    from logos_experiment_design.timing import planned_set, ranked_columns
    from logos_experiment_design.tools.timing import ANSWER

    ranked = {r.column: r.hypotheses for r in ranked_columns(ws)}
    names = columns if columns is not None else list(ranked)
    planned = {c: any(c in planned_set(ws, h) for h in ranked.get(c, [])) for c in names}
    words = {c: "before" if planned[c] != flip else "changed" for c in names}
    return ("researcher", ANSWER, "", words)


def build(ctx: StubCtx, ws: Workspace, pick: dict[str, str] | None = None) -> None:
    """The design code builds for every hypothesis at the start of the run; ``pick`` is the
    model's answer of the family call (none keeps code's default family)."""
    from types import SimpleNamespace  # noqa: PLC0415

    from logos_experiment_design.workbench import families  # noqa: PLC0415
    from logos_experiment_design.workbench.prelude import prelude_workbench  # noqa: PLC0415

    def answer(_ctx: Any, _spec: Any, **_kwargs: Any) -> Any:
        return None if pick is None else SimpleNamespace(output=families.Pick(families=pick))

    saved = families.call_blocking
    families.call_blocking = answer
    try:
        with bound_workspace(ws):
            prelude_workbench(ctx, ws)  # type: ignore[arg-type]
    finally:
        families.call_blocking = saved


#: The parts code builds at the start of the run, in the order of the plan; the design diagnosis
#: it makes there measures no power, which ``measure_power`` does after.
BUILT = (
    "comparison",
    "estimands",
    "protocols",
    "adjustment",
    "programs",
    "decision_rules",
    "robustness",
)
#: The parts written after the build, each with its tool and its calls, in the order of the plan.
AFTER: list[tuple[str, str, list[dict[str, Any]]]] = [
    ("levels", "show_levels", [LEVELS]),
    ("design_diagnosis", "measure_power", [{}]),
    ("external_validation", "set_external_validation", VALIDATION),
    ("timing", "confirm_timing", [{}]),
    ("prior_knowledge", "record_prior_knowledge", [{}]),
]
#: What the researcher types as the smallest effect that matters, in the unit the question names.
MARGINS = {"H1": "0.5", "H2": "10", "H3": "0.3"}
ORDER = ["levels", *BUILT, *[item for item, _, _ in AFTER[1:]], "lock"]


def fill(ctx: StubCtx, ws: Workspace, *, until: str = "lock", resume: str | None = None) -> None:
    """Build the design, then write each later part of the plan with its tool, in the order of
    the plan; stop before the part named by ``until``. With ``resume``, the build and the parts
    before it are already written."""
    if resume is None:
        build(ctx, ws)
        for hid, typed in MARGINS.items():
            margin(ctx, ws, hid, typed)
    first = ORDER.index(resume) if resume is not None else 0
    for item, tool, calls in AFTER:
        if not first <= ORDER.index(item) < ORDER.index(until):
            continue
        for args in calls:
            if item == "prior_knowledge":
                ctx.reply = ("researcher", "approve", "")  # I have seen none of the data values
            if item == "timing":
                ctx.reply = timing_reply(ws)
            result = call(ctx, ws, tool, **args)
            assert "error" not in result, (item, result)


def margin(ctx: StubCtx, ws: Workspace, hid: str, typed: str) -> None:
    """The researcher types ``typed`` as the smallest effect that matters for ``hid``."""
    ctx.reply = ("researcher", "other", typed)
    result = call(ctx, ws, "ask_margin", hypothesis_id=hid)
    assert "error" not in result, result


#: The researcher's teach-back sentence of a lock in the tests.
TEACH_BACK = "The design compares remote and in-person developers and cannot show a cause."


def researcher_answer(ws: Workspace, gate: str = "said") -> Any:
    """The answer the researcher gave at ``gate``, held by the context as a real gate's is."""
    return answered(
        ws._ctx, option_id="answer", label="answer", text="", by="researcher", gate_id=gate
    )


def researcher_gate(ws: Workspace, gate: str) -> Any:
    """A scope for what the running action records under the researcher's answer at ``gate``,
    which the context holds as it holds the answers a real gate gives."""
    from logos_engine.answering import under_answer  # noqa: PLC0415

    researcher_answer(ws, gate)
    return under_answer(f"gate:{gate}")


def lock(ctx: StubCtx, ws: Workspace, said: str = TEACH_BACK, by: str = "researcher") -> Any:
    """The answer of ``by`` that approves the lock, with the sentence ``said``, as the pinned gate
    passes it to the tool."""
    from logos_engine.answering import under_answer  # noqa: PLC0415
    from logos_engine.harness.actions import _answer_text, _answered_by  # noqa: PLC0415

    # the gate passes on only the words a researcher typed
    who, typed = _answered_by.set(by), _answer_text.set(said if by == "researcher" else "")
    try:
        with researcher_gate(ws, "test") if by == "researcher" else under_answer(""):
            return call(ctx, ws, "lock_plan")
    finally:
        _answered_by.reset(who)
        _answer_text.reset(typed)


_DIAGNOSED = "external_validation"  # the first part after the only costly one
_shared: dict[str, Any] = {}


def filled(until: str) -> tuple[StubCtx, Workspace]:
    """What ``world`` and ``fill`` give for a default world stopped at ``until``, a part at or
    after ``external_validation``. The build takes nearly all the time of a fill, so each process
    runs it once and every caller gets its own copy, with its own run id."""
    if not _shared:
        _shared["folder"] = tempfile.TemporaryDirectory()
        ctx, ws = world(Path(_shared["folder"].name))
        fill(ctx, ws, until=_DIAGNOSED)
        _shared["state"] = (ctx, ws)
    ctx, ws = copy.deepcopy(_shared["state"])
    ctx.run_id = f"stub-run-{next(_runs)}"
    fill(ctx, ws, until=until, resume=_DIAGNOSED)
    return ctx, ws
