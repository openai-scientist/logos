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
from logos_contract.actions import Level, Presence
from logos_contract.base import InteractionMode
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot, HypothesisSet
from logos_contract.runs import ArtifactRef
from logos_engine import Answer, InputFile
from logos_engine.harness import Actor, Outcome, Workspace, bound_workspace
from logos_engine.harness.actions import DecisionEntry
from logos_engine.harness.journal import Journal
from logos_engine.store import encode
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
    "min_permutations": 12,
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
    """The hypothesis set of the Stack Overflow fixture. Its programs are the ones in ``PROGRAMS``,
    which adjust only the causal claim, so the claims that are not causal name no covariate."""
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

    def __init__(
        self,
        settings: ExperimentDesignSettings,
        params: dict[str, Any],
        inputs,
        prior_unseals: list[PriorUnseal] | None = None,
    ):
        self.run_id = f"stub-run-{next(_runs)}"
        self.request = SimpleNamespace(
            inputs=Inputs(prior_unseals=prior_unseals or []),
            permission_policy=None,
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
            }
        )
        if sealed:
            self.sealed.append(question)
        by, option_id, text, *rest = self.reply
        label = next((o.label for o in options if o.id == option_id), "other")
        params = rest[0] if rest else {}
        return Answer(option_id=option_id, label=label, text=text, by=by, params=params)  # type: ignore[arg-type]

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
    journal: Journal | None = None,
    jobs: Callable[[JobRequest], JobResult] | None = None,
    keep_defaults: bool = False,
    **snapshot_options: Any,
) -> tuple[StubCtx, Workspace]:
    """A workspace after the prelude. With ``platform_frame`` the run holds that table as the
    Platform's dataset file and no runner job may be sent; otherwise a data host answers jobs.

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
    params = {
        "dataset": {"dataset_version_id": "dv-1", "sha256": sha256, "original_filename": "so.csv"}
    }
    ctx = StubCtx(
        ExperimentDesignSettings(**{**FAST, **(settings or {})}), params, files, prior_unseals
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


def place_tier(ws: Workspace, column: str, tier: str, status: str = "confirmed") -> None:
    """The published timeline holds ``column`` in ``tier``; a tier a model proposed is not
    confirmed."""
    source = "codebook" if status == "confirmed" else "model"
    _reclaim(ws, {column: {"value": tier, "source": source, "status": status}})


def near_copy(*columns: str) -> dict[str, Any]:
    """The finding of the dataset stage that ``columns`` move almost together."""
    return {
        "id": f"near_copy:{'+'.join(columns)}",
        "check_id": "near_copy",
        "category": "plausibility",
        "columns": list(columns),
    }


def add_finding(ws: Workspace, finding: dict[str, Any]) -> None:
    """A finding of the snapshot that the prelude copied to the workspace."""
    put(ws, "findings", [*(ws.get("findings") or []), finding], Actor.code)


def _prelude_covariates_of_the_world(ctx: StubCtx, ws: Workspace) -> None:
    prelude_covariates(ctx, ws)  # type: ignore[arg-type]
    clear_default(ws, "H3")


#: The prelude of the engine with the default of H3 cleared, for a flow over the world.
PRELUDE_WITHOUT_H3_DEFAULT = [
    _prelude_covariates_of_the_world if step is prelude_covariates else step for step in PRELUDE
]


def refused_with(journal: Journal, action: str, typed: str) -> None:
    """The researcher refused ``action`` and typed ``typed``, as the decision log records it."""
    journal.state.entries.append(
        DecisionEntry(
            action=action,
            level=Level.must_ask,
            policy_version="v",
            actor=Actor.agent,
            presence=Presence.present,
            args_digest="d",
            outcome=Outcome.refused,
            reason=f'the researcher did not approve this and wrote: "{typed}"',
            typed=typed,
        )
    )


def call(ctx: StubCtx, ws: Workspace, name: str, **args: Any) -> Any:
    """Run the tool ``name`` on the workspace, as the agent loop does without the pipeline."""
    held = next(t for t in design_tools() if t.tool.name == name)
    with bound_workspace(ws):
        return held.tool.run(ctx, held.tool.args(**args))  # type: ignore[operator, misc]


# -- the plan an agent would write -------------------------------------------------------------

COVARIATES = ["WorkExp", "OrgSize", "Age", "EdLevel", "Country"]
#: The default covariates code chooses for H1 and H2: every column the timeline orders before the
#: exposure, no key, no near copy of the outcome, in dictionary order. AISelect is an exposure, so
#: it shares the tier of RemoteWork and is not in it. The diagram of H1 (a causal claim) decides
#: its own set, ``COVARIATES``.
DEFAULT_H2 = [*COVARIATES]
ESTIMANDS = {
    "estimands": [
        {
            "hypothesis_id": "H1",
            "effect_measure": "linear_coefficient",
            "population": "employed professional developers",
            "exposure": {"variable": "RemoteWork", "contrast": ["In-person", "Remote"]},
            "outcome": {"variable": "JobSat", "transform": None},
            "intercurrent": {"strategy": "while_on_treatment", "note": "no change of setting"},
            "summary_measure": "adjusted difference in mean job satisfaction",
        },
        {
            "hypothesis_id": "H2",
            "effect_measure": "linear_coefficient",
            "population": "employed professional developers",
            "exposure": {"variable": "RemoteWork", "contrast": ["In-person", "Remote"]},
            "outcome": {"variable": "ConvertedCompYearly", "transform": "log"},
            "intercurrent": {"strategy": "while_on_treatment", "note": "no change of setting"},
            "summary_measure": "adjusted difference in mean log yearly pay",
        },
        {
            "hypothesis_id": "H3",
            "effect_measure": "eta_squared",
            "population": "employed professional developers",
            "exposure": {"variable": "AISelect", "contrast": ["No", "Daily"]},
            "outcome": {"variable": "JobSat", "transform": None},
            "intercurrent": {"strategy": "while_on_treatment", "note": "no change of use"},
            "summary_measure": "difference in mean job satisfaction between groups",
        },
    ]
}
TARGET_TRIAL = {
    "eligibility": "employed professional developers",
    "treatment_strategies": "fully remote versus fully in-person work",
    "assignment": "observed work setting, adjusted for the covariates",
    "time_zero": "date of the survey response",
    "follow_up": "none: a cross-sectional survey",
    "outcome": "job satisfaction",
    "causal_contrast": "average difference between the two strategies",
    "assumptions": "no unmeasured confounding given the adjustment set",
}
ASSOCIATION = {
    "population": "employed professional developers",
    "variables": "exposure and outcome of the hypothesis",
    "summary": "difference between the groups",
}
DAG = {
    "hypothesis_id": "H1",
    "nodes": [{"name": n, "measured": True} for n in ["RemoteWork", "JobSat", *COVARIATES]],
    "edges": [["RemoteWork", "JobSat"]]
    + [[c, t] for c in COVARIATES for t in ("RemoteWork", "JobSat")],
    "adjustment_set": COVARIATES,
}
LEVELS = {"variables": ["RemoteWork", "AISelect"]}
PROGRAMS = [
    {
        "hypothesis_id": "H1",
        "family": "linear_regression",
        "covariates": COVARIATES,
        "reference_level": "In-person",
    },
    {
        "hypothesis_id": "H2",
        "family": "linear_regression",
        "covariates": DEFAULT_H2,
        "reference_level": "In-person",
        "transforms": [{"kind": "log", "variables": ["ConvertedCompYearly"]}],
    },
    {"hypothesis_id": "H3", "family": "anova"},
]
RULES = [
    {
        "hypothesis_id": "H1",
        "sesoi": 0.5,
        "sesoi_source_kind": "instrument",
        "sesoi_source": "half a point on the satisfaction scale",
        "direction": "> 0",
        "label": "confirmatory",
        "label_reason": "the diagnosed power at the SESOI is high enough",
    },
    {
        "hypothesis_id": "H2",
        "sesoi": 0.1,
        "sesoi_source_kind": "researcher",
        "sesoi_source": "a tenth of a log point of pay",
        "direction": "> 0",
        "label": "confirmatory",
        "label_reason": "the diagnosed power at the SESOI is high enough",
    },
    {
        "hypothesis_id": "H3",
        "sesoi": 0.3,
        "sesoi_source_kind": "researcher",
        "sesoi_source": "a third of a point on the satisfaction scale",
        "direction": "!= 0",
        "label": "confirmatory",
        "label_reason": "the diagnosed power at the SESOI is high enough",
    },
]
ROBUSTNESS = [
    {
        "hypothesis_id": "H1",
        "forks": [
            {
                "name": "unadjusted",
                "change": "drop the covariates",
                "program": {"family": "mean_difference", "covariates": []},
            }
        ],
        "negative_control_variable": "AISelect",
        "negative_control_reason": "the use of AI tools does not follow from the work setting",
        "sensitivity": "confounding_evalue",
        "missing_note": "answers are assumed to be missing independently of the outcome",
    },
    {
        "hypothesis_id": "H2",
        "forks": [
            {
                "name": "rank test",
                "change": "compare ranks",
                "program": {"family": "rank_difference", "covariates": []},
            }
        ],
        "none_reason": "every column is a default covariate of this claim, so none is left out",
        "missing_note": "answers are assumed to be missing independently of the outcome",
    },
    {
        "hypothesis_id": "H3",
        "forks": [
            {
                "name": "rank test",
                "change": "compare ranks across groups",
                "program": {"family": "kruskal"},
            }
        ],
        "none_reason": "no variable is plausibly unrelated to the use of AI tools",
        "missing_note": "answers are assumed to be missing independently of the outcome",
    },
]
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
PROTOCOLS = [
    {"hypothesis_id": "H1", "fields": TARGET_TRIAL},
    {"hypothesis_id": "H2", "fields": ASSOCIATION},
    {"hypothesis_id": "H3", "fields": ASSOCIATION},
]
FORECASTS = {
    "forecasts": [
        {"hypothesis_id": "H1", "probability": 0.6, "reason": "the literature reports this link"},
        {"hypothesis_id": "H2", "probability": 0.35, "reason": "the effect is small in the cards"},
        {"hypothesis_id": "H3", "probability": 0.5, "reason": "the cards disagree on the sign"},
    ]
}


MODEL_FORMS = [{"hypothesis_id": p["hypothesis_id"], "family": p["family"]} for p in PROGRAMS]


def lock_tiers(ctx: StubCtx, ws: Workspace) -> None:
    """Pin the covariate set, rehearse every program and choose each model form."""
    for tool, calls in (
        ("lock_covariates", [{}]),
        ("rehearse", [{}]),
        ("choose_model_form", MODEL_FORMS),
    ):
        for args in calls:
            result = call(ctx, ws, tool, **args)
            assert "error" not in result, (tool, result)


def decline_convention(ctx: StubCtx, ws: Workspace, hid: str) -> None:
    """The researcher declines the generic margin of ``hid``, as the kinds researcher and
    instrument need while code can compute it; the reply goes back to a yes after."""
    kept = ctx.reply
    ctx.reply = ("researcher", "reject", "I have a value of my own")
    asked = len(ctx.asked)
    given = next(r for r in RULES if r["hypothesis_id"] == hid)
    convention = {k: v for k, v in given.items() if k != "sesoi"}
    result = call(ctx, ws, "set_decision_rule", **{**convention, "sesoi_source_kind": "convention"})
    ctx.reply = kept
    if len(ctx.asked) > asked:
        assert "did not accept" in result["error"], result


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


def fill(ctx: StubCtx, ws: Workspace, *, until: str = "lock", resume: str | None = None) -> None:
    """Write every part of the plan, in the order of the contract, with the tools; stop before the
    item named by ``until``. With ``resume``, the items before it are already written."""
    steps: list[tuple[str, list[dict[str, Any]]]] = [
        ("levels", [LEVELS]),
        ("comparison", [{}]),
        ("estimands", [ESTIMANDS]),
        ("protocols", PROTOCOLS),
        ("adjustment", [DAG]),
        ("programs", PROGRAMS),
        ("decision_rules", RULES),
        ("robustness", ROBUSTNESS),
        ("design_diagnosis", [{}]),
        ("external_validation", VALIDATION),
        ("forecasts", [FORECASTS]),
        ("timing", [{}]),
        ("prior_knowledge", [{}]),
        ("premortem", [{}]),
        ("covariate_lock", [{}]),
        ("rehearsal", [{}]),
        ("model_form", MODEL_FORMS),
    ]
    tool = {
        "estimands": "define_estimands",
        "protocols": "set_protocol",
        "adjustment": "set_dag",
        "levels": "show_levels",
        "comparison": "ask_comparison",
        "programs": "set_program",
        "decision_rules": "set_decision_rule",
        "robustness": "set_robustness",
        "design_diagnosis": "run_diagnosis",
        "external_validation": "set_external_validation",
        "forecasts": "record_forecasts",
        "timing": "confirm_timing",
        "prior_knowledge": "record_prior_knowledge",
        "premortem": "record_premortem",
        "covariate_lock": "lock_covariates",
        "rehearsal": "rehearse",
        "model_form": "choose_model_form",
    }
    skipping = resume is not None
    for item, calls in steps:
        skipping = skipping and item != resume
        if skipping:
            continue
        if item == until:
            return
        for args in calls:
            if item == "decision_rules":
                decline_convention(ctx, ws, args["hypothesis_id"])
            if item in ("prior_knowledge", "premortem"):
                ctx.reply = ("researcher", "approve", "")  # I have seen none of the data values
            if item == "timing":
                ctx.reply = timing_reply(ws)
            asked = len(ctx.asked)
            result = call(ctx, ws, tool[item], **args)
            assert "error" not in result, (item, result)
            if item == "comparison":
                del ctx.asked[asked:]  # the tests that follow count the questions of their own tool


_DIAGNOSED = "external_validation"  # the first item after the only costly one
_shared: dict[str, Any] = {}


def filled(until: str) -> tuple[StubCtx, Workspace]:
    """What ``world`` and ``fill`` give for a default world stopped at ``until``, an item at or
    after ``external_validation``. The design diagnosis takes nearly all the time of a fill, so
    each process runs it once and every caller gets its own copy, with its own run id."""
    if not _shared:
        _shared["folder"] = tempfile.TemporaryDirectory()
        ctx, ws = world(Path(_shared["folder"].name))
        fill(ctx, ws, until=_DIAGNOSED)
        _shared["state"] = (ctx, ws)
    ctx, ws = copy.deepcopy(_shared["state"])
    ctx.run_id = f"stub-run-{next(_runs)}"
    fill(ctx, ws, until=until, resume=_DIAGNOSED)
    return ctx, ws
