"""A small coherent world for the engine tests: a synthetic table, a validation table, and the
snapshot, plan and lock that a design stage would hand over for them. Every digest comes from the
shared code, so the lock check and the rehearsal pass on the untouched world.

Remote work (``group`` b) adds 0.5 to ``y`` and 0.4 to ``z``; in site ``s`` it adds 1.2 more to
``y``, the interaction the exploration has to find. ``w`` is noise, the negative control."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import golden
from logos_analysis.twin import draw_twin, twin_card
from logos_contract import AnalysisPlan, DatasetSnapshot, Forecast, Lock
from logos_contract.artifacts import RowFilter
from logos_contract.base import InteractionMode
from logos_contract.envelope import EnvelopeEntry, EnvelopeReceipt, UnsealRequest, UnsealResult
from logos_contract.handoff import content_hash
from logos_contract.handoff_decisions import COLUMN_TIME, Decision
from logos_contract.runs import ArtifactRef, Inputs, PriorUnseal
from logos_engine import EnvelopeRefused, InputFile
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.store import encode
from logos_engine.testing.gate import answered
from logos_tables.ops import OPS
from logos_tables.split import mask_digest

from logos_execution import names
from logos_execution.data import lockcheck, tables
from logos_execution.prelude import PRELUDE
from logos_execution.settings import ExecutionSettings
from logos_execution.tools import session_tools
from tests.data.builders import program as make_program

N_ROWS = 3000
FAST = {
    "permutation_k": 12,
    "min_cell": 5,
}
TWIN_N, TWIN_SEED = 400, 7
SESOI = {"H1": 0.2, "H2": 0.2}
#: The data checks the dataset snapshot states, as the dataset stage publishes them (counts only).
IDA_SUMMARY = {
    "checks": [
        {
            "check_id": "missing_pattern",
            "category": "completeness",
            "reads_outcome": False,
            "result": "none_found",
        },
        {
            "check_id": "little_mcar",
            "category": "completeness",
            "reads_outcome": False,
            "result": "not_applicable",
            "reason": "no_missing_pattern",
        },
        {
            "check_id": "floor_ceiling",
            "category": "distribution",
            "reads_outcome": True,
            "result": "found",
            "n_findings": 2,
        },
    ],
    "profile_basis": {"part": "exploration", "rows": 600, "of_all_rows": 3000, "columns": 6},
    "cleaning": {"rules_applied": 0, "kept_both_ways": 0, "recorded_as_requirements": 0},
}
DICTIONARY = [
    {"column": "group", "type": "string", "measure": "nominal", "missing_values": []},
    {"column": "age", "type": "numeric", "measure": "scale", "missing_values": []},
    {"column": "site", "type": "string", "measure": "nominal", "missing_values": []},
    {"column": "y", "type": "numeric", "measure": "scale", "missing_values": []},
    {"column": "z", "type": "numeric", "measure": "scale", "missing_values": []},
    {"column": "w", "type": "numeric", "measure": "scale", "missing_values": []},
]


#: The columns ``masked`` adds: ``dose`` and ``hours`` are numeric exposures; ``severity`` raises
#: ``dose`` and lowers ``m``, so the crude slope of ``m`` on ``dose`` is near zero and the slope
#: adjusted for ``severity`` is 0.5; ``need`` does the same to ``hours`` and ``r``.
MASKED = [
    {"column": c, "type": "numeric", "measure": "scale", "missing_values": []}
    for c in ("dose", "severity", "m", "hours", "need", "r")
]
MASKED_SLOPE = 0.5
#: The reason an agent gave for the order of ``need``; nobody confirmed it.
NEED_REASON = "need is assessed at intake, before any hours are given"


def masked_columns(n: int, seed: int) -> pd.DataFrame:
    """Two masked pairs, drawn from their own generator so the other columns stay as they are."""
    rng = np.random.default_rng(seed + 2)
    severity, need = rng.normal(0, 1, n), rng.normal(0, 1, n)
    dose = 3 + severity + rng.normal(0, 1, n)
    hours = 3 + need + rng.normal(0, 1, n)
    m = MASKED_SLOPE * dose - 2 * MASKED_SLOPE * severity + rng.normal(0, 1, n)
    r = MASKED_SLOPE * hours - 2 * MASKED_SLOPE * need + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "dose": dose.round(3),
            "severity": severity.round(3),
            "m": m.round(4),
            "hours": hours.round(3),
            "need": need.round(3),
            "r": r.round(4),
        }
    )


PILOT = {
    "column": "pilot",
    "type": "string",
    "measure": "nominal",
    "missing_values": [],
    "role": "other",
}


def make_frame(
    n: int = N_ROWS, seed: int = 11, extra: str | None = None, masked: bool = False
) -> pd.DataFrame:
    """The table. ``extra`` adds a two-valued column ``pilot``: with ``planted`` it adds 0.8 to
    ``y`` when it is "yes", with ``noise`` it has no effect. ``masked`` adds ``MASKED``."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b"], n)
    site = rng.choice(["n", "s", "e"], n)
    age = rng.normal(0, 1, n).round(3)
    remote = group == "b"
    y = 0.5 * remote + 1.2 * (remote & (site == "s")) + 0.1 * age + rng.normal(0, 1, n)
    z = 0.4 * remote + rng.normal(0, 1, n)
    frame = pd.DataFrame(
        {
            "group": group,
            "age": age,
            "site": site,
            "y": y.round(4),
            "z": z.round(4),
            "w": rng.normal(0, 1, n).round(4),
        }
    )
    if extra is not None:
        pilot = np.random.default_rng(seed + 1).choice(["no", "yes"], n)
        frame["pilot"] = pilot
        if extra == "planted":
            frame["y"] = (frame["y"] + 0.8 * (pilot == "yes")).round(4)
    if masked:
        frame = pd.concat([frame, masked_columns(n, seed)], axis=1)
    return frame


def validation_frame(n: int = 900, seed: int = 5, extra: str | None = None) -> pd.DataFrame:
    later = make_frame(n, seed, extra)
    return later.rename(
        columns={
            "group": "grp",
            "age": "agev",
            "site": "site_v",
            "y": "yv",
            "z": "zv",
            "pilot": "pilot_v",
        }
    ).drop(columns=["w"])


def _sha(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _sha_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _interpretation(hid: str) -> list[dict[str, Any]]:
    def ref(field: str) -> str:
        return "{{ref:" + hid + "." + field + "}}"

    est, interval, p, sesoi = ref("estimate"), ref("interval"), ref("p_value"), ref("sesoi")
    return [
        {
            "condition": {
                "interval_within_sesoi": False,
                "p_below_adjusted_alpha": True,
                "sign": "predicted",
            },
            "next_step": "write_paper",
            "statement": f"The data support the hypothesis: the estimate is {est} with interval "
            f"{interval}, the p value {p} is below the adjusted level, the sign is as predicted "
            f"and the interval is not inside the margin of {sesoi}.",
            "verdict": "supported",
        },
        {
            "condition": {"interval_within_sesoi": True, "p_below_adjusted_alpha": True},
            "next_step": "write_paper",
            "statement": f"The estimate {est} differs from zero, but the whole interval "
            f"{interval} lies inside the margin {sesoi}, so the difference is too small to matter.",
            "verdict": "trivial",
        },
        {
            "condition": {"p_below_adjusted_alpha": True, "sign": "opposite"},
            "next_step": "write_paper",
            "statement": f"The data contradict the hypothesis: estimate {est}, interval "
            f"{interval}.",
            "verdict": "contradicted",
        },
        {
            "condition": {
                "equivalence_interval_within_sesoi": True,
                "p_below_adjusted_alpha": False,
            },
            "next_step": "write_paper",
            "statement": f"The data show no effect that matters: p value {p}, estimate {est}.",
            "verdict": "equivalent",
        },
        {
            "condition": {"otherwise": True},
            "next_step": "collect_more_data",
            "statement": f"The data do not settle the question: estimate {est}, interval "
            f"{interval}, p value {p}.",
            "verdict": "inconclusive",
        },
        {
            "condition": {"estimate_available": False},
            "next_step": "revise_plan",
            "statement": "No estimate exists, so the plan must be revised.",
            "verdict": "not_computed",
        },
    ]


@dataclass
class World:
    folder: Path
    frame: pd.DataFrame
    primary_csv: bytes
    validation_csv: bytes
    snapshot: dict[str, Any]
    plan: dict[str, Any]
    lock: dict[str, Any]
    labels: np.ndarray

    def inputs(self, *, with_validation: bool = True, with_primary: bool = True) -> list[InputFile]:
        found = [
            _input(self.folder, names.SNAPSHOT, "snapshot.json", self.snapshot),
            _input(self.folder, names.PLAN, "plan.json", self.plan),
            _input(self.folder, names.LOCK, "lock.json", self.lock),
        ]
        if with_primary:
            found.append(_file(self.folder, "so.csv", self.primary_csv))
        if with_validation:
            found.append(_file(self.folder, "val.csv", self.validation_csv))
        return found


def _ref(schema: str, name: str, content: bytes) -> ArtifactRef:
    return ArtifactRef(
        artifact_id=name,
        schema=schema,
        version=1,
        sha256=_sha_bytes(content),
        download_url="http://platform.test/a",
    )


def _input(folder: Path, schema: str, name: str, body: dict[str, Any]) -> InputFile:
    content = json.dumps(body).encode()
    (folder / name).write_bytes(content)
    return InputFile(ref=_ref(schema, name, content), path=folder / name)


def _file(folder: Path, name: str, content: bytes) -> InputFile:
    (folder / name).write_bytes(content)
    return InputFile(ref=_ref(names.DATASET_FILE, name, content), path=folder / name)


def build(
    folder: Path,
    *,
    reserve: float = 0.3,
    exploration: float = 0.2,
    extra: str | None = None,
    if_then: list[dict[str, Any]] | None = None,
    power: float = 1.0,
    masked: bool = False,
    h1_covariates: tuple[str, ...] = ("age",),
    h1_complete_on_site: bool = False,
    h1_fork_site: str | None = None,
    rows: str = "confirmation",
) -> World:
    """The world; ``reserve`` is the share of rows held back (0 gives a split with no reserve) and
    ``exploration`` the share the scan reads (0 with no reserve gives a split of kind none).
    ``extra`` adds the column ``pilot`` (see ``make_frame``). ``if_then`` is the tree of the
    plan and ``power`` the diagnosed power of every hypothesis. ``masked`` adds the columns of
    ``MASKED`` and two hypotheses on them: H3, ``dose`` on ``m`` with no adjustment and a
    comparison that adds ``severity``, whose order nobody stated; H4, ``hours`` on ``r`` adjusted
    for ``need``, whose order an agent stated, and a comparison that takes it out; H5, ``dose``
    on ``m`` on rows no row matches, so it computes no estimate. With ``h1_complete_on_site``,
    every seventh row lacks the site and H1 requires a known site to include a row. ``rows`` is the
    part the programs of H1 and H2 read (``all`` when the plan chose every row)."""
    folder.mkdir(parents=True, exist_ok=True)
    frame = make_frame(extra=extra, masked=masked)
    if h1_complete_on_site:
        frame.loc[frame.index % 7 == 0, "site"] = None
    dictionary = [*DICTIONARY, *(MASKED if masked else [])]
    primary_csv = frame.to_csv(index=False).encode()
    validation_csv = validation_frame(extra=extra).to_csv(index=False).encode()
    columns = [("group", "grp"), ("y", "yv"), ("age", "agev"), ("site", "site_v")]
    pairs = [
        {"primary_column": c, "validation_column": v, "value_map": {}, "overlap": 1.0}
        for c, v in [*columns, *([("pilot", "pilot_v")] if extra else [])]
    ]
    fractions = {
        **({"exploration": exploration} if exploration else {}),
        **({"reserve": reserve} if reserve else {}),
        **({} if exploration or reserve else {"confirmation": 1.0}),
    }
    snapshot_body = {
        "id": "dataset-snapshot",
        "version": 1,
        "sources": [
            {
                "id": "primary",
                "role": "primary",
                "filename": "so.csv",
                "sha256": _sha_bytes(primary_csv),
            },
            {
                "id": "validation",
                "role": "validation",
                "filename": "val.csv",
                "sha256": _sha_bytes(validation_csv),
                "harmonisation": {"pairs": pairs},
            },
        ],
        "dictionary": [*dictionary, *([PILOT] if extra else [])],
        "cleaning_recipe": {},
        "split": {
            "kind": "three_way" if fractions != {"confirmation": 1.0} else "none",
            "fractions": fractions,
        },
        "source_roles": {"primary": "primary", "validation": "validation"},
        "fitness": "fit",
        "ida_summary": IDA_SUMMARY,
    }
    snapshot = DatasetSnapshot.model_validate(snapshot_body)
    (folder / "so.csv").write_bytes(primary_csv)
    loaded = tables.load_primary(folder / "so.csv", "so.csv", snapshot)
    labels = tables.part_labels(loaded, snapshot)
    confirmation_rows = int((labels == 1).sum())

    mains = {
        "H1": make_program(
            "H1-main",
            covariates=list(h1_covariates),
            complete_on=["site"] if h1_complete_on_site else [],
            hypothesis_ids=["H1"],
            rows=rows,
        ),
        "H2": make_program(
            "H2-main",
            hypothesis_ids=["H2"],
            family="mean_difference",
            outcome=["z"],
            role="secondary",
            rows=rows,
        ),
    }
    forks = {
        "H1": make_program(
            "H1-fork-1",
            hypothesis_ids=["H1"],
            family="mean_difference",
            role="exploratory",
            rows=rows,
        ),
        "H2": make_program(
            "H2-fork-1",
            hypothesis_ids=["H2"],
            family="rank_difference",
            outcome=["z"],
            role="exploratory",
            rows=rows,
        ),
    }
    if h1_fork_site is not None:
        forks["H1"] = forks["H1"].model_copy(
            update={
                "population": [
                    *forks["H1"].population,
                    RowFilter(variable="site", levels=[h1_fork_site]),
                ]
            }
        )
    comparisons: dict[str, dict[str, Any]] = {}
    if masked:
        for hid, exposure, outcome, column, adjusted in (
            ("H3", "dose", "m", "severity", False),
            ("H4", "hours", "r", "need", True),
        ):
            shared = {
                "hypothesis_ids": [hid],
                "exposure": [exposure],
                "outcome": [outcome],
                "reference_level": None,
                "rows": "confirmation",
            }
            mains[hid] = make_program(
                f"{hid}-main",
                covariates=[column] if adjusted else [],
                role="secondary",
                **shared,
            )
            forks[hid] = make_program(
                f"{hid}-fork-timing_{column}",
                covariates=[] if adjusted else [column],
                role="exploratory",
                **shared,
            )
            moved = "taken out of" if adjusted else "added to"
            comparisons[hid] = {
                "name": f"timing_{column}",
                "change": f"Comparison added by code: {column} {moved} the planned set.",
                "comparison": "unconfirmed_timing_column",
                "column": column,
            }
        # H5 keeps rows of a dose no row has, so its program computes no estimate
        empty = [{"variable": "dose", "min": 1000.0}]
        for name, role in (("H5-main", "secondary"), ("H5-fork-1", "exploratory")):
            built = make_program(
                name,
                hypothesis_ids=["H5"],
                exposure=["dose"],
                outcome=["m"],
                reference_level=None,
                rows="confirmation",
                role=role,
                population=empty,
            )
            (mains if role == "secondary" else forks)["H5"] = built
    releases, diagnosed, hypotheses = [], {}, []
    for number, hid in enumerate(mains, start=1):
        main = mains[hid]
        covariates = list(main.covariates)
        exposure = main.exposure[0]
        kind = "categorical" if exposure == "group" else "numeric"
        args = {
            "columns": [
                {"name": exposure, "kind": kind, "levels": [], "missing": []},
                *(
                    {
                        "name": c,
                        "kind": "categorical" if c == "site" else "numeric",
                        "levels": [],
                        "missing": [],
                    }
                    for c in dict.fromkeys([*covariates, *main.complete_on, *main.outcome])
                ),
            ],
            "related": [exposure, *covariates],
            "population": [],
            "min_cell": 5,
            "max_levels": 30,
        }
        answer = json.loads(json.dumps(OPS["relations"](loaded, args)))
        card = twin_card(answer, dictionary, 5)
        drawn = draw_twin(answer, card, TWIN_N, TWIN_SEED)
        releases.append(
            {
                "id": f"release-{number}",
                "job_id": f"job-{number}",
                "op": "relations",
                "columns": [c["name"] for c in args["columns"]],
                "related": args["related"],
                "population": [],
                "args": args,
                "answer_sha256": _sha(answer),
                "at": "2026-10-27T21:06:51Z",
                "args_sha256": _sha(args),
            }
        )
        diagnosed[hid] = {
            "twin": {"releases": [f"release-{number}"], "n": TWIN_N, "seed": TWIN_SEED},
            "golden": golden(main, card, drawn, TWIN_SEED),
            "power": {"n": confirmation_rows, "value": power},
        }
        hypotheses.append(
            {
                "id": hid,
                "claim_key": f"{exposure}->{main.outcome[0]}",
                "statement": f"Group b raises {main.outcome[0]}."
                if exposure == "group"
                else f"More {exposure} goes with higher {main.outcome[0]}.",
                "claim_type": "causal" if hid == "H1" else "association",
                "role": "primary" if hid == "H1" else "secondary",
                "label": "confirmatory",
                "label_reason": "",
                "outcome_requirements": [],
                "estimand": {},
                "protocol": {},
                "dag": None,
                "program": main.model_dump(mode="json"),
                "decision_rule": {
                    "alpha": 0.05,
                    "sesoi": SESOI.get(hid, 0.2),
                    "sesoi_source": "a fifth of a point",
                    "direction": "> 0",
                    "metric": "mean_difference" if hid == "H2" else "linear_coefficient",
                },
                "interpretation": _interpretation(hid),
            }
        )
    robustness = {
        hid: {
            "forks": [
                {
                    **comparisons.get(hid, {"name": "variant", "change": "another family"}),
                    "program": forks[hid].model_dump(mode="json"),
                }
            ],
            "missing_data": {"strategy": "complete_case"},
        }
        for hid in mains
    }
    robustness["H1"]["negative_control"] = {"variable": "w", "reason": "noise"}
    decisions = []
    if masked:
        # the agent's order of need on a passage of the codebook, which nobody confirmed;
        # severity has no record
        decisions = [
            Decision(
                id="column_time:need#1",
                kind=COLUMN_TIME,
                subject="need",
                value="before",
                by="agent",
                reason=NEED_REASON,
                evidence_refs=["passage:codebook:codebook.csv"],
                status="standing",
                stage="experiment_design",
                at="2026-10-27",
            )
        ]
    plan = AnalysisPlan(
        id="analysis-plan",
        version=1,
        pinned={snapshot.id: content_hash(snapshot)},
        hypotheses=hypotheses,
        robustness=robustness,
        design_diagnosis={"releases": releases, "hypotheses": diagnosed},
        if_then=if_then or [],
        external_validation={
            "H1": {
                "column_map": {"group": "grp", "y": "yv", "age": "agev"},
                "source_id": "validation",
                "unadjusted_for": [],
                "when": "after_primary_result",
            }
        },
        figure_slots=[
            {
                "id": "F1",
                "chart_key": "flow_diagram",
                "data_source": "population counts at each filter of the programs",
                "hypothesis_id": None,
                "placement": "main",
                "question": "How many rows remain?",
            },
            {
                "id": "F2",
                "chart_key": "estimate_interval",
                "data_source": "bundle:H1-main",
                "hypothesis_id": "H1",
                "placement": "main",
                "question": "What is the estimate?",
            },
            {
                "id": "F3",
                "chart_key": "dag",
                "data_source": "plan:H1.dag",
                "hypothesis_id": "H1",
                "placement": "supplement",
                "question": "What is the diagram?",
            },
        ],
        family_structure={
            "alpha": 0.05,
            "gatekeeping": "none",
            "order": list(mains),
            "primary": "H1",
            "secondary_correction": "holm",
            "secondary_power_alpha": 0.025,
            "rule": "Every hypothesis is tested with the Holm correction at the same alpha.",
        },
        decisions=decisions,
    )
    lock = Lock(
        id="analysis-lock",
        version=1,
        pinned={plan.id: content_hash(plan)},
        spec_hash=content_hash(plan),
        program_hash=lockcheck.program_hash(plan),
        golden_outputs_hash=lockcheck.golden_hash(plan),
        snapshot_version=1,
        split_digest=mask_digest(labels),
        locked_by="researcher",
        locked_at="2026-10-27T21:14:44Z",
        forecasts=[
            Forecast(hypothesis_id="H1", probability=0.7, reason="the cards report this link"),
            Forecast(hypothesis_id="H2", probability=0.25, reason="the cards disagree"),
        ],
    )
    return World(
        folder,
        frame,
        primary_csv,
        validation_csv,
        snapshot_body,
        plan.model_dump(mode="json"),
        lock.model_dump(mode="json"),
        labels,
    )


def tampered(world: World) -> World:
    """The same world with one field of the plan changed after the lock."""
    plan = copy.deepcopy(world.plan)
    plan["hypotheses"][0]["statement"] = "Group b lowers y."
    return World(
        world.folder,
        world.frame,
        world.primary_csv,
        world.validation_csv,
        world.snapshot,
        plan,
        world.lock,
        world.labels,
    )


# -- a run context in memory ---------------------------------------------------------------------


class StubPlatform:
    """The envelope and the unseal of the Platform, in memory, with its refusals."""

    def __init__(self, plan: dict[str, Any]) -> None:
        self.plan = plan
        self.entries: dict[str, EnvelopeEntry] = {}
        self.receipts: dict[str, str] = {}
        self.unsealed: UnsealResult | None = None
        #: When set, an unseal that names a commit or a confirm result of the approach search is
        #: refused, as the Platform refuses entries it cannot release.
        self.refuses_search = False
        self.requests: list[UnsealRequest] = []
        self._tick = 0

    def _now(self) -> str:
        self._tick += 1
        return f"2026-10-28T00:00:{self._tick:02d}.000000Z"

    def post(self, entry: EnvelopeEntry) -> EnvelopeReceipt:
        if self.unsealed is not None:
            raise EnvelopeRefused("ENVELOPE_CLOSED", "The results were already unsealed.")
        self.entries[entry.entry_id] = entry
        self.receipts.setdefault(entry.entry_id, self._now())
        return EnvelopeReceipt(entry_id=entry.entry_id, received_at=self.receipts[entry.entry_id])

    def unseal(self, request: UnsealRequest) -> UnsealResult:
        self.requests.append(request)
        if self.unsealed is not None:
            return self.unsealed
        named = [i for i in request.entry_ids if i.startswith(("commit:", "confirm:"))]
        if self.refuses_search and named:
            raise EnvelopeRefused("ENTRIES_LEFT_OUT", "A search entry cannot be released.")
        mains = [h["program"]["experiment_id"] for h in self.plan["hypotheses"]]
        if missing := [m for m in mains if m not in self.entries]:
            raise EnvelopeRefused(
                "ENTRIES_MISSING", "No confirmatory result for: " + ", ".join(missing)
            )
        times = [self.receipts[k] for k, e in self.entries.items() if e.kind == "confirmatory"]
        self.unsealed = UnsealResult(
            lock_id=request.lock_id,
            unsealed_at=self._now(),
            last_confirmatory_at=max(times),
            approved_by=request.approved_by,
            entries=list(self.entries.values()),
        )
        return self.unsealed


class StubCtx:
    """What the prelude, the tools and the checks use of a run context, kept in memory."""

    engine_key = names.ENGINE_KEY
    language = "en"
    _runs = itertools.count(1)

    def __init__(
        self,
        world: World,
        inputs: list[InputFile],
        settings: dict[str, Any] | None,
        prior_unseals: list[PriorUnseal] | None = None,
        iteration: int = 1,
        params: dict[str, Any] | None = None,
    ):
        self.run_id = f"stub-run-{next(self._runs)}"
        self.settings = ExecutionSettings(**{**FAST, **(settings or {})})
        self.params: dict[str, Any] = params or {}
        self.asked: list[dict[str, Any]] = []
        self.reply: tuple[str, str] = ("researcher", "approve")
        #: What the researcher types with their answer.
        self.said = ""
        self.inputs = inputs
        self.files: dict[str, bytes] = {}
        self.events: list[dict[str, Any]] = []
        self.platform = StubPlatform(world.plan)
        self.request = SimpleNamespace(
            inputs=Inputs(prior_unseals=prior_unseals or []),
            round=1,
            iteration=iteration,
            permission_policy=None,
            interaction_mode=InteractionMode.light,
            stage_key=names.ENGINE_KEY,
        )

    def input(self, schema_id: str) -> InputFile | None:
        return next((i for i in self.inputs if i.ref.schema_id == schema_id), None)

    def write(self, name: str, value: Any) -> None:
        self.files[name] = encode(value)

    def checkpoint(self) -> None:
        return None

    def emit(
        self,
        activity_type: str,
        payload: dict[str, Any],
        summary: str | None = None,
        *,
        check: bool = True,
    ) -> None:
        self.events.append({"type": activity_type, "summary": summary, **payload})

    def envelope_post_blocking(self, entry: EnvelopeEntry) -> EnvelopeReceipt:
        return self.platform.post(entry)

    def unseal_blocking(self, request: UnsealRequest) -> UnsealResult:
        return self.platform.unseal(request)

    def ask(self, question: str, options: list[Any], recommended: str, why: str, **more: Any):
        """The researcher's answer to a question: ``self.reply`` is ``(who, option id)``."""
        # The engine's own bound on a question's options (``RunContext.ask_async``).
        ids = [o.id for o in options]
        if not 2 <= len(ids) <= 3 or len(set(ids)) != len(ids) or "other" in ids:
            raise ValueError(f"options out of the engine's bound: {ids}")
        if recommended not in ids:
            raise ValueError("recommended must be the id of one of the options")
        self.asked.append({"question": question, "options": options, **more})
        who, option_id = self.reply
        label = next(o.label for o in options if o.id == option_id)
        gate_id = f"ask_user-{len(self.asked)}" if who == "researcher" else ""
        return answered(
            self, option_id=option_id, label=label, text=self.said, by=who, gate_id=gate_id
        )


def prepared(
    world: World,
    *,
    settings: dict[str, Any] | None = None,
    prior_unseals: list[PriorUnseal] | None = None,
    iteration: int = 1,
    params: dict[str, Any] | None = None,
    **input_options: bool,
) -> tuple[StubCtx, Workspace]:
    """A workspace after the prelude."""
    ctx = StubCtx(world, world.inputs(**input_options), settings, prior_unseals, iteration, params)
    ws = Workspace(ctx)  # type: ignore[arg-type]  # a stub of the parts the code reads
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)  # type: ignore[arg-type]
    return ctx, ws


def call(ctx: StubCtx, ws: Workspace, name: str, **args: Any) -> Any:
    """Run the tool ``name`` of the session on the workspace, as the agent does."""
    held = next(t for t in session_tools(ws) if t.name == name)
    found = held.run(ctx, held.args(**args))  # type: ignore[operator, misc]
    return asyncio.run(found) if inspect.iscoroutine(found) else found  # an async tool is awaited


def keys(value: Any):
    """Every key of every dict in a JSON-like value."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from keys(inner)
