"""The default plan of the product, run on one generated table with no model.

Product code makes every choice and every verdict:

- the default covariates of each hypothesis: ``logos_experiment_design.covariates.apply_defaults``
  over a workspace holding the dictionary, the split and the hypotheses; the data host's answer is
  the real ``covariate_screen`` operation behind the output firewall, read from memory;
- the margin: ``tools.decision.convention_value`` over the released spreads;
- the estimate: ``logos_analysis.program`` (the registry) on the confirmation rows;
- the verdict: ``logos_execution.report.judge.judge`` over the interpretation table that
  ``report.interpretation.interpretation`` writes.

What the bench chooses, where the product has an agent: the claim list (every exposure with every
outcome of the dictionary), the model family of a claim, the predicted direction (a difference of
either sign) and the dictionary. The planted truth reaches ``score_table`` only.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import estimate_program, prepare
from logos_contract import TableAsk, TableCall
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    IndexedExperiment,
    Summary,
    ValueLabel,
    Variable,
    claim_key,
)
from logos_contract.handoff import AnalysisPlan
from logos_contract.handoff_dataset import NEAR_COPY
from logos_engine.harness import Actor, Workspace
from logos_execution.report.judge import (
    fork_verdict,
    judge,
    main_adjustment,
    timing_withheld,
)
from logos_experiment_design import adjustment, covariates, releases, timing
from logos_experiment_design.families import metric_of
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.tools.decision import convention_value
from logos_experiment_design.workspace import limits_of, put, variables_of
from logos_tables.firewall import answer_screened
from logos_tables.masks import as_missing
from logos_tables.numeric_anomalies import near_copies
from logos_tables.ops import stored
from logos_tables.split import CONFIRMATION, split_labels

from logos_eval.gate_table import (
    BINARY_OUTCOME,
    KEY_COLUMN,
    MEDIATOR,
    NUMERIC_OUTCOME,
    THERAPY_GAIN,
)
from logos_eval.verdict_limit import adjustment_legs, apply_adjustment_limit

#: The parts of the three-way split the dataset stage draws.
FRACTIONS = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
#: The share of columns whose time axis a dictionary error flips.
FLIP_SHARE = 0.10
#: The tiers a generated timeline orders, earliest first; ``unknown`` places no column.
TIERS = ("before", "concurrent", "after", "unknown")
DIRECTION = "!= 0"
SUPPORTED = "supported"
_BEFORE = ("site", "age_years", "sex", "baseline_severity", "prior_admissions", "income_k")
_AFTER = (NUMERIC_OUTCOME, BINARY_OUTCOME, MEDIATOR, "followup_score")
#: The columns that lie between an exposure and the outcome.
_MEDIATORS = (MEDIATOR, THERAPY_GAIN)


class _Host:
    """The run context of a workspace that nothing reads back."""

    engine_key = "experiment_design"

    def write(self, name: str, value: Any) -> None:
        return None


def dictionary_of(
    frame: pd.DataFrame,
    exposures: tuple[str, ...],
    outcomes: tuple[str, ...] = (NUMERIC_OUTCOME, BINARY_OUTCOME),
    before: tuple[str, ...] = _BEFORE,
) -> list[dict[str, Any]]:
    """The dictionary rows of the generated table, written from what each column means: the
    background (``before``) is measured before the exposures, the outcomes and the mediator
    after them."""
    rows = []
    for column in frame.columns:
        if column == KEY_COLUMN:
            role, axis = "key", "unknown"
        elif column in exposures:
            role, axis = "exposure", "concurrent"
        elif column in outcomes:
            role, axis = "outcome", "after"
        elif column in before:
            role, axis = "covariate", "before"
        else:
            role, axis = "other", "after"
        numeric = pd.api.types.is_numeric_dtype(frame[column])
        rows.append(
            {
                "column": column,
                "type": "numeric" if numeric else "string",
                "measure": "scale" if numeric else "nominal",
                "role": role,
                "tier": axis,
                "missing_values": [],
            }
        )
    return rows


def timing_dictionary(
    frame: pd.DataFrame,
    exposures: tuple[str, ...],
    outcomes: tuple[str, ...] = (NUMERIC_OUTCOME, BINARY_OUTCOME),
    before: tuple[str, ...] = _BEFORE,
) -> list[dict[str, Any]]:
    """The dictionary of the table with each tier as the dataset stage asks it: could any
    exposure have changed this column? An exposure and a mediator (which an exposure changes) are
    ``concurrent``, the background is ``before`` and what the outcome causes or what is measured
    after it is ``after``."""
    return [
        {**row, "tier": "concurrent"} if row["column"] in _MEDIATORS else row
        for row in dictionary_of(frame, exposures, outcomes, before)
    ]


def flip_tiers(
    rows: list[dict[str, Any]], seed: int, share: float = FLIP_SHARE
) -> list[dict[str, Any]]:
    """The dictionary with the tier of each column wrong with probability ``share``: a flipped
    column gets one of the three other values. The same seed flips the same columns."""
    rng = np.random.default_rng([seed, 7])
    out = []
    for row in rows:
        wrong = rng.random() < share
        others = [tier for tier in TIERS if tier != row["tier"]]
        tier = others[int(rng.integers(len(others)))] if wrong else row["tier"]
        out.append({**row, "tier": tier})
    return out


def _kept_before(rows: list[dict[str, Any]], seed: int) -> str:
    """The one truly ``before`` column that a mostly unlabelled dictionary keeps, picked by the
    seed."""
    before = [r["column"] for r in rows if r["tier"] == "before"]
    return before[int(np.random.default_rng([seed, 11]).integers(len(before)))]


def mostly_unlabelled(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """The dictionary with every tier ``unknown`` except one column that is truly ``before``,
    which the seed picks: a dictionary whose agent could not date most columns."""
    kept = _kept_before(rows, seed)
    return [{**r, "tier": "before" if r["column"] == kept else "unknown"} for r in rows]


def mostly_concurrent(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """The dictionary with every tier ``concurrent`` except the one truly ``before`` column that
    ``mostly_unlabelled`` keeps: a model that took a one-time survey to be measured at once."""
    kept = _kept_before(rows, seed)
    return [{**r, "tier": "before" if r["column"] == kept else "concurrent"} for r in rows]


def outcome_relative(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """The dictionary with the tier true relative to the outcome, as the dataset stage asks:
    an exposure and a mediator are measured ``before`` the outcome, a column measured after the
    outcome is ``after``. The background, the outcomes and the key keep their clean label."""
    return [
        {**r, "tier": "before"} if r["role"] == "exposure" or r["column"] in _MEDIATORS else r
        for r in rows
    ]


def timeline_of_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rows' tiers as a confirmed timeline: the generated labels are what the bench takes as
    settled, and ``unknown`` places no column. An exposure stays ``concurrent``: a scenario changes
    what the dictionary says of the other columns, and those are dated against the exposure."""
    tiers = {r["column"]: "concurrent" if r.get("role") == "exposure" else r["tier"] for r in rows}
    return {
        "tiers": [t for t in TIERS if t != "unknown"],
        "columns": {
            column: {"value": tier, "source": "codebook", "status": "confirmed"}
            if tier != "unknown"
            else {"source": "code", "status": "unknown"}
            for column, tier in tiers.items()
        },
    }


def _digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _workspace(
    frame: pd.DataFrame, rows: list[dict[str, Any]], pairs: list[tuple[str, str]], digest: str
) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]  # the host only has to take a write
    numeric = [r["column"] for r in rows if r["type"] == "numeric"]
    keys = [r["column"] for r in rows if r["role"] == "key"]
    findings = [
        {
            "id": f"{NEAR_COPY}:{a}+{b}",
            "check_id": NEAR_COPY,
            "category": "plausibility",
            "columns": [a, b],
        }
        for a, b in near_copies(frame, numeric, keys, len(numeric))["pairs"]
    ]
    published = [{k: v for k, v in r.items() if k != "tier"} for r in rows]
    put(ws, "variables", published, Actor.code)
    put(ws, "findings", findings, Actor.code)
    put(
        ws,
        "snapshot",
        {
            "dictionary": published,
            "sources": [{"role": "primary", "sha256": digest}],
            "timeline": timeline_of_rows(rows),
            "findings": findings,
        },
        Actor.code,
    )
    put(
        ws,
        "split",
        {"kind": "three_way", "method": "random_rows", "fractions": dict(FRACTIONS)},
        Actor.code,
    )
    put(
        ws,
        "hypotheses",
        [
            {
                "id": f"H{i}",
                "primary": i == 1,
                "claim_type": "associational",
                "exposure": [x],
                "outcome": [y],
                "covariates": [],
            }
            for i, (x, y) in enumerate(pairs, start=1)
        ],
        Actor.code,
    )
    return ws


@contextmanager
def _host_answers(
    frame: pd.DataFrame, seen: dict[str, list[dict[str, Any]]] | None = None
) -> Iterator[None]:
    """Have ``releases.ask`` answer from ``frame`` in memory, as it does for a file the Platform
    holds: the same operation behind the same output firewall. ``seen`` keeps the answers of the
    asks of ``frame`` by ask, so a caller that asks the same table the same thing again (another
    state or dictionary of one table) gets a copy of the first answers instead of a new screen."""
    held = as_missing(stored(frame), None)
    original = releases.ask

    def ask(ctx: Any, ws: Workspace, calls: list[dict[str, Any]], op: str = "relations"):
        answers: list[dict[str, Any]] = [{}] * len(calls)
        for (outcome, exposure), positions in releases.grouped_by_roles(ws, op, calls).items():
            table = TableAsk(
                filename="gate_table",
                recipe=None,
                calls=[TableCall(op=op, args=calls[i]) for i in positions],
                outcome=outcome,
                exposure=exposure,
            )
            key = table.model_dump_json()
            if seen is None:
                found = answer_screened(held, table)
            else:
                if key not in seen:
                    seen[key] = answer_screened(held, table)
                found = copy.deepcopy(seen[key])
            for position, answer in zip(positions, found, strict=True):
                answers[position] = answer
        return "job-in-memory", answers

    releases.ask = ask  # type: ignore[assignment]
    try:
        yield
    finally:
        releases.ask = original


def _family(ws: Workspace, x: str, y: str) -> tuple[str, str | None, str | None]:
    """The family of a claim, its reference level and its event level."""
    variables = variables_of(ws)
    reference = None if variables[x]["type"] == "numeric" else "No"
    if y == BINARY_OUTCOME:
        return "logistic_regression", reference, "Yes"
    return "linear_regression", reference, None


def _card(frame: pd.DataFrame, rows: list[dict[str, Any]], digest: str) -> DataCard:
    variables = []
    for position, row in enumerate(rows):
        column = frame[row["column"]]
        levels = [] if row["type"] == "numeric" else sorted(column.dropna().astype(str).unique())
        variables.append(
            Variable(
                name=row["column"],
                position=position,
                type=row["type"],
                measure=row["measure"],
                measure_source="code",
                values=[ValueLabel(value=v) for v in levels],
                summary=Summary(
                    n_valid=int(column.notna().sum()), n_missing=int(column.isna().sum())
                ),
            )
        )
    return DataCard(
        title="Clinic follow-up",
        n_rows=len(frame),
        n_columns=len(variables),
        source=DataSource(filename="gate_table.csv", format="csv", sha256=digest),
        variables=variables,
    )


def _setup(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    name: str,
    seen: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[Workspace, list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    """The workspace of the claims of ``frame`` after the product chose the default covariates of
    each (``covariates.apply_defaults``), the hypotheses with those covariates, the program of each
    (family and variables) and the digest that seeds the split. The spreads of the numeric columns
    are released, so the margin can be read. ``seen`` is the answer memory of ``_host_answers``."""
    digest = _digest(name)
    exposures = [r["column"] for r in rows if r["role"] == "exposure"]
    outcomes = [r["column"] for r in rows if r["role"] == "outcome"]
    pairs = [(x, y) for y in outcomes for x in exposures]
    ws = _workspace(frame, rows, pairs, digest)
    with _host_answers(frame, seen):
        covariates.apply_defaults(None, ws)  # type: ignore[arg-type]  # the answers need no ctx
        hypotheses = ws.get("hypotheses")
        programs = {}
        for h in hypotheses:
            family, reference, event = _family(ws, h["exposure"][0], h["outcome"][0])
            programs[h["id"]] = {
                "family": family,
                "exposure": h["exposure"],
                "outcome": h["outcome"],
                "reference_level": reference,
                "event_level": event,
            }
        put(ws, "programs", programs, Actor.code)
        spreads = [
            releases.spread_args(ws, v)
            for v in dict.fromkeys(
                v
                for h in hypotheses
                for v in (*h["outcome"], *h["exposure"])
                if variables_of(ws)[v]["type"] == "numeric"
            )
        ]
        releases.release_missing(None, ws, spreads)  # type: ignore[arg-type]
    return ws, hypotheses, programs, digest


def _experiment(hid: str, h: dict[str, Any], program: dict[str, Any]) -> IndexedExperiment:
    """The registry row of the claim ``h`` under its program and its covariates."""
    return IndexedExperiment(
        experiment_id=f"E-{hid}",
        type="analysis",
        hypothesis_ids=[hid],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="gate",
        family=program["family"],
        outcome=h["outcome"],
        exposure=h["exposure"],
        reference_level=program["reference_level"],
        event_level=program["event_level"],
        covariates=list(h["covariates"]),
        rows="confirmation",
    )


def _rule(alpha: float, program: dict[str, Any], margin: float | None) -> dict[str, Any]:
    return {
        "alpha": alpha,
        "direction": DIRECTION,
        "sesoi": margin,
        "metric": metric_of(program["family"]),
        "sesoi_source_kind": "convention",
    }


def analyse(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    name: str,
    setup: tuple[Workspace, list[dict[str, Any]], dict[str, dict[str, Any]], str] | None = None,
    only: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """The verdicts of every claim of ``frame`` under the dictionary ``rows``: one record per
    claim with the exposure, the outcome, the verdict, the estimate, the default covariates and the
    margin. ``name`` seeds the split. The verdict is the one of the planned set alone. ``setup``
    is the result of ``_setup`` for the same table, when the caller holds it; ``only`` names the
    hypothesis ids to judge, so that the multiplicity is that of those claims."""
    ws, hypotheses, programs, digest = setup or _setup(frame, rows, name)
    if only is not None:
        hypotheses = [h for h in hypotheses if h["id"] in only]
    labels = split_labels(len(frame), digest, FRACTIONS, None, frame)
    keep = labels == CONFIRMATION
    card = _card(frame, rows, digest)
    alpha = limits_of(ws).alpha
    plan_hypotheses, results, records = [], {}, []
    for h in hypotheses:
        hid, program = h["id"], programs[h["id"]]
        margin, why_none = convention_value(ws, hid)
        experiment = _experiment(hid, h, program)
        analysis = prepare(experiment, card, frame, 0, keep=keep)
        result = analysis if isinstance(analysis, str) else estimate_program(analysis)
        rule = _rule(alpha, program, margin)
        plan_hypotheses.append(
            {
                "id": hid,
                "claim_key": claim_key(h["exposure"], h["outcome"], DIRECTION),
                "decision_rule": rule,
                "interpretation": interpretation(hid, rule, "confirmatory"),
                "program": {"experiment_id": experiment.experiment_id},
            }
        )
        results[experiment.experiment_id] = (
            {"not_computed": result}
            if isinstance(result, str)
            else {"estimate": result.model_dump()}
        )
        records.append(
            {
                "hypothesis": hid,
                "exposure": h["exposure"][0],
                "outcome": h["outcome"][0],
                "covariates": list(h["covariates"]),
                "margin": margin,
                "margin_missing": why_none or None,
                "estimate": None if isinstance(result, str) else result.value,
                "not_computed": result if isinstance(result, str) else None,
            }
        )
    plan = AnalysisPlan(
        id="gate_plan",
        version=1,
        hypotheses=plan_hypotheses,
        family_structure={"order": [h["id"] for h in hypotheses], "primary": hypotheses[0]["id"]},
    )
    for record, verdict in zip(records, judge(plan, results), strict=True):
        record["verdict"] = verdict["verdict"]
        record["p_adjusted"] = verdict["p_adjusted"]
    return records


def _estimate(
    experiment: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    cache: dict[tuple, dict[str, Any]],
) -> dict[str, Any]:
    """The result of a program, estimated once for each exposure, outcome and covariate set of a
    table (the same data, split and set give the same estimate under any dictionary)."""
    key = (experiment.exposure[0], experiment.outcome[0], tuple(sorted(experiment.covariates)))
    if key not in cache:
        analysis = prepare(experiment, card, frame, 0, keep=keep)
        result = analysis if isinstance(analysis, str) else estimate_program(analysis)
        cache[key] = (
            {"not_computed": result}
            if isinstance(result, str)
            else {"estimate": result.model_dump()}
        )
    return cache[key]


def analyse_timing(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    name: str,
    confirmed: bool,
    cache: dict[tuple, dict[str, Any]],
    seen: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """The verdicts of every claim of ``frame`` under the dictionary ``rows`` with the timing rule
    of the product: the planned set (``covariates.apply_defaults``), the comparison forks of the
    plan (``adjustment.comparison_forks``: no adjustment and the wide set, a set equal to the
    planned one left out), the verdict of the planned set (``judge``), the verdict of each fork
    (``fork_verdict``) and the limit the forks put on the verdict (``apply_adjustment_limit``).
    ``confirmed`` says that a researcher, the file or a codebook gave the timing, so the
    no-adjustment leg drops out. ``cache`` holds the estimates of this table by covariate set and
    ``seen`` the answers of its asks (``_host_answers``)."""
    ws, hypotheses, programs, digest = _setup(frame, rows, name, seen)
    labels = split_labels(len(frame), digest, FRACTIONS, None, frame)
    keep = labels == CONFIRMATION
    card = _card(frame, rows, digest)
    alpha = limits_of(ws).alpha
    experiments, rules, margins = {}, {}, {}
    for h in hypotheses:
        hid = h["id"]
        margins[hid] = convention_value(ws, hid)
        rules[hid] = _rule(alpha, programs[hid], margins[hid][0])
        experiments[hid] = _experiment(hid, h, programs[hid])
    # the comparison forks come from the product, which reads the plan objects of the workspace
    put(ws, "programs", {k: e.model_dump(mode="json") for k, e in experiments.items()}, Actor.code)
    put(
        ws,
        "decision_rules",
        {k: {"sesoi": r["sesoi"], "sesoi_source": "convention"} for k, r in rules.items()},
        Actor.code,
    )
    put(ws, "robustness", {k: {"forks": []} for k in experiments}, Actor.code)
    plan_hypotheses, robustness, results, records = [], {}, {}, []
    unconfirmed: dict[str, list[str]] = {}
    asked_in_order = timing.ranked_columns(ws)
    for h in hypotheses:
        hid = h["id"]
        experiment, forks = experiments[hid], adjustment.comparison_forks(ws, hid)
        # the fork of the columns whose timing nobody confirmed; a confirmed state has none
        unconfirmed[hid] = [] if confirmed else timing.unconfirmed_columns(ws, hid)
        if unconfirmed[hid]:
            forks = [*forks, *timing.unconfirmed_fork(ws, hid)]
        results[experiment.experiment_id] = {
            **_estimate(experiment, card, frame, keep, cache),
            "hypothesis_id": hid,
            "experiment_id": experiment.experiment_id,
            "kind": "main",
        }
        for fork in forks:
            program = fork["program"]
            results[program.experiment_id] = {
                **_estimate(program, card, frame, keep, cache),
                "hypothesis_id": hid,
                "experiment_id": program.experiment_id,
                "kind": "fork",
            }
        plan_hypotheses.append(
            {
                "id": hid,
                "claim_key": claim_key(h["exposure"], h["outcome"], DIRECTION),
                "decision_rule": rules[hid],
                "interpretation": interpretation(hid, rules[hid], "confirmatory"),
                "program": experiment.model_dump(mode="json"),
            }
        )
        robustness[hid] = {
            "forks": [
                {
                    "name": f["name"],
                    "change": f["change"],
                    adjustment.COMPARISON: f[adjustment.COMPARISON],
                    "program": f["program"].model_dump(mode="json"),
                }
                for f in forks
            ],
            "timing_confirmed": confirmed,
            **({"timing_unconfirmed": unconfirmed[hid]} if unconfirmed[hid] else {}),
        }
        result = results[experiment.experiment_id]
        margin, why_none = margins[hid]
        estimate = result.get("estimate")
        records.append(
            {
                "hypothesis": hid,
                "exposure": h["exposure"][0],
                "outcome": h["outcome"][0],
                "covariates": list(h["covariates"]),
                "margin": margin,
                "margin_missing": why_none or None,
                "estimate": None if estimate is None else estimate["value"],
                "not_computed": result.get("not_computed"),
                "legs": [f["name"] for f in forks],
            }
        )
    plan = AnalysisPlan(
        id="gate_plan",
        version=1,
        hypotheses=plan_hypotheses,
        robustness=robustness,
        family_structure={"order": [h["id"] for h in hypotheses], "primary": hypotheses[0]["id"]},
    )
    by_id = {h["id"]: h for h in plan_hypotheses}
    for record, verdict in zip(records, judge(plan, results), strict=True):
        hid = record["hypothesis"]
        record["base_verdict"] = verdict["verdict"]
        record["p_adjusted"] = verdict["p_adjusted"]
        forks = [
            fork_verdict(plan, r, gate=verdict["gate"], adjustment=main_adjustment(verdict))
            for r in results.values()
            if r["kind"] == "fork" and r["hypothesis_id"] == hid
        ]
        # the product verdict: the planned set, withheld when the unconfirmed columns change it
        withheld = timing_withheld(plan, verdict, forks)
        record["planned_verdict"] = withheld or verdict["verdict"]
        record["unconfirmed_columns"] = unconfirmed[hid]
        record["withheld"] = withheld
        # the confirm_timing question reaches every ranked column; the bench reads that list
        record["asked"] = set(unconfirmed[hid]) <= {r.column for r in asked_in_order}
        apply_adjustment_limit(
            verdict,
            by_id[hid],
            results[verdict["experiment_id"]],
            adjustment_legs(plan, hid, forks, results),
            confirmed,
        )
        record["verdict"] = verdict["verdict"]
        record["limited"] = verdict["verdict"] != record["base_verdict"]
        record["gaps"] = len(verdict.get("verdict_limit_gaps") or [])
    return records


# -- the truth, read here only -----------------------------------------------------------------


def score_table(records: list[dict[str, Any]], truth: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The records with the planted pair each claim is (its kind, or none) and, for a supported
    claim of a real effect, whether the sign of the estimate is the planted one."""
    plants = {(p["exposure"], p["outcome"]): p for p in truth["plants"]}
    scored = []
    for record in records:
        plant = plants.get((record["exposure"], record["outcome"]))
        right = None
        if plant and plant["kind"] == "real":
            estimate = record["estimate"]
            right = estimate is not None and (estimate > 0) == (plant["sign"] > 0) and estimate != 0
        scored.append(
            {
                **record,
                "plant": plant["id"] if plant else None,
                "kind": plant["kind"] if plant else None,
                "right_sign": right,
            }
        )
    return scored
