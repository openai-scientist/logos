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
)
from logos_contract.handoff import AnalysisPlan
from logos_engine.harness import Actor, Workspace
from logos_execution.report.judge import judge
from logos_experiment_design import covariates, releases
from logos_experiment_design.families import metric_of
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.tools.decision import convention_value
from logos_experiment_design.workspace import limits_of, put, variables_of
from logos_tables.firewall import answer_screened
from logos_tables.masks import as_missing
from logos_tables.numeric_anomalies import near_copies
from logos_tables.ops import stored
from logos_tables.split import CONFIRMATION, split_labels

from logos_eval.gate_table import BINARY_OUTCOME, KEY_COLUMN, MEDIATOR, NUMERIC_OUTCOME

#: The parts of the three-way split the dataset stage draws.
FRACTIONS = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
#: The share of columns whose time axis a dictionary error flips.
FLIP_SHARE = 0.10
TIME_AXES = ("before", "concurrent", "after", "unknown")
DIRECTION = "!= 0"
SUPPORTED = "supported"
_BEFORE = ("site", "age_years", "sex", "baseline_severity", "prior_admissions", "income_k")
_AFTER = (NUMERIC_OUTCOME, BINARY_OUTCOME, MEDIATOR, "followup_score")


class _Host:
    """The run context of a workspace that nothing reads back."""

    engine_key = "experiment_design"

    def write(self, name: str, value: Any) -> None:
        return None


def dictionary_of(frame: pd.DataFrame, exposures: tuple[str, ...]) -> list[dict[str, Any]]:
    """The dictionary rows of the generated table, written from what each column means: the
    background is measured before the exposures, the outcomes and the mediator after them."""
    rows = []
    for column in frame.columns:
        if column == KEY_COLUMN:
            role, axis = "key", "unknown"
        elif column in exposures:
            role, axis = "exposure", "concurrent"
        elif column in (NUMERIC_OUTCOME, BINARY_OUTCOME):
            role, axis = "outcome", "after"
        elif column in _BEFORE:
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
                "time_axis": axis,
                "missing_values": [],
            }
        )
    return rows


def flip_time_axis(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """The dictionary with the time axis of each column wrong with probability ``FLIP_SHARE``: a
    flipped column gets one of the three other values. The same seed flips the same columns."""
    rng = np.random.default_rng([seed, 7])
    out = []
    for row in rows:
        wrong = rng.random() < FLIP_SHARE
        others = [axis for axis in TIME_AXES if axis != row["time_axis"]]
        axis = others[int(rng.integers(len(others)))] if wrong else row["time_axis"]
        out.append({**row, "time_axis": axis})
    return out


def _digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _workspace(
    frame: pd.DataFrame, rows: list[dict[str, Any]], pairs: list[tuple[str, str]], digest: str
) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]  # the host only has to take a write
    numeric = [r["column"] for r in rows if r["type"] == "numeric"]
    keys = [r["column"] for r in rows if r["role"] == "key"]
    anomalies = [
        {"id": f"near_copy:{a}+{b}", "kind": "near_copy", "columns": [a, b]}
        for a, b in near_copies(frame, numeric, keys, len(numeric))["pairs"]
    ]
    put(ws, "variables", rows, Actor.code)
    put(
        ws,
        "snapshot",
        {
            "dictionary": rows,
            "sources": [{"role": "primary", "sha256": digest}],
            "profile": {"anomalies": anomalies},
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
def _host_answers(frame: pd.DataFrame) -> Iterator[None]:
    """Have ``releases.ask`` answer from ``frame`` in memory, as it does for a file the Platform
    holds: the same operation behind the same output firewall."""
    held = as_missing(stored(frame), None)
    original = releases.ask

    def ask(ctx: Any, ws: Workspace, calls: list[dict[str, Any]], op: str = "relations"):
        table = TableAsk(
            filename="gate_table", recipe=None, calls=[TableCall(op=op, args=a) for a in calls]
        )
        return "job-in-memory", answer_screened(held, table)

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


def analyse(frame: pd.DataFrame, rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The verdicts of every claim of ``frame`` under the dictionary ``rows``: one record per
    claim with the exposure, the outcome, the verdict, the estimate, the default covariates and the
    margin. ``name`` seeds the split."""
    digest = _digest(name)
    exposures = [r["column"] for r in rows if r["role"] == "exposure"]
    outcomes = [r["column"] for r in rows if r["role"] == "outcome"]
    pairs = [(x, y) for y in outcomes for x in exposures]
    ws = _workspace(frame, rows, pairs, digest)
    with _host_answers(frame):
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
    labels = split_labels(len(frame), digest, FRACTIONS, None, frame)
    keep = labels == CONFIRMATION
    card = _card(frame, rows, digest)
    alpha = limits_of(ws).alpha
    plan_hypotheses, results, records = [], {}, []
    for h in hypotheses:
        hid, program = h["id"], programs[h["id"]]
        margin, why_none = convention_value(ws, hid)
        experiment = IndexedExperiment(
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
        analysis = prepare(experiment, card, frame, 0, keep=keep)
        result = analysis if isinstance(analysis, str) else estimate_program(analysis)
        rule = {
            "alpha": alpha,
            "direction": DIRECTION,
            "sesoi": margin,
            "metric": metric_of(program["family"]),
            "sesoi_source_kind": "convention",
        }
        plan_hypotheses.append(
            {
                "id": hid,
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
