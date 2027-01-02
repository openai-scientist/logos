"""The result of one run of one design, typed by what the design estimates.

The sandbox writes counts, names and the scorer's numbers (``facts.json``, ``scores.json``);
this module turns them into the items a result is read from, each with its evidence:

- ``comparison``: a difference of the primary metric between two configurations (a prediction,
  a forecast, an ablation, a comparison of methods), by fold on the development rows or once on
  the sealed rows;
- ``estimate``: the estimate of a registered method with its 95% interval (a description, a
  difference of groups);
- ``stability``: the stability of a clustering over its resamples.

No single shape is forced on every question (one exposure, one outcome and
one estimate key): each kind of question has the result its estimand names."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from logos_design import comparisons
from logos_design.check import shared_rows
from logos_design.model import Protocol
from logos_design.standard import CONSTANT, standard_of
from pydantic import BaseModel, ConfigDict, Field

from logos_execution.evidence import Evidence, bootstrap, corrected_t, registered, spread
from logos_execution.plan import Part, pairs

Kind = Literal["comparison", "estimate", "stability"]
#: the arm of a guess: what average precision a model with no skill scores on the same rows
GUESS = "guess"

#: How a result says that a configuration stopped with an error and has no score.
STOPPED = "stopped with an error."


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Item(_Frozen):
    key: str
    kind: Kind
    metric: str | None
    evidence: Evidence
    compared: str | None = None
    reference: str | None = None
    #: what the item says, in words a reader of the report reads
    label: str
    #: a registered method: what was computed, its independent units when rows
    #: repeat them (``units``), and those on each side
    method: str | None = Field(default=None, exclude_if=lambda v: v is None)
    units: dict[str, int] | None = Field(default=None, exclude_if=lambda v: v is None)
    #: what a reader needs of how its rows were counted: units that cross, blank ids, no weight,
    #: rows both groups name
    counted: list[str] = Field(default=[], exclude_if=lambda v: not v)
    #: a relation with an amount: its change below and above the middle, and if they clearly differ
    bend: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None)
    #: each declared subgroup: the comparison in its levels and the test that they differ
    subgroups: list[dict[str, Any]] = Field(default=[], exclude_if=lambda v: not v)


class Arm(_Frozen):
    """What one configuration scored by itself, beside the differences the rule reads."""

    config: str
    name: str
    metric: str
    #: the mean over the folds, or the one score on the sealed rows
    value: float
    folds: int
    #: the score of each fold, in the order of the splits (empty: one score)
    by_fold: list[float] = Field(default=[], exclude_if=lambda v: not v)


class Skill(_Frozen):
    """One model's primary metric read against the constant prediction scored on the same rows
    (the mean of the outcome of the training rows, which reads no column): whether the model
    predicts at all here. A difference between two models that do not is no finding."""

    config: str
    name: str
    metric: str
    #: the model's score and the constant prediction's, each the mean over the folds
    value: float
    floor: float
    #: the model's score minus the constant's, turned so that above zero is better
    gain: float
    #: the 95% interval of the gain over the folds (the corrected resampled t that reads the
    #: fold comparisons); none where the rows were scored once
    low: float | None = None
    high: float | None = None
    #: in how many folds the model scored better than the constant, of how many
    better: int
    folds: int

    @property
    def shown(self) -> bool:
        """Whether the model is shown to beat the constant prediction on these rows."""
        return self.low > 0 if self.low is not None else self.gain > 0


class Result(_Frozen):
    """What one run of one design found: frozen once written."""

    design: str
    member: str
    part: Part
    question_type: str
    items: list[Item]
    arms: list[Arm] = []
    #: the constant prediction the platform scores on every split beside the plan's models, by
    #: metric, and each model's primary metric read against it
    floor: list[Arm] = Field(default=[], exclude_if=lambda v: not v)
    skill: list[Skill] = Field(default=[], exclude_if=lambda v: not v)
    #: the hyperparameters each configuration's search chose, one per fit (each fold, or the one
    #: fit scored on the sealed rows): what a reader needs to know of a tuned model
    chosen: dict[str, list[dict[str, Any]]] = Field(default={}, exclude_if=lambda v: not v)
    #: what could not be computed, in words (never a row or a cell)
    not_computed: list[str] = []
    rows: int
    #: the software the run used, with its versions (its id alone in results of before 2027)
    environment: dict[str, Any] | str | None = None
    #: the hashes of the files the run used, as the scorer read them
    hashes: dict[str, str] = {}

    def digest(self) -> str:
        body = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _models(protocol: Protocol) -> dict[str, str]:
    """Each configuration's name: its model, and its arm when the arms are what is compared."""
    return {c.id: f"{c.model} with {c.arm}" if c.arm else c.model for c in protocol.matrix}


def _ratio(facts: dict[str, Any]) -> float:
    """The mean ``n_test / n_train`` of the splits the run made (Nadeau & Bengio's correction)."""
    found = [s["test"] / s["train"] for s in facts.get("splits") or [] if s.get("train")]
    return sum(found) / len(found) if found else 0.0


def _differences(folds: dict[str, Any], compared: str, reference: str, metric: str):
    base = {
        (f["repeat"], f["fold"]): f.get(metric)
        for f in folds.get(reference) or []
        if f.get(metric) is not None
    }
    return [
        float(f[metric]) - float(base[(f["repeat"], f["fold"])])
        for f in folds.get(compared) or []
        if f.get(metric) is not None and (f["repeat"], f["fold"]) in base
    ]


def _repeats(folds: dict[str, Any], compared: str, reference: str, metric: str) -> set[int]:
    """The repeats the differences of ``_differences`` come from: folds both models scored."""

    def keys(config):
        return {
            (f["repeat"], f["fold"]) for f in folds.get(config) or [] if f.get(metric) is not None
        }

    return {repeat for repeat, _ in keys(compared) & keys(reference)}


def _arms(scores: dict[str, Any], metrics: list[str], names: dict[str, str]) -> list[Arm]:
    """Each model's score in the primary metric and in every secondary one the plan locked."""
    out = []
    configs = scores.get("configs") or {}
    for metric in metrics:
        for config, folds in configs.items():
            got = [float(f[metric]) for f in folds or [] if f.get(metric) is not None]
            if got:
                out.append(
                    Arm(
                        config=config, name=names.get(config, config), metric=metric,
                        value=sum(got) / len(got), folds=len(got),
                        by_fold=got if len(got) > 1 else [],
                    )
                )  # fmt: skip
    # every configuration scores the same rows: the share of positives is read from the first
    first = next(iter(configs.values()), None) or []
    shares = [float(f["prevalence"]) for f in first if f.get("prevalence") is not None]
    if shares:
        out.append(
            Arm(
                config=GUESS, name="a guess (the share of positives)", metric="prevalence",
                value=sum(shares) / len(shares), folds=len(shares),
                by_fold=shares if len(shares) > 1 else [],
            )
        )  # fmt: skip
    return out


#: the constant prediction of every run (``floor.parquet``, written by the harness)
FLOOR = "floor"
FLOOR_NAME = "a constant prediction (the mean of the outcome of the training rows)"


def _floor(scores: dict[str, Any], metrics: list[str]) -> list[Arm]:
    """The constant prediction's score in each metric it has one in."""
    out = []
    for metric in metrics:
        got = [float(f[metric]) for f in scores.get("floor") or [] if f.get(metric) is not None]
        if got:
            out.append(
                Arm(
                    config=FLOOR, name=FLOOR_NAME, metric=metric,
                    value=sum(got) / len(got), folds=len(got),
                    by_fold=got if len(got) > 1 else [],
                )
            )  # fmt: skip
    return out


def _skill(
    protocol: Protocol, scores: dict[str, Any], names: dict[str, str], ratio: float
) -> list[Skill]:
    """Each model's primary metric against the constant prediction, fold by fold."""
    metric = protocol.analysis.primary_metric
    if not metric or not scores.get("floor"):
        return []
    sign = 1.0 if protocol.analysis.rule.higher_is_better else -1.0
    folds = {**(scores.get("configs") or {}), FLOOR: scores["floor"]}
    constant = [float(f[metric]) for f in folds[FLOOR] if f.get(metric) is not None]
    out = []
    for c in protocol.matrix:
        if c.model in CONSTANT:
            continue  # the plan's own constant baseline is the floor itself
        mine = [float(f[metric]) for f in folds.get(c.id) or [] if f.get(metric) is not None]
        gains = [sign * d for d in _differences(folds, c.id, FLOOR, metric)]
        if not gains or not constant:
            continue
        low = high = None
        if len(gains) > 1:
            low, high = corrected_t(gains, ratio).interval()
        out.append(
            Skill(
                config=c.id, name=names.get(c.id, c.id), metric=metric,
                value=sum(mine) / len(mine), floor=sum(constant) / len(constant),
                gain=sum(gains) / len(gains), low=low, high=high,
                better=sum(1 for g in gains if g > 0), folds=len(gains),
            )
        )  # fmt: skip
    return out


def read(
    protocol: Protocol,
    *,
    design: str,
    member: str,
    part: Part,
    facts: dict[str, Any],
    scores: dict[str, Any],
) -> Result:
    """The result of a run from what the sandbox wrote."""
    qtype = protocol.question_type
    metric = protocol.analysis.primary_metric
    names = _models(protocol)
    items: list[Item] = []
    missing: list[str] = []
    # the test the plan locked reads the sealed rows; the development rows are read with the
    # test that fits their resampling (the same table Design wrote the plan from)
    sealed = part == "sealed"
    test = protocol.analysis.test if sealed else comparisons.test_for(qtype, False)
    if why := comparisons.misfit(test, qtype, sealed):
        missing.append(why)
        reads = None
    else:
        reads = comparisons.TESTS[test].reads
    if reads == "estimate":
        values = (scores.get("estimate") or {}).get("values")
        estimate = facts.get("estimate") or {}
        if not values or not (scores.get("estimate") or {}).get("finite"):
            why = f": {estimate['method']}" if estimate.get("method") else ""
            missing.append(f"The registered method gave no finite estimate{why}.")
        else:
            n = int(estimate.get("n") or (estimate.get("n_a", 0) + estimate.get("n_b", 0)))
            units = {k: int(estimate[k]) for k in ("units", "units_a", "units_b") if k in estimate}
            if not units and "n_a" in estimate:  # each row is a unit of its own
                units = {"units_a": int(estimate["n_a"]), "units_b": int(estimate["n_b"])}
            label = (
                f"{protocol.decisions.groups.a_label} minus {protocol.decisions.groups.b_label}"
                if qtype == "compare_groups" and protocol.decisions.groups is not None
                else f"The change in {protocol.decisions.outcome or protocol.data.outcome} with "
                f"{protocol.decisions.exposure.more()}"
                if qtype == "compare_groups" and protocol.decisions.exposure is not None
                else protocol.estimator.contrast
                if qtype == "compare_groups" and protocol.estimator is not None
                else f"The {metric or 'estimate'} in the population"
            )
            counted = [estimate["units_note"]] if estimate.get("units_note") else []
            if left := estimate.get("no_weight"):
                counted.append(f"{left:,} rows have no weight above zero and are left out.")
            if shared := estimate.get("in_both_groups"):
                counted.append(shared_rows(protocol, shared))
            items.append(
                Item(
                    key="E1", kind="estimate", metric=metric, label=label,
                    method=estimate.get("method"), units=units or None,
                    bend=estimate.get("bend"), counted=counted,
                    subgroups=estimate.get("subgroups") or [],
                    evidence=registered(
                        values[0], values[1], values[2], units.get("units") or n,
                        df=estimate.get("df"), alpha=standard_of(protocol).alpha,
                    ),
                )
            )  # fmt: skip
    elif reads == "stability":
        for config, folds in (scores.get("configs") or {}).items():
            got = [f["stability"] for f in folds or [] if f.get("stability") is not None]
            if not got:
                missing.append(f"{config} ({names.get(config, config)}): no stability computed.")
                continue
            items.append(
                Item(
                    key=config, kind="stability", metric="stability",
                    label=f"{names.get(config, config)}: stability over {len(got)} resamples",
                    evidence=spread(got),
                )
            )  # fmt: skip
    elif reads == "screen":
        missing.append(
            "A screen of many relations is not computed by Execution yet: its relations stay "
            "leads for a later confirmation."
        )
    elif reads == "sealed":
        for found in scores.get("paired") or []:
            if found is None:
                continue
            c, r = found["compared"], found["reference"]
            try:
                counted = found["units"] or found["rows"]
                evidence = bootstrap(found["estimate"], found["draws"], counted)
            except ValueError:
                missing.append(f"{c} against {r}: too few bootstrap draws gave a metric.")
                continue
            where = "on the sealed rows"
            if found.get("widened"):
                where += (
                    ", the interval widened on a side to the spread of a random ranking "
                    "(few positives)"
                )
            if left := found.get("no_metric"):
                where += f" ({left:,} of the draws held one class only and give no metric)"
            by = found.get("subgroups") or []
            if not protocol.analysis.rule.higher_is_better:  # above 0 is better, as in the answer
                by = [{**g, "levels": [
                    {**x, "estimate": -x["estimate"], "low": -x["high"], "high": -x["low"]}
                    if "estimate" in x else x for x in g["levels"]]} for g in by]  # fmt: skip
            items.append(_comparison(c, r, metric, names, evidence, where, by))
        for c, r in pairs(protocol):
            scored = any(i.compared == c and i.reference == r for i in items)
            if not scored and not any(m.startswith(f"{c} against {r}") for m in missing):
                missing.append(f"{c} against {r}: no prediction to score on the sealed rows.")
    elif reads == "folds":
        folds = scores.get("configs") or {}
        ratio = _ratio(facts)
        for c, r in pairs(protocol):
            diffs = _differences(folds, c, r, metric or "")
            ran = len(folds.get(c) or [])
            if len(diffs) < 2:
                missing.append(f"{c} against {r}: fewer than two folds have the metric.")
                continue
            if len(diffs) < ran:
                missing.append(
                    f"{c} against {r}: {ran - len(diffs)} of the {ran} folds give no {metric} and "
                    "are left out."
                )
            evidence = corrected_t(diffs, ratio, len(_repeats(folds, c, r, metric or "")))
            items.append(_comparison(c, r, metric, names, evidence, f"over {len(diffs)} folds"))
    failed = [c.get("id") for c in facts.get("configs") or [] if c.get("error")]
    for config in failed:
        missing.append(f"{config} ({names.get(config, config)}) {STOPPED}")
    return Result(
        design=design,
        member=member,
        part=part,
        question_type=qtype,
        items=items,
        arms=_arms(scores, [m for m in (metric, *protocol.analysis.secondary_metrics) if m], names),
        floor=_floor(scores, [m for m in (metric, *protocol.analysis.secondary_metrics) if m]),
        chosen={
            str(c["id"]): list(c["chosen"]) for c in facts.get("configs") or [] if c.get("chosen")
        },
        skill=_skill(protocol, scores, names, _ratio(facts))
        if comparisons.reads(qtype, sealed) in ("folds", "sealed")
        else [],
        not_computed=missing,
        rows=int(facts.get("rows") or 0),
        environment=scores.get("environment") or None,
        hashes=dict(scores.get("hashes") or {}),
    )


def _comparison(
    c, r, metric, names, evidence: Evidence, where: str, subgroups: list[dict[str, Any]] = ()
) -> Item:
    return Item(
        subgroups=list(subgroups),
        key=f"{c}-{r}",
        kind="comparison",
        metric=metric,
        compared=c,
        reference=r,
        label=f"{names.get(c, c)} minus {names.get(r, r)} in {metric}, {where}",
        evidence=evidence,
    )
