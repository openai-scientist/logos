"""Features and patterns on one data version: what data preparation adds after cleaning.

A feature is a new column of the view layer, never a change of a column that exists (that is a
cleaning step, and is refused as one). Its formula comes from a small catalogue and is tested for
row locality like a step: ``local`` row by row, ``data`` learning from the other rows (labelled
"learns from the data"), or ``outcome`` learning from the outcome (labelled "learns from the
outcome"): only
once the seal is decided, only on the exploration rows, through one look. A feature that learns
waits for a person and hands the design stage a constraint "learn inside the fold".

A pattern is what an exploration found, with the run that computed it. Without a run it is
refused. Every feature and pattern starts "exploratory, not corrected" and becomes "corrected"
only by a run that reports its p values: the correction is computed here (Benjamini and
Hochberg, ``fdr.py``) over a family of at least every test the record counts since the seal (the
comparisons of every ``Look``), never fewer; a method or an ``m`` the run prints is kept as
information only. There is no "confirmed" label. Each carries how many runs and looks the study
record held when it was made.

A run is a ``Run`` of the sandbox on this data version that ended ok: the code that ran and the
numbers it returned after the disclosure check.

Every number a pattern's description or question writes should be a number of its run; every number
a feature's reason writes, one of its parameters or of its measured locality; another is warned
about (``numbers``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, get_args

import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

from logos_data.fdr import benjamini_hochberg
from logos_data.objects import (
    Constraint,
    Feature,
    Learning,
    Look,
    Pattern,
    PatternStatus,
    Run,
    Stored,
)
from logos_data.reads import lineage
from logos_dataset.cleaning import (
    LEARNS,
    Cleaning,
    CleaningError,
    _next,
    current,
)
from logos_dataset.numbers import unknown, warn
from logos_dataset.seal import UNSEALED, NotSealed, SealGate
from logos_dataset.steps import CATALOGUE as STEPS
from logos_dataset.steps import Outcomes, StepRefused, cell_key, locality, protected_of

LOCAL = "row by row"
LEARNS_OUTCOME = "learns from the outcome"
LABELS: dict[Learning, str] = {"local": LOCAL, "data": LEARNS, "outcome": LEARNS_OUTCOME}
CLAIMS = {"exploratory_uncorrected": "exploratory, not corrected", "corrected": "corrected"}
AFTER_LOOKING = "raised after looking"
UNCHALLENGED = "no other explanation tried"
#: What is left of a pattern after the test of another explanation, in words.
STANDS = {
    "holds": "it holds against another explanation",
    "weaker": "weaker once another explanation is taken into account",
    "falls": "it falls: another explanation accounts for it",
    "cannot_tell": "these data cannot tell it from another explanation",
}
#: The images the ready-made methods run under; a run of any other is code the agent wrote.
LIBRARY_IMAGES = frozenset({"logos_data", "logos_dataset"})
CLEANING_STEP = "that is a cleaning step"


class ExploreRefused(CleaningError):
    """The feature or pattern cannot be recorded as asked; ``reason`` names the rule."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


# ---- the catalogue ------------------------------------------------------------------------------


def _numbers(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _ratio(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.Series:
    """The first column over the second; a zero or missing divisor gives a missing cell."""
    top, bottom = _numbers(frame[columns[0]]), _numbers(frame[columns[1]])
    return top / bottom.where(bottom != 0)


def _frequency(frame: pd.DataFrame, columns: list[str], params: Mapping[str, Any]) -> pd.Series:
    """Each level replaced by its share of the rows (the cleaning catalogue's own code, writing a
    new column instead): it learns from the other rows."""
    name = columns[0]
    return STEPS["frequency_encode"].apply(frame[[name]], [name], params)[name]


@dataclass(frozen=True)
class FeatureKind:
    compute: Callable[[pd.DataFrame, list[str], Mapping[str, Any]], pd.Series] | None
    arity: int
    formula: str
    outcome: bool = False  # learns from the outcome, through the seal's gate


CATALOGUE: dict[str, FeatureKind] = {
    "ratio": FeatureKind(_ratio, 2, "{0} / {1}"),
    "frequency": FeatureKind(_frequency, 1, "share of the rows with the level of {0}"),
    "target_mean": FeatureKind(
        None, 1, "mean outcome of the level of {0} on the exploration rows, smoothed", True
    ),
}


def formula(kind: str, columns: list[str], params: Mapping[str, Any]) -> str:
    text = CATALOGUE[kind].formula.format(*columns)
    return text + (f" {json.dumps(dict(params), sort_keys=True)}" if params else "")


def _positive(values: pd.Series, positive: Any) -> pd.Series:
    """The outcome as numbers: 1 for the positive class when one is declared."""
    if positive is not None:
        keys = values.map(cell_key)
        return (keys == cell_key(positive)).astype("float64").where(keys.notna())
    numbers = _numbers(values)
    if numbers.notna().sum() < values.notna().sum():
        raise ExploreRefused(
            "outcome_not_numeric",
            "the outcome is not a number and no positive class is declared",
        )
    return numbers


#: A missing cell is a level of its own for the encoder.
MISSING_LEVEL = "\x00missing"


def _levels(values: pd.Series) -> np.ndarray:
    keys = values.map(cell_key)
    return keys.where(keys.notna(), MISSING_LEVEL).to_numpy(dtype=object).reshape(-1, 1)


def target_encoder(learned: pd.DataFrame, column: str, outcome: str, positive: Any):
    """scikit-learn's ``TargetEncoder`` fitted on ``learned`` (the exploration rows): the
    smoothed outcome mean of each level of ``column``. Kept in memory only: a level may be one
    row's own value, so its encoding is never recorded; it is learnt again from the same rows."""
    y = _positive(learned[outcome], positive).to_numpy()
    kind = "binary" if positive is not None else "continuous"
    return TargetEncoder(target_type=kind, random_state=0).fit(_levels(learned[column]), y)


def encode(frame: pd.DataFrame, column: str, encoder) -> pd.Series:
    """The feature on any rows, from an encoder learnt on the exploration rows."""
    values = encoder.transform(_levels(frame[column]))[:, 0]
    return pd.Series(values, index=frame.index, dtype="float64")


# ---- counting the attempts ----------------------------------------------------------------------


def attempts(record) -> dict[str, int]:
    """How many runs of code and looks at the outcome the study record holds."""
    return {"runs": record.count(Run), "looks": record.count(Look)}


def _p_values(node: Any) -> list[float]:
    """Every number a run's output gives under ``p_value``, in the order written."""
    if isinstance(node, dict):
        out: list[float] = []
        for key, value in node.items():
            if key == "p_value" and isinstance(value, int | float) and not isinstance(value, bool):
                out.append(float(value))
            else:
                out += _p_values(value)
        return out
    if isinstance(node, list | tuple):
        return [p for item in node for p in _p_values(item)]
    return []


def tests_counted(record, seal_key: str) -> int:
    """The tests the record counts under the seal ``seal_key``: the comparisons of every look."""
    return sum(k.comparisons for k in record.items(Look) if k.seal == seal_key)  # type: ignore[attr-defined]


def _reported(run: Run) -> dict[str, Any] | None:
    """The correction a run prints in its output: its method and its number of tests ``m``
    (under ``correction``, or at the top), or None. Information only."""
    result = run.output or {}
    reported = result.get("correction") if isinstance(result.get("correction"), dict) else result
    method, m = reported.get("method"), reported.get("m")
    if not isinstance(method, str) or not method.strip():
        return None
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        return None
    return {"method": method.strip(), "m": m}


def structure_tests(record, version_id: str, reads_outcome) -> int:
    """The tests of structure the record counts on a data version: every p value printed by a run
    of the version that read no outcome (``reads_outcome(run_id)`` false). Their family is apart
    from the looks at the outcome: a test of how columns relate among themselves is no comparison
    about the outcome, and the outcome's looks do not dilute it."""
    return sum(
        len(_p_values(r.output or {}))
        for r in record.items(Run)
        if version_id in r.based_on and not reads_outcome(r.id)
    )


def correction(run: Run, counted: int, family: str = "outcome") -> dict[str, Any] | None:
    """The Benjamini-Hochberg correction of the run's p values over a family of ``m`` tests, ``m``
    the larger of its own tests and ``counted``; None when the run gives no p value. ``family``:
    ``outcome`` (``counted`` the comparisons of the looks since the seal) or ``structure``
    (``counted`` the tests of structure on the version, ``structure_tests``)."""
    p_values = _p_values(run.output or {})
    if not p_values or any(not 0.0 <= p <= 1.0 for p in p_values):
        return None
    m = max(len(p_values), counted)
    # tests the run does not report count as p = 1: they lower no adjusted value
    adjusted = benjamini_hochberg([*p_values, *[1.0] * (m - len(p_values))])[: len(p_values)]
    return {
        "method": "benjamini_hochberg",
        "family": family,
        "m": m,
        "counted": counted,
        "p_values": p_values,
        "adjusted": adjusted,
        "reported": _reported(run),
        "run": run.id,
    }


# ---- the exploration ----------------------------------------------------------------------------


class Exploration:
    def __init__(self, cleaning: Cleaning) -> None:
        self.cleaning = cleaning
        self.record = cleaning.record
        self.version = cleaning.version

    def _append(self, item: Stored) -> Any:
        return self.cleaning._append(item)

    # ---- runs ------------------------------------------------------------------------------

    def run(self, run_id: str) -> Run:
        """A run of code on this data version that ended ok."""
        for item in self.record.items(Run):
            if item.id == run_id:
                if self.version.id not in item.based_on:
                    raise ExploreRefused(
                        "run_on_other_version", f"run {run_id} is on another data version"
                    )
                if item.status != "ok":  # type: ignore[attr-defined]
                    raise ExploreRefused("run_not_ok", f"run {run_id} did not end ok")
                return item  # type: ignore[return-value]
        raise ExploreRefused("no_run", f"no run {run_id} in the study record")

    def reads_outcome(self, any_id: str) -> bool:
        return self.cleaning.reads_outcome(any_id)

    # ---- features --------------------------------------------------------------------------

    def features(self) -> list[Feature]:
        own = [f for f in self.record.items(Feature) if self.version.id in f.based_on]
        return current(own)  # type: ignore[arg-type]

    def feature(self, feature_id: str) -> Feature:
        for f in self.features():
            if f.id == feature_id or feature_id in f.based_on:
                return f
        raise CleaningError(f"no feature {feature_id}")

    def propose_feature(
        self,
        kind: str,
        name: str,
        columns: list[str],
        params: dict[str, Any] | None = None,
        *,
        reason: str,
        by: str,
    ) -> Feature:
        """Record a proposed feature, its locality measured on the exploration rows. A feature
        that learns from the outcome reads it once, through the seal's gate."""
        params = dict(params or {})
        if kind not in CATALOGUE:
            raise ExploreRefused(
                "unknown_kind", f"no feature {kind}; one of {', '.join(CATALOGUE)}"
            )
        entry = CATALOGUE[kind]
        head = self.cleaning.head()
        frame = self.cleaning.tier2(head)
        outcome = self.cleaning.outcome
        taken = {str(c) for c in frame.columns} | {
            f.name for f in self.features() if f.state != "rejected"
        }
        if name in taken:
            raise ExploreRefused(
                "cleaning_step",
                f"{name} is a column that exists: {CLEANING_STEP}; a feature makes a new column "
                "and never changes one, and no cleaning step is learnt from the outcome",
            )
        if len(columns) != entry.arity:
            raise ExploreRefused("columns", f"{kind} takes {entry.arity} column(s)")
        absent = [c for c in columns if c not in frame.columns]
        if absent:
            raise ExploreRefused("no_column", self.cleaning.no_column(absent[0]))
        named = [o for o in self.cleaning.protected if o in columns]
        if named:
            raise ExploreRefused(
                "reads_outcome",
                f"{kind} names the outcome {named[0]} as a source column; a feature learns from "
                f"the outcome {outcome} only through target_mean, after the seal",
            )
        looks_before = self.record.count(Look)
        part = self.cleaning.exploration(frame)
        look: Look | None = None
        learned_from = None
        if entry.outcome:
            local = self._learn_outcome(frame, columns[0], name)
            look = local.pop("look")
            learning: Learning = "outcome"
            learned_from = "exploration"
        else:
            local = self._locality(kind, name, columns, params, part)
            learning = "local" if local["local"] else "data"
            if learning == "data":
                learned_from = "all"
        strange = unknown(reason, params, local)
        feature = Feature(
            name=name,
            kind=kind,
            columns=list(columns),
            params=params,
            formula=formula(kind, columns, params),
            reason=reason,
            proposed_by=by,
            clean_version=head.id,
            learning=learning,
            label=LABELS[learning],
            learned_from=learned_from,
            look=None if look is None else look.id,
            rows_digest=None if look is None else look.rows_digest,
            locality=local,
            after_outcome=looks_before > 0 or look is not None,
            **attempts(self.record),
            based_on=[self.version.id, head.id, *([look.id] if look else [])],
        )
        made = self._append(feature)
        warn(self.record, made, strange)
        return made

    def _locality(
        self, kind: str, name: str, columns: list[str], params: dict, part: pd.DataFrame
    ) -> dict[str, Any]:
        compute = CATALOGUE[kind].compute
        assert compute is not None

        def apply(table: pd.DataFrame, _step: Mapping[str, Any], outcome: Outcomes):
            hidden = table.drop(columns=[o for o in protected_of(outcome) if o in table.columns])
            return pd.DataFrame({name: compute(hidden, columns, params)}, index=table.index)

        seed = self.cleaning.seal.seed if self.cleaning.seal is not None else 0
        try:
            return locality({"step_class": "value"}, part, self.cleaning.protected, seed=seed,
                            apply=apply)  # fmt: skip
        except StepRefused as refused:
            raise ExploreRefused(refused.reason, str(refused)) from refused

    def _learn_outcome(self, frame: pd.DataFrame, column: str, name: str) -> dict[str, Any]:
        """The feature learnt on the exploration rows through the gate: one look."""
        outcome = self.cleaning.outcome
        if outcome is None:
            raise ExploreRefused("no_outcome", "no outcome is declared for this data version")
        if self.cleaning.seal is None:
            raise NotSealed(
                "no seal decision yet: a feature learnt from the outcome waits for the seal; "
                "decide the seal first (the data_seal tool, or POST .../data/seal), then it "
                "learns on the exploration rows only"
            )
        positive = self.cleaning.positive()
        gate = SealGate(self.cleaning.frame, self.cleaning.seal, self.record)
        read = gate.exploration(f"feature:{name}", [column, outcome])
        look = list(self.record.items(Look))[-1]
        # both columns as layer 2 has them, on the exploration rows the gate gave
        learned = frame.loc[frame.index.isin(read.index), [outcome, column]]
        learned = learned.dropna(subset=[outcome])
        encoder = target_encoder(learned, column, outcome, positive)
        return {
            "local": False,
            "reason": "learns_from_outcome",
            "rows": int(len(learned)),
            "levels": len(encoder.categories_[0]),
            "look": look,
        }

    def _decide_feature(self, feature_id: str) -> Feature:
        feature = self.feature(feature_id)
        if feature.state != "proposed":
            raise CleaningError(f"this feature is {feature.state}, not proposed")
        return feature

    def approve_feature(
        self, feature_id: str, reviewer: str, reason: str | None = None
    ) -> tuple[Feature, Constraint | None]:
        """A person approves the feature; one that learns hands on "learn inside the fold"."""
        feature = self._decide_feature(feature_id)
        approved = self._append(
            _next(feature, state="approved", reviewer=reviewer, review_reason=reason)
        )
        constraint = None
        if feature.learning != "local":
            constraint = self._append(
                Constraint(
                    kind="learn_in_fold",
                    columns=[feature.name, *feature.columns],
                    value={
                        "feature": feature.name,
                        "kind": feature.kind,
                        "params": feature.params,
                        "label": feature.label,
                        "learned_from": feature.learned_from,
                        "binding": False,
                    },
                    based_on=[approved.id],
                )
            )
        return approved, constraint

    def reject_feature(self, feature_id: str, reviewer: str, reason: str) -> Feature:
        if not reason.strip():
            raise CleaningError("a rejection needs a reason")
        feature = self._decide_feature(feature_id)
        return self._append(
            _next(feature, state="rejected", reviewer=reviewer, review_reason=reason)
        )

    # ---- patterns --------------------------------------------------------------------------

    def patterns(self) -> list[Pattern]:
        own = [p for p in self.record.items(Pattern) if self.version.id in p.based_on]
        return current(own)  # type: ignore[arg-type]

    def add_pattern(
        self,
        *,
        description: str,
        run: str | None,
        columns: list[str],
        size: int,
        by: str,
        question: str | None = None,
        challenge: str | None = None,
        challenge_run: str | None = None,
        stands: str | None = None,
    ) -> Pattern:
        """A pattern with the run that computed it; refused without one. ``challenge`` goes with
        the run of the agent's own code that tried it (``_challenged``)."""
        if not run:
            raise ExploreRefused("no_run", "a pattern needs the run that computed it")
        computed = self.run(run)
        if not description.strip():
            raise ExploreRefused("no_description", "a pattern needs a description")
        absent = self.cleaning.absent(columns)
        if absent:
            raise ExploreRefused("no_column", self.cleaning.no_column(absent[0]))
        if question is not None and not question.strip().endswith("?"):
            raise ExploreRefused(
                "not_a_question", "a candidate question is an open question, ending with '?'"
            )
        tried = self._challenged(computed.id, challenge, challenge_run, stands)
        strange = unknown(f"{description} {question or ''}", computed.output or {})
        looks = self.record.count(Look)
        known = next(
            (p for p in self.patterns()
             if p.run == computed.id and set(p.columns) == set(columns)
             and (tried is None or p.challenge_run != tried.id)),
            None,
        )  # fmt: skip
        if tried is not None and known is not None:  # the same pattern, tested (again)
            made = self._append(
                _next(known, description=description, size=size,
                      question=question.strip() if question else known.question,
                      challenge=str(challenge).strip(), challenge_run=tried.id,
                      stands=stands, _also=[tried.id])
            )  # fmt: skip
            warn(self.record, made, strange)
            return made
        pattern = Pattern(
            description=description,
            run=computed.id,
            columns=list(columns),
            size=size,
            question=question.strip() if question else None,
            challenge=challenge.strip() if tried and challenge else None,
            challenge_run=tried.id if tried else None,
            stands=stands if tried else None,
            reads_outcome=self.reads_outcome(computed.id),
            after_outcome=looks > 0,
            **attempts(self.record),
            proposed_by=by,
            based_on=[self.version.id, computed.id, *([tried.id] if tried else [])],
        )
        made = self._append(pattern)
        warn(self.record, made, strange)
        return made

    def assess_pattern(
        self,
        pattern_id: str,
        status: str,
        reason: str,
        evidence: list[str],
        duplicate_of: str | None = None,
    ) -> Pattern:
        """The pattern's place in the registry of candidates, as a new version of it. Every
        status but ``pending`` gives its reason and evidence of the record; ``duplicate`` names
        the pattern it repeats; ``relevant`` and ``opportunity`` need the pattern checked against
        chance first (a p value does not make it relevant, nor its absence irrelevant: the
        reason says what it means in practice)."""
        # the id of any version of the pattern names it: its latest version is assessed
        every = [p for p in self.record.items(Pattern) if self.version.id in p.based_on]
        pattern = next((p for p in self.patterns() if pattern_id in lineage(p, every)), None)
        if pattern is None:
            held = "; ".join(f"{p.id} ({p.description[:60]})" for p in self.patterns())
            raise ExploreRefused(
                "no_pattern",
                f"no pattern {pattern_id} on this version; there are: {held or 'none'}",
            )
        if status not in get_args(PatternStatus):
            raise ExploreRefused(
                "no_status", f"a status is one of {', '.join(get_args(PatternStatus))}"
            )
        if status != "pending" and (not reason.strip() or not evidence):
            raise ExploreRefused("no_evidence", "a status gives its reason and its evidence")
        known = {item.id for item in self.record.items()}
        missing = [e for e in evidence if e not in known]
        if missing:
            raise ExploreRefused("no_evidence", f"no object {missing[0]} in the record")
        if status == "duplicate":
            if not any(p.id == duplicate_of and p.id != pattern.id for p in self.patterns()):
                raise ExploreRefused("no_original", "a duplicate names the pattern it repeats")
        elif duplicate_of is not None:
            raise ExploreRefused("no_original", "only a duplicate names another pattern")
        if status in ("relevant", "opportunity") and pattern.claim == "exploratory_uncorrected":
            raise ExploreRefused(
                "unchecked",
                f"{pattern.id} rests on {pattern.run}, which gives no p value: check it against "
                "chance (data_mine with method code, or a run of your own that prints "
                '{"tests": [{"p_value": ...}]}), then give that run as p_values_run, before '
                "calling it relevant or an opportunity",
            )
        return self._append(
            _next(pattern, status=status, status_reason=reason.strip() or None,
                  status_evidence=list(evidence), duplicate_of=duplicate_of)
        )  # fmt: skip

    def _challenged(
        self, run: str, challenge: str | None, by_run: str | None, stands: str | None
    ) -> Run | None:
        """The run that tried another explanation of a pattern: the agent's own code, another
        run than the pattern's, and one that read the outcome when the pattern did."""
        given = [(challenge or "").strip(), by_run, stands]
        if not any(given):
            return None
        if not all(given) or stands not in STANDS:
            raise ExploreRefused(
                "challenge_incomplete",
                "a challenge is the other explanation tried with what came out, its run, and what "
                f"is left of the pattern: one of {', '.join(STANDS)}",
            )
        tried = self.run(by_run)
        if tried.id == run or tried.image in LIBRARY_IMAGES:
            raise ExploreRefused(
                "not_a_challenge",
                "the challenge rests on a run of your own code, not on the run that found the "
                "pattern nor on a ready-made method",
            )
        if self.reads_outcome(run) and not self.reads_outcome(tried.id):
            raise ExploreRefused(
                "challenge_without_outcome",
                "the pattern is about the outcome and this run did not read it: call "
                "data_load_outcome, then test the other explanation on the rows it loads",
            )
        return tried

    def correct(self, object_id: str, run: str) -> Feature | Pattern:
        """The feature or pattern labelled "corrected" by the correction of the p values a run
        reports, over at least the tests of its family: the looks at the outcome since the seal
        for a run that read the outcome, the tests of structure on the version for one that did
        not; refused with no p value."""
        target: Feature | Pattern | None = next(
            (x for x in [*self.features(), *self.patterns()]
             if x.id == object_id or object_id in x.based_on),
            None,
        )  # fmt: skip
        if target is None:
            raise CleaningError(f"no feature or pattern {object_id}")
        if isinstance(target, Feature) and target.state != "approved":
            raise CleaningError(
                f"this feature is {target.state}: only an approved one is corrected"
            )
        seal = self.cleaning.seal
        if self.reads_outcome(run):
            family = "outcome"
            counted = tests_counted(self.record, UNSEALED if seal is None else seal.id)
        else:
            family = "structure"
            counted = structure_tests(self.record, self.version.id, self.reads_outcome)
        reported = correction(self.run(run), counted, family)
        if reported is None:
            raise ExploreRefused(
                "no_correction",
                "the run reports no p_value: the correction is computed from the p values of "
                "the run, over every test counted since the seal. Print them as the last line, "
                'in JSON: {"tests": [{"column": "...", "p_value": 0.01}, ...]}',
            )
        return self._append(_next(target, claim="corrected", correction=reported, _also=[run]))

    def questions(self) -> list[dict[str, Any]]:
        """The candidate questions the patterns raise, each with its source: open questions,
        generated after looking, for the hand-off."""
        return [
            {
                "text": p.question,
                "source": p.id,
                "run": p.run,
                "label": AFTER_LOOKING,
                "claim": CLAIMS[p.claim] + challenged(p),
                "runs": p.runs,
                "looks": p.looks,
            }
            for p in self.patterns()
            if p.question
        ]


#: What ``changed_columns`` gives when a changed step drops or merges rows or touches the
#: outcome: the rows of every column moved, so nothing explored stands.
EVERY_COLUMN = "*"
#: The step classes that change which rows there are, or the outcome, not only some columns.
ROW_CLASSES = ("rows", "outcome")


def changed_columns(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> set[str]:
    """The columns of every step whose state, kind or parameters differ between two lists of
    steps of the Working Revision (added, removed, approved, rejected, changed);
    ``{EVERY_COLUMN}`` when one of them drops or merges rows or touches the outcome."""

    def keyed(steps: list[dict[str, Any]]) -> dict[str, tuple]:
        return {
            str(s.get("id")): (s.get("state"), s.get("kind"), repr(s.get("params")),
                               tuple(s.get("columns") or []), s.get("step_class"))
            for s in steps
        }  # fmt: skip

    old, new = keyed(before), keyed(after)
    moved = {i for i in old.keys() | new.keys() if old.get(i) != new.get(i)}
    sides = [k for i in moved for k in (old.get(i), new.get(i)) if k is not None]
    if any(k[4] in ROW_CLASSES for k in sides):
        return {EVERY_COLUMN}
    return {c for k in sides for c in k[3]}


def resting_on(exploration: Exploration, columns: set[str]) -> list[str]:
    """The current patterns and features that rest on any of ``columns`` (a feature on the
    columns it is made from), or every one for ``EVERY_COLUMN``: what a change of the steps on
    those columns makes stale. The rest stands."""
    items: list[Feature | Pattern] = [*exploration.patterns(), *exploration.features()]
    every = EVERY_COLUMN in columns
    return [x.id for x in items if every or set(x.columns) & columns]


def challenged(pattern: Pattern) -> str:
    """What was done to break a pattern, in words after its claim; nothing for a pattern that
    did not read the outcome and that nobody tried to break."""
    if pattern.challenge is not None:
        left = STANDS.get(pattern.stands or "", "another explanation was tried")
        return f"; {left}: {pattern.challenge}"
    return f"; {UNCHALLENGED}" if pattern.reads_outcome else ""


def shown(item: Feature | Pattern) -> dict[str, Any]:
    """The object as a route shows it: its claim in words and its attempts beside it."""
    out = {
        "type": type(item).__name__,
        **item.model_dump(mode="json"),
        "claim_label": CLAIMS[item.claim],
        "attempts": {"runs": item.runs, "looks": item.looks},
    }
    if isinstance(item, Pattern) and item.question:
        out["question_label"] = AFTER_LOOKING
    return out
