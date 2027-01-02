"""What the paper may say, computed from the experiment result package before any model writes.

* The **ledger** holds every number the paper may print, each under a key a writer cites as
  ``{{key}}``. Code prints the value; a model never types a result.
* The **verdicts** apply the decision rule of each confirmatory analysis to its primary
  comparison. The package states results, never verdicts: this is where they are decided.
* The **obligations** are what an honest report of the package must contain: every hypothesis
  with its verdict, each deferred hypothesis, each deviation, each analysis added after the lock,
  each violated assumption and each flag. An obligation lists the ledger keys that show it is met.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, get_args

from logos_contract.artifacts import PartitionPart
from logos_contract.artifacts.experiment_result import (
    WITHDRAWN,
    AnalysisPlan,
    Comparison,
    DecisionRule,
    Descriptive,
    ExperimentResultPackage,
)
from logos_contract.artifacts.hypothesis import HypothesesArtifact

from logos_writing import studies
from logos_writing.threat_reading import evalue_id, evalue_keys
from logos_writing.threat_signals import RECORD_KEY, study_facts

Verdict = Literal[
    "supported",
    "not_shown",
    "contradicted",
    "equivalent",
    "trivial",
    "open",
    "deferred",
    "untested",
]
Kind = Literal["number", "estimate", "interval", "bound", "count", "share", "word"]
#: The words a count is printed with when nothing better names its unit.
RECORDS = "records"

#: The verdicts a test can reach; deferred and untested hypotheses were never tested.
TESTED = ("supported", "not_shown", "contradicted", "equivalent", "trivial", "open")
#: Beyond this many tested hypotheses, the abstract and the conclusion name the primary ones and
#: count the rest together ("two of the five planned hypotheses were not shown").
MAX_NAMED_VERDICTS = 3

#: The claim assessments of a producer that withhold the claim of a verdict its rule reached.
WITHHELD_CLAIMS = ("inconclusive", "invalid")
#: The obligation kinds whose words are the record's own: a limitation worded from one keeps
#: the record's numbers and cites only the keys the record names.
RECORD_WORDED = ("condition", "violated_assumption", "withheld_claim", "question_scope")
VERDICT_WORDS: dict[str, str] = {
    "supported": "supported",
    "not_shown": "not shown",
    "contradicted": "contradicted",
    "equivalent": "equivalent",
    "trivial": "trivial",
    #: The rule reached a verdict on the main analysis, and the producer withholds the claim.
    "open": "left open",
    "deferred": "deferred",
    "untested": "not tested",
}


def verdict_said(verdict: str) -> str:
    """The verdict as it is said of the hypothesis (``tokens.equivalence_supported``)."""
    if verdict == "equivalent":
        return "supported (its two sides are equivalent within the margin)"
    return VERDICT_WORDS[verdict]


def verdict_cell(verdict: str) -> str:
    """The verdict as a table prints it beside the hypothesis: the text says H2 was supported,
    so its row does too, and says by what (COIL run 1356f196: "equivalent" in Table 1)."""
    return "supported (equivalent)" if verdict == "equivalent" else VERDICT_WORDS[verdict]


@dataclass(frozen=True)
class Entry:
    """One value the paper may print. ``source`` is the id of the package record it comes from.
    ``noun``: what a count counts ("dropouts", "runs"); code prints it with the number, so a
    count never prints bare and is never read as an id."""

    key: str
    value: float | int | str | tuple[float, float]
    kind: Kind
    label: str
    source: str
    unit: str = ""
    noun: str = ""
    #: For a value code derives from others: how, and from which keys.
    formula: str = ""
    inputs: tuple[str, ...] = ()
    #: The decimals its analysis is printed at, shared with the analysis's rechecks
    #: (``shared_places``); None: the value's own (``places_for``).
    places: int | None = None
    #: A share its table prints as a percentage, so its mark prints one everywhere.
    percent: bool = False

    def as_json(self) -> dict[str, Any]:
        value = list(self.value) if isinstance(self.value, tuple) else self.value
        out = {
            "key": self.key,
            "value": value,
            "kind": self.kind,
            "label": self.label,
            "source": self.source,
            "unit": self.unit,
            "noun": self.noun,
        }
        if self.formula:
            out |= {"formula": self.formula, "inputs": list(self.inputs)}
        return out


def level_words(level: float) -> str:
    """An interval's level as a reader meets it: "95%", and "98.3%" for a level between two whole
    percentages (an interval widened for several comparisons), never rounded to another level."""
    return f"{level * 100:.3g}%"


def noun_of_unit(unit: str, label: str) -> str:
    """What the n of a descriptive counts: the splits a mean is taken over, else the thing its
    unit is a share of ("share of dropouts" -> "dropouts")."""
    if "over" in label and "split" in label:
        return "splits"
    if unit.startswith("share of "):
        return unit.removeprefix("share of ")
    return RECORDS


def noun_of_basis(basis: str | None, n: int) -> str:
    """What an n counts when the record's own words for the value say it: "folds" of "mean over 25
    folds". The means over folds of COIL each had "25 records", a count of records they are not
    taken over."""
    said = re.search(rf"\bover {n} ([a-z]+s)\b", basis or "")
    return said.group(1) if said else ""


def _denominator(label: str, noun: str, share: bool) -> str:
    """The label of the n of a descriptive: for a share, all the things it is taken over, so the
    n is never read as the count of things that have the property. A label that opens on a
    record id or an acronym ("LR-E, mean over five splits") keeps its case."""
    from logos_writing.style import running

    label = running(label)
    if share:
        return f"denominator of the {label}: all {noun} it is taken over, not only those it counts"
    return f"number of {noun} the {label} is taken over"


def noun_of_name(name: str) -> str:
    """What a named count counts, from its name: "test_dropouts" -> "dropouts in the test set",
    "impossible_rows" -> "impossible rows"; a name that is not a plural noun counts records."""
    words = name.replace("-", "_").split("_")
    if not words[-1].endswith("s") or words[-1] in ("analysed", "class"):
        return RECORDS
    if words[0] in ("test", "train", "training") and len(words) > 1:
        return f"{' '.join(words[1:])} in the {'test' if words[0] == 'test' else 'training'} set"
    return " ".join(words)


#: The parts a split of research rows can name in its facts.
PARTS = get_args(PartitionPart)


def part_words(split) -> tuple[str, str]:
    """What a split calls its two counted parts: ``n_train`` and ``n_test`` hold the exploration
    and the confirmation rows of a split whose facts name a confirmation part."""
    if "confirmation" in split.facts:
        return "exploration", "confirmation"
    if named := (split.model_extra or {}).get("parts"):
        return named[0], named[1]
    return "training", "test"


@dataclass(frozen=True)
class Judgement:
    hypothesis_id: str
    statement: str
    priority: str
    verdict: Verdict
    analysis_ids: list[str]
    comparison_ids: list[str]
    reason: str  # one sentence written by code, with the numbers it used
    #: Why the producer withholds the claim the rule reached; "" when it does not.
    claim_reason: str = ""

    @property
    def withheld(self) -> bool:
        """The decision rule reached a verdict, but the producer withholds the claim."""
        return self.verdict == "open"

    def as_json(self) -> dict[str, Any]:
        found = {
            "hypothesis_id": self.hypothesis_id,
            "statement": self.statement,
            "priority": self.priority,
            "verdict": self.verdict,
            "analysis_ids": self.analysis_ids,
            "comparison_ids": self.comparison_ids,
            "reason": self.reason,
        }
        if self.claim_reason:
            found["claim_reason"] = self.claim_reason
        return found


@dataclass(frozen=True)
class Obligation:
    """Something the paper must report. ``requires``: groups of ledger keys; the paper meets the
    obligation when it cites at least one key of every group. Empty: only a reviewer can tell."""

    obligation_id: str
    kind: str
    what: str
    section: str  # the section it belongs in, by the journal's section id
    requires: list[list[str]] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "kind": self.kind,
            "what": self.what,
            "section": self.section,
            "requires": self.requires,
        }


def default_rule(pkg: ExperimentResultPackage, analysis: AnalysisPlan) -> DecisionRule:
    """The rule a confirmatory analysis without one is judged by: its interval must clear 0 on
    the side its metric prefers."""
    metric = next(
        m for m in pkg.protocol.specification.metrics if m.metric_id == analysis.metric_id
    )
    return DecisionRule(direction="greater" if metric.direction == "higher" else "less")


def places_for(values, places: int = 3) -> int:
    """The decimals that show every value that is not zero: ``places`` unless one of them would
    print as zero, then as many as give it two significant digits, at most six (I16: a
    difference of 0.00034 with its interval [0.00015, 0.00052] printed as "+0.000 [0.000,
    0.001]", in the abstract too)."""
    import math

    need = places
    for v in values:
        if v and round(v, places) == 0 and math.isfinite(v):
            need = max(need, min(6, -math.floor(math.log10(abs(v))) + 1))
    return need


def role_said(treatment) -> str:
    """A treatment's role as the paper says it: the plan's own word when the record gives one. A
    study that compares known ways of doing a thing proposes none of them: COIL's paper called
    the class weights whose harm it tests "the proposed model"."""
    return (treatment.model_extra or {}).get("role_said") or treatment.role


def fits_models(spec) -> bool:
    """Whether the study fits models: a comparison of groups of rows fits none, and its
    treatments are the groups, which read no input and have no setting."""
    return any(t.inputs or t.grid for t in spec.treatments)


def margins_of(pkg: ExperimentResultPackage) -> dict[str, float]:
    """The margin each analysis is read against, as its plan locked it."""
    return {
        a.analysis_id: a.decision.min_effect
        for a in pkg.analyses()
        if a.decision is not None and a.decision.min_effect
    }


def finer(margin: float | None) -> int:
    """The decimals of a value read against ``margin``: one more than the margin has, three at
    least. An interval of 0.0006 to 0.0036 inside a margin of 0.004 printed as [0.001, 0.004],
    and one that crosses 0.002 as +0.002 (the paper on three SMOTE studies)."""
    if not margin:
        return 3
    exponent = Decimal(f"{margin:g}").normalize().as_tuple().exponent
    return min(6, max(3, 1 - int(exponent)))


def shared_places(
    comparisons: Iterable[Comparison], margins: dict[str, float] | None = None
) -> dict[str, int]:
    """The decimals each comparison is printed at: its analysis's own (``places_for`` over its
    estimate and interval), which every recheck of that analysis shares, with one more only where
    a value of the recheck would else print as zero. COIL's paper printed the rechecks of one
    difference as +0.000600, +0.00062, +0.00057 and +0.000622 under one another. A value read
    against a margin has one decimal more than the margin (``finer``)."""
    margins = margins or {}

    def values(c: Comparison) -> list[float]:
        return [v for v in (c.estimate, c.ci_low, c.ci_high) if v]

    comparisons = list(comparisons)
    own = {
        c.analysis_id: places_for(values(c), finer(margins.get(c.analysis_id)))
        for c in comparisons
        if c.role == "primary" and c.analysis_id
    }
    out = {}
    for c in comparisons:
        base = own.get(c.analysis_id)
        if base is None or c.role != "robustness":
            margin = margins.get(c.analysis_id or "")
            out[c.comparison_id] = places_for(values(c), finer(margin))
            continue
        while base < 6 and any(round(v, base) == 0 for v in values(c)):
            base += 1
        out[c.comparison_id] = base
    return out


def fmt(value: float) -> str:
    return f"{value:.{places_for([value])}f}".replace("-", "−")


def judge(comparison: Comparison, rule: DecisionRule) -> tuple[Verdict, str]:
    """The verdict of one comparison under one rule, and the sentence that says why."""
    lo, hi, est = comparison.ci_low, comparison.ci_high, comparison.estimate
    null = rule.null_value
    if lo is None or hi is None:
        return "not_shown", f"{comparison.comparison_id} has no interval"
    interval = f"[{fmt(lo)}, {fmt(hi)}]"
    up = rule.direction == "greater"
    clears = lo > null if up else hi < null
    against = hi < null if up else lo > null
    side = "above" if up else "below"
    if against:
        return "contradicted", (
            f"the interval {interval} lies wholly on the other side of {fmt(null)}"
        )
    if not clears:
        return "not_shown", f"the interval {interval} includes {fmt(null)}"
    if rule.min_effect is not None and abs(est - null) < rule.min_effect:
        return "not_shown", (
            f"the interval {interval} lies {side} {fmt(null)} but the estimate {fmt(est)} is "
            f"short of the minimum effect {fmt(rule.min_effect)}"
        )
    tail = (
        f" and the estimate {fmt(est)} reaches the minimum effect {fmt(rule.min_effect)}"
        if rule.min_effect is not None
        else ""
    )
    return "supported", f"the interval {interval} lies {side} {fmt(null)}{tail}"


@dataclass
class Evidence:
    pkg: ExperimentResultPackage
    ledger: dict[str, Entry]
    judgements: list[Judgement]
    obligations: list[Obligation]
    assumed_rules: list[str]  # analyses judged by the default rule
    #: Why each chosen number of a hypothesis is what it is, in the hypothesis stage's words;
    #: empty when that stage's artifact did not reach the run.
    rationales: dict[str, str] = field(default_factory=dict)
    #: The reading of the question against the bank's claim types and metric entries, once the
    #: run has read it (``question_reading``); empty before.
    question: dict[str, Any] = field(default_factory=dict)
    #: By study of a paper on several, the sentences of its record that say rows of its source
    #: file are not among its data (``rows_reading``); empty before the run has read them.
    left_out_rows: dict[str, list[str]] = field(default_factory=dict)

    def keys_of(self, record_id: str) -> list[str]:
        return [k for k, e in self.ledger.items() if e.source == record_id]


def _add(ledger: dict[str, Entry], entry: Entry) -> None:
    ledger.setdefault(entry.key, entry)


def _estimate_entries(
    ledger: dict[str, Entry],
    prefix: str,
    label: str,
    source: str,
    estimate: float,
    lo: float | None,
    hi: float | None,
    level: float | None,
    places: int | None = None,
) -> None:
    _add(ledger, Entry(prefix, estimate, "estimate", label, source, places=places))
    if lo is None or hi is None:
        return
    width = level_words(level) if level else "the"
    _add(ledger, Entry(f"{prefix}.lo", lo, "bound", f"{label}, low end", source))
    _add(ledger, Entry(f"{prefix}.hi", hi, "bound", f"{label}, high end", source))
    said = f"{width} interval of {label}"
    _add(ledger, Entry(f"{prefix}.ci", (lo, hi), "interval", said, source, places=places))


#: Treatments a paper compares; a sensitivity or ablation variant is read beside them.
COMPARED = ("proposed", "baseline", "control")


def treatment_means(pkg: ExperimentResultPackage, metric_id: str) -> dict[str, Descriptive]:
    """Each treatment's mean of a metric: the descriptive whose runs all belong to it."""
    job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    of_run = {r.run_id: job.get(r.job_id) for r in pkg.execution.runs}
    out: dict[str, Descriptive] = {}
    for d in pkg.results.descriptives:
        owners = {of_run.get(r) for r in d.run_ids}
        if d.metric_id == metric_id and d.analysis_id is None and len(owners) == 1:
            owner = owners.pop()
            if owner is not None:
                out.setdefault(owner, d)
    return out


def means_compared(pkg: ExperimentResultPackage, comparison: Any) -> list[str]:
    """The two means a comparison's estimate is the difference of, the target's first: each a
    mean of its metric over runs that all belong to its treatment. The record tells which of a
    treatment's means it is (over the folds, on the sealed rows) by the difference itself;
    [] when no pair gives the estimate."""
    job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    of_run = {r.run_id: job.get(r.job_id) for r in pkg.execution.runs}
    target, control = (
        [
            d
            for d in pkg.results.descriptives
            if d.metric_id == comparison.metric_id
            and d.analysis_id is None
            and {of_run.get(r) for r in d.run_ids} == {treatment}
        ]
        for treatment in (comparison.target_treatment_id, comparison.control_treatment_id)
    )
    return next(
        (
            [t.descriptive_id, c.descriptive_id]
            for t in target
            for c in control
            if comparison.estimate is not None
            and math.isclose(t.value - c.value, comparison.estimate, abs_tol=1e-9)
        ),
        [],
    )


def ceiling_of_package(pkg: ExperimentResultPackage) -> Descriptive | None:
    """The highest value the data allow for a metric where higher is better, when the package
    states one and no run passes it: a ceiling a run contradicts bounds nothing."""
    ceiling = next((d for d in pkg.results.descriptives if d.descriptive_id == "ceiling"), None)
    if source_conflicts(pkg):
        return None
    metric = next(
        (
            m
            for m in pkg.protocol.specification.metrics
            if ceiling and m.metric_id == ceiling.metric_id
        ),
        None,
    )
    if ceiling is None or metric is None or metric.direction != "higher" or ceiling.value <= 0:
        return None
    return ceiling


def _ceiling_entries(ledger: dict[str, Entry], pkg: ExperimentResultPackage) -> None:
    """How close each treatment comes to the ceiling, computed by code: the share of the ceiling
    its mean reaches, and the room left above it, which bounds any gain a model could show over
    it."""
    ceiling = ceiling_of_package(pkg)
    if ceiling is None or ceiling.metric_id is None:
        return
    for d in treatment_means(pkg, ceiling.metric_id).values():
        _add(
            ledger,
            Entry(
                f"{d.descriptive_id}.of-ceiling",
                d.value / ceiling.value,
                "share",
                f"{d.label} as a share of the ceiling",
                d.descriptive_id,
                "share of the ceiling",
            ),
        )
        _add(
            ledger,
            Entry(
                f"{d.descriptive_id}.room",
                ceiling.value - d.value,
                "number",
                f"room left between {d.label} and the ceiling",
                d.descriptive_id,
            ),
        )


#: What a count adds after its noun when it is a total over several test sets.
POOLED = " across the "


def splits_of_runs(pkg: ExperimentResultPackage, run_ids: list[str]) -> set[str]:
    """The splits the given runs were made on, through each run's job."""
    jobs = {j.job_id: j.split_id for j in pkg.design.jobs}
    runs = {r.run_id: jobs.get(r.job_id) for r in pkg.execution.runs}
    return {runs[r] for r in run_ids or [] if runs.get(r)}


def build_ledger(pkg: ExperimentResultPackage) -> dict[str, Entry]:
    ledger: dict[str, Entry] = {}
    res = pkg.results
    # A comparison a deviation reran says so in its label: its value is the one that ran, and
    # the verdict is decided from it; the rerun as planned is a check, under its own key.
    reran = {
        r.analysis_id: dev
        for dev in pkg.protocol.deviations
        for r in (dev.check.results if dev.check else [])
    }
    places = shared_places(res.comparisons, margins_of(pkg))
    for c in res.comparisons:
        dev = reran.get(c.analysis_id) if c.role == "primary" else None
        _estimate_entries(
            ledger,
            c.comparison_id,
            c.label
            if dev is None
            else f"{c.label}, as run with {dev.ran} (the verdict is decided from it); the rerun "
            f"as planned with {dev.planned} is {dev.deviation_id}.{c.analysis_id}",
            c.comparison_id,
            c.estimate,
            c.ci_low,
            c.ci_high,
            c.ci_level,
            places[c.comparison_id],
        )
        # the rows this estimate used, as its computation counted them, and the rows of each group:
        # the count to write for an analysis, never the rows of the whole file
        if c.n_used is not None:
            _add(
                ledger,
                Entry(
                    f"{c.comparison_id}.n_used",
                    c.n_used,
                    "count",
                    f"rows used by {c.label}: {c.n_population or 'rows after its filters'}",
                    c.comparison_id,
                    noun="rows analysed",
                ),
            )
        for i, g in enumerate(c.n_by_group):
            _add(
                ledger,
                Entry(
                    f"{c.comparison_id}.n.g{i}",
                    g.n,
                    "count",
                    f"rows of group {g.label} among the rows used by {c.label}",
                    c.comparison_id,
                    noun=f"rows with {g.label}",
                ),
            )
        me = c.marginal_effect
        if me is not None:
            # The effect on the scale a reader uses: the change in the probability of the event,
            # in percentage points, per unit of the exposure (or between its two values).
            per = (
                "per one unit of the exposure"
                if me.kind == "derivative"
                else ("between the exposure's two values")
            )
            _estimate_entries(
                ledger,
                f"{c.comparison_id}.me",
                f"{c.label}: the average change in the probability of the event {per}, in "
                "percentage points",
                c.comparison_id,
                me.value * 100,
                me.ci_low * 100,
                me.ci_high * 100,
                me.ci_level,
            )
    for r in res.row_counts:
        _add(
            ledger,
            Entry(
                f"rows.{r.population}",
                r.n,
                "count",
                r.meaning,
                "row_counts",
                noun=f"{r.population} rows",
            ),
        )
    # How strong an unmeasured confounder would have to be to explain a comparison away: the
    # E-value the package computed, for the estimate and for the interval's limit nearest the
    # null, on the risk-ratio scale. A comparison with no valid conversion has none.
    for s in res.confounding_sensitivity:
        if s.status != "computed" or s.evalue_point is None:
            continue
        point, limit = evalue_keys(s.comparison_id)
        of = f"{s.comparison_id} ({s.contrast})" if s.contrast else s.comparison_id
        _add(
            ledger,
            Entry(
                point,
                s.evalue_point,
                "number",
                f"the E-value of {of}: the risk ratio an unmeasured confounder would need with "
                "both the exposure and the outcome to explain the estimate away",
                evalue_id(s.comparison_id),
            ),
        )
        if s.evalue_limit is not None:
            _add(
                ledger,
                Entry(
                    limit,
                    s.evalue_limit,
                    "number",
                    f"the E-value of {of} for the interval's limit nearest the null: the risk "
                    "ratio an unmeasured confounder would need to move that limit to the null",
                    evalue_id(s.comparison_id),
                ),
            )
    # A ceiling a run contradicts is never stated: the experiment must say which is right.
    contradicted = {"ceiling"} if source_conflicts(pkg) else set()
    for check in res.checks:
        if check.value is not None:
            _add(
                ledger,
                Entry(
                    f"{check.check_id}.value",
                    check.value,
                    "number",
                    f"{check.assumption}: the value the check measured for {check.analysis_id}",
                    check.check_id,
                ),
            )
    for d in res.descriptives:
        if d.descriptive_id in contradicted:
            continue
        share = "share" in d.unit
        _add(
            ledger,
            Entry(
                d.descriptive_id,
                d.value,
                "share" if share else "number",
                d.label,
                d.descriptive_id,
                d.unit,
            ),
        )
        extra = d.model_extra or {}
        if extra.get("ci_low") is not None and extra.get("ci_high") is not None:
            # an estimate of an analysis added after the plan, with the interval it computed
            # (I05: the upper end 0.0013 of a recalibrated model's Brier difference, the
            # result the analysis was for, never reached the paper)
            lo, hi = float(extra["ci_low"]), float(extra["ci_high"])
            label = d.label
            _add(ledger, Entry(f"{d.descriptive_id}.lo", lo, "bound", f"{label}, low end",
                               d.descriptive_id))  # fmt: skip
            _add(ledger, Entry(f"{d.descriptive_id}.hi", hi, "bound", f"{label}, high end",
                               d.descriptive_id))  # fmt: skip
            _add(ledger, Entry(f"{d.descriptive_id}.ci", (lo, hi), "interval",
                               f"95% interval of {label}", d.descriptive_id))  # fmt: skip
        # A value scored once is the mean of nothing: its n of one counts no record.
        if d.n is not None and not (d.n == 1 and d.run_ids):
            # A count taken over the runs of several splits is a total over their test sets,
            # never the size of one: "720 flagged dropouts across the 5 test sets".
            noun = noun_of_basis(d.basis, d.n) or noun_of_unit(d.unit, d.label)
            pooled = len(splits_of_runs(pkg, d.run_ids))
            if pooled > 1 and share and d.n != pooled:
                noun = f"{noun}{POOLED}{pooled} test sets"
            _add(
                ledger,
                Entry(
                    f"{d.descriptive_id}.n",
                    d.n,
                    "count",
                    _denominator(d.label, noun, share),
                    d.descriptive_id,
                    noun=noun,
                ),
            )
    _ceiling_entries(ledger, pkg)
    for o in res.observations:
        if o.value is not None:
            _add(
                ledger,
                Entry(
                    o.observation_id,
                    o.value,
                    "number",
                    f"{o.metric_id} of run {o.run_id}",
                    o.observation_id,
                ),
            )
    for s in pkg.design.randomization.splits:
        for name, value in (("n_train", s.n_train), ("n_test", s.n_test), *s.facts.items()):
            kind: Kind = "count" if isinstance(value, int) else "number"
            noun = noun_of_name(name) if kind == "count" else ""
            first, second = part_words(s)
            label = {
                "n_train": f"records in the {first} set",
                "n_test": f"records in the {second} set",
                **{p: f"records in the {p} part" for p in PARTS},
            }
            _add(
                ledger,
                Entry(
                    f"{s.split_id}.{name}",
                    value,
                    kind,
                    f"{label.get(name, name)} of {s.split_id}",
                    s.split_id,
                    noun=noun,
                ),
            )
    for d in pkg.provenance.data:
        # The rows and classes describe the whole file, before the exclusion rule.
        facts: list[tuple[str, float | int, str, str]] = [
            ("rows", d.rows, f"rows of the whole file {d.name}, before exclusions", "rows"),
            ("columns", d.columns, f"columns of {d.name}", "columns"),
        ]
        facts += [
            (k, v, "rows of a primary analysis, after its filters", RECORDS)
            if k.startswith("analysed")
            else (k, v, f"{k} of {d.name}", noun_of_name(k))
            for k, v in d.facts.items()
        ]
        facts += [
            (
                f"classes.{k}",
                v,
                f"rows of class {k} in the whole file, before exclusions",
                f"{k} rows",
            )
            for k, v in d.classes.items()
        ]
        for name, value, label, noun in facts:
            kind = "count" if isinstance(value, int) else ("share" if "rate" in name else "number")
            _add(
                ledger,
                Entry(
                    f"{d.data_id}.{name}",
                    value,
                    kind,
                    label,
                    d.data_id,
                    noun=noun if kind == "count" else "",
                    # the table of the studies sets their shares side by side, in per cent
                    percent=kind == "share" and studies.several(pkg),
                ),
            )
    for dev in pkg.protocol.deviations:
        for r in dev.check.results if dev.check else []:
            _estimate_entries(
                ledger,
                f"{dev.deviation_id}.{r.analysis_id}",
                f"{r.analysis_id} as planned, rerun for {dev.deviation_id}",
                dev.deviation_id,
                r.estimate,
                r.ci_low,
                r.ci_high,
                None,
            )
    runs = pkg.execution.runs
    counts = {
        "runs.planned": (len(pkg.design.jobs), "jobs planned", "runs"),
        "runs.completed": (sum(r.status == "completed" for r in runs), "runs completed", "runs"),
        "runs.failed": (sum(r.status == "failed" for r in runs), "runs failed", "failed runs"),
        "runs.attempts": (len(pkg.execution.attempts), "attempts", "attempts"),
        "runs.retries": (
            sum(a.retry_index > 0 for a in pkg.execution.attempts),
            "retries",
            "retries",
        ),
        "seeds.count": (len(pkg.design.randomization.seeds), "seeds", "seeds"),
    }
    for key, (value, label, noun) in counts.items():
        _add(ledger, Entry(key, value, "count", label, pkg.design.matrix_id, noun=noun))
    # The facts of the study code computes for the bank's threat signals (how many analyses
    # were added after the lock, how many tests confirm): a threat that applies rests on them,
    # and its limitation prints them by their marks, as every count is printed. The bank names
    # each fact by what it counts, which is the noun the count prints with.
    for name, value in study_facts(pkg).items():
        said = name.replace("_", " ")
        _add(ledger, Entry(f"{RECORD_KEY}.{name}", value, "count", said, pkg.erp_id, noun=said))
    # the search tree of the execution stage, when the package carries one: how many directions
    # were tried and how many tests the multiplicity adjustment covers
    tree = (pkg.model_extra or {}).get("research_tree") or {}
    found = {
        "tree.tried": ((tree.get("counts") or {}).get("tried"), "directions tried", "directions"),
        "tree.tests": ((tree.get("multiplicity") or {}).get("tests"), "tests run", "tests"),
    }
    for key, (value, label, noun) in found.items():
        if isinstance(value, int) and not isinstance(value, bool):
            _add(ledger, Entry(key, value, "count", label, "research_tree", noun=noun))
    # the round that searched, the rows it searched and the exploratory estimate of each direction
    # the researcher chose to confirm: chosen out of many tries, so never the evidence for it
    if explored := chosen_directions(pkg):
        rows = tree.get("rows") or {}
        if isinstance(rows.get("n"), int) and rows.get("part") == "exploration":
            _add(
                ledger,
                Entry(
                    "tree.rows",
                    rows["n"],
                    "count",
                    "exploration rows searched",
                    "research_tree",
                    noun="exploration rows",
                ),
            )
        if isinstance(tree.get("round"), int):
            rounds = {
                "tree.round": (str(tree["round"]), "round of the exploration"),
                "tree.confirm_round": (str(pkg.version), "round of the confirmation"),
            }
            for key, (value, label) in rounds.items():
                _add(ledger, Entry(key, value, "word", label, "research_tree"))
        chosen = Entry(
            "tree.chosen",
            len(explored),
            "count",
            "directions the researcher chose",
            "research_tree",
            noun="directions",
        )
        _add(ledger, chosen)
        for node_id, estimate in explored:
            _estimate_entries(
                ledger,
                f"tree.{node_id}",
                f"exploratory estimate of direction {node_id}",
                "research_tree",
                estimate["value"],
                estimate.get("ci_low"),
                estimate.get("ci_high"),
                None,
            )
    return ledger


def chosen_directions(pkg: ExperimentResultPackage) -> list[tuple[str, dict[str, Any]]]:
    """The directions of the package's research tree that the researcher chose, each with its
    exploratory estimate; empty when the package carries no tree or none was chosen."""
    nodes = ((pkg.model_extra or {}).get("research_tree") or {}).get("nodes") or []
    return [
        (n["node_id"], n["estimate"])
        for n in nodes
        if n.get("status") == "chosen"
        and isinstance((n.get("estimate") or {}).get("value"), int | float)
    ]


def judge_hypotheses(
    pkg: ExperimentResultPackage,
) -> tuple[list[Judgement], list[str]]:
    spec = pkg.protocol.specification
    primary = {c.analysis_id: c for c in pkg.results.comparisons if c.role == "primary"}
    declared = {v.hypothesis_id: v for v in pkg.results.verdicts}
    judgements: list[Judgement] = []
    assumed: list[str] = []
    for h in spec.hypotheses:
        if h.status == "deferred":
            judgements.append(
                Judgement(
                    h.hypothesis_id,
                    h.statement,
                    h.priority,
                    "deferred",
                    [],
                    [],
                    f"deferred: {h.reason}",
                )
            )
            continue
        if (row := declared.get(h.hypothesis_id)) is not None:
            # The producer decided this verdict under the rule it locked; it is not decided again.
            # One whose claim it withholds is said as open everywhere: "H1 was supported" stood in
            # every section of the taxi paper over a record whose answer "stays open".
            held = row.assessment
            withheld = held is not None and held.value in WITHHELD_CLAIMS
            judgements.append(
                Judgement(
                    h.hypothesis_id,
                    h.statement,
                    h.priority,
                    "open" if withheld else row.verdict,
                    row.analysis_ids,
                    row.comparison_ids,
                    row.reason,
                    claim_reason=held.reason if withheld else "",
                )
            )
            continue
        analyses = [
            a
            for a in spec.analyses
            if a.analysis_class == "confirmatory" and h.hypothesis_id in a.hypothesis_ids
        ]
        outcomes: list[tuple[Verdict, str]] = []
        used: list[str] = []
        for a in analyses:
            c = primary.get(a.analysis_id)
            if c is None:
                outcomes.append(("not_shown", f"{a.analysis_id} has no primary comparison"))
                continue
            rule = a.decision
            if rule is None:
                rule = default_rule(pkg, a)
                assumed.append(a.analysis_id)
            verdict, why = judge(c, rule)
            outcomes.append((verdict, f"{a.analysis_id}: {why}"))
            used.append(c.comparison_id)
        if not outcomes:
            judgements.append(
                Judgement(
                    h.hypothesis_id,
                    h.statement,
                    h.priority,
                    "untested",
                    [],
                    [],
                    "no confirmatory analysis tests it",
                )
            )
            continue
        verdicts = {v for v, _ in outcomes}
        if "contradicted" in verdicts:
            verdict: Verdict = "contradicted"
        elif verdicts == {"supported"}:
            verdict = "supported"
        else:
            verdict = "not_shown"
        judgements.append(
            Judgement(
                h.hypothesis_id,
                h.statement,
                h.priority,
                verdict,
                [a.analysis_id for a in analyses],
                used,
                "; ".join(w for _, w in outcomes),
            )
        )
    return judgements, assumed


def tested_ids(judgements: list[Judgement]) -> set[str]:
    return {j.hypothesis_id for j in judgements if j.verdict in TESTED}


def required_groups(judgements: list[Judgement], pkg: ExperimentResultPackage) -> list[list[str]]:
    """The hypotheses whose verdict the abstract and the conclusion state, each group met by any
    of its members: every planned hypothesis the package tested, whatever its verdict, since
    leaving a failed main result out of them is the best documented kind of spin. Beyond
    :data:`MAX_NAMED_VERDICTS`, the primary ones; the rest are counted. For several studies, the
    hypotheses that test one shared hypothesis and got one verdict are a group: a sentence says
    them together, with one mark ("H3a, H3b and H3c were …"), and each verdict a shared
    hypothesis got is stated."""
    tested = [j for j in judgements if j.verdict in TESTED]
    if studies.several(pkg):
        shared = studies.shared_ids(pkg)
        groups: dict[tuple[str, str], list[str]] = {}
        for j in tested:
            key = (shared.get(j.hypothesis_id, j.hypothesis_id), j.verdict)
            groups.setdefault(key, []).append(j.hypothesis_id)
        return list(groups.values())
    if len(tested) > MAX_NAMED_VERDICTS:
        tested = [j for j in tested if j.priority == "primary"]
    return [[j.hypothesis_id] for j in tested]


def required_verdicts(judgements: list[Judgement], pkg: ExperimentResultPackage) -> list[str]:
    """One hypothesis of each group the abstract and the conclusion state (``required_groups``)."""
    return [group[0] for group in required_groups(judgements, pkg)]


#: Where a condition of the record names one column, by the words the stages word it with.
CONDITION_COLUMN = (
    re.compile(r"each level of (?P<col>.+?)\s*$"),
    re.compile(r"reports a problem with (?P<col>.+?)\s*$"),
    re.compile(r"events per parameter of (?P<col>.+?) and its covariates"),
    re.compile(r"(?:^|:\s)(?P<col>[^:]+?) holds whole numbers"),
)


def analysed_columns(pkg: ExperimentResultPackage) -> set[str]:
    """The columns the confirmatory analyses read: the inputs of the treatments their comparisons
    set side by side, and the outcome's source columns."""
    spec = pkg.protocol.specification
    confirmatory = {a.analysis_id for a in spec.analyses if a.analysis_class == "confirmatory"}
    treatments = {t.treatment_id: t for t in spec.treatments}
    groups = {g.group_id: g for g in spec.inputs}
    used = {
        tid
        for c in pkg.results.comparisons
        if c.analysis_id in confirmatory
        for tid in (c.target_treatment_id, c.control_treatment_id)
    }
    columns: set[str] = set()
    for tid in used:
        for gid in getattr(treatments.get(tid), "inputs", []) or []:
            columns |= set(getattr(groups.get(gid), "column_names", None) or [])
    outcome = getattr(spec, "outcome", None)
    if isinstance(outcome, dict):
        columns |= set(outcome.get("source_columns") or [])
    return columns


def _column_of(condition: str) -> tuple[str, str] | None:
    """The column one condition names and the condition with it taken out, or None for a
    condition on no single column (the sample, the design, the power)."""
    for pattern in CONDITION_COLUMN:
        m = pattern.search(condition)
        if m:
            col = m["col"].strip().rstrip(".;,")
            return col, condition[: m.start("col")] + "{column}" + condition[m.end("col") :]
    return None


def _joined(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def grouped_conditions(
    conditions: list[tuple[int, str]], analysed: set[str]
) -> list[tuple[str, str]]:
    """The conditions a paper's Limitations weighs, as (obligation id, text): a condition on a
    column no confirmatory analysis reads bounds nothing this paper claims and is left to the
    research package, which lists every condition; conditions worded alike on several analysed
    columns are said once, naming them all. A condition on no single column stays as it is.
    Without the analysed columns known, every condition stays."""
    out: list[tuple[str, str]] = []
    alike: dict[str, list[tuple[int, str]]] = {}
    order: list[str] = []
    for i, condition in conditions:
        found = _column_of(condition)
        if found is None or not analysed:
            out.append((f"condition-{i}", condition))
            continue
        col, template = found
        if col not in analysed:
            continue
        if template not in alike:
            alike[template] = []
            order.append(template)
        alike[template].append((i, col))
    for template in order:
        members = alike[template]
        oid = "condition-" + "-".join(str(i) for i, _ in members)
        out.append((oid, template.replace("{column}", _joined([c for _, c in members]))))
    return out


def said_by_flag(pkg: ExperimentResultPackage, obligations: list[Obligation]) -> dict[str, str]:
    """The conditions of the evidence that repeat a flag on the results word for word, each with
    the flag: one limit the record gives twice. COIL's record gave six limits as flags and again
    as conditions, so each was worded, judged and weighed twice, and the table of limits set
    aside listed one that the Limitations opened on."""
    flags = {" ".join(f.rationale.split()): f.flag_id for f in pkg.results.flags}
    return {
        o.obligation_id: flags[said]
        for o in obligations
        if o.kind == "condition" and (said := " ".join(o.what.split())) in flags
    }


def _lower_first(text: str) -> str:
    """A sentence carried on after "because": its first word in lower case, unless it is a name
    or an id ("H1", "UCI")."""
    if len(text) > 1 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def question_scope(
    pkg: ExperimentResultPackage, reading: dict[str, Any] | None = None
) -> Obligation | None:
    """What the paper owes when the question asks a kind of claim no confirmatory analysis
    answers: the study answers another question, and says so. ``reading``: the reading of the
    question against the bank's claim types and metric entries (``question_reading``), which
    says the kinds asked and the analyses answering each. The analyses added after the lock that
    answer such a kind are cited as exploratory; without them the paper says that part of the
    question is not answered. None without a reading, or when every kind asked has a
    confirmatory analysis answering it."""
    from logos_writing.question_reading import answering, open_parts, unanswered

    missing = unanswered(reading)
    if not missing:
        return None
    analyses = pkg.analyses()
    added = {a for k in missing for a in answering(reading, k["claim_type"], False)}
    keys = [
        c.comparison_id
        for c in pkg.results.comparisons
        if c.analysis_id in added and c.role == "primary"
    ]
    asked = open_parts(reading)
    what = (
        f"The question asks {asked}, but no confirmatory analysis answers that part of it: the "
        "locked analyses estimate "
        + ", ".join(
            dict.fromkeys(a.estimand for a in analyses if a.analysis_class == "confirmatory")
        )
    )
    if keys:
        what += (
            "; analyses added after the lock, and so exploratory, address it ("
            + ", ".join(f"{{{{{k}}}}}" for k in keys)
            + ")."
        )
    else:
        what += "; the study does not answer that part of the question."
    return Obligation(
        "question-scope", "question_scope", what, "limitations", [keys] if keys else []
    )


#: The obligations of what several studies explored, and the note that carries both.
EXPLORED, EXPLORED_ADDED = "explored", "explored-added"
#: The obligation, and the note that carries it, of what the analyses added over the development
#: rows found of why a result came out as it did.
EXPLORED_WHY = "explored-why"


def secondary_obligations(pkg: ExperimentResultPackage) -> list[Obligation]:
    """What a paper on several studies tells of the secondary analyses their plans locked: each
    question once, the studies side by side, each with its estimates that have an interval. Told
    study by study from the first two results of each analysis, the first joint paper listed the
    curved models' scores and left out the differences and their intervals, and no sentence said
    that the tested form fits two of its three data sets poorly, though the record holds both
    scores."""
    names = {s.study_id: s.name for s in pkg.studies}
    spec = pkg.protocol.specification
    primary = next((m.metric_id for m in spec.metrics if m.primary), None)
    scores = studies.sealed_scores(pkg)
    out = []
    for group in studies.same_question(a for a in spec.analyses if a.secondary):
        held = [(a, studies.results_of(pkg, a)) for a in group]
        held = [(a, rows) for a, rows in held if rows]
        if not held:
            continue
        what = (
            "A secondary analysis the plans locked beside the hypotheses, which decides none of "
            f"them: {held[0][0].estimand.rstrip('.')} ("
            + "; ".join(
                f"{a.analysis_id} in {names.get(studies.study_of(a) or '', '')}" for a, _ in held
            )
            + "). Say what it shows of the hypotheses, the studies side by side: whether each "
            "difference it takes again stays on the same side of its margin, with the estimate "
            "and interval by their marks where the analysis gives them; what holds in every "
            "study is said once for all of them, and the values given are those of the result "
            "it leaves nearest its margin or past it"
        )
        requires = []
        formed = False
        for a, rows in held:
            letter = studies.study_of(a)
            form = studies.other_form(pkg, a)
            sure = [d.descriptive_id for d in rows if studies.with_interval(d)]
            requires.append(sure or [d.descriptive_id for d in rows])
            if form:
                formed = True
                requires.append([d.descriptive_id for d in form])
                what += (
                    f"; {names.get(letter or '', '')}: "
                    + ", ".join(f"{d.descriptive_id} ({d.label})" for d in form)
                    + ", against the scores as tested "
                    + ", ".join(
                        f"D-{t}-sealed-{letter}"
                        for (of, t, metric) in scores
                        if of == letter and metric == primary
                    )
                )
        if formed:
            what += (
                ". The analysis fits the models in another form: first say how the score of the "
                "model without the treatment changed from its score as tested, in both values, "
                "and what that says of how well the tested form fits those data; then what the "
                "other form leaves of the differences"
            )
        out.append(
            Obligation(
                f"secondary-{held[0][0].analysis_id}",
                "added_analysis",
                what + ".",
                "results",
                requires,
            )
        )
    return out


def explored_why(pkg: ExperimentResultPackage) -> list[Obligation]:
    """What the analyses added over the development rows found of why a result came out as it
    did, where the studies asked alike: the first joint paper left a gap after its correction
    unexplained in the text, though its three studies had each fitted the same models with class
    weights, without any synthetic row, and found the same gap."""
    added = studies.added_on_development(pkg)
    if len({studies.study_of(a) for a, _ in added}) < 2:
        return []
    names = {s.study_id: s.name for s in pkg.studies}
    return [
        Obligation(
            EXPLORED_WHY,
            "added_analysis",
            "Analyses of the development rows added after the plans were locked asked why the "
            "results came out as they did. Where two or more studies asked the same thing, say "
            "in one to three sentences what they found of it, as exploratory, each study's "
            "estimate and interval by their marks, and which explanation it makes less likely "
            "or leaves standing; what one study alone asked is left to Supplementary Table S2: "
            + "; ".join(
                f"{a.analysis_id} ({names.get(studies.study_of(a) or '', '')}, for "
                f"{', '.join(a.hypothesis_ids)}): {a.estimand.rstrip('.')}"
                for a, _ in added
            )
            + ".",
            "results",
            [[d.descriptive_id for _, rows in added for d in rows]],
        )
    ]


def explored_obligations(pkg: ExperimentResultPackage) -> list[Obligation]:
    """What a paper on several studies tells in its text of what they explored: only what adds to
    the tests. The first one gave each study a paragraph that went through its repeats over the
    development folds one by one, 662 of the 1,506 words of its Results, nearly all of them to
    say again what the sealed rows had said."""
    out = []
    apart, beside = studies.repeats_apart(pkg), studies.beside_tests(pkg)
    names = {t.treatment_id: t.name for t in pkg.protocol.specification.treatments}
    by_study = {s.study_id: s.name for s in pkg.studies}

    def said(c: Any) -> str:
        return (
            f"{c.comparison_id} ({by_study.get(studies.study_of(c) or '', '')}, "
            f"{names[c.target_treatment_id]} minus {names[c.control_treatment_id]}, {c.metric_id})"
        )

    if apart or beside:
        parts = []
        if apart:
            parts.append(
                "over the development folds these repeats of a test do not say what the sealed "
                f"rows said: {'; '.join(said(c) for c in apart)}; every other repeat over the "
                "folds was read as on the sealed rows"
            )
        if beside:
            parts.append(
                "on the sealed rows the plans report beside the tests, as deciding nothing: "
                + "; ".join(said(c) for c in beside)
                + ": say in one sentence whether that pair shows what the tested one shows"
            )
        out.append(
            Obligation(
                EXPLORED,
                "explored",
                "Of what the studies explored, say in the text only what adds to the tests, and "
                f"point to Supplementary Table S2 for the rest: {'; '.join(parts)}",
                "results",
                [
                    *([c.comparison_id] for c in apart),
                    *([[c.comparison_id for c in beside]] if beside else []),
                ],
            )
        )
    if added := studies.added_on_sealed(pkg):
        # a shared comparison one study's plan did not test, which an analysis added there may give
        untested = [
            f" {f.family_id} was not tested in {s.name}: where an analysis added there gives "
            f"{names[f.target_treatment_id]} minus {names[f.control_treatment_id]}, that is its "
            "most telling result."
            for f in pkg.families
            if f.claim is not None
            for s in pkg.studies
            if s.study_id not in f.members
            and any(studies.study_of(a) == s.study_id for a, _ in added)
        ]
        out.append(
            Obligation(
                EXPLORED_ADDED,
                "added_analysis",
                "Analyses of the sealed rows added after a plan was locked: give each in one "
                "sentence with its most telling result, as exploratory, and say that they were "
                "added after the results on those rows were read where the record says so: "
                + "; ".join(
                    f"{a.analysis_id} ({by_study.get(studies.study_of(a) or '', '')}: "
                    f"{a.estimand.rstrip('.')}; {a.method.rstrip('.')})"
                    for a, _ in added
                )
                + "."
                + "".join(untested),
                "results",
                [[d.descriptive_id for d in held] for _, held in added],
            )
        )
    return out


def skill_obligations(pkg: ExperimentResultPackage, ledger: dict[str, Entry]) -> list[Obligation]:
    """Beside a verdict of equivalence whose margin is wider than what a model gains over a
    constant prediction, what each of the two models gains: the reader of the first paper on
    three studies met "practically the same Brier score" in COIL 2000 with the skill that both
    models nearly lack two pages away."""
    out = []
    decided = {
        h: c
        for c in studies.deciding(pkg)
        for a in pkg.analyses()
        if a.analysis_id == c.analysis_id
        for h in a.hypothesis_ids
    }
    for flag in pkg.results.flags:
        if getattr(flag, "kind", None) != "margin_holds_constant":
            continue
        for h in [x for x in flag.affected_ids if x in decided]:
            c = decided[h]
            keys = [
                k
                for t in (c.control_treatment_id, c.target_treatment_id)
                if (k := studies.SKILL.format(t, studies.study_of(c))) in ledger
            ]
            if not keys:
                continue
            out.append(
                Obligation(
                    f"skill-{h}",
                    "skill_beside",
                    f"The margin of {h} is wider than what the models gain over the constant "
                    "prediction: beside the result give the skill score of each of the two "
                    "models, say that it was computed after the results were known, and that the "
                    "equivalence shows the two score alike, not that either predicts better than "
                    "the constant",
                    "results",
                    [[k] for k in keys],
                )
            )
    return out


def build_obligations(
    pkg: ExperimentResultPackage,
    ledger: dict[str, Entry],
    judgements: list[Judgement],
    question: dict[str, Any] | None = None,
) -> list[Obligation]:
    res = pkg.results
    out: list[Obligation] = []
    for j in judgements:
        key = f"{j.hypothesis_id}.verdict"
        if j.verdict == "deferred":
            out.append(
                Obligation(
                    f"report-{j.hypothesis_id}",
                    "deferred_hypothesis",
                    f"{j.hypothesis_id} was deferred: say so and why",
                    "methods",
                    [[key]],
                )
            )
            continue
        groups = [[key]]
        on_probability = False
        for cid in j.comparison_ids:
            groups.append([cid])
            interval = [k for k in (f"{cid}.ci", f"{cid}.lo") if k in ledger]
            if interval:
                groups.append(interval)
            if f"{cid}.me" in ledger:
                # the effect on the scale a reader uses, beside the model's own coefficient
                groups.append([f"{cid}.me"])
                on_probability = True
        out.append(
            Obligation(
                f"report-{j.hypothesis_id}",
                "hypothesis",
                f"{j.hypothesis_id} ({j.priority}): report its estimate, interval and verdict "
                f"({VERDICT_WORDS[j.verdict]}), whatever the verdict"
                + (
                    ", and its effect on the probability of the event in percentage points"
                    if on_probability
                    else ""
                )
                + (", and what the main analysis alone shows" if j.withheld else ""),
                "results",
                groups,
            )
        )
        if j.withheld:
            out.append(
                Obligation(
                    f"claim-{j.hypothesis_id}",
                    "withheld_claim",
                    f"{j.hypothesis_id} was {{{{{key}}}}}, although the main analysis met a "
                    "condition of its decision rule, for the reason the record gives: "
                    f"{_lower_first(j.claim_reason.rstrip('.'))}.",
                    "limitations",
                    [[key]],
                )
            )
    required = required_groups(judgements, pkg)
    if required:
        given = {j.hypothesis_id: VERDICT_WORDS[j.verdict] for j in judgements}
        rest = len(tested_ids(judgements)) - sum(len(g) for g in required)
        what = (
            "state, for each shared hypothesis, what each study's rule gave, whatever it is: "
            + "; ".join(f"{', '.join(g)} {given[g[0]]}" for g in required)
            if studies.several(pkg)
            else f"state the verdict of {', '.join(h for g in required for h in g)}, whatever it is"
        )
        out.append(
            Obligation(
                "verdicts",
                "verdicts",
                what + (f"; count the other {rest} together by verdict" if rest else ""),
                "conclusion",
                [[f"{h}.verdict" for h in g] for g in required],
            )
        )
    ceiling = ceiling_of_package(pkg)
    if ceiling is not None and "ceiling" in ledger:
        # A result near the highest value the data allows reads differently from one far below
        # it, so the means of that metric print beside it.
        means = [
            d.descriptive_id
            for d in res.descriptives
            if d.metric_id == ceiling.metric_id and d.analysis_id is None and d is not ceiling
        ]
        out.append(
            Obligation(
                "ceiling",
                "ceiling",
                f"{ceiling.label}: print it beside the means of the same metric, so the reader "
                "sees how close the models come to it",
                "results",
                [["ceiling"], means] if means else [["ceiling"]],
            )
        )
    for dev in pkg.protocol.deviations:
        # analyses withdrawn after they ran changed no step of the plan and report nothing: the
        # supplementary table of deviations lists them, and no section must tell them
        if dev.ran == WITHDRAWN:
            continue
        keys = [k for k, e in ledger.items() if e.source == dev.deviation_id]
        out.append(
            Obligation(
                f"deviation-{dev.deviation_id}",
                "deviation",
                f"{dev.deviation_id}: planned {dev.planned}, ran {dev.ran}; say when it was found, "
                "what was done and whether the verdicts change",
                "methods",
                [keys] if keys else [],
            )
        )
    if studies.several(pkg):
        out += [*secondary_obligations(pkg), *explored_obligations(pkg), *explored_why(pkg)]
    for added in studies.by_study(pkg, res.added_analyses) if not studies.several(pkg) else ():
        ids = [a.analysis_id for a in added]
        keys = [d.descriptive_id for d in res.descriptives if d.analysis_id in ids]
        keys += [c.comparison_id for c in res.comparisons if c.analysis_id in ids]
        # What the record says of each: the rows it read and whether the results on the sealed
        # rows had been read by then. Told only as "after the plan was locked", the true "after
        # the sealed rows were read" had no premise, and the last check weakened it twice
        # (merged run 2).
        by_method: dict[str, list[str]] = {}
        for a in added:
            by_method.setdefault(a.method.rstrip("."), []).append(a.analysis_id)
        made = "; ".join(f"{', '.join(x)}: {method}" for method, x in by_method.items())
        what = (
            f"{ids[0]} was added after the lock ({added[0].reason}; {made}): report it as "
            "exploratory, and where it was added after results were read, say so"
        )
        out.append(
            Obligation(f"added-{ids[0]}", "added_analysis", what, "results", [keys] if keys else [])
        )
    for check in res.checks:
        if check.status != "violated":
            continue
        # The robustness comparisons of the analysis: what the result reads where the assumption
        # fails. The number the check measured is its own group, so a sentence never cites a
        # comparison's estimate as that number.
        keys = [
            c.comparison_id
            for c in res.comparisons
            if c.analysis_id == check.analysis_id and c.role == "robustness"
        ]
        measured = f"{check.check_id}.value"
        groups = ([[measured]] if measured in ledger else []) + ([keys] if keys else [])
        out.append(
            Obligation(
                f"check-{check.check_id}",
                "violated_assumption",
                f"The assumption “{check.assumption}” does not hold for "
                f"{check.analysis_id}: {check.evidence}"
                + (f"; its measured value is {{{{{measured}}}}}" if measured in ledger else ""),
                "results",
                groups,
            )
        )
    out += skill_obligations(pkg, ledger) if studies.several(pkg) else []
    readings = flag_readings(pkg)
    for flag in res.flags:
        keys = [k for k in flag.affected_ids if k in ledger]
        # What the flag measured is said as found; what it reads into that, only as possible.
        seen, read = readings.get(flag.flag_id, (flag.rationale, ""))
        what = f"{flag.severity}: {seen}" + (
            f"; this may mean that {read}, which nothing measured: say it as a possibility"
            if read
            else ""
        )
        out.append(
            Obligation(
                f"flag-{flag.flag_id}",
                "flag",
                what,
                "limitations",
                [keys] if keys else [],
            )
        )
    for f in res.failures:
        out.append(
            Obligation(
                f"failure-{f.failure_id}",
                "failure",
                f"run {f.run_id} {f.category}: {f.detail} ({f.handling.replace('_', ' ')})",
                "results",
            )
        )
    deviations = [d.deviation_id for d in pkg.protocol.deviations]
    kept = [
        (i, condition)
        for i, condition in enumerate(pkg.quality.assurance.conditions, start=1)
        # a condition about a deviation is reported with the deviation itself
        if not any(re.search(rf"\b{re.escape(d)}\b", condition) for d in deviations)
    ]
    for oid, condition in grouped_conditions(kept, analysed_columns(pkg)):
        out.append(Obligation(oid, "condition", condition, "limitations"))
    scope = question_scope(pkg, question)
    if scope is not None:
        out.append(scope)
    if studies.several(pkg):
        out += [
            Obligation(
                "studies-apart",
                "condition",
                f"The {len(pkg.studies)} studies differ in population, size, predictors and "
                "outcome at once, and no analysis compares one with another: a difference between "
                "their results cannot be put down to any one of these",
                "limitations",
            ),
            Obligation(
                "studies-chosen",
                "condition",
                "The studies were brought into one paper after the results of each were known, so "
                "together they are no planned replication",
                "limitations",
            ),
        ]
    # what the dataset and design stages recorded of the data, with its state: a fact the
    # researcher confirmed is stated as fact, one only proposed or never said is a limit
    stated = pkg.provenance.data_status
    for i, s in enumerate(stated, start=1):
        if s.state in ("proposed", "unknown"):
            who = (
                f"proposed by the {s.said_by}" if s.state == "proposed" else "not stated by anyone"
            )
            value = f" ({s.value})" if s.value else ""
            out.append(
                Obligation(
                    f"data-status-{i}",
                    "missing_item",
                    f"Data status: the {s.subject} of {s.scope}{value} is {who}, not confirmed "
                    "by the researcher",
                    "limitations",
                )
            )
    # Units the exclusion rule left out bound the population the results describe: the model
    # was tested on the units kept, and a use reaches the units excluded as well.
    rule = (pkg.protocol.specification.exclusion_rule or "").strip().rstrip(".")
    left_out = [d for d in pkg.provenance.data if 0 < d.facts.get("analysed", d.rows) < d.rows]
    if rule and left_out:
        out.append(
            Obligation(
                "exclusion",
                "condition",
                f"The analysis keeps only the units its exclusion rule leaves (“{rule}”), so its "
                "results describe those units, not the ones excluded",
                "limitations",
            )
        )
    overlap = split_overlap(pkg)
    if overlap:
        out.append(Obligation("split-overlap", "overlap", overlap, "limitations"))
    for i, item in enumerate(pkg.quality.validation.missing_items, start=1):
        if stated and item.required_by == "provenance.data":
            continue  # the data status above says it, with its state
        out.append(
            Obligation(
                f"missing-{i}",
                "missing_item",
                f"Missing: {item.item} (needed by {item.required_by})",
                "limitations",
            )
        )
    out += reader_obligations(pkg, ledger, judgements)
    return out


#: A split method whose test sets do not overlap: folds, or periods in time order.
DISJOINT_SPLITS = re.compile(
    r"\b(?:fold|folds|rolling|origin|month|year|week|day|period|later|earlier|chronolog\w*|"
    r"time|temporal|cohort)\b",
    re.I,
)
#: An interval taken within each split and averaged over the splits.
WITHIN_SPLITS = re.compile(r"\bwithin each split\b.*\baverag\w* over\b", re.I)


def split_overlap(pkg: ExperimentResultPackage) -> str:
    """What repeated random splits leave out of the intervals: each split draws its test set
    from the same units, so the test sets of different splits share units, while the planned
    comparisons' intervals resample within one split and are averaged over them. Only for
    several splits of one size that are neither folds nor periods, with intervals the record
    says are so taken."""
    splits = pkg.design.randomization.splits
    if len(splits) < 2 or len({(x.n_train, x.n_test) for x in splits}) != 1:
        return ""
    methods = [pkg.design.randomization.method or "", *(x.method or "" for x in splits)]
    if any(DISJOINT_SPLITS.search(m) for m in methods):
        return ""
    planned = [c for c in pkg.results.comparisons if c.role == "primary"]
    if not planned or not all(WITHIN_SPLITS.search(c.method or "") for c in planned):
        return ""
    units = pkg.protocol.specification.units
    unit = (units[0].name if units else "record").lower()
    return (
        f"Each split draws its test set from the same {unit}s, so the test sets of different "
        f"splits share {unit}s, while the intervals of the planned comparisons resample within "
        "one split and are averaged over the splits, so they do not account for that overlap."
    )


#: How far a recorded value may pass a bound the package states before the two disagree: run
#: metrics carry four decimals.
BOUND_TOLERANCE = 5e-4


def source_conflicts(pkg: ExperimentResultPackage) -> list[dict[str, str]]:
    """Values of the package that contradict each other: a run value above the ceiling the
    package states for its metric. Writing cannot tell which is right, so the paper never states
    either as settled; the experiment that made the package must resolve it."""
    ceiling = next((d for d in pkg.results.descriptives if d.descriptive_id == "ceiling"), None)
    if ceiling is None or ceiling.metric_id is None:
        return []
    return [
        {
            "kind": "source_data_conflict",
            "id": o.observation_id,
            "why": f"run {o.run_id} records {o.metric_id} {o.value:.4f}, above the ceiling "
            f"{ceiling.value:.4f} the package states ({ceiling.label}); the experiment must say "
            "which is right",
            "severity": "critical",
            "route": "author",
            "needs": "record",
            "owner": "experiment",
        }
        for o in pkg.results.observations
        if o.metric_id == ceiling.metric_id
        and o.value is not None
        and o.value > ceiling.value + BOUND_TOLERANCE
    ]


#: Where a flag's rationale turns from what the record measured to what it reads into it ("22% of
#: the flagged sat no test, so some flags come after …"): the clause after it is a reading.
READS_INTO = re.compile(
    r",?\s+(?:so|therefore|thus|hence|which means|meaning|suggesting|implying|indicating)\s+"
    r"(?:that\s+)?",
    re.I,
)


#: The flags that measure nothing, by the words that open them: a preparation step that cites no
#: evidence (the data stage's handoff: the choice, its reason and what was not chosen), and the
#: researcher's answers to the ethics check (what the paper must say of its use), which a record of
#: several studies opens with the study's name ("Adult Income: The researcher's answers …").
NO_MEASURE = re.compile(
    r"\brests on an assumption, not on evidence\b"
    r"|(?:^|:\s)The researcher's answers to the ethics check\b",
    re.I,
)


def flag_readings(pkg) -> dict[str, tuple[str, str]]:
    """Each flag of the record whose rationale reads something into what was measured: (what
    was measured, what it is read as), by flag id. A flag that measured nothing (``NO_MEASURE``)
    holds no reading: its "so" opens a reason (I16: the reason for dropping one column refused
    sentences about training the models)."""
    out = {}
    for f in getattr(getattr(pkg, "results", None), "flags", None) or []:
        if NO_MEASURE.search(f.rationale or ""):
            continue
        parts = READS_INTO.split(f.rationale or "", maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            out[f.flag_id] = (parts[0].strip(), parts[1].strip().rstrip("."))
    return out


def rationales_of(artifact: HypothesesArtifact) -> dict[str, str]:
    """One rationale for each number a hypothesis relies on, with where it comes from: a reason
    the authors gave for a chosen number, what computed a calculated one, the card behind a
    sourced one."""
    out = {}
    for h in artifact.hypotheses:
        for n, q in enumerate(h.quantities, start=1):
            value = q.value + ("" if not q.unit else q.unit if q.unit == "%" else f" {q.unit}")
            why = {
                "chosen": f"chosen because {q.why}",
                "calculated": f"calculated from {q.ref}",
                "source": f"taken from {q.ref}",
            }[q.provenance]
            out[f"rationale-{h.id}-{n}"] = f"{h.id} uses a {q.name} of {value}, {why}."
    return out


def reader_obligations(
    pkg: ExperimentResultPackage, ledger: dict[str, Entry], judgements: list[Judgement]
) -> list[Obligation]:
    """What a reader needs beside the main result to weigh it: what the difference means in
    cases, the base rate, how far the compared treatments moved across splits, and their
    calibration when the record measures it."""
    out: list[Obligation] = []
    main = next((j for j in judgements if j.priority == "primary" and j.comparison_ids), None)
    if main:
        cid = main.comparison_ids[0]
        if f"{cid}.cases" in ledger:
            bounds = [k for k in (f"{cid}.cases.lo", f"{cid}.cases.hi") if k in ledger]
            out.append(
                Obligation(
                    f"practical-{cid}",
                    "practical",
                    f"say what {cid} means in cases found per test set, with its range",
                    "results",
                    [[f"{cid}.cases"], *([bounds] if bounds else [])],
                )
            )
    rate = [
        k
        for k, e in ledger.items()
        if e.kind == "share"
        and k.endswith("_rate")
        and any(k.startswith(f"{d.data_id}.") for d in pkg.provenance.data)
    ]
    if rate:
        out.append(
            Obligation(
                "base-rate",
                "base_rate",
                "state the base rate beside the primary metric where the results first report it",
                "results",
                [rate],
            )
        )
    spread = sorted({k.rsplit(".", 1)[0] for k in ledger if k.startswith("spread-")})
    proposed = [
        t.treatment_id for t in pkg.protocol.specification.treatments if t.role == "proposed"
    ]
    for tid in proposed:
        if f"spread-{tid}" in spread:
            out.append(
                Obligation(
                    f"spread-{tid}",
                    "spread",
                    f"say how far {tid} moved across the splits (its lowest and highest run)",
                    "results",
                    [[f"spread-{tid}.min"], [f"spread-{tid}.max"]],
                )
            )
    calibration = [m for m in pkg.protocol.specification.metrics if "brier" in m.metric_id.lower()]
    for m in calibration:
        keys = [k for tid in proposed for k in (f"mean-{tid}-{m.metric_id}",) if k in ledger]
        if keys:
            out.append(
                Obligation(
                    f"calibration-{m.metric_id}",
                    "calibration",
                    f"report the calibration of the proposed model ({m.name})",
                    "results",
                    [keys],
                )
            )
    return out


def positives_of(unit: str, split) -> tuple[str, int] | None:
    """For a metric that is a share of some cases ("share of dropouts"), the fact of a split that
    counts those cases in its test set ("test_dropouts")."""
    m = re.match(r"share of (?:all )?(\w+)", unit)
    if not m:
        return None
    name = f"test_{m[1]}"
    value = split.facts.get(name)
    return (name, value) if isinstance(value, int) else None


def derived_entries(
    ledger: dict[str, Entry], pkg: ExperimentResultPackage, judgements: list[Judgement]
) -> list[str]:
    """Values code derives for the reader, each with its formula and inputs: what the main
    difference means in cases found, and how far each compared treatment moved across the
    splits. Returns the keys of the main difference's practical meaning."""
    spec = pkg.protocol.specification
    metric = next((m for m in spec.metrics if m.primary), None)
    splits = pkg.design.randomization.splits
    out: list[str] = []
    main = next((j for j in judgements if j.priority == "primary" and j.comparison_ids), None)
    # what a difference means in cases is counted on one set of rows: several studies have several
    if metric and splits and main and not studies.several(pkg):
        cid = main.comparison_ids[0]
        found = positives_of(metric.unit, splits[0])
        same = found and all(s.facts.get(found[0]) == found[1] for s in splits)
        comparison = next((c for c in pkg.results.comparisons if c.comparison_id == cid), None)
        if found and same and comparison is not None and cid in ledger:
            name, positives = found
            noun = name.removeprefix("test_")
            for key, value, src, end in (
                (f"{cid}.cases", comparison.estimate, cid, ""),
                (f"{cid}.cases.lo", comparison.ci_low, f"{cid}.lo", ", low end"),
                (f"{cid}.cases.hi", comparison.ci_high, f"{cid}.hi", ", high end"),
            ):
                if value is None:
                    continue
                fact = f"{splits[0].split_id}.{name}"
                _add(
                    ledger,
                    Entry(
                        key,
                        round(value * positives),
                        "count",
                        f"{noun} more found in a {part_words(splits[0])[1]} set of "
                        f"{splits[0].n_test} for "
                        f"{comparison.label}{end}",
                        cid,
                        noun=f"more {noun}",
                        formula=f"{src} × {fact}",
                        inputs=(src, fact),
                    ),
                )
                out.append(key)
    for letter, tid, mine, floor in studies.skills(pkg):
        treatment = next(t for t in spec.treatments if t.treatment_id == tid)
        _add(
            ledger,
            Entry(
                studies.SKILL.format(tid, letter),
                1 - mine.value / floor.value,
                "number",
                f"skill score of {treatment.name} on the sealed rows in "
                f"{studies.name_of(pkg, letter)}: 1 minus its {metric.name} over that of the "
                "constant prediction; computed after the results were known, it decides nothing",
                mine.observation_id,
                formula=f"1 − {mine.observation_id} / {floor.observation_id}",
                inputs=(mine.observation_id, floor.observation_id),
            ),
        )
    # the runs of several studies scored different data: their lowest and highest are no spread
    if metric and not studies.several(pkg):
        job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
        of_run = {r.run_id: job.get(r.job_id) for r in pkg.execution.runs}
        for t in spec.treatments:
            if t.role not in COMPARED:
                continue
            obs = [
                o
                for o in pkg.results.observations
                if o.metric_id == metric.metric_id
                and of_run.get(o.run_id) == t.treatment_id
                and o.value is not None
            ]
            if len(obs) < 2:
                continue
            values = [o.value for o in obs]
            ids = tuple(o.observation_id for o in obs)
            for end, value in (("min", min(values)), ("max", max(values))):
                _add(
                    ledger,
                    Entry(
                        f"spread-{t.treatment_id}.{end}",
                        value,
                        "number",
                        f"{'lowest' if end == 'min' else 'highest'} {metric.name} of "
                        f"{t.treatment_id} over its {len(values)} runs",
                        t.treatment_id,
                        formula=end,
                        inputs=ids,
                    ),
                )
    return out


def build_evidence(
    pkg: ExperimentResultPackage, question: dict[str, Any] | None = None
) -> Evidence:
    ledger = build_ledger(pkg)
    judgements, assumed = judge_hypotheses(pkg)
    derived_entries(ledger, pkg, judgements)
    for j in judgements:
        ledger[f"{j.hypothesis_id}.verdict"] = Entry(
            f"{j.hypothesis_id}.verdict",
            VERDICT_WORDS[j.verdict],
            "word",
            f"verdict of {j.hypothesis_id}",
            j.hypothesis_id,
        )
    obligations = build_obligations(pkg, ledger, judgements, question)
    return Evidence(pkg, ledger, judgements, obligations, assumed, question=dict(question or {}))
