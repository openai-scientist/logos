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

import re
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from logos_contract.artifacts import PartitionPart
from logos_contract.artifacts.experiment_result import (
    AnalysisPlan,
    Comparison,
    DecisionRule,
    Descriptive,
    ExperimentResultPackage,
)
from logos_contract.artifacts.hypothesis import HypothesesArtifact

from logos_writing.threat_reading import evalue_id, evalue_keys
from logos_writing.threat_signals import RECORD_KEY, study_facts

Verdict = Literal[
    "supported", "not_shown", "contradicted", "equivalent", "trivial", "deferred", "untested"
]
Kind = Literal["number", "estimate", "interval", "bound", "count", "share", "word"]
#: The words a count is printed with when nothing better names its unit.
RECORDS = "records"

#: The verdicts a test can reach; deferred and untested hypotheses were never tested.
TESTED = ("supported", "not_shown", "contradicted", "equivalent", "trivial")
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
    "deferred": "deferred",
    "untested": "not tested",
}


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
    #: The producer's assessment of how far the claim stands beside the verdict ("inconclusive"
    #: when one computation alone stands behind the estimate), with its reason; "" when none.
    claim: str = ""
    claim_reason: str = ""

    @property
    def withheld(self) -> bool:
        """The decision rule reached a verdict, but the producer withholds the claim."""
        return self.claim in WITHHELD_CLAIMS and self.verdict in TESTED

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
        if self.claim:
            found["claim"] = self.claim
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


def fmt(value: float) -> str:
    return f"{value:.3f}".replace("-", "−")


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
) -> None:
    _add(ledger, Entry(prefix, estimate, "estimate", label, source))
    if lo is None or hi is None:
        return
    width = level_words(level) if level else "the"
    _add(ledger, Entry(f"{prefix}.lo", lo, "bound", f"{label}, low end", source))
    _add(ledger, Entry(f"{prefix}.hi", hi, "bound", f"{label}, high end", source))
    _add(
        ledger, Entry(f"{prefix}.ci", (lo, hi), "interval", f"{width} interval of {label}", source)
    )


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
        if d.n is not None:
            # A count taken over the runs of several splits is a total over their test sets,
            # never the size of one: "720 flagged dropouts across the 5 test sets".
            noun = noun_of_unit(d.unit, d.label)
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
            assessment = row.assessment
            judgements.append(
                Judgement(
                    h.hypothesis_id,
                    h.statement,
                    h.priority,
                    row.verdict,
                    row.analysis_ids,
                    row.comparison_ids,
                    row.reason,
                    claim=assessment.value if assessment is not None else "",
                    claim_reason=assessment.reason if assessment is not None else "",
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


def required_verdicts(judgements: list[Judgement]) -> list[str]:
    """The hypotheses whose verdict the abstract and the conclusion state: every planned
    hypothesis the package tested, whatever its verdict, since leaving a failed main result out of
    them is the best documented kind of spin. Beyond :data:`MAX_NAMED_VERDICTS`, the primary
    ones; the rest are counted."""
    tested = [j for j in judgements if j.verdict in TESTED]
    if len(tested) > MAX_NAMED_VERDICTS:
        tested = [j for j in tested if j.priority == "primary"]
    return [j.hypothesis_id for j in tested]


#: Where a condition of the record names one column, by the words the stages word it with.
CONDITION_COLUMN = (
    re.compile(r"each level of (?P<col>.+?)\s*$"),
    re.compile(r"reports a problem with (?P<col>.+?)\s*$"),
    re.compile(r"events per parameter of (?P<col>.+?) and its covariates"),
    re.compile(r"^(?P<col>.+?) holds whole numbers"),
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
    from logos_writing.question_reading import answering, unanswered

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
    asked = "; ".join(f"“{k['words']}”" for k in missing)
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
        claim = f"{j.hypothesis_id}.claim"
        if j.withheld:
            # the verdict of the rule never travels alone when the claim is withheld
            groups.append([claim])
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
                + (f", and that its claim stays {j.claim}" if j.withheld else ""),
                "results",
                groups,
            )
        )
        if j.withheld:
            out.append(
                Obligation(
                    f"claim-{j.hypothesis_id}",
                    "withheld_claim",
                    f"By its decision rule, {j.hypothesis_id} was {{{{{key}}}}}, but its claim "
                    f"stays {{{{{claim}}}}}, for the reason the record gives: "
                    f"{_lower_first(j.claim_reason.rstrip('.'))}.",
                    "limitations",
                    [[claim]],
                )
            )
    required = required_verdicts(judgements)
    if required:
        tested = sum(j.verdict in TESTED for j in judgements)
        rest = tested - len(required)
        out.append(
            Obligation(
                "verdicts",
                "verdicts",
                f"state the verdict of {', '.join(required)}, whatever it is"
                + (f"; count the other {rest} together by verdict" if rest else ""),
                "conclusion",
                [[f"{h}.verdict"] for h in required],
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
    for a in res.added_analyses:
        keys = [d.descriptive_id for d in res.descriptives if d.analysis_id == a.analysis_id]
        keys += [c.comparison_id for c in res.comparisons if c.analysis_id == a.analysis_id]
        out.append(
            Obligation(
                f"added-{a.analysis_id}",
                "added_analysis",
                f"{a.analysis_id} was added after the lock ({a.reason}): report it as exploratory",
                "results",
                [keys] if keys else [],
            )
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


def flag_readings(pkg) -> dict[str, tuple[str, str]]:
    """Each flag of the record whose rationale reads something into what was measured: (what
    was measured, what it is read as), by flag id."""
    out = {}
    for f in getattr(getattr(pkg, "results", None), "flags", None) or []:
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
    if metric and splits and main:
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
    if metric:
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
        if j.claim:
            ledger[f"{j.hypothesis_id}.claim"] = Entry(
                f"{j.hypothesis_id}.claim",
                j.claim,
                "word",
                f"assessment of the claim of {j.hypothesis_id}, beside its verdict",
                j.hypothesis_id,
            )
    obligations = build_obligations(pkg, ledger, judgements, question)
    return Evidence(pkg, ledger, judgements, obligations, assumed, question=dict(question or {}))
