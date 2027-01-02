"""The standard report frame for data science on tabular data, and the rules that read a record
against it.

The frame is the same for every study: 14 parts, 51 fields, each naming the checklist items that
ask for it (REFORMS, secondary-data preregistration, the NeurIPS checklist, Datasheets for
Datasets, PRISMA 2020, CONSORT 2010, the record contract). A record fills it: a value per field
and a profile of the study's design. The status of each field and the claim ceiling are never
typed by hand; :func:`check_record` derives them from the rules, so two studies of the same kind
are held to the same standard. The web app holds the same frame and rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from logos_contract.artifacts.experiment_result import ExperimentResultPackage
from pydantic import BaseModel

from logos_writing.studies import several
from logos_writing.tokens import UNRESOLVED_OPEN

Level = Literal["must", "should", "may"]
Strength = Literal["none", "suggest", "indicate", "show"]
STRENGTHS: list[Strength] = ["none", "suggest", "indicate", "show"]


@dataclass(frozen=True)
class FrameField:
    id: str
    label: str
    level: Level
    std: tuple[str, ...]
    to: str  # what the field becomes in the paper
    results: bool = False  # only a study with results can fill it
    predictive: bool = False  # only a predictive model has it
    na_ok: bool = False  # may be not applicable in any study, with a reason


def _f(id_: str, label: str, level: Level, std: list[str], to: str, **flags: bool) -> FrameField:
    return FrameField(id_, label, level, tuple(std), to, **flags)


FRAME: list[tuple[str, str, list[FrameField]]] = [
    (
        "A",
        "Manifest",
        [
            _f("A.1", "Owner and team", "must", ["RRP"], "Governance"),
            _f("A.2", "Licence of the record", "must", ["NI 12"], "Governance"),
            _f("A.3", "Contract and file hashes", "must", ["RRP"], "Governance"),
        ],
    ),
    (
        "B",
        "Plan, locked before the runs",
        [
            _f("B.1", "Background sources", "should", [], "BACKGROUND"),
            _f("B.2", "Gap and its search strategy", "must", ["PR 6-7"], "GAP"),
            _f("B.3", "Research question and objective", "must", ["SD Q3"], "RQ · OBJECTIVE"),
            _f("B.4", "Hypotheses, direction and priority", "must", ["SD Q4"], "HYPOTHESIS"),
            _f(
                "B.5",
                "Population the claims are about",
                "must",
                ["RF 1a-1b"],
                "Scope of every claim",
            ),
            _f("B.6", "Why a model, and the kind of claim", "must", ["RF 1c"], "Claim ceiling"),
            _f("B.7", "Measure", "must", ["SD Q12"], "WARRANT"),
            _f("B.8", "Conditions compared", "must", ["SD Q11"], "METHOD"),
            _f("B.9", "Analysis plan", "must", ["SD Q19", "SD Q22", "NI 7"], "METHOD"),
            _f("B.10", "Exclusion rule", "must", ["SD Q13", "RF 4a"], "METHOD"),
            _f(
                "B.11",
                "Sample size and power",
                "should",
                ["SD Q20-21"],
                "Qualifier for null results",
            ),
            _f("B.12", "Assumptions", "should", ["NI 2", "SD Q23"], "ASSUMPTION"),
            _f(
                "B.13",
                "What the team knew of the data before the lock",
                "must",
                ["SD Q17-18"],
                "Confirmatory status",
            ),
        ],
    ),
    (
        "C",
        "Data",
        [
            _f(
                "C.1",
                "Dataset, version, splits, clusters",
                "must",
                ["RF 2a", "SD Q5-7"],
                "Scope of every claim",
            ),
            _f(
                "C.2",
                "Source and how it was collected",
                "must",
                ["RF 3a", "SD Q9-10", "DS Collection"],
                "METHOD",
            ),
            _f(
                "C.3",
                "Sampling frame, and why it stands for the population",
                "must",
                ["RF 3b-3c", "RF 3g"],
                "Scope · LIMITATION",
            ),
            _f("C.4", "Outcome: definition and distribution", "must", ["RF 3d-3e"], "WARRANT"),
            _f(
                "C.5",
                "Missing, impossible or corrupt values",
                "must",
                ["RF 3f", "RF 4b", "SD Q14-15"],
                "METHOD",
            ),
            _f("C.6", "Every step from raw data to model input", "must", ["RF 4c"], "METHOD"),
            _f("C.7", "Personal or sensitive data", "must", ["DS Composition"], "-"),
            _f("C.8", "Data made by people", "must", ["NI 14-15"], "-", na_ok=True),
        ],
    ),
    (
        "D",
        "Models and setup",
        [
            _f(
                "D.1",
                "Models and baselines, and why these",
                "must",
                ["RF 5a-5b", "RF 5f"],
                "METHOD",
            ),
            _f("D.2", "How the models are evaluated", "must", ["RF 5c"], "METHOD", predictive=True),
            _f(
                "D.3",
                "Hyperparameters, and how the reported model was chosen",
                "must",
                ["RF 5d-5e", "NI 6"],
                "METHOD",
                predictive=True,
            ),
            _f("D.4", "Seeds and runs", "should", ["NI 7"], "Qualifier"),
            _f("D.5", "Compute and time per run", "should", ["RF 2c", "NI 8"], "Qualifier"),
            _f(
                "D.6",
                "Code and a script that reproduces the results",
                "must",
                ["RF 2b", "RF 2d-2e", "NI 5"],
                "Reproducibility statement",
            ),
        ],
    ),
    (
        "E",
        "Data leakage",
        [
            _f(
                "E.1",
                "Only training data shapes the model",
                "must",
                ["RF 6a"],
                "METHOD",
                predictive=True,
            ),
            _f(
                "E.2",
                "Dependencies and duplicates across units",
                "must",
                ["RF 6b"],
                "Qualifier · LIMITATION",
            ),
            _f(
                "E.3",
                "Every input is fair for the task",
                "must",
                ["RF 6c"],
                "METHOD",
                predictive=True,
            ),
        ],
    ),
    (
        "F",
        "Runs and results",
        [
            _f("F.1", "A trace per run", "must", ["NI 4"], "Recomputation", results=True),
            _f(
                "F.2",
                "Machine-readable results",
                "must",
                ["NI 4"],
                "FINDING · evidence",
                results=True,
            ),
        ],
    ),
    (
        "G",
        "Analyses",
        [
            _f("G.1", "Confirmatory analyses", "must", ["SD Q19"], "FINDING", results=True),
            _f(
                "G.2",
                "Exploratory analyses",
                "must",
                ["SD Q25"],
                "Exploratory note only",
                results=True,
            ),
            _f("G.3", "Metrics, and why they fit the task", "must", ["RF 7a"], "WARRANT"),
            _f(
                "G.4",
                "Uncertainty and statistical tests",
                "must",
                ["RF 7b-7c", "NI 7"],
                "Qualifier",
                results=True,
            ),
        ],
    ),
    (
        "H",
        "Deviations",
        [
            _f(
                "H.1",
                "Deviations from the plan",
                "must",
                ["CON 3b", "CON 6b"],
                "Rebuttal · scope",
                results=True,
            ),
        ],
    ),
    (
        "I",
        "Interpretation",
        [
            _f(
                "I.1",
                "Observations kept apart from readings",
                "should",
                [],
                "Debate grounds",
                results=True,
            ),
            _f(
                "I.2",
                "Proposed conclusion and implications",
                "should",
                [],
                "CONCLUSION · IMPLICATION",
                results=True,
            ),
        ],
    ),
    (
        "J",
        "Known limits",
        [
            _f("J.1", "Limitations and threats", "must", ["NI 2"], "LIMITATION"),
            _f(
                "J.2",
                "Where the findings should and should not hold",
                "must",
                ["RF 8a-8b"],
                "Scope · LIMITATION",
            ),
            _f("J.3", "Risks and wider impact", "should", ["NI 10"], "Impact statement"),
        ],
    ),
    (
        "K",
        "Literature",
        [
            _f("K.1", "Bibliography with identifiers", "must", ["NI 12"], "Citations"),
            _f("K.2", "Reading notes with spans", "should", [], "BACKGROUND · debate grounds"),
            _f("K.3", "Permission per source", "must", ["NI 12"], "Cite-only limit"),
        ],
    ),
    (
        "L",
        "Figures and tables",
        [
            _f("L.1", "Data behind each figure", "must", ["RRP"], "Figures", results=True),
        ],
    ),
    ("M", "Writing target", [_f("M.1", "Journal and article type", "may", [], "Journal merge")]),
    (
        "N",
        "AI use",
        [
            _f("N.1", "How AI was used in the research", "must", ["NI 16"], "AI-use statement"),
        ],
    ),
]
FIELDS: list[FrameField] = [f for _, _, fields in FRAME for f in fields]
FIELD = {f.id: f for f in FIELDS}
#: A value that says the record does not hold the information: present, but partial.
NOT_STATED = re.compile(r"^\s*not stated\b", re.I)


def lacks(value: str) -> bool:
    """The value says the record does not hold the information, or holds a mark that could not
    be traced to the record: present, but partial."""
    return bool(NOT_STATED.match(value)) or UNRESOLVED_OPEN in value


class StudyProfile(BaseModel):
    task: Literal["classification", "regression", "estimation"]
    claim: Literal["predictive", "descriptive", "explanatory", "association", "causal"]
    design: Literal["observational", "experiment"]
    phase: Literal["proposal", "results"]
    time: bool  # the data have an order in time a model could exploit
    groups: str | None  # the group units are nested in, or None
    split: Literal["random", "time", "group", "none"]
    #: The split keeps each group whole as well (a later block "with every col0 on one side"):
    #: one label cannot say both a time split and a grouped one.
    split_grouped: bool = False
    uncertainty: Literal["unit", "group"]  # the unit an interval resamples
    metric: Literal["ranking", "classification", "regression", "estimate"]
    plan: Literal["before", "after"]  # locked before or after the outcome data were analysed
    sites: int  # sites or datasets the findings were seen in
    tests: Literal["intervals", "p-values"]
    deviations: int
    cite_only: int  # sources the paper may cite but not quote


class Rule(BaseModel):
    field: str
    status: Literal["warn", "bad"]
    code: str
    text: str


class Ceiling(BaseModel):
    """The strongest verb a finding may take, and what may never be claimed."""

    strength: Strength
    causes: Literal["never", "allowed"]
    significant: Literal["never", "with its test"]
    confirmatory: bool


class FrameCheck(BaseModel):
    status: dict[str, Literal["ok", "warn", "bad", "na", "partial"]]
    findings: list[Rule]
    ceiling: Ceiling
    blocked: bool


METRIC_OF = {
    "classification": ["ranking", "classification"],
    "regression": ["regression"],
    "estimation": ["estimate"],
}


def check_record(values: dict[str, str], na: dict[str, str], p: StudyProfile) -> FrameCheck:
    """``values``: the text of each field; ``na``: fields marked not applicable, with the reason."""
    status: dict[str, str] = {}
    findings: list[Rule] = []

    def flag(field_id: str, s: Literal["warn", "bad"], code: str, text: str) -> None:
        findings.append(Rule(field=field_id, status=s, code=code, text=text))
        if status.get(field_id) != "bad":
            status[field_id] = s

    for f in FIELDS:
        proposal_only = f.results and p.phase == "proposal"
        na_allowed = f.na_ok or proposal_only or (f.predictive and p.claim != "predictive")
        value = (values.get(f.id) or "").strip()
        if proposal_only and value and f.id not in na:
            flag(f.id, "bad", "results-in-proposal", "A proposal has no results; this stays empty.")
            continue
        if f.id in na:
            if na_allowed:
                status[f.id] = "na"
            else:
                flag(
                    f.id, "bad", "na-not-allowed", "This field applies to every study of this kind."
                )
            continue
        if value:
            status[f.id] = "partial" if lacks(value) else "ok"
        elif proposal_only or f.level == "may":
            status[f.id] = "na"
        elif f.level == "must":
            flag(f.id, "bad", "missing", "A must field is empty.")
        else:
            flag(f.id, "warn", "missing-should", "A should field is empty.")

    def applies(field_id: str) -> bool:
        return status.get(field_id) != "na"

    if p.time and p.claim == "predictive" and p.split != "time" and applies("D.2"):
        # The package names no column that orders the units in time, so whether a later-cohort
        # split was possible is not known: the split bounds the claims instead of blocking them.
        flag(
            "D.2",
            "warn",
            "time-split",
            "The data span several years, but the test set is not later than the training set: "
            "the findings hold within these splits and do not show performance in later periods.",
        )
    if p.groups:
        if p.split != "group" and p.uncertainty != "group":
            flag(
                "E.2",
                "bad",
                "groups-ignored",
                f"Units share a {p.groups}, but neither the split nor the intervals respect it.",
            )
        elif p.claim == "predictive" and p.split != "group" and not p.split_grouped:
            flag(
                "E.2",
                "warn",
                "groups-checked",
                f"Units share a {p.groups}; the split does not group by it, and an interval "
                "resamples by it.",
            )
    if p.metric not in METRIC_OF[p.task]:
        flag("G.3", "bad", "metric-task", f"A {p.metric} measure does not fit a {p.task} task.")
    if p.claim == "causal" and p.design != "experiment":
        flag(
            "B.6",
            "bad",
            "causal-claim",
            "A causal claim needs an experiment or a stated identification strategy.",
        )
    if p.plan == "after":
        flag(
            "B.4",
            "warn",
            "plan-after-data",
            "The plan was locked after the data were analysed: nothing is confirmatory.",
        )
        flag("G.1", "warn", "plan-after-data", "Planned analyses become exploratory.")
    if p.deviations > 0:
        flag(
            "H.1",
            "warn",
            "deviation",
            f"{p.deviations} declared deviation(s) qualify the findings.",
        )
    if p.cite_only > 0:
        flag("K.3", "warn", "cite-only", f"{p.cite_only} source(s) may be cited but not quoted.")

    blocked = any(r.status == "bad" for r in findings)
    strength: Strength = "show" if p.sites > 1 else "indicate"
    if p.plan == "after":
        strength = "suggest"
    if p.phase == "proposal" or blocked:
        strength = "none"
    return FrameCheck(
        status=status,  # type: ignore[arg-type]
        findings=findings,
        blocked=blocked,
        ceiling=Ceiling(
            strength=strength,
            causes="allowed" if p.claim == "causal" and p.design == "experiment" else "never",
            significant="with its test" if p.tests == "p-values" else "never",
            confirmatory=p.plan == "before" and p.phase == "results" and not blocked,
        ),
    )


def present_and_partial(fields: list[dict]) -> tuple[int, int]:
    """The data report fields that state a value, and those whose value says the record lacks it.
    A warning qualifies a stated value, so it counts as present (an empty should field warns too,
    and is not); a partial is never counted as present."""
    stated = [
        f["value"]
        for f in fields
        if f["status"] in ("ok", "warn", "partial") and f["value"].strip()
    ]
    partial = sum(lacks(v) for v in stated)
    return len(stated) - partial, partial


# ---------- the profile, from the package ----------
#: The kind of measure and of task each family of the bank's metric entries is. An entry that
#: supports an inferential claim (a coefficient of a model) is an estimate, whatever its family.
FAMILY_KIND = {
    "ranking_retrieval": ("ranking", "classification"),
    "classification": ("classification", "classification"),
    "calibration_uncertainty": ("classification", "classification"),
    "regression": ("regression", "regression"),
}


def metric_kind(metric, entries: list[dict]) -> tuple[str, str, str]:
    """The kind of measure and of task of a protocol metric, read from the bank entry its name
    matches, with why; an estimate when no entry matches."""
    from logos_writing.comparability import metric_ref

    ref = metric_ref(metric.name, entries)
    entry = next((e for e in entries if e.get("id") == ref.entry_id), None)
    if entry is None:
        return "estimate", "estimation", f"no metric entry of the bank names {metric.name}"
    family = entry.get("family", "")
    kind, task = FAMILY_KIND.get(family, ("estimate", "estimation"))
    if entry.get("maxClaim") == "inferential":
        kind, task = "estimate", "estimation"
    return kind, task, f"the bank's entry {entry['id']} ({family}) is {metric.name}"


@dataclass
class Derived:
    """The profile facts code reads from the package, and the ones only a reader can judge."""

    facts: dict[str, object] = field(default_factory=dict)
    why: dict[str, str] = field(default_factory=dict)


#: Two years in a span ("2008/09–2018/19", "2015-2020").
YEAR_SPAN = re.compile(r"\b((?:19|20)\d\d)\b.*?[–-].*?\b((?:19|20)\d\d)\b")
#: The data-report warnings that bound the paper's claims: each becomes a limitation.
BOUNDING = ("time-split", "groups-checked")


def spans_years(population: str) -> bool:
    """The population is stated over more than one year, so its units have an order in time."""
    m = YEAR_SPAN.search(population or "")
    return bool(m) and m[1] != m[2]


def split_kind(text: str) -> str:
    if re.search(r"time|temporal|rolling|chronolog|later", text):
        return "time"
    if re.search(r"group|leave[- ]one|cluster", text):
        return "group"
    return "random" if text else "none"


def derive_profile(
    pkg: ExperimentResultPackage, cite_only: int, metrics: list[dict] = ()
) -> Derived:
    """Every profile fact the package states. ``time`` is left out: whether the data carry an
    order in time is a judgement on the data, made at the data report with its reason."""
    spec = pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), spec.metrics[0])
    mid = primary.metric_id
    metric, task, kind_why = metric_kind(primary, list(metrics))
    methods = set(spec.classification.methods)
    design = "experiment" if methods & {"controlled_experiment", "online_ab"} else "observational"
    nested = next((u.nested_in for u in spec.units if u.nested_in), None)
    # Each seed has its own split, mostly by the same method: each method is named once.
    split_methods = [s.method.lower() for s in pkg.design.randomization.splits]
    split_text = "; ".join(dict.fromkeys(split_methods))
    # A record whose runs were split by a rule it names no split of (rolling origins of an
    # exploration, with no sealed part) is split by that rule: read as "none", I08's study of
    # contacts scored only after those the model learned on was warned its test set "is not later".
    split_text = split_text or (pkg.design.randomization.method or "").lower()
    split = split_kind(split_text)
    if several(pkg) and len({split_kind(m) for m in split_methods}) > 1:
        split = "random"  # what no study does of all of them is claimed of none
    # An interval respects the grouping when it resamples by the group: the planned interval
    # itself (whole days resampled together), or a robustness check of it (courses resampled).
    by_group = bool(nested) and any(
        nested.lower() in (c.method + " " + c.label).lower() for c in pkg.results.comparisons
    )
    lock = pkg.protocol.lock
    plan = "before" if lock and lock.frozen_at <= pkg.execution.started_at else "after"
    tests = (
        "p-values"
        if any("p_value" in (c.model_extra or {}) for c in pkg.results.comparisons)
        else "intervals"
    )
    facts: dict[str, object] = {
        "task": task,
        "claim": spec.claim_kind,
        "design": design,
        # a comparison of groups has results and no run of a model whose score is an observation
        "phase": "results" if pkg.results.observations or pkg.results.comparisons else "proposal",
        "groups": nested,
        "split": split,
        # A split by time that keeps each group on one side, as its method says (C01: "the last
        # 140 rows in arrival order …, with every col0 on one side" read as a split that "does
        # not group by it", a limitation the record contradicts).
        "split_grouped": bool(nested)
        and bool(re.search(rf"\b{re.escape(nested.lower())}\b", split_text)),
        "uncertainty": "group" if by_group else "unit",
        "metric": metric,
        "plan": plan,
        "sites": max(len(pkg.provenance.data), 1),
        "tests": tests,
        "deviations": len(pkg.protocol.deviations),
        "cite_only": cite_only,
    }
    why = {
        "task": f"the primary metric is {mid}: {kind_why}",
        "metric": f"the primary metric is {mid}: {kind_why}",
        "claim": "the protocol's claim kind",
        "design": f"the protocol's methods are {', '.join(sorted(methods)) or 'none'}",
        "groups": f"units are nested in {nested}" if nested else "no unit is nested",
        "split": f"the splits are “{split_text or 'none'}”",
        "uncertainty": (
            f"an interval resamples by {nested}" if by_group else "no interval resamples by a group"
        ),
        "plan": "the lock precedes the first run"
        if plan == "before"
        else "no lock, or the lock follows the first run",
        "sites": f"{len(pkg.provenance.data)} dataset(s)",
        "tests": tests,
        "deviations": f"{len(pkg.protocol.deviations)} declared",
        "cite_only": f"{cite_only} verified source(s) without a text to quote",
    }
    return Derived(facts, why)
