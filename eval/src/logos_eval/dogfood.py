"""Print the baseline table, counted from saved run folders.

    python -m logos_eval.dogfood RUNS_FOLDER [--json FILE]

A run folder is any folder under RUNS_FOLDER that holds ``events.jsonl`` and ``objects/*.json``. The
script reads them only: it calls no model, no network and writes nothing but the optional JSON. Each
row is a count over a total with its share, and the number of runs read is printed first. A run that
cannot be read is listed and never counted. A row whose number no saved field supports prints
"not measurable" with the reason; a row that only a bench can measure prints "measured by a bench".
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from logos_contract.handoff_dataset import (
    MEASURE_ASSUMED,
    NEAR_COPY,
    OUTSIDE_SCOPE,
    SCALE_SHIFT,
    UNIT_BREAK,
)

EVENTS_FILE = "events.jsonl"
OBJECTS_DIR = "objects"

# The smallest confirmation part the saved plans ask for is 786 rows and the reserve is 0.2 of the
# table, so a table of 786 / 0.8 (about 983) rows or more can be split; 1000 is the round number.
MIN_ROWS_TO_SPLIT = 1000

# The kind of a failed required step that the dataset stage knew before the plan was locked.
PRE_LOCK_MUST = "dataset_fitness"
# The label source that means a person confirmed the label.
PERSON_SOURCE = "researcher"
DIAGNOSTIC_FLAG = "bad_diagnostic"
# The failure codes with which the Platform ends a stage after it tried to heal it: each tells the
# researcher what to do, so the run ended and did not just stop.
ENDING_CODES = frozenset({"STAGE_INPUT_MISSING", "INPUT_ARTIFACT_MISSING"})
# The Platform event that closes one signal (handled, accepted or assumed).
SIGNAL_CLOSED = "signal.closed"
# The anomalies of a column that fail the dataset_fitness step of a hypothesis reading that column
# (the execution stage's own list), and the cause when the whole table is not fit.
COLUMN_ANOMALIES = (NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, OUTSIDE_SCOPE, MEASURE_ASSUMED)
NOT_TESTABLE = "descriptive_pair"
UNKNOWN_CAUSE = "unknown"
# Bundle robustness entries and verdict fields that carry a confounding or identification result.
IDENTIFICATION_ENTRY_KINDS = frozenset(
    {"confounding_evalue", "confounding_sensitivity", "identification"}
)
IDENTIFICATION_VERDICT_FIELDS = ("confounding_sensitivity", "evalue", "e_value", "identification")
# The item state a stage run reaches when the agent could not repair it and the researcher is asked.
NEEDS_YOU = "needs_you"
# The reason of an item that needs the researcher, sorted into a class by the first rule that
# matches (case-insensitive); a reason that matches none is ``other``, which the report counts.
REASON_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "external_source",
        re.compile(
            r"\b429\b|circuit.?breaker|rate.?limit|semantic.?scholar|http \d{3}|"
            r"source (outage|failed|unavailable)|timed? ?out|provider",
            re.I,
        ),
    ),
    (
        "missing_tool",
        re.compile(
            r"\bno (available |remaining |other )?tools?\b|\b(tools?|tool instructions) "
            r"(cannot|can't|does not|do not)|available tools? (cannot|can't)|"
            r"cannot (edit|rebuild|alter|change)",
            re.I,
        ),
    ),
    (
        "dead_end",
        re.compile(
            r"limit|ceiling|budget|exceed|refused|prohibited|forbidden|no further|"
            r"not repairable|cannot be repaired|would not repair|no column|no hypotheses|"
            r"no alternate|cannot be met|cannot (select|designate)",
            re.I,
        ),
    ),
)
OTHER_REASON = "other"
# How an agent task ends when it ran out of turns (``stopped`` of ``*.agent.done``).
STOPPED_BY_TURNS = "turns"
# The locked plan: a second delivered version of it in one run is a reopen.
LOCK_SCHEMA = "experiment_design.lock"


@dataclass
class Run:
    path: Path
    events: list[dict[str, Any]]
    objects: dict[str, Any]


@dataclass
class Row:
    key: str
    label: str
    count: int | None = None
    total: int | None = None
    note: str = ""
    value: str = ""

    @property
    def share(self) -> float | None:
        if self.count is None or not self.total:
            return None
        return self.count / self.total


@dataclass
class Report:
    runs_read: int
    unreadable: list[str] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    findings: list[Row] = field(default_factory=list)
    run_shares: list[dict[str, Any]] = field(default_factory=list)


def find_run_folders(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob(EVENTS_FILE) if (p.parent / OBJECTS_DIR).is_dir())


def load_run(folder: Path) -> Run:
    events: list[dict[str, Any]] = []
    for line in (folder / EVENTS_FILE).read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    objects: dict[str, Any] = {}
    for file in sorted((folder / OBJECTS_DIR).glob("*.json")):
        objects[file.name.split(".")[0] + "." + file.name.split(".")[1]] = json.loads(
            file.read_text(encoding="utf-8")
        )
    return Run(folder, events, objects)


def load_runs(root: Path) -> tuple[list[Run], list[str]]:
    runs: list[Run] = []
    unreadable: list[str] = []
    for folder in find_run_folders(root):
        try:
            runs.append(load_run(folder))
        except (OSError, ValueError) as error:
            unreadable.append(f"{folder}: {error}")
    return runs, unreadable


def snapshot(run: Run) -> Mapping[str, Any]:
    return run.objects.get("dataset.snapshot") or {}


def bundle(run: Run) -> Mapping[str, Any]:
    return run.objects.get("execution.bundle") or {}


def plan(run: Run) -> Mapping[str, Any]:
    return run.objects.get("experiment_design.plan") or {}


def split_of(run: Run) -> Mapping[str, Any]:
    return snapshot(run).get("split") or {}


def main_verdicts(run: Run) -> Iterator[Mapping[str, Any]]:
    for verdict in bundle(run).get("verdicts") or []:
        if str(verdict.get("experiment_id", "")).endswith("-main"):
            yield verdict


def decisions(run: Run) -> Iterator[Mapping[str, Any]]:
    for event in run.events:
        if event.get("type") == "decision.recorded":
            yield event.get("payload") or {}


def has_written_decision(run: Run) -> bool:
    """A person answered a gate with words of their own, which is what a recorded decision on a
    problem looks like in the saved events."""
    return any(
        str(p.get("text") or "").strip() for p in decisions(run) if p.get("action") == "answer_gate"
    )


def hypothesis_columns(run: Run, hypothesis_id: str) -> set[str]:
    """The columns the program of a plan hypothesis reads, a derived column through its sources."""
    hypotheses = plan(run).get("hypotheses") or []
    hypothesis = next((h for h in hypotheses if h.get("id") == hypothesis_id), {})
    program = hypothesis.get("program") or {}
    names = {
        *(program.get("exposure") or []),
        *(program.get("outcome") or []),
        *(program.get("covariates") or []),
    }
    for transform in program.get("transforms") or []:
        if transform.get("into") in names:
            names |= set(transform.get("variables") or [])
    return names


def claims_of(snap: dict[str, Any]) -> list[dict[str, Any]]:
    """The tier claim of each column of a snapshot's timeline. A column code left unplaced carries
    no claim: nobody stated a tier for it."""
    columns = ((snap.get("timeline") or {}).get("columns") or {}).values()
    return [c for c in columns if not (c.get("source") == "code" and c.get("status") == "unknown")]


def fitness_causes(run: Run, hypothesis_id: str) -> list[tuple[str, str]]:
    """The (anomaly kind, column) pairs behind a failed dataset_fitness step of one hypothesis.

    The failed step records only a reason text, so the causes are read where the execution stage
    reads them: a pair of the hypothesis that can only be described fails it (kind
    ``descriptive_pair``, no column); otherwise each finding of the snapshot that names a column of
    the hypothesis. A run whose snapshot and plan show none gives ``unknown``."""
    snap = snapshot(run)
    columns = hypothesis_columns(run, hypothesis_id)
    if any(
        p.get("claim_ceiling") == "descriptive" and {p.get("exposure"), p.get("outcome")} <= columns
        for p in snap.get("pair_fitness") or []
    ):
        return [(NOT_TESTABLE, "")]
    found: list[tuple[str, str]] = []
    for finding in snap.get("findings") or []:
        kind = finding.get("check_id")
        if kind not in COLUMN_ANOMALIES:
            continue
        named = finding.get("columns") or []
        scope = named[:1] if kind == UNIT_BREAK else named
        found += [(str(kind), str(c)) for c in scope if c in columns]
    return found or [(UNKNOWN_CAUSE, "")]


def failed_must_kinds(run: Run, hypothesis_id: str) -> list[str]:
    grade = (bundle(run).get("grade") or {}).get(hypothesis_id) or {}
    return [str(m.get("kind")) for m in grade.get("failed_musts") or []]


def has_claim_key(verdict: Mapping[str, Any]) -> bool:
    return bool(verdict.get("claim_key") or (verdict.get("not_fresh") or {}).get("claim_key"))


def rows_of(runs: Sequence[Run]) -> list[Row]:
    splittable = [r for r in runs if split_of(r).get("kind") is not None]
    none_large = [
        r
        for r in splittable
        if split_of(r)["kind"] == "none" and (split_of(r).get("n_rows") or 0) >= MIN_ROWS_TO_SPLIT
    ]
    labels: Counter[str] = Counter()
    for r in runs:
        for claim in claims_of(snapshot(r)):
            labels[str(claim.get("source") or "none")] += 1
    mains = [(r, v) for r in runs for v in main_verdicts(r)]
    lowered = [
        (r, v)
        for r, v in mains
        if PRE_LOCK_MUST in failed_must_kinds(r, str(v.get("hypothesis_id")))
    ]
    unanswered = [(r, v) for r, v in lowered if not has_written_decision(r)]
    by_source = ", ".join(f"{k} {n}" for k, n in sorted(labels.items())) or "no labels"
    return [
        Row(
            "split_none_large",
            f"runs with split none on a table of at least {MIN_ROWS_TO_SPLIT} rows",
            len(none_large),
            len(splittable),
            "split.kind and split.n_rows of dataset.snapshot; "
            "total is runs whose snapshot has a split kind",
        ),
        Row(
            "found_before_lock",
            "problems found before lock / all problems",
            None,
            None,
            "not measurable: grade, flags and diagnostics are written after the unseal and "
            "no field records when a problem was seen or that it was acted on before the lock",
        ),
        Row(
            "timing_confirmed",
            "timing labels confirmed by a person / all labels",
            labels[PERSON_SOURCE],
            sum(labels.values()),
            f"timeline.columns[] tier claims, source in the claim; by source: {by_source}",
        ),
        Row(
            "signals_handled",
            "signals handled",
            0,
            None,
            "no signal ledger yet",
        ),
        Row(
            "grade_lowered_no_decision",
            "main verdicts whose grade a pre-lock problem lowered with no recorded decision",
            len(unanswered),
            len(mains),
            f"grade[h].failed_musts kind {PRE_LOCK_MUST}; a decision is a gate answer with the "
            f"person's own words in the run; {len(lowered)} verdicts were lowered by the problem",
        ),
        Row(
            "claim_key",
            "main verdicts that carry a claim_key",
            sum(1 for _, v in mains if has_claim_key(v)),
            len(mains),
            "claim_key on the verdict or in its not_fresh block",
        ),
        Row(
            "fishing_false_claims",
            "fishing-agent null tables with a false claim",
            None,
            None,
            "measured by a bench",
        ),
        Row(
            "loop_comparison",
            "false claims, wrong-time robustness and grade, loop against no loop, same seed",
            None,
            None,
            "measured by a bench",
        ),
    ]


def grade_counts(runs: Sequence[Run]) -> Counter[str]:
    """Every grade of every saved bundle, counted once: the one source of the grade tables."""
    grades: Counter[str] = Counter()
    for r in runs:
        for g in (bundle(r).get("grade") or {}).values():
            grades[str(g.get("grade"))] += 1
    return grades


def run_start(run: Run) -> str | None:
    stamps = [str(e["ts"]) for e in run.events if e.get("ts")]
    return min(stamps) if stamps else None


def share_by_run(runs: Sequence[Run]) -> list[dict[str, Any]]:
    """For each run with main verdicts: supported over main verdicts, ordered by run start."""
    shares = []
    for r in runs:
        verdicts = list(main_verdicts(r))
        if not verdicts:
            continue
        supported = sum(1 for v in verdicts if v.get("verdict") == "supported")
        shares.append(
            {
                "run": r.path.name,
                "start": run_start(r),
                "main_verdicts": len(verdicts),
                "supported": supported,
                "share": supported / len(verdicts),
            }
        )
    return sorted(shares, key=lambda s: (s["start"] is None, s["start"] or "", s["run"]))


def carries_identification(run: Run, verdict: Mapping[str, Any]) -> bool:
    if any(verdict.get(name) for name in IDENTIFICATION_VERDICT_FIELDS):
        return True
    return any(
        e.get("hypothesis_id") == verdict.get("hypothesis_id")
        and e.get("kind") in IDENTIFICATION_ENTRY_KINDS
        for e in bundle(run).get("robustness") or []
    )


def dogfood_rows(runs: Sequence[Run], shares: Sequence[Mapping[str, Any]]) -> list[Row]:
    """The four rows of the design audit, each from saved bundles only."""
    mains = [(r, v) for r in runs for v in main_verdicts(r)]
    failed = [
        (r, v)
        for r, v in mains
        if PRE_LOCK_MUST in failed_must_kinds(r, str(v.get("hypothesis_id")))
    ]
    kinds: Counter[str] = Counter()
    columns: Counter[str] = Counter()
    only_assumed = 0
    for r, v in failed:
        causes = fitness_causes(r, str(v.get("hypothesis_id")))
        kinds.update({kind for kind, _ in causes})
        columns.update({f"{kind}:{column}" for kind, column in causes if column})
        only_assumed += {kind for kind, _ in causes} == {MEASURE_ASSUMED}
    rows = [
        Row(
            "runs_without_bundle",
            "runs read without an execution bundle (no verdicts, skipped)",
            sum(1 for r in runs if not bundle(r)),
            len(runs),
        ),
        *(
            Row(
                f"failed_fitness_cause_{kind}",
                f"failed dataset_fitness main verdicts with cause {kind}",
                n,
                len(failed),
                "a verdict can carry several causes; kind and column from the snapshot findings "
                "named by the hypothesis program; descriptive_pair from snapshot.pair_fitness",
            )
            for kind, n in sorted(kinds.items(), key=lambda kn: (-kn[1], kn[0]))
        ),
        Row(
            "failed_fitness_only_measure_assumed",
            "failed dataset_fitness main verdicts whose only cause is measure_assumed",
            only_assumed,
            len(failed),
            f"top columns {dict(columns.most_common(8))}",
        ),
    ]
    grades: Counter[str] = Counter()
    for r, v in mains:
        grade = (bundle(r).get("grade") or {}).get(v.get("hypothesis_id")) or {}
        grades[str(grade.get("grade"))] += 1
    rows += [
        Row(f"grade_{g}", f"main verdicts with grade {g}", n, len(mains))
        for g, n in sorted(grades.items())
    ]
    values = [s["share"] for s in shares]
    dated = [s["share"] for s in shares if s["start"]]
    jumps = [abs(b - a) for a, b in zip(dated, dated[1:], strict=False)]
    rows += [
        Row(
            "supported_median",
            "median supported share per run",
            value=f"{statistics.median(values):.1%}" if values else "no run has a main verdict",
            note=f"{len(values)} runs with main verdicts; per run in the table below",
        ),
        Row(
            "supported_largest_jump",
            "largest jump of the supported share between consecutive runs by start time",
            value=f"{max(jumps):.1%}" if jumps else "fewer than two dated runs",
            note=f"{len(dated)} dated runs; runs without any event time are left out of the order",
        ),
        Row(
            "identification",
            "main verdicts with a sensitivity or identification block",
            sum(1 for r, v in mains if carries_identification(r, v)),
            len(mains),
            f"bundle.robustness kinds {sorted(IDENTIFICATION_ENTRY_KINDS)} or verdict fields "
            f"{list(IDENTIFICATION_VERDICT_FIELDS)}; sesoi_sensitivity is a threshold check and "
            "does not count",
        ),
    ]
    words = Counter(identification_word(v) for _, v in mains)
    rows += [
        Row(
            f"identification_{word}",
            f"main verdicts whose identification is {word}",
            n,
            len(mains),
            "absent: a bundle judged before the verdict carried the word",
        )
        for word, n in sorted(words.items())
    ]
    return rows


def identification_word(verdict: Mapping[str, Any]) -> str:
    """The identification status of a main verdict (robust, fragile, not_assessed), or absent."""
    found = verdict.get("identification")
    return str(found.get("status")) if isinstance(found, Mapping) else "absent"


def findings_of(runs: Sequence[Run]) -> list[Row]:
    mains = [(r, v) for r in runs for v in main_verdicts(r)]
    decision_actions: Counter[str] = Counter()
    gate_options: Counter[str] = Counter()
    iterations: set[int] = set()
    for r in runs:
        for event in r.events:
            if isinstance(event.get("iteration"), int):
                iterations.add(event["iteration"])
        for p in decisions(r):
            decision_actions[str(p.get("action"))] += 1
            if p.get("action") == "answer_gate":
                gate_options["approve" if p.get("option_id") == "approve" else "other"] += 1
    next_steps = Counter(str(v.get("next_step")) for _, v in mains)
    grades = grade_counts(runs)
    musts = 0
    for r in runs:
        for g in (bundle(r).get("grade") or {}).values():
            musts += sum(1 for m in g.get("failed_musts") or [] if m.get("kind") == PRE_LOCK_MUST)
    snaps = [snapshot(r) for r in runs if snapshot(r)]
    exploring = [(s.get("split") or {}).get("inputs", {}).get("exploring") for s in snaps]
    exploring = [e for e in exploring if e is not None]
    scans = [
        t
        for r in runs
        for t in bundle(r).get("tried_ledger") or []
        if t.get("procedure") == "subgroup_scan"
    ]
    on_confirmation = sum(1 for t in scans if t.get("part") == "confirmation")
    too_few = [
        r
        for r in runs
        if split_of(r).get("kind") == "none"
        and split_of(r).get("n_complete") == 0
        and str(split_of(r).get("reason", "")).startswith("too few complete rows")
    ]
    labels: Counter[str] = Counter()
    unknown = 0
    for s in snaps:
        for claim in claims_of(s):
            labels[str(claim.get("source") or "none")] += 1
            unknown += claim.get("status") == "unknown"
    flags: Counter[str] = Counter(f for _, v in mains for f in v.get("flags") or [])
    robust = [h for r in runs for h in (plan(r).get("robustness") or {}).values()]
    diag: Counter[tuple[str, bool]] = Counter()
    for r in runs:
        for d in bundle(r).get("diagnostics") or []:
            if "check" in d:
                diag[(str(d["check"]), bool(d.get("bad")))] += 1

    def diag_row(check: str) -> tuple[int, int]:
        return diag[(check, True)], diag[(check, True)] + diag[(check, False)]

    het, vif = diag_row("heteroscedasticity"), diag_row("vif_above_10")
    return [
        Row(
            "stages_past_first_iteration",
            "stages past iteration 1 (runs with an event of iteration above 1)",
            sum(1 for r in runs if any(e.get("iteration", 1) > 1 for e in r.events)),
            len(runs),
            f"iterations seen {sorted(iterations)}; "
            f"send_back decisions {decision_actions['send_back']}",
        ),
        Row(
            "next_step_replicate",
            "main verdicts whose next step is replicate",
            next_steps["replicate"],
            len(mains),
            f"next_step: {dict(sorted(next_steps.items()))}",
        ),
        Row(
            "failed_fitness_step",
            "hypotheses with a failed dataset_fitness step",
            musts,
            sum(grades.values()),
            f"grades {dict(sorted(grades.items()))}",
        ),
        Row(
            "snapshots_not_exploring",
            "snapshots with exploring false",
            sum(1 for e in exploring if e is False),
            len(exploring),
            f"subgroup scans on the confirmation part {on_confirmation} of {len(scans)}",
        ),
        Row(
            "split_none_no_complete_rows",
            "runs with split none and zero complete rows",
            len(too_few),
            len(runs),
            "reason starts with 'too few complete rows'",
        ),
        Row(
            "timing_labels_from_model",
            "timing labels from the model",
            labels["model"],
            sum(labels.values()),
            f"unknown labels {unknown}; by source {dict(sorted(labels.items()))}",
        ),
        Row(
            "adjustment_dependent",
            "main verdicts flagged adjustment_dependent",
            flags["adjustment_dependent"],
            len(mains),
            f"not_robust {flags['not_robust']}",
        ),
        Row(
            "plan_sensitivity_none",
            "plan hypotheses with sensitivity none",
            sum(1 for h in robust if h.get("sensitivity") is None),
            len(robust),
            f"negative_control_associated flags {flags['negative_control_associated']}",
        ),
        Row(
            "bad_heteroscedasticity",
            "bad heteroscedasticity checks",
            het[0],
            het[1],
            f"bad vif_above_10 {vif[0]} of {vif[1]}; "
            f"{DIAGNOSTIC_FLAG} flags {flags[DIAGNOSTIC_FLAG]}",
        ),
        Row(
            "deviations_logged",
            "deviations logged",
            sum(len(bundle(r).get("deviation_log") or []) for r in runs),
            None,
            "deviation_log entries of all bundles",
        ),
        Row(
            "verdicts_with_claim_key",
            "main verdicts with a claim_key",
            sum(1 for _, v in mains if has_claim_key(v)),
            len(mains),
            "claim_key is present only inside not_fresh",
        ),
        Row(
            "gate_answers_approve",
            "gate answers that approve",
            gate_options["approve"],
            gate_options["approve"] + gate_options["other"],
            f"other {gate_options['other']}",
        ),
    ]


def run_ends(events: Sequence[Mapping[str, Any]]) -> bool:
    """A run ends when it never failed, when it published after its last failure (a rerun took
    over), or when the Platform gave up with a stable code that tells the researcher what to do."""
    last_failed = max(
        (i for i, e in enumerate(events) if e.get("type") == "run.failed"), default=-1
    )
    if last_failed < 0:
        return True
    if any(e.get("type") == "run.published" for e in events[last_failed + 1 :]):
        return True
    return any(
        e.get("type") == "stage.heal_exhausted"
        and (e.get("payload") or {}).get("code") in ENDING_CODES
        for e in events[last_failed:]
    )


def ending_row(root: Path) -> Row:
    """Counted over every ``events.jsonl`` under `root`, with or without saved objects: a run that
    failed early has none."""
    ended = total = failed = 0
    for file in sorted(root.rglob(EVENTS_FILE)):
        try:
            events = [
                json.loads(line)
                for line in file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, ValueError):
            continue  # listed as unreadable by the table when it has objects
        total += 1
        failed += any(e.get("type") == "run.failed" for e in events)
        ended += run_ends(events)
    return Row(
        "runs_end",
        "runs that end (completed, or stopped by a stable failure code after healing)",
        ended,
        total,
        f"events.jsonl of every run folder; {failed} runs had a run.failed event; "
        f"stable codes {sorted(ENDING_CODES)}",
    )


def signal_row(root: Path) -> Row:
    """The signals the Platform closed, from the ``signal.closed`` events of every run folder: how
    many a loop handled, and the median tokens its loop spent on those. The baseline is a median
    of 2.18M tokens per run (47 runs); the value after the loops needs live runs."""
    handled: list[int] = []
    total = 0
    for file in sorted(root.rglob(EVENTS_FILE)):
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
            events = [json.loads(line) for line in lines if line.strip()]
        except (OSError, ValueError):
            continue
        for event in events:
            payload = event.get("payload") or {}
            if event.get("type") != SIGNAL_CLOSED:
                continue
            total += 1
            if payload.get("status") == "handled":
                handled.append(int(payload.get("tokens") or 0))
    median = f"{statistics.median(handled):.0f}" if handled else "none handled"
    return Row(
        "ME9_signal_tokens",
        "ME-9 signals handled by a loop / signals closed",
        len(handled),
        total,
        f"median loop tokens per handled signal {median}; baseline 2.18M tokens per run (n 47)",
    )


def reason_class(reason: str) -> str:
    return next((name for name, rule in REASON_RULES if rule.search(reason)), OTHER_REASON)


def stage_run_of(file: Path, event: Mapping[str, Any]) -> tuple[str, str, str]:
    """One stage run: the id the Platform gave it, or the stage and iteration when it has none."""
    own = event.get("stage_run_id") or f"{event.get('stage_key')}#{event.get('iteration')}"
    return (str(file), str(event.get("stage_key")), str(own))


def event_files(root: Path) -> Iterator[tuple[Path, list[dict[str, Any]]]]:
    """The events of every ``events.jsonl`` under `root`, with or without saved objects."""
    for file in sorted(root.rglob(EVENTS_FILE)):
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
            yield file, [json.loads(line) for line in lines if line.strip()]
        except (OSError, ValueError):
            continue  # listed as unreadable by the table when it has objects


def agentic_rows(root: Path) -> list[Row]:
    """The measures of the agentic loops, each counted from ``events.jsonl`` only."""
    stage_runs: set[tuple[str, str, str]] = set()
    asked: dict[tuple[str, str, str], set[str]] = {}
    reasons: dict[tuple[tuple[str, str, str], str], str] = {}
    tasks = by_turns = 0
    rounds: dict[tuple[tuple[str, str, str], str], dict[int, int]] = {}
    locks: Counter[str] = Counter()
    reopened: list[str] = []
    for file, events in event_files(root):
        for event in events:
            kind, payload = str(event.get("type")), event.get("payload") or {}
            where = stage_run_of(file, event)
            if kind.endswith(".item") and "state" in payload:
                stage_runs.add(where)
                if payload["state"] == NEEDS_YOU:
                    asked.setdefault(where, set()).add(str(payload.get("key")))
                    reasons[where, str(payload.get("key"))] = str(payload.get("reason") or "")
            elif kind.endswith(".agent.done"):
                tasks += 1
                by_turns += payload.get("stopped") == STOPPED_BY_TURNS
            elif kind.endswith(".review") and "blocking" in payload:
                key = (where, str(payload.get("object")))
                rounds.setdefault(key, {})[int(payload.get("round") or 0)] = int(
                    payload["blocking"]
                )
            elif kind == "artifact.delivered" and str(payload.get("schema", "")).startswith(
                LOCK_SCHEMA
            ):
                locks[str(file)] += 1
                if int(payload.get("version") or 1) > 1:
                    reopened.append(f"{file} version {payload.get('version')}")
    classes = Counter(reason_class(r) for r in reasons.values())
    other = [r[:80] for r in reasons.values() if reason_class(r) == OTHER_REASON][:5]
    blocked = {k: r for k, r in rounds.items() if any(b > 0 for b in r.values())}
    followed = fixed = open_after = 0
    for by_round in blocked.values():
        ordered = sorted(by_round.items())
        first = next(i for i, (_, b) in enumerate(ordered) if b > 0)
        later = ordered[first + 1 :]
        followed += bool(later)
        fixed += any(b < ordered[first][1] for _, b in later)
        open_after += ordered[-1][1] > 0
    per_item = Counter(f"{w[1]}.{k}" for w, keys in asked.items() for k in keys)
    return [
        Row(
            "A1_needs_you",
            "A1 stage runs with an item that needs the researcher",
            len(asked),
            len(stage_runs),
            f"item events with state {NEEDS_YOU}; {sum(len(k) for k in asked.values())} items; "
            f"by stage.item {dict(per_item.most_common())}",
        ),
        *(
            Row(
                f"A2_reason_{name}",
                f"A2 needs_you items whose reason is {name}",
                classes[name],
                len(reasons),
                "class by the first matching rule on the item reason"
                + (
                    f"; first 5 reasons not classed (80 characters): {other}"
                    if name == "other"
                    else ""
                ),
            )
            for name in [*(n for n, _ in REASON_RULES), OTHER_REASON]
        ),
        Row(
            "A3_tasks_ended_by_turns",
            "A3 agent tasks that ended by turns / agent tasks",
            by_turns,
            tasks,
            "stopped of the *.agent.done events",
        ),
        Row(
            "A4_blocking_findings_fixed",
            "A4 review objects with a blocking round followed by a round with fewer blocking",
            fixed,
            len(blocked),
            f"{followed} had any later round; {open_after} still blocking in their last round; "
            "the item check state is not tied to a review object in any event, so only the "
            "later round counts as a measured fix",
        ),
        Row(
            "A5_obligations_controlled",
            "A5 PI obligations that became controlled",
            value="not recorded",
            note="no event carries an obligation status change; obligations live only in the "
            "Platform database; missing event: pi.obligation_status_changed",
        ),
        Row(
            "A6_lock_reopens",
            "A6 locked plans delivered again as a later version (must be 0)",
            len(reopened),
            sum(locks.values()),
            f"artifact.delivered of schema {LOCK_SCHEMA} with version above 1; found: {reopened}",
        ),
        Row(
            "A7_next_research_used",
            "A7 runs that used a proposal of the next research list",
            value="not measurable yet (no next-research list)",
        ),
    ]


def build_report(root: Path) -> Report:
    runs, unreadable = load_runs(root)
    rows = [*rows_of(runs), ending_row(root), signal_row(root)]
    shares = share_by_run(runs)
    findings = [*findings_of(runs), *dogfood_rows(runs, shares), *agentic_rows(root)]
    return Report(len(runs), unreadable, rows, findings, shares)


def format_row(row: Row) -> str:
    if row.count is None and row.value:
        note = f"  [{row.note}]" if row.note else ""
        return f"{row.label}: {row.value}{note}"
    if row.count is None:
        value = row.note if row.note.startswith(("not measurable", "measured by")) else "-"
        return f"{row.label}: {value}"
    total = "" if row.total is None else f" / {row.total}"
    share = "" if row.share is None else f" ({row.share:.1%})"
    note = f"  [{row.note}]" if row.note else ""
    return f"{row.label}: {row.count}{total}{share}{note}"


def format_report(report: Report) -> str:
    lines = [f"Runs read: {report.runs_read}"]
    lines += [f"Unreadable run: {u}" for u in report.unreadable]
    lines += ["", "Table", *(format_row(r) for r in report.rows)]
    lines += ["", "Findings", *(format_row(r) for r in report.findings)]
    lines += ["", "Supported share per run (by start time)"]
    lines += [
        f"{s['start'] or 'no time'} {s['run']}: {s['supported']} / {s['main_verdicts']} "
        f"({s['share']:.1%})"
        for s in report.run_shares
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json", type=Path, default=None, dest="json_file")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        print(f"not a folder: {args.folder}", file=sys.stderr)
        return 2
    report = build_report(args.folder)
    print(format_report(report))
    if args.json_file:
        payload = asdict(report)
        for key in ("rows", "findings"):
            for item, row in zip(payload[key], getattr(report, key), strict=True):
                item["share"] = row.share
        args.json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
