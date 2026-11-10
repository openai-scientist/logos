"""Print the baseline table of the layers, counted from saved run folders.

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
import statistics
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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
        for entry in snapshot(r).get("dictionary") or []:
            if entry.get("time_axis") is not None:
                labels[str((entry.get("source_marks") or {}).get("time_axis") or "none")] += 1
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
            "L1_split_none_large",
            f"L1 runs with split none on a table of at least {MIN_ROWS_TO_SPLIT} rows",
            len(none_large),
            len(splittable),
            "split.kind and split.n_rows of dataset.snapshot; "
            "total is runs whose snapshot has a split kind",
        ),
        Row(
            "L2_found_before_lock",
            "L2 problems found before lock / all problems",
            None,
            None,
            "not measurable: grade, flags and diagnostics are written after the unseal and "
            "no field records when a problem was seen or that it was acted on before the lock",
        ),
        Row(
            "L5_timing_confirmed",
            "L5 timing labels confirmed by a person / all labels",
            labels[PERSON_SOURCE],
            sum(labels.values()),
            f"dictionary[].time_axis not null, source in source_marks.time_axis; "
            f"by source: {by_source}",
        ),
        Row(
            "L6_signals_handled",
            "L6 signals handled",
            0,
            None,
            "no signal ledger yet",
        ),
        Row(
            "L6_grade_lowered_no_decision",
            "L6 main verdicts whose grade a pre-lock problem lowered with no recorded decision",
            len(unanswered),
            len(mains),
            f"grade[h].failed_musts kind {PRE_LOCK_MUST}; a decision is a gate answer with the "
            f"person's own words in the run; {len(lowered)} verdicts were lowered by the problem",
        ),
        Row(
            "L0_claim_key",
            "L0 main verdicts that carry a claim_key",
            sum(1 for _, v in mains if has_claim_key(v)),
            len(mains),
            "claim_key on the verdict or in its not_fresh block",
        ),
        Row(
            "L1_fishing_g1",
            "L1 fishing-agent G1",
            None,
            None,
            "measured by a bench",
        ),
        Row(
            "L6_loop_comparison",
            "L6 G1/G3 and grade, loop against no loop, same seed",
            None,
            None,
            "measured by a bench",
        ),
    ]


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
    grades: Counter[str] = Counter()
    musts = 0
    for r in runs:
        for g in (bundle(r).get("grade") or {}).values():
            grades[str(g.get("grade"))] += 1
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
        for entry in s.get("dictionary") or []:
            if entry.get("time_axis") is not None:
                labels[str((entry.get("source_marks") or {}).get("time_axis") or "none")] += 1
                unknown += entry["time_axis"] == "unknown"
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
            "F1",
            "F1 stages past iteration 1 (runs with an event of iteration above 1)",
            sum(1 for r in runs if any(e.get("iteration", 1) > 1 for e in r.events)),
            len(runs),
            f"iterations seen {sorted(iterations)}; "
            f"send_back decisions {decision_actions['send_back']}",
        ),
        Row(
            "F2",
            "F2 main verdicts whose next step is replicate",
            next_steps["replicate"],
            len(mains),
            f"next_step: {dict(sorted(next_steps.items()))}",
        ),
        Row(
            "F3",
            "F3 hypotheses with a failed dataset_fitness step",
            musts,
            sum(grades.values()),
            f"grades {dict(sorted(grades.items()))}",
        ),
        Row(
            "F4",
            "F4 snapshots with exploring false",
            sum(1 for e in exploring if e is False),
            len(exploring),
            f"subgroup scans on the confirmation part {on_confirmation} of {len(scans)}",
        ),
        Row(
            "F5",
            "F5 runs with split none and zero complete rows",
            len(too_few),
            len(runs),
            "reason starts with 'too few complete rows'",
        ),
        Row(
            "F6",
            "F6 timing labels from the model",
            labels["model"],
            sum(labels.values()),
            f"unknown labels {unknown}; by source {dict(sorted(labels.items()))}",
        ),
        Row(
            "F7",
            "F7 main verdicts flagged adjustment_dependent",
            flags["adjustment_dependent"],
            len(mains),
            f"not_robust {flags['not_robust']}",
        ),
        Row(
            "F8",
            "F8 plan hypotheses with sensitivity none",
            sum(1 for h in robust if h.get("sensitivity") is None),
            len(robust),
            f"negative_control_associated flags {flags['negative_control_associated']}",
        ),
        Row(
            "F9",
            "F9 bad heteroscedasticity checks",
            het[0],
            het[1],
            f"bad vif_above_10 {vif[0]} of {vif[1]}; "
            f"{DIAGNOSTIC_FLAG} flags {flags[DIAGNOSTIC_FLAG]}",
        ),
        Row(
            "F10",
            "F10 deviations logged",
            sum(len(bundle(r).get("deviation_log") or []) for r in runs),
            None,
            "deviation_log entries of all bundles",
        ),
        Row(
            "F11",
            "F11 main verdicts with a claim_key",
            sum(1 for _, v in mains if has_claim_key(v)),
            len(mains),
            "claim_key is present only inside not_fresh",
        ),
        Row(
            "F12",
            "F12 gate answers that approve",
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
        "L6_runs_end",
        "L6 runs that end (completed, or stopped by a stable failure code after healing)",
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


def build_report(root: Path) -> Report:
    runs, unreadable = load_runs(root)
    rows = [*rows_of(runs), ending_row(root), signal_row(root)]
    return Report(len(runs), unreadable, rows, findings_of(runs))


def format_row(row: Row) -> str:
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
