"""The proof of an end-to-end run, computed by code from the files the driver saved.

Layout of the out folder (written by ``logos_eval.e2e``): ``run.json`` (the run, its stage runs, the
researcher's answers and any failure), ``events.jsonl`` (the event timeline) and
``objects/<schema>.json`` (the hand-off objects each stage published). Every check answers
``pass``, ``fail`` or ``unproven``; a fact the files do not hold is ``unproven``, never ``pass``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import ExperimentResultPackage, check_result_package
from logos_contract.base import CONTRACT_VERSION
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
    LiteratureBase,
    Lock,
    content_hash,
)
from pydantic import ValidationError

PASS, FAIL, UNPROVEN = "pass", "fail", "unproven"
STAGES = ("dataset", "hypothesis", "experiment_design", "execution", "writing")
RUN_FILE = "run.json"
EVENTS_FILE = "events.jsonl"
OBJECTS_DIR = "objects"
RECOMPUTE_REPORT = "recompute_report.json"
#: The hand-off objects of the paper hand-off (``PaperPack``). The hypothesis set is checked with
#: them because the plan pins it.
PAPER_INPUTS = (DatasetSnapshot, AnalysisPlan, Lock, EvidenceBundle, LiteratureBase)
CHECKED_HANDOFF = (
    DatasetSnapshot,
    LiteratureBase,
    HypothesisSet,
    AnalysisPlan,
    Lock,
    EvidenceBundle,
)
#: Stage statuses that mean the stage ended.
_ENDED = frozenset({"COMPLETED", "ACCEPTED", "FAILED"})
PROOF_JSON = "proof.json"
PROOF_MD = "proof.md"
#: The file that names the frozen commit when no argument does; absent means not frozen.
FROZEN_FILE = Path(__file__).resolve().parents[2] / "frozen_commit"
NOT_FROZEN = "not_frozen"

UNSEAL_ACTION = "execution.unseal"
#: Keys that hold an estimate, an interval or a p-value of a result.
SEALED_KEYS = frozenset(
    {
        "estimate",
        "ci_low",
        "ci_high",
        "ci90_low",
        "ci90_high",
        "p_value",
        "p_adjusted",
        "permutation_p",
    }
)
_ESTIMATE_FIELDS = ("value", "ci_low", "ci_high", "ci90_low", "ci90_high", "p_value")
#: A number needs this many digits to be searched for by value; shorter ones match by chance.
_MIN_DIGITS = 5
#: A cell of the input table is a leak candidate when it is at least this long and this rare.
_CELL_MIN_LENGTH = 8
_ID_MIN_LENGTH = 6
#: A count of model tokens in the timeline: a long whole number that may equal a row id by chance.
_TOKEN_COUNT = re.compile(r'"\w*tokens\w*": \d+')
_CELL_MAX_COUNT = 2
_CELL_SAMPLE = 300


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    status: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


def rollup(statuses: Iterable[str]) -> str:
    found = set(statuses)
    if FAIL in found:
        return FAIL
    if UNPROVEN in found or not found:
        return UNPROVEN
    return PASS


# -- the saved files ------------------------------------------------------------------------


@dataclass(frozen=True)
class Saved:
    run: dict[str, Any]
    events: list[dict[str, Any]]
    objects: dict[str, Any]


def schema_filename(schema_id: str) -> str:
    return schema_id.replace("/", ".") + ".json"


def load_saved(out: Path) -> Saved:
    """Read what the driver saved; a file that is missing is an empty value, so a check on it is
    ``unproven``."""
    run: dict[str, Any] = {}
    run_file = out / RUN_FILE
    if run_file.is_file():
        run = json.loads(run_file.read_text(encoding="utf-8"))
    events: list[dict[str, Any]] = []
    events_file = out / EVENTS_FILE
    if events_file.is_file():
        events = [
            json.loads(line)
            for line in events_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    objects: dict[str, Any] = {}
    for schema_id in HANDOFF_SCHEMAS.values():
        path = out / OBJECTS_DIR / schema_filename(schema_id)
        if path.is_file():
            objects[schema_id] = json.loads(path.read_text(encoding="utf-8"))
    package = out / OBJECTS_DIR / schema_filename(PLATFORM_EXPERIMENT_RESULT)
    if package.is_file():
        objects[PLATFORM_EXPERIMENT_RESULT] = json.loads(package.read_text(encoding="utf-8"))
    return Saved(run=run, events=events, objects=objects)


def _load(objects: Mapping[str, Any], cls: type) -> tuple[Any, str | None]:
    """The validated object, or ``None`` and why not."""
    schema_id = HANDOFF_SCHEMAS[cls]
    raw = objects.get(schema_id)
    if raw is None:
        return None, f"{schema_id} was not saved"
    try:
        return cls.model_validate(raw), None
    except ValidationError as exc:
        return None, f"{schema_id} does not match the contract ({exc.error_count()} errors)"


def _latest_stages(run: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for stage in run.get("stages") or []:
        latest[stage["stage_key"]] = stage  # the list is in start order: the last one wins
    return latest


# -- 1: every stage ended and was accepted ----------------------------------------------------


def check_stages(run: Mapping[str, Any], last_stage: str = STAGES[-1]) -> Check:
    """Each stage up to ``last_stage`` ended and was accepted; a later stage is out of the proof's
    scope and only listed."""
    scope = STAGES[: STAGES.index(last_stage) + 1]
    title = f"Each of the {len(scope)} stages up to {last_stage} ended and was accepted"
    if not run:
        return Check("stages", title, UNPROVEN, f"{RUN_FILE} was not saved")
    latest = _latest_stages(run)
    states = {key: (latest[key]["status"] if key in latest else "not started") for key in scope}
    detail: dict[str, Any] = {"stages": states}
    if outside := {key: latest[key]["status"] for key in STAGES[len(scope) :] if key in latest}:
        detail["out_of_scope"] = outside
    if run.get("failure"):
        detail["failure"] = run["failure"]
    bad = {key: state for key, state in states.items() if state != "ACCEPTED"}
    if bad:
        return Check("stages", title, FAIL, "not accepted: " + _pairs(bad), detail)
    return Check("stages", title, PASS, f"all {len(scope)} stages are ACCEPTED", detail)


def _pairs(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in values.items())


# -- 2: the hash chain --------------------------------------------------------------------------


def check_hash_chain(objects: Mapping[str, Any]) -> Check:
    title = "Hash chain: snapshot, plan, lock and bundle"
    snapshot, e_snap = _load(objects, DatasetSnapshot)
    plan, e_plan = _load(objects, AnalysisPlan)
    lock, e_lock = _load(objects, Lock)
    bundle, e_bundle = _load(objects, EvidenceBundle)
    hypotheses, e_hyp = _load(objects, HypothesisSet)
    links: list[dict[str, str]] = []

    def link(name: str, status: str, reason: str) -> None:
        links.append({"link": name, "status": status, "reason": reason})

    def missing(name: str, *errors: str | None) -> None:
        reasons = [e for e in errors if e]
        status = FAIL if any("does not match" in r for r in reasons) else UNPROVEN
        link(name, status, "; ".join(reasons))

    def compare(name: str, expected: Any, actual: Any, absent: str) -> None:
        if actual is None:
            link(name, UNPROVEN, absent)
        elif actual == expected:
            link(name, PASS, f"{str(actual)[:16]} equal")
        else:
            link(name, FAIL, f"saved {str(expected)[:16]} but the pin says {str(actual)[:16]}")

    if plan and lock:
        plan_hash = content_hash(plan)
        compare("lock.spec_hash = hash of the plan", plan_hash, lock.spec_hash, "no spec_hash")
        compare(
            "lock.pinned[plan] = hash of the plan",
            plan_hash,
            lock.pinned.get(plan.id),
            f"the lock does not pin {plan.id}",
        )
    else:
        missing("lock.spec_hash = hash of the plan", e_plan, e_lock)
        missing("lock.pinned[plan] = hash of the plan", e_plan, e_lock)
    if lock and snapshot:
        compare(
            "lock.snapshot_version = snapshot.version",
            snapshot.version,
            lock.snapshot_version,
            "no snapshot_version",
        )
        digest = snapshot.split.get("mask_digest") or "none"
        compare("lock.split_digest = snapshot split digest", digest, lock.split_digest, "none")
    else:
        missing("lock.snapshot_version = snapshot.version", e_lock, e_snap)
        missing("lock.split_digest = snapshot split digest", e_lock, e_snap)
    if plan and snapshot:
        compare(
            "plan.pinned[snapshot] = hash of the snapshot",
            content_hash(snapshot),
            plan.pinned.get(snapshot.id),
            f"the plan does not pin {snapshot.id}",
        )
    else:
        missing("plan.pinned[snapshot] = hash of the snapshot", e_plan, e_snap)
    if plan and hypotheses:
        compare(
            "plan.pinned[hypothesis set] = hash of the set",
            content_hash(hypotheses),
            plan.pinned.get(hypotheses.id),
            f"the plan does not pin {hypotheses.id}",
        )
    else:
        missing("plan.pinned[hypothesis set] = hash of the set", e_plan, e_hyp)
    for name, obj, err in (
        ("lock", lock, e_lock),
        ("plan", plan, e_plan),
        ("snapshot", snapshot, e_snap),
    ):
        label = f"bundle.pinned[{name}] = hash of the {name}"
        if bundle and obj:
            compare(label, content_hash(obj), bundle.pinned.get(obj.id), f"not pinned: {obj.id}")
        else:
            missing(label, e_bundle, err)
    status = rollup(item["status"] for item in links)
    failed = [item["link"] for item in links if item["status"] == FAIL]
    open_ = [item["link"] for item in links if item["status"] == UNPROVEN]
    if status == PASS:
        reason = f"all {len(links)} links hold"
    else:
        reason = "; ".join(
            part
            for part in (
                f"broken: {', '.join(failed)}" if failed else "",
                f"not carried or not saved: {', '.join(open_)}" if open_ else "",
            )
            if part
        )
    return Check("hash_chain", title, status, reason, {"links": links})


# -- 3: the seal --------------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _digits(value: float) -> int:
    return sum(ch.isdigit() for ch in format(abs(value), ".6g"))


def sealed_numbers(results: Iterable[Mapping[str, Any]]) -> list[float]:
    """The estimates, interval ends and p-values of the results that have enough digits to be
    found by value."""
    found: list[float] = []
    for result in results:
        estimate = result.get("estimate")
        values = [estimate.get(name) for name in _ESTIMATE_FIELDS] if estimate else []
        values.append(result.get("permutation_p"))
        found.extend(float(v) for v in values if _is_number(v) and _digits(v) >= _MIN_DIGITS)
    return found


def _holds_number(node: Any) -> bool:
    if _is_number(node):
        return True
    if isinstance(node, Mapping):
        return any(_holds_number(v) for v in node.values())
    if isinstance(node, list | tuple):
        return any(_holds_number(v) for v in node)
    return False


def find_sealed(
    node: Any, numbers: Sequence[float], *, by_key: bool = True, path: str = ""
) -> list[str]:
    """Paths in ``node`` that hold a sealed value: a key of ``SEALED_KEYS`` with a number under it
    (``by_key``), or a number equal to one of ``numbers`` (alone or inside a string)."""
    hits: list[str] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if by_key and key in SEALED_KEYS and _holds_number(value):
                hits.append(here)
            else:
                hits.extend(find_sealed(value, numbers, by_key=by_key, path=here))
    elif isinstance(node, list | tuple):
        for index, value in enumerate(node):
            hits.extend(find_sealed(value, numbers, by_key=by_key, path=f"{path}[{index}]"))
    elif _is_number(node):
        if any(math.isclose(node, n, rel_tol=1e-9, abs_tol=0.0) for n in numbers):
            hits.append(path)
    elif isinstance(node, str):
        shown = [format(n, ".6g") for n in numbers]
        if any(text in node for text in shown):
            hits.append(path)
    return hits


def _when(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _stage_of(event: Mapping[str, Any], stage_ids: Mapping[str, str]) -> str | None:
    return event.get("stage_key") or stage_ids.get(event.get("stage_run_id") or "")


def unseal_cutoff(
    events: Sequence[Mapping[str, Any]], bundle: EvidenceBundle
) -> tuple[int | None, str]:
    """The sequence number of the first sign of the unseal and where it came from: the earlier of
    the engine's record of the unseal action and the first event at or after the time the bundle's
    envelope log gives for the unseal."""
    candidates: list[tuple[int, str]] = []
    for event in events:
        payload = event.get("payload") or {}
        if (
            str(event.get("type", "")).endswith(".action")
            and payload.get("action") == UNSEAL_ACTION
            and payload.get("outcome") == "done"
        ):
            candidates.append((event["seq"], "the unseal action event"))
            break
    logged = next(
        (e for e in bundle.envelope_log if e.get("kind") == "unseal" and e.get("unsealed_at")), None
    )
    unsealed_at = _when(logged["unsealed_at"]) if logged else None
    if unsealed_at is not None:
        for event in events:
            moment = _when(event.get("ts"))
            if moment is not None and moment >= unsealed_at:
                candidates.append((event["seq"], "the first event after the logged unseal time"))
                break
    return min(candidates) if candidates else (None, "no sign of the unseal in the timeline")


def check_seal(
    events: Sequence[Mapping[str, Any]], objects: Mapping[str, Any], run: Mapping[str, Any]
) -> Check:
    title = "Seal: no estimate, interval or p-value before the unseal"
    bundle, err = _load(objects, EvidenceBundle)
    if bundle is None:
        return Check("seal", title, UNPROVEN, err or "no bundle")
    if not events:
        return Check("seal", title, UNPROVEN, f"{EVENTS_FILE} holds no events")
    numbers = sealed_numbers(bundle.confirmatory_results)
    if not numbers:
        return Check("seal", title, UNPROVEN, "the bundle's results hold no number to look for")
    cutoff, source = unseal_cutoff(events, bundle)
    if cutoff is None:
        return Check("seal", title, UNPROVEN, source)
    stage_ids = {s["stage_run_id"]: s["stage_key"] for s in run.get("stages") or []}
    before = [e for e in events if e["seq"] < cutoff]
    after = [e for e in events if e["seq"] >= cutoff]

    def scan(batch: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for event in batch:
            # Keys are read in the execution stage's events only: the earlier stages quote
            # literature numbers. A value of the bundle's results is searched in every event.
            by_key = _stage_of(event, stage_ids) == "execution"
            for path in find_sealed(event.get("payload"), numbers, by_key=by_key):
                found.append({"seq": event["seq"], "type": event.get("type"), "path": path})
            if event.get("summary") and find_sealed(event["summary"], numbers, by_key=False):
                found.append({"seq": event["seq"], "type": event.get("type"), "path": "summary"})
        return found

    leaks = scan(before)
    published = [
        HANDOFF_SCHEMAS[cls]
        for cls in (DatasetSnapshot, HypothesisSet, AnalysisPlan, Lock)
        if HANDOFF_SCHEMAS[cls] in objects
    ]
    object_leaks = [
        {"schema": schema, "path": path}
        for schema in published
        for path in find_sealed(objects[schema], numbers, by_key=False)
    ]
    detail: dict[str, Any] = {
        "first_unseal_seq": cutoff,
        "cutoff_source": source,
        "events_before": len(before),
        "events_after": len(after),
        "numbers_searched": len(numbers),
    }
    control = scan(after)
    if control:
        detail["control"] = f"the matcher found {len(control)} sealed values in events after it"
    else:
        found = find_sealed(bundle.model_dump(mode="json"), numbers, by_key=False)
        if found:
            detail["control"] = "the matcher found the bundle's values in the saved bundle only"
    if leaks or object_leaks:
        detail["leaks"] = (leaks + object_leaks)[:10]
        return Check(
            "seal",
            title,
            FAIL,
            f"{len(leaks)} events before seq {cutoff} and {len(object_leaks)} earlier objects "
            "hold a sealed value",
            detail,
        )
    if "control" not in detail:
        return Check(
            "seal",
            title,
            UNPROVEN,
            "nothing before the unseal holds a sealed value, but the matcher found none after "
            "it either, so it is not shown to work",
            detail,
        )
    return Check(
        "seal",
        title,
        PASS,
        f"no sealed value in {len(before)} events before seq {cutoff} ({source}); "
        f"{detail['control']}",
        detail,
    )


# -- the question -------------------------------------------------------------------------------


def _levels(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, frozenset[str]]:
    """The levels a population keeps, by column (a range has no levels and keeps an empty set)."""
    return {str(r[key]): frozenset(str(v) for v in r.get("levels") or ()) for r in rows}


def question_problems(hypothesis: Mapping[str, Any], planned: Mapping[str, Any]) -> list[str]:
    """Where the locked program of a hypothesis answers another question than the hypothesis
    asks: other exposure or outcome columns, or other rows than the confirmed population the
    question names, or rows the question did not ask for, that the plan does not state
    (``speaks_for.differs``). A population the researcher did not confirm is not the question's,
    so it is not held against the program. A column the program derives (``transforms``) stands
    for the columns it is derived from."""
    program, problems = planned.get("program") or {}, []
    sources = {t["into"]: set(t.get("variables") or ()) for t in program.get("transforms") or ()}
    for role in ("exposure", "outcome"):
        used = set().union(*(sources.get(c, {c}) for c in program.get(role) or ()))
        if set(hypothesis.get(role) or ()) != used:
            problems.append(
                f"{role} {program.get(role)} is not the hypothesis's {hypothesis.get(role)}"
            )
    asked = _levels((p for p in hypothesis.get("population") or () if p.get("confirmed")), "column")
    kept = _levels(program.get("population") or (), "variable")
    scope = planned.get("speaks_for")
    stated = {d.get("column") for d in (scope or {}).get("differs") or ()}
    for column, levels in asked.items():
        if column in stated:
            continue  # the plan says the rows differ from the question's, and how
        if column not in kept:
            problems.append(f"the question keeps rows by {column}; the program keeps them all")
        elif levels != kept[column]:
            problems.append(
                f"{column}: the program keeps {sorted(kept[column])}, the question {sorted(levels)}"
            )
    for column in sorted(set(kept) - set(asked)):
        if scope is not None and not scope.get("differs"):
            problems.append(
                f"the program filters {column}, which the question does not, and says not"
            )
    return problems


def check_question(objects: Mapping[str, Any]) -> Check | None:
    """The locked programs answer the questions the hypotheses ask: the same exposure and
    outcome, the same population, and a filter of another column stated as a difference. None
    for a plan that states for no hypothesis who its result speaks for (written before
    ``speaks_for``), whose filters cannot be read against the question."""
    title = "Each locked program answers the question of its hypothesis"
    hypotheses = (objects.get(HANDOFF_SCHEMAS[HypothesisSet]) or {}).get("hypotheses") or []
    plan = (objects.get(HANDOFF_SCHEMAS[AnalysisPlan]) or {}).get("hypotheses") or []
    if plan and not any("speaks_for" in p for p in plan):
        return None
    if not hypotheses or not plan:
        return Check("question", title, UNPROVEN, "the hypothesis set or the plan was not saved")
    # an entry with no id is named by its place, as the design stage names it
    asked = {h.get("id") or f"H{n}": h for n, h in enumerate(hypotheses, start=1)}
    detail = {p["id"]: question_problems(asked[p["id"]], p) for p in plan if p.get("id") in asked}
    if not detail:
        return Check("question", title, UNPROVEN, "no planned hypothesis is in the hypothesis set")
    wrong = {hid: found for hid, found in detail.items() if found}
    if wrong:
        reason = "; ".join(f"{hid}: {', '.join(found)}" for hid, found in wrong.items())
        return Check("question", title, FAIL, reason, detail)
    return Check("question", title, PASS, f"{len(detail)} programs answer their question", detail)


# -- 4: the verdicts ----------------------------------------------------------------------------


def _main_ids(plan: AnalysisPlan) -> dict[str, str]:
    return {h["id"]: h["program"]["experiment_id"] for h in plan.hypotheses}


def replayed_verdicts(
    plan: AnalysisPlan, bundle: EvidenceBundle, snapshot: DatasetSnapshot
) -> list[dict[str, Any]]:
    """The main verdicts as the stage writes them: the judge on the saved plan and results, then
    the next step settled by the stage's one claim rule over the flags of the bundle, a
    requirement of an earlier stage that failed (read from the saved snapshot) and the forks of
    unconfirmed timing judged again from the saved robustness results. The sentence on the
    comparison adjustment sets (``adjustment_note``: one that places the effect elsewhere against
    the margin, else one that only moves the estimate, else None) is written again from the saved
    results, so a bundle judged by another comparison rule differs here."""
    from logos_execution.report.assessment import second_path_differs, second_path_unproven
    from logos_execution.report.claims import failed_musts
    from logos_execution.report.judge import (
        adjustment_flip_note,
        adjustment_move_note,
        fork_verdict,
        judge,
        main_adjustment,
        settle_next_step,
    )

    results = {r.get("experiment_id"): r for r in bundle.confirmatory_results}
    reported = {v.get("experiment_id"): v for v in bundle.verdicts}
    recomputed = judge(plan, results)
    gates = {v["hypothesis_id"]: v["gate"] for v in recomputed}
    adjustment = {v["hypothesis_id"]: main_adjustment(v) for v in recomputed}
    forks = [
        fork_verdict(
            plan,
            r,
            gate=gates[r["hypothesis_id"]],
            adjustment=adjustment[r["hypothesis_id"]],
        )
        for r in bundle.robustness
        if r.get("kind") == "fork" and r.get("hypothesis_id") in gates
    ]
    for verdict in recomputed:
        saved = reported.get(verdict["experiment_id"]) or {}
        hypothesis = next(h for h in plan.hypotheses if h["id"] == verdict["hypothesis_id"])
        failed = failed_musts(snapshot, hypothesis)

        result = results.get(verdict["experiment_id"])
        flagged = {**verdict, "flags": saved.get("flags") or []}
        settle_next_step(
            plan,
            flagged,
            forks,
            failed,
            unproven=second_path_unproven(result),
            differs=second_path_differs(result),
        )
        verdict.update({k: v for k, v in flagged.items() if k != "flags"})
    # a robustness entry may carry the id of a main program (a description of it): the
    # program's own result is the one the judge reads
    every = {**{r.get("experiment_id"): r for r in bundle.robustness}, **results}
    for verdict in recomputed:
        hid = verdict["hypothesis_id"]
        verdict["adjustment_note"] = adjustment_flip_note(plan, hid, every) or adjustment_move_note(
            plan, hid, every
        )
    return recomputed


#: Keys of a verdict that hold words, not a decision: they are not compared.
_PROSE_KEYS = frozenset({"next_step_note"})


def _decision(key: str, value: Any) -> Any:
    """A verdict value as the stage decides it: a next step as the step an action follows
    (``collect_more_data`` is a replication), so a bundle and the judge name one step."""
    if key == "next_step" and value:
        from logos_analysis.finding import live_step

        return live_step(value) or value
    return value


def check_verdicts(objects: Mapping[str, Any]) -> Check:
    title = "Each verdict equals the judge recomputed on the saved plan and results"
    plan, e_plan = _load(objects, AnalysisPlan)
    bundle, e_bundle = _load(objects, EvidenceBundle)
    snapshot, e_snapshot = _load(objects, DatasetSnapshot)
    if plan is None or bundle is None or snapshot is None:
        return Check(
            "verdicts", title, UNPROVEN, "; ".join(e for e in (e_plan, e_bundle, e_snapshot) if e)
        )
    results = {r.get("experiment_id"): r for r in bundle.confirmatory_results}
    reported = {v.get("experiment_id"): v for v in bundle.verdicts}
    try:
        from logos_execution.report.judge import judge  # noqa: F401
    except ImportError as exc:
        return _nearest_verdicts(title, plan, reported, results, type(exc).__name__)
    try:
        recomputed = replayed_verdicts(plan, bundle, snapshot)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return Check(
            "verdicts", title, FAIL, f"the judge cannot run on the saved plan: {type(exc).__name__}"
        )
    differences: list[str] = []
    for verdict in recomputed:
        saved = reported.get(verdict["experiment_id"])
        if saved is None:
            differences.append(f"{verdict['experiment_id']}: no verdict in the bundle")
            continue
        # the note is prose the handoff takes from the finding; the step itself is compared
        differences.extend(
            f"{verdict['experiment_id']}.{key}: bundle {saved.get(key)!r}, judge {value!r}"
            for key, value in verdict.items()
            if key not in _PROSE_KEYS and _decision(key, saved.get(key)) != _decision(key, value)
        )
    detail = {"recomputed": len(recomputed), "bundle_verdicts": len(bundle.verdicts)}
    if not recomputed:
        return Check("verdicts", title, UNPROVEN, "the plan has no hypothesis to judge", detail)
    if differences:
        return Check(
            "verdicts",
            title,
            FAIL,
            f"{len(differences)} differences",
            {**detail, "diff": differences[:10]},
        )
    return Check(
        "verdicts", title, PASS, f"{len(recomputed)} main verdicts equal the judge's", detail
    )


def _nearest_verdicts(
    title: str,
    plan: AnalysisPlan,
    reported: Mapping[Any, Mapping[str, Any]],
    results: Mapping[Any, Mapping[str, Any]],
    error: str,
) -> Check:
    """When the judge cannot be imported: each hypothesis has a main verdict with the p-value of
    its posted result. This does not recompute the verdict, so the best it can give is unproven."""
    problems: list[str] = []
    for hid, experiment_id in _main_ids(plan).items():
        verdict = reported.get(experiment_id)
        estimate = (results.get(experiment_id) or {}).get("estimate")
        if verdict is None:
            problems.append(f"{hid}: no verdict")
        elif estimate and verdict.get("p") != estimate.get("p_value"):
            problems.append(f"{hid}: the verdict p differs from the result p")
    why = f"logos_execution cannot be imported ({error}); nearest check"
    if problems:
        return Check("verdicts", title, FAIL, f"{why}: {'; '.join(problems)}")
    return Check(
        "verdicts",
        title,
        UNPROVEN,
        f"{why} passed (every hypothesis has a verdict with its result's p), but the verdicts "
        "were not recomputed",
    )


# -- 5: the replicator --------------------------------------------------------------------------


def check_replicator(objects: Mapping[str, Any]) -> Check:
    title = "The replicator's hashes are equal"
    bundle, err = _load(objects, EvidenceBundle)
    if bundle is None:
        return Check("replicator", title, UNPROVEN, err or "no bundle")
    report = bundle.replicator_report
    entries = report.get("entries") or []
    if not entries:
        return Check("replicator", title, UNPROVEN, "the replicator report has no entries")
    unequal = [
        e.get("entry_id") for e in entries if not e.get("now") or e.get("now") != e.get("then")
    ]
    detail = {"entries": len(entries), "unequal": unequal}
    if unequal:
        return Check("replicator", title, FAIL, f"hashes differ or are missing: {unequal}", detail)
    if report.get("all_equal") is not True:
        return Check(
            "replicator", title, FAIL, "every entry is equal but all_equal is not true", detail
        )
    return Check("replicator", title, PASS, f"all {len(entries)} hashes are equal", detail)


# -- 5b: the independent recomputation ------------------------------------------------------------


def check_recompute(out: Path) -> Check:
    title = "Independent recomputation of the confirmatory estimates"
    path = out / RECOMPUTE_REPORT
    if not path.is_file():
        return Check(
            "recompute",
            title,
            UNPROVEN,
            f"{RECOMPUTE_REPORT} was not written; run "
            "python -m logos_eval.e2e_recompute --out <folder> --csv <file>",
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return Check("recompute", title, UNPROVEN, f"{RECOMPUTE_REPORT} is unreadable: {exc}")
    if not isinstance(report, dict):
        return Check("recompute", title, UNPROVEN, f"{RECOMPUTE_REPORT} is not a report")
    programs = report.get("programs") or []
    inputs = report.get("checks") or []
    summary = report.get("summary") or {}
    detail: dict[str, Any] = {"summary": summary, "programs": len(programs)}
    if report.get("ok") is True:
        return Check(
            "recompute", title, PASS, f"all {len(programs)} programs and inputs match", detail
        )
    wrong = [
        str(item.get("experiment_id") or item.get("name"))
        for item in (*inputs, *programs)
        if item.get("status") == "mismatch"
    ]
    if wrong:
        detail["mismatch"] = wrong
        return Check("recompute", title, FAIL, f"mismatch: {', '.join(wrong)}", detail)
    open_ = [p for p in programs if p.get("status") != "match"]
    reasons = sorted({str(p.get("reason")) for p in open_ if p.get("reason")})
    findings = [str(f) for f in report.get("findings") or []]
    why = "; ".join(reasons[:3] or findings[:1]) or "no reason given"
    detail["unproven_reasons"] = reasons
    return Check(
        "recompute",
        title,
        UNPROVEN,
        f"{len(open_)} of {len(programs)} programs are unproven, none mismatch: {why}",
        detail,
    )


# -- 5c: the hand-off to the paper team -----------------------------------------------------------


def _execution_ended(run: Mapping[str, Any]) -> bool:
    return _latest_stages(run).get("execution", {}).get("status") in _ENDED


def check_contract(objects: Mapping[str, Any], run: Mapping[str, Any]) -> Check:
    title = "Hand-off objects match the contract and the paper's inputs are present"
    version = f"contract version {CONTRACT_VERSION}"
    invalid: list[str] = []
    absent: list[str] = []
    valid: list[str] = []
    for cls in CHECKED_HANDOFF:
        loaded, error = _load(objects, cls)
        schema_id = HANDOFF_SCHEMAS[cls]
        if loaded is not None:
            valid.append(schema_id)
        elif schema_id in objects:
            invalid.append(error or schema_id)
        else:
            absent.append(schema_id)
    needed = {HANDOFF_SCHEMAS[cls] for cls in (*PAPER_INPUTS, HypothesisSet)}
    missing = sorted(needed & set(absent))
    detail = {
        "contract_version": CONTRACT_VERSION,
        "valid": valid,
        "invalid": invalid,
        "missing": missing,
        "paper_reads": [HANDOFF_SCHEMAS[cls] for cls in PAPER_INPUTS],
    }
    if invalid:
        return Check("contract", title, FAIL, f"{'; '.join(invalid)} ({version})", detail)
    if missing and _execution_ended(run):
        return Check(
            "contract", title, FAIL, f"not saved: {', '.join(missing)} ({version})", detail
        )
    if missing:
        return Check(
            "contract",
            title,
            UNPROVEN,
            f"not saved: {', '.join(missing)}, and the execution stage has not ended ({version})",
            detail,
        )
    return Check("contract", title, PASS, f"{len(valid)} objects validate ({version})", detail)


def check_result_package_saved(objects: Mapping[str, Any]) -> Check | None:
    """The result package that the writing stage reads: valid, traceable and not blocked. None
    when the driver saved none, so a run that predates it is neither failed nor made unproven."""
    title = "The result package the writing stage reads is valid and traceable"
    raw = objects.get(PLATFORM_EXPERIMENT_RESULT)
    if raw is None:
        return None
    key = "result_package"
    try:
        package = ExperimentResultPackage.model_validate(raw)
    except ValidationError as exc:
        return Check(key, title, FAIL, f"does not match the contract ({exc.error_count()} errors)")
    problems = check_result_package(package)
    if problems:
        return Check(key, title, FAIL, "; ".join(problems[:5]), {"problems": problems})
    if package.status == "blocked":
        return Check(key, title, FAIL, "the package is blocked, so the writing stage refuses it")
    detail = {
        "status": package.status,
        "verdicts": len(package.results.verdicts),
        "missing_items": [m.item for m in package.quality.validation.missing_items],
    }
    return Check(
        key,
        title,
        PASS,
        f"{len(package.results.verdicts)} verdicts, {len(detail['missing_items'])} missing items "
        "named",
        detail,
    )


# -- 6: no row in the out folder ---------------------------------------------------------------


_CELL_MAX_BYTES = 2**31 - 1  # the largest limit csv accepts on every platform


def rare_cells(csv_path: Path) -> list[str]:
    """A deterministic sample of string cells that occur at most twice in the table."""
    counts: Counter[str] = Counter()
    csv.field_size_limit(_CELL_MAX_BYTES)  # a free-text survey answer can pass the default limit
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            for cell in row:
                cell = cell.strip()
                if _is_identifier(cell) or (
                    len(cell) >= _CELL_MIN_LENGTH and not _is_numeric_text(cell)
                ):
                    counts[cell] += 1
    rare = [cell for cell, n in counts.items() if n <= _CELL_MAX_COUNT]
    rare.sort(key=lambda cell: hashlib.sha256(cell.encode()).hexdigest())
    return rare[:_CELL_SAMPLE]


def _is_identifier(text: str) -> bool:
    """A long whole number: an id of a row, which a purely numeric table still holds."""
    return text.isdigit() and len(text) >= _ID_MIN_LENGTH


def _found(cell: str, text: str) -> bool:
    """An id counts only as a whole number, so ``100123`` is not found inside ``0.1001234``."""
    if _is_identifier(cell):
        return re.search(rf"(?<![\d.]){cell}(?![\d.])", text) is not None
    return cell in text


def _is_numeric_text(text: str) -> bool:
    try:
        float(text.replace(",", ""))
    except ValueError:
        return False
    return True


def out_text(out: Path) -> str:
    """Everything in the out folder except the proof itself, as text."""
    parts: list[str] = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in (PROOF_JSON, PROOF_MD):
            parts.append(path.read_text(encoding="utf-8", errors="replace"))
    return _TOKEN_COUNT.sub("", "\n".join(parts))


def check_no_row_leak(csv_path: Path | None, out: Path) -> Check:
    title = "No row of the input table is in the out folder"
    if csv_path is None or not csv_path.is_file():
        return Check("row_leak", title, UNPROVEN, "the input table was not given")
    try:
        cells = rare_cells(csv_path)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return Check("row_leak", title, UNPROVEN, f"the table cannot be read: {type(exc).__name__}")
    if not cells:
        return Check("row_leak", title, UNPROVEN, "the table has no rare cell or id to look for")
    text = out_text(out)
    # Positive control: the same scan must find a cell planted in a copy of the text.
    planted = cells[0]
    if not _found(planted, f"{text}\n{planted}"):
        return Check("row_leak", title, UNPROVEN, "the scan did not find a planted cell")
    leaked = [cell for cell in cells if _found(cell, text)]
    detail = {"cells_sampled": len(cells), "leaked": len(leaked)}
    if leaked:
        return Check(
            "row_leak", title, FAIL, f"{len(leaked)} sampled cells are in the folder", detail
        )
    return Check(
        "row_leak",
        title,
        PASS,
        f"none of {len(cells)} rare cells is in the folder; the scan finds a planted cell",
        detail,
    )


# -- 7: facts per stage ---------------------------------------------------------------------------


def _minutes(stage: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> float | None:
    start, end = _when(stage.get("created_at")), _when(stage.get("finished_at"))
    if start is None or end is None:
        stamps = [m for m in (_when(e.get("ts")) for e in events) if m is not None]
        if len(stamps) < 2:
            return None
        start, end = min(stamps), max(stamps)
    return round((end - start).total_seconds() / 60, 1)


def _tokens(events: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The last cost event of each stage run, summed: the engine reports a running total."""
    last: dict[str, Mapping[str, Any]] = {}
    for event in events:
        if event.get("type") == "run.cost":
            last[event.get("stage_run_id") or ""] = event.get("payload") or {}
    if not last:
        return None
    roles: dict[str, dict[str, int]] = {}
    for payload in last.values():
        for role, usage in (payload.get("usage") or {}).items():
            slot = roles.setdefault(role, {"input": 0, "output": 0})
            slot["input"] += int(usage.get("input_tokens") or 0)
            slot["output"] += int(usage.get("output_tokens") or 0)
    total = sum(v["input"] + v["output"] for v in roles.values())
    return {"total": total, "by_role": roles}


def _ends(event: Mapping[str, Any], suffix: str) -> bool:
    return str(event.get("type", "")).endswith(suffix)


def stage_facts(saved: Saved) -> dict[str, dict[str, Any]]:
    stage_ids = {s["stage_run_id"]: s["stage_key"] for s in saved.run.get("stages") or []}
    latest = _latest_stages(saved.run)
    answers = saved.run.get("answers") or []
    facts: dict[str, dict[str, Any]] = {}
    for key in STAGES:
        events = [e for e in saved.events if _stage_of(e, stage_ids) == key]
        states: dict[str, str] = {}
        for event in events:
            if _ends(event, ".item"):
                payload = event.get("payload") or {}
                states[payload.get("key")] = payload.get("state")
        stage = latest.get(key, {})
        facts[key] = {
            "status": stage.get("status"),
            "events": len(events),
            "minutes": _minutes(stage, events) if events else None,
            "tokens": _tokens(events),
            "cost": None,  # events carry tokens, not money
            "repair_attempts": sum(
                1
                for e in events
                if _ends(e, ".agent.done")
                and str((e.get("payload") or {}).get("agent", "")).startswith("repair-")
            ),
            "cannot_repair": sum(
                1
                for e in events
                if _ends(e, ".agent.tool")
                and (e.get("payload") or {}).get("tool") == "cannot_repair"
            ),
            "questions_asked": sum(1 for e in events if e.get("type") == "run.gate_opened"),
            "questions_answered": sum(1 for a in answers if a.get("stage") == key),
            "gaps": {
                "items_needing_the_researcher": sorted(
                    k for k, s in states.items() if s == "needs_you"
                ),
                "assumptions": sum(1 for e in events if _ends(e, ".assumption")),
            },
        }
    return facts


def _count(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def stage_counters(saved: Saved) -> dict[str, dict[str, Any]]:
    """Counts per stage from the events alone. A counter is information, never a pass or a fail,
    and an event type that is not in the timeline counts as 0. The events carry no start of a
    repair task, so a started repair is one whose agent ended; a miscorrection is not in the
    events and is not counted."""
    stage_ids = {s["stage_run_id"]: s["stage_key"] for s in saved.run.get("stages") or []}
    counters: dict[str, dict[str, Any]] = {}
    for key in STAGES:
        events = [e for e in saved.events if _stage_of(e, stage_ids) == key]
        states: dict[str, str] = {}
        regressions = 0
        actions: Counter[str] = Counter()
        row: dict[str, Any] = {
            "repairs_started": 0,
            "repairs_green": 0,
            "repairs_not_accepted": 0,
            "items_left_red": 0,
            "items_left_needs_you": 0,
            "regressions": 0,
            "gates_opened": 0,
            "review_rounds": 0,
            "review_findings": 0,
            "review_blocking": 0,
            "inbox_items": 0,
            "tool_errors": 0,
            "failed_calls": 0,
            "rejections": 0,
            "ask_limit_mentions": 0,
        }
        for event in events:
            payload = event.get("payload") or {}
            if event.get("type") == "run.gate_opened":
                row["gates_opened"] += 1
            elif _ends(event, ".item"):
                item, state = payload.get("key"), payload.get("state")
                if states.get(item) == "green" and state in ("red", "needs_you"):
                    regressions += 1
                states[item] = state
            elif _ends(event, ".agent.done"):
                row["tool_errors"] += _count(payload.get("tool_errors"))
                row["failed_calls"] += _count(payload.get("failed_calls"))
                row["rejections"] += _count(payload.get("rejections"))
                if str(payload.get("agent", "")).startswith("repair-"):
                    row["repairs_started"] += 1
                    green = payload.get("reason") == "accepted"
                    row["repairs_green" if green else "repairs_not_accepted"] += 1
            elif _ends(event, ".action"):
                actions[str(payload.get("outcome"))] += 1
            elif _ends(event, ".review"):
                row["review_rounds"] += 1
                row["review_findings"] += _count(payload.get("findings"))
                row["review_blocking"] += _count(payload.get("blocking"))
            elif _ends(event, ".inbox_item"):
                row["inbox_items"] += 1
            text = json.dumps(event, default=str).lower()
            if "asklimit" in text or "limit reached" in text:
                row["ask_limit_mentions"] += 1
        row["items_left_red"] = sum(1 for s in states.values() if s == "red")
        row["items_left_needs_you"] = sum(1 for s in states.values() if s == "needs_you")
        row["regressions"] = regressions
        row["actions"] = dict(sorted(actions.items()))
        counters[key] = row
    return counters


def verdict_rows(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    bundle, _ = _load(objects, EvidenceBundle)
    if bundle is None:
        return []
    results = {r.get("experiment_id") for r in bundle.confirmatory_results}
    return [
        {
            "hypothesis_id": v.get("hypothesis_id"),
            "verdict": v.get("verdict"),
            "gate": v.get("gate"),
            "source_record_id": v.get("experiment_id"),
            "source_result_in_bundle": v.get("experiment_id") in results,
            "interpretation_row": v.get("row"),
        }
        for v in bundle.verdicts
    ]


def check_facts(
    saved: Saved, last_stage: str = STAGES[-1]
) -> tuple[Check, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    title = "Facts per stage and the source of each verdict"
    facts = stage_facts(saved)
    verdicts = verdict_rows(saved.objects)
    scope = STAGES[: STAGES.index(last_stage) + 1]
    silent = [key for key, f in facts.items() if not f["events"] and key in scope]
    detail = {"stages": facts, "verdicts": verdicts}
    if silent:
        reason = f"the timeline has no event of: {', '.join(silent)}"
        return Check("facts", title, UNPROVEN, reason, detail), facts, verdicts
    if not verdicts:
        return (
            Check("facts", title, UNPROVEN, "the bundle holds no verdict", detail),
            facts,
            verdicts,
        )
    return (
        Check("facts", title, PASS, "facts read from the timeline and the bundle", detail),
        facts,
        verdicts,
    )


# -- provenance ----------------------------------------------------------------------------


def frozen_commit(value: str | Path | None = None) -> str | None:
    """The frozen commit: ``value`` is the commit or a file that holds it; without a value the
    ``FROZEN_FILE`` is read. ``None`` means no freeze."""
    if value is not None and not Path(str(value)).is_file():
        return str(value).strip() or None
    path = FROZEN_FILE if value is None else Path(str(value))
    return path.read_text(encoding="utf-8").strip() or None if path.is_file() else None


def git_head() -> str | None:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def provenance(
    scorer_file: Path, frozen: str | Path | None = None, run_commit: str | None = None
) -> dict[str, Any]:
    """The git commit, the hash of the scorer file and whether the commit is the frozen one.

    The commit is the one the driver saved when the run started (``run_commit``); a saved run
    without it falls back to the HEAD of this checkout at the time of the call.

    ``freeze`` is ``not_frozen`` when no frozen commit is given, else ``pass`` or ``fail``."""
    commit = run_commit or git_head()
    frozen_sha = frozen_commit(frozen)
    freeze = NOT_FROZEN if frozen_sha is None else PASS if commit == frozen_sha else FAIL
    return {
        "commit": commit,
        "scorer_file": scorer_file.name,
        "scorer_sha256": hashlib.sha256(scorer_file.read_bytes()).hexdigest(),
        "frozen_commit": frozen_sha,
        "freeze": freeze,
    }


def check_freeze(info: Mapping[str, Any]) -> Check:
    title = "The run's commit is the frozen commit"
    if info["freeze"] == PASS:
        return Check("freeze", title, PASS, f"commit {info['commit']} is the frozen commit")
    reason = f"commit {info['commit'] or 'unknown'} differs from the frozen {info['frozen_commit']}"
    return Check("freeze", title, FAIL, reason)


# -- the proof -----------------------------------------------------------------------------


def build_proof(
    out: Path,
    csv_path: Path | None,
    frozen: str | Path | None = None,
    last_stage: str = STAGES[-1],
) -> dict[str, Any]:
    saved = load_saved(out)
    info = provenance(Path(__file__), frozen, saved.run.get("commit"))
    facts_check, facts, verdicts = check_facts(saved, last_stage)
    checks = [
        check_stages(saved.run, last_stage),
        check_hash_chain(saved.objects),
        check_seal(saved.events, saved.objects, saved.run),
        check_verdicts(saved.objects),
        check_replicator(saved.objects),
        check_recompute(out),
        check_contract(saved.objects, saved.run),
        check_no_row_leak(csv_path, out),
        facts_check,
    ]
    if (packaged := check_result_package_saved(saved.objects)) is not None:
        checks.append(packaged)
    if (question := check_question(saved.objects)) is not None:
        checks.append(question)
    if info["freeze"] != NOT_FROZEN:
        checks.append(check_freeze(info))
    return {
        "run_id": saved.run.get("run_id"),
        "provenance": info,
        "contract_version": CONTRACT_VERSION,
        "overall": rollup(c.status for c in checks),
        "checks": [asdict(c) for c in checks],
        "stage_facts": facts,
        "counters": stage_counters(saved),
        "verdicts": verdicts,
        "researcher_answers": saved.run.get("answers") or [],
    }


def exit_code(proof: Mapping[str, Any]) -> int:
    return 0 if all(c["status"] == PASS for c in proof["checks"]) else 1


def render_markdown(proof: Mapping[str, Any]) -> str:
    lines = [f"# End-to-end proof of run {proof.get('run_id') or 'unknown'}", ""]
    lines.append(f"Overall: **{proof['overall']}**")
    info = proof.get("provenance")
    if info:
        lines += [
            "",
            f"Commit: {info['commit'] or 'unknown'}. Scorer {info['scorer_file']}: "
            f"sha256 {info['scorer_sha256']}.",
        ]
        lines.append(
            "Not frozen: no frozen commit was given, so the commit is not checked."
            if info["freeze"] == NOT_FROZEN
            else f"Frozen commit: {info['frozen_commit']} ({info['freeze']})."
        )
    lines += ["", "| Check | Result | Reason |", "| --- | --- | --- |"]
    for check in proof["checks"]:
        reason = str(check["reason"]).replace("|", "/")
        lines.append(f"| {check['title']} | {check['status']} | {reason} |")
    for check in proof["checks"]:
        if check["key"] == "hash_chain":
            lines += ["", "## Links of the hash chain", ""]
            lines += [
                f"- {i['status']}: {i['link']} ({i['reason']})" for i in check["detail"]["links"]
            ]
    lines += ["", "## Facts per stage", ""]
    lines += ["| Stage | Status | Minutes | Tokens | Repairs | Cannot repair | Questions | Gaps |"]
    lines += ["| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, f in proof["stage_facts"].items():
        tokens = f["tokens"]["total"] if f["tokens"] else "n/a"
        gaps = f["gaps"]
        gap_text = (
            f"{len(gaps['items_needing_the_researcher'])} items, {gaps['assumptions']} assumptions"
        )
        lines.append(
            f"| {key} | {f['status']} | {f['minutes'] if f['minutes'] is not None else 'n/a'} "
            f"| {tokens} | {f['repair_attempts']} | {f['cannot_repair']} "
            f"| {f['questions_asked']} asked, {f['questions_answered']} answered | {gap_text} |"
        )
    lines += ["", "Cost in money is not carried by the events.", "", "## Counters", ""]
    lines += [
        f"Contract version: {proof.get('contract_version', 'unknown')}. Counters come from the "
        "events only and are neither a pass nor a fail.",
        "",
        "| Stage | Repairs | Green | Left red | Left needs_you | Regressions | Actions | Gates "
        "| Review rounds | Findings (blocking) | Inbox | Tool errors | Rejections | Ask limit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, c in (proof.get("counters") or {}).items():
        actions = ", ".join(f"{k} {v}" for k, v in c["actions"].items()) or "none"
        lines.append(
            f"| {key} | {c['repairs_started']} | {c['repairs_green']} | {c['items_left_red']} "
            f"| {c['items_left_needs_you']} | {c['regressions']} | {actions} | {c['gates_opened']} "
            f"| {c['review_rounds']} | {c['review_findings']} ({c['review_blocking']}) "
            f"| {c['inbox_items']} | {c['tool_errors']} | {c['rejections']} "
            f"| {c['ask_limit_mentions']} |"
        )
    lines += ["", "## Verdicts", ""]
    lines += ["| Hypothesis | Verdict | Gate | Source record |", "| --- | --- | --- | --- |"]
    for v in proof["verdicts"]:
        lines.append(
            f"| {v['hypothesis_id']} | {v['verdict']} | {v['gate']} | {v['source_record_id']} |"
        )
    lines += ["", "## Answers of the scripted researcher", ""]
    for a in proof["researcher_answers"]:
        place = a.get("gate_id") or a["kind"]  # taking the PI's advice answers no gate
        lines.append(f"- {a['stage']} / {place}: {a['rule']} -> {json.dumps(a.get('answer'))}")
    return "\n".join(lines) + "\n"


def write_proof(out: Path, proof: Mapping[str, Any]) -> None:
    (out / PROOF_JSON).write_text(
        json.dumps(proof, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    (out / PROOF_MD).write_text(render_markdown(proof), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild the proof of a saved out folder:
    ``python -m logos_eval.e2e_checks OUT [CSV] [--frozen COMMIT_OR_FILE] [--last-stage KEY]``."""
    parser = argparse.ArgumentParser(prog="logos_eval.e2e_checks", description=main.__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--frozen", help="the frozen commit, or a file that holds it")
    parser.add_argument(
        "--last-stage",
        choices=STAGES,
        default=STAGES[-1],
        help="the last stage the proof requires to be accepted; later stages are only listed",
    )
    args = parser.parse_args(argv)
    proof = build_proof(args.out, args.csv, args.frozen, args.last_stage)
    write_proof(args.out, proof)
    return exit_code(proof)


if __name__ == "__main__":
    raise SystemExit(main())
