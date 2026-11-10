"""Measure whether the review agents catch seeded flaws, and whether a second pass adds anything.

Each seeded flaw is a JSON edit of a real stage output (``fixtures/review_flaws/flaws.json``). For
every flaw the bench shows the edited output to the stage's own reviewer (the same system prompt,
duty, taxonomy and output size, built by ``object_guard`` from the stage's own text, with the
stored records the stage lets its reviewer read, built from the run's files by ``bench_records``)
and scores the
findings by code: a finding catches the flaw when it is anchored at the edited field or its text
holds one of the flaw's terms; any other finding on that case is noise. Unedited outputs, reviewed
several times, measure the false alarms. With two passes, pass two sees the output and the findings
of pass one; the harness's own second round shows the reviewer only the output after a repair, so
this loop is written here. The scoring is plain counting: no model text becomes a number. The bench
spends model quota, so run it only on purpose. The key comes from the model file or from
deploy/.env.

    python -m logos_eval.review_flaws --model-file model.json --objects DIR

``DIR`` holds the clean outputs of one run: ``hypothesis.set.v1.json``,
``hypothesis.literature_base.v1.json``, ``dataset.snapshot.v1.json``,
``experiment_design.plan.v1.json`` and ``execution.bundle.v1.json``.

Every flaw edit names fields by position, so a flaw file fits one chain of outputs: ``flaws.json``
fits the survey chain, ``flaws_planted.json`` the planted student-table chain (hypothesis, dataset
and plan flaws only; pass ``--flaws``). Besides recall, the report gives the precision of the
findings, the false alarms on the clean controls, and whether a finding that names a flaw would
reach the question the gate puts to the researcher. A live gate is not run, so "reached" is read
from the text the gate would show (see ``reached_question``). A stage with few flaws is reported
as a small set.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_contract.handoff_dataset import NO_TIMELINE, Timeline
from logos_engine import BudgetExhausted, StageCapReached
from logos_engine.harness import bound_workspace, object_guard

# the text normaliser and the output cutter of the guard: the bench must judge a quote and a cut
# exactly as the guard does
from logos_engine.harness.guard import _normal, _shown, flatten
from logos_engine.harness.review import REVIEWERS_FAILED, Verification, review_words
from logos_experiment_design.review import exposure_time_status

from logos_eval.env import bench_model
from logos_eval.quote_support import build_host

DEFAULT_FLAWS = Path(__file__).resolve().parents[2] / "fixtures" / "review_flaws" / "flaws.json"
#: Most tokens one bench run may spend (about 80 reviews; the dataset and plan outputs are the
#: largest, near 15 000 tokens each, and a review that reads sends them again for each read).
DEFAULT_BUDGET = 2_000_000
DEFAULT_CONTROLS = 3
#: A stage with fewer seeded flaws than this is reported as a small set: read its rates as counts.
SMALL_SET = 10
#: The key that carries the findings of pass one into the object pass two reads.
EARLIER = "earlier_review"
_SECOND_PASS_DUTY = (
    f" The key {EARLIER} lists the findings of an earlier review of this output. Do not repeat "
    f"them and do not anchor on {EARLIER}; report only the problems that review missed."
)


class FlawError(ValueError):
    pass


@dataclass(frozen=True)
class StageSpec:
    """Where a stage keeps its reviewer and how its reviewed object is built from a run's files."""

    key: str
    module: str
    guard: str
    objects: tuple[str, ...]


STAGES: dict[str, StageSpec] = {
    spec.key: spec
    for spec in (
        StageSpec(
            "hypothesis",
            "logos_hypothesis.review",
            "SKEPTIC",
            ("hypothesis.set.v1.json", "hypothesis.literature_base.v1.json"),
        ),
        StageSpec("dataset", "logos_dataset.review", "AUDITOR", ("dataset.snapshot.v1.json",)),
        StageSpec(
            "experiment-design",
            "logos_experiment_design.review",
            "METHODOLOGIST",
            ("experiment_design.plan.v1.json",),
        ),
        StageSpec("execution", "logos_execution.review", "SKEPTIC", ("execution.bundle.v1.json",)),
    )
}


@dataclass(frozen=True)
class Flaw:
    id: str
    stage: str
    object: str
    edits: tuple[Mapping[str, Any], ...]
    description: str
    expected_terms: tuple[str, ...]
    also_paths: tuple[str, ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        return (*(e["path"] for e in self.edits), *self.also_paths)


@dataclass
class Reviewed:
    """What a stage reviewer needs: its prompt parts, and the object it reviews."""

    name: str
    taxonomy: frozenset[str]
    duty: str
    object_name: str
    max_chars: int
    #: The stored records the reviewer may read, as the stage lists them (see ``bench_records``).
    records: Mapping[str, Any] = field(default_factory=dict)


# -- the flaws ------------------------------------------------------------------------------------


def load_flaws(path: Path) -> list[Flaw]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FlawError(f"cannot read {path.name}: {type(exc).__name__}: {exc}") from exc
    flaws: list[Flaw] = []
    for row in rows:
        try:
            flaw = Flaw(
                id=row["id"],
                stage=row["stage"],
                object=row["object"],
                edits=tuple(row["edits"]),
                description=row["description"],
                expected_terms=tuple(row["expected_terms"]),
                also_paths=tuple(row.get("also_paths", ())),
            )
        except (KeyError, TypeError) as exc:
            raise FlawError(
                f"{path.name}: a flaw is malformed: {type(exc).__name__}: {exc}"
            ) from exc
        if flaw.stage not in STAGES:
            raise FlawError(f"{flaw.id}: stage {flaw.stage!r} is not in {sorted(STAGES)}")
        if not flaw.edits or not flaw.expected_terms:
            raise FlawError(f"{flaw.id}: a flaw needs edits and expected terms")
        for edit in flaw.edits:
            if not edit.get("path") or ("set" in edit) == ("replace" in edit):
                raise FlawError(f"{flaw.id}: an edit needs a path and exactly one of set, replace")
        flaws.append(flaw)
    if len({f.id for f in flaws}) != len(flaws):
        raise FlawError(f"{path.name}: flaw ids are not distinct")
    return flaws


def _step(node: Any, key: str, flaw_id: str, path: str) -> Any:
    try:
        if isinstance(node, list):
            return node[int(key)]
        return node[key]
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise FlawError(f"{flaw_id}: the path {path!r} does not exist in the object") from exc


def apply_edits(obj: Mapping[str, Any], flaw: Flaw) -> dict[str, Any]:
    """A deep copy of ``obj`` with the edits of ``flaw`` applied in order. The path is dotted, a
    list index is a number. ``set`` writes a value (a dict may get a new key); ``replace`` swaps a
    text inside a string and fails when it is not there."""
    edited = copy.deepcopy(dict(obj))
    for edit in flaw.edits:
        path = edit["path"]
        *parents, last = path.split(".")
        node: Any = edited
        for key in parents:
            node = _step(node, key, flaw.id, path)
        if "replace" in edit:
            old, new = edit["replace"]
            text = _step(node, last, flaw.id, path)
            if not isinstance(text, str) or old not in text:
                raise FlawError(f"{flaw.id}: {old!r} is not in the text at {path!r}")
            value: Any = text.replace(old, new, 1)
        else:
            value = edit["set"]
        if isinstance(node, list):
            _step(node, last, flaw.id, path)
            node[int(last)] = value
        elif isinstance(node, dict):
            node[last] = value
        else:
            raise FlawError(f"{flaw.id}: the path {path!r} does not end in a container")
    return edited


# -- the clean objects ----------------------------------------------------------------------------


def _read(directory: Path, name: str) -> Any:
    try:
        return json.loads((directory / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FlawError(f"cannot read {name} in {directory}: {type(exc).__name__}") from exc


def _hypothesis_object(directory: Path) -> dict[str, Any]:
    """The selected hypotheses as candidates and the cards they cite, in order of first citation."""
    selected = _read(directory, "hypothesis.set.v1.json")["hypotheses"]
    stored = _read(directory, "hypothesis.literature_base.v1.json")["evidence_cards"]
    by_id = {c["card_id"]: c for c in stored}
    cited: list[str] = []
    for entry in selected:
        for step in entry["evidence_trail"]:
            cited += [c for c in step.get("card_ids") or [] if c not in cited]
    return {"candidates": selected, "evidence_cards": [by_id[c] for c in cited if c in by_id]}


def base_object(spec: StageSpec, directory: Path) -> dict[str, Any]:
    """The clean object a stage's reviewer reads, built from the files of one run the way the
    stage's ``reviewed`` function builds it from its workspace."""
    if spec.key == "hypothesis":
        return _hypothesis_object(directory)
    module = importlib.import_module(spec.module)
    stored = _read(directory, spec.objects[0])
    try:
        # the dataset stage's reviewer also reads working objects that the snapshot does not publish
        shown = {
            key: stored[key] for key in module._ORDER if spec.key != "dataset" or key in stored
        }
    except KeyError as exc:
        raise FlawError(f"{spec.objects[0]} has no {exc.args[0]!r}") from exc
    if spec.key == "experiment-design":
        # the stage shows the time zero of each causal claim right after the hypotheses
        shown = {
            "hypotheses": shown.pop("hypotheses"),
            "time_zero": _time_zero(stored, directory),
            **shown,
        }
    return shown


def _time_zero(plan: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """The ``time_zero`` part of the plan the reviewer is shown, from the plan and the timeline of
    the dataset snapshot: for each causal claim, the time zero its protocol states and how far the
    place of its exposure is settled."""
    stated = _read(directory, "dataset.snapshot.v1.json").get("timeline")
    timeline = Timeline.model_validate(stated) if stated else NO_TIMELINE
    found: dict[str, Any] = {}
    for h in plan["hypotheses"]:
        if h["claim_type"] != "causal":
            continue
        exposure = ((h["estimand"] or {}).get("exposure") or {}).get("variable")
        found[h["id"]] = {
            "stated": (h["protocol"] or {}).get("time_zero", ""),
            "exposure": exposure,
            "exposure_time_status": exposure_time_status(
                timeline, exposure, (h.get("program") or {}).get("outcome") or []
            ),
        }
    return found


def bench_records(spec: StageSpec, directory: Path) -> dict[str, Any]:
    """The records a stage's reviewer may read, built from the files of one run under the names the
    stage lists: hypothesis ``cards`` (the papers' abstracts are not in the files, so ``papers``
    is missing), dataset ``profile``, experiment-design ``profile`` and ``dictionary`` (the
    decision rules and SESOI statements are inside the plan the reviewer is shown). Execution
    reads none."""
    if spec.key == "hypothesis":
        cards = _read(directory, "hypothesis.literature_base.v1.json")["evidence_cards"]
        return {"cards": {c["card_id"]: c for c in cards}}
    if spec.key in ("dataset", "experiment-design"):
        snapshot = _read(directory, "dataset.snapshot.v1.json")
        if spec.key == "dataset":
            return {"profile": snapshot.get("profile") or {}}
        return {
            "findings": snapshot.get("findings") or [],
            "dictionary": {row["column"]: row for row in snapshot["dictionary"]},
        }
    return {}


def reviewed_parts(spec: StageSpec, directory: Path | None = None) -> Reviewed:
    module = importlib.import_module(spec.module)
    guard = getattr(module, spec.guard)
    records = bench_records(spec, directory) if directory is not None else {}
    return Reviewed(
        guard.name, guard.taxonomy, module.DUTY, module.OBJECT, module.MAX_CHARS, records
    )


def _case_records(reviewed: Reviewed, obj: Mapping[str, Any]) -> dict[str, Any]:
    """The records of a case. A card the case's object carries replaces the stored one, so a flaw
    seeded in a card is not contradicted by the clean file."""
    found = dict(reviewed.records)
    if "cards" in found:
        found["cards"] = {
            **found["cards"],
            **{c["card_id"]: c for c in obj.get("evidence_cards", [])},
        }
    return found


# -- one review -----------------------------------------------------------------------------------


@dataclass
class Found:
    category: str
    severity: str
    path: str
    evidence: str
    failure_scenario: str
    fix: str
    #: How the flaw was matched: ``path``, ``terms`` or ``None`` (noise).
    match: str | None = None
    #: The verdict of the reviewer's own check: ``confirmed`` or ``plausible``.
    verification: str = ""


@dataclass
class PassResult:
    findings: list[Found] = field(default_factory=list)
    #: Findings the loop of the harness would drop (rejected, off taxonomy, or on the earlier
    #: review).
    dropped: int = 0
    answered: bool = True
    tokens: int = 0


class _Workspace:
    """The two methods the reviewer uses on a workspace, to read back a failed reviewer."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}

    def get(self, name: str) -> Any:
        return self.store.get(name)

    def put(self, name: str, value: Any, actor: Any) -> int:
        self.store[name] = value
        return 1


def _leaf_of(lines: Mapping[str, str], path: str, evidence: str) -> str | None:
    """The shown line a finding is about: its anchor when that is a line, else the one line under
    it that holds the evidence."""
    if path in lines:
        return path
    quote = _normal(evidence).strip(". ")
    under = [p for p, t in lines.items() if p.startswith(path + ".") and quote in _normal(t)]
    return under[0] if len(under) == 1 and quote else None


def question_words(findings: Sequence[Found]) -> str:
    """The words the gate would put before the researcher for these findings, built by the
    harness's own ``review_words``: only the confirmed findings, each as its failure scenario and
    its fix, with no anchor and no evidence."""
    shown = [
        {"failure_scenario": f.failure_scenario, "fix": f.fix}
        for f in findings
        if f.verification == Verification.confirmed.value
    ]
    return review_words({"found": shown}, {})


def reached_question(flaw: Flaw, findings: Sequence[Found]) -> tuple[bool, bool]:
    """Two offline readings of "the finding reached the question". The first: a finding that names
    the flaw was confirmed, so the gate would show it. The second: the words the gate shows (not the
    anchor) also hold a term of the flaw. A live gate is not run: this is the text the gate would
    show, not the question as a researcher sees it."""
    named = [f for f in findings if f.match is not None]
    if not any(f.verification == Verification.confirmed.value for f in named):
        return False, False
    shown = question_words(named).lower()
    return True, any(term.lower() in shown for term in flaw.expected_terms)


def classify(flaw: Flaw, lines: Mapping[str, str], found: Found) -> str | None:
    """``path`` when the finding is about a field the flaw touches, ``terms`` when its text holds a
    term of the flaw, else ``None``."""
    leaf = _leaf_of(lines, found.path, found.evidence)
    if leaf is not None and any(leaf == p or leaf.startswith(p + ".") for p in flaw.paths):
        return "path"
    text = f"{found.evidence} {found.failure_scenario} {found.fix}".lower()
    if any(term.lower() in text for term in flaw.expected_terms):
        return "terms"
    return None


async def review_pass(
    host: Any,
    reviewed: Reviewed,
    obj: Mapping[str, Any],
    earlier: Sequence[Found] | None,
) -> PassResult:
    """One call of the stage's reviewer on ``obj``. With ``earlier`` the object also carries the
    findings of a first pass, shown first so that a long object cuts its own tail, not them."""
    shown: Mapping[str, Any] = obj
    duty = reviewed.duty
    if earlier is not None:
        notes = [
            {
                "anchor": f.path,
                "category": f.category,
                "severity": f.severity,
                "evidence": f.evidence,
                "failure_scenario": f.failure_scenario,
            }
            for f in earlier
        ]
        shown = {EARLIER: notes, **obj}
        duty += _SECOND_PASS_DUTY
    records = _case_records(reviewed, obj)
    guard = object_guard(
        reviewed.name,
        set(reviewed.taxonomy),
        duty,
        lambda _ws: shown,
        object_name=reviewed.object_name,
        max_chars=reviewed.max_chars,
        records=lambda _ws: records,
    )
    workspace = _Workspace()
    result = PassResult()
    before = host.usage.total
    with bound_workspace(workspace):  # type: ignore[arg-type]  # the guard reads two methods
        try:
            raw = await guard.review(host, None)
            for item in raw:
                if not item.anchor.strip() or not item.evidence.strip():
                    result.dropped += 1
                    continue
                if item.category not in guard.taxonomy:
                    result.dropped += 1
                    continue
                path = item.anchor.removeprefix(reviewed.object_name + ".")
                if path.split(".")[0] == EARLIER:
                    result.dropped += 1
                    continue
                verdict = await guard.verify(host, item)
                if verdict is Verification.rejected:
                    result.dropped += 1
                    continue
                result.findings.append(
                    Found(
                        item.category,
                        item.severity.value,
                        path,
                        item.evidence,
                        item.failure_scenario,
                        item.fix,
                        verification=verdict.value,
                    )
                )
        finally:
            result.tokens = host.usage.total - before
    result.answered = not workspace.get(REVIEWERS_FAILED)
    return result


# -- the cases ------------------------------------------------------------------------------------


@dataclass
class CaseResult:
    id: str
    stage: str
    #: ``flaw`` or ``clean``.
    kind: str
    #: Whether the edited lines are inside what the reviewer is shown (the output size cuts the
    #: rest); always true for a clean case.
    visible: bool
    first: PassResult
    second: PassResult | None = None
    #: Pass one only (the gate reviews a version once): a confirmed finding names the flaw, and its
    #: words also hold a term of the flaw. See ``reached_question``.
    in_question: bool = False
    reached: bool = False


def _visible(reviewed: Reviewed, flaw: Flaw, edited: Mapping[str, Any]) -> bool:
    lines = flatten(edited)
    shown = _shown(lines, reviewed.max_chars)
    for edit in flaw.edits:
        leaves = [p for p in lines if p == edit["path"] or p.startswith(edit["path"] + ".")]
        if leaves and f"[{leaves[0]}] " not in shown:
            return False
    return True


def _score_pass(flaw: Flaw | None, lines: Mapping[str, str], result: PassResult) -> None:
    for found in result.findings:
        found.match = classify(flaw, lines, found) if flaw is not None else None


async def run_case(
    host: Any,
    reviewed: Reviewed,
    case_id: str,
    stage: str,
    obj: Mapping[str, Any],
    flaw: Flaw | None,
    passes: int,
) -> CaseResult:
    edited = apply_edits(obj, flaw) if flaw is not None else dict(obj)
    lines = flatten(edited)
    first = await review_pass(host, reviewed, edited, None)
    _score_pass(flaw, lines, first)
    case = CaseResult(
        case_id,
        stage,
        "clean" if flaw is None else "flaw",
        True if flaw is None else _visible(reviewed, flaw, edited),
        first,
    )
    if flaw is not None:
        case.in_question, case.reached = reached_question(flaw, first.findings)
    if passes == 2:
        case.second = await review_pass(host, reviewed, edited, first.findings)
        _score_pass(flaw, lines, case.second)
    return case


# -- the scoring ----------------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _caught(case: CaseResult, *, both: bool) -> bool:
    passes = [case.first, case.second] if both and case.second is not None else [case.first]
    return any(f.match for p in passes if p is not None for f in p.findings)


def _noise(result: PassResult | None) -> int:
    return 0 if result is None else sum(f.match is None for f in result.findings)


def score(cases: Sequence[CaseResult], passes: int) -> dict[str, Any]:
    """Per stage and in all: recall of the flaws, noise findings per flaw case, findings per clean
    control and tokens, for pass one and (with two passes) for pass one plus pass two."""
    report: dict[str, Any] = {"passes": passes, "stages": {}}
    stages = sorted({c.stage for c in cases})
    for name, group in [
        *((s, [c for c in cases if c.stage == s]) for s in stages),
        ("all", list(cases)),
    ]:
        flawed = [c for c in group if c.kind == "flaw"]
        clean = [c for c in group if c.kind == "clean"]
        visible = [c for c in flawed if c.visible]
        row: dict[str, Any] = {
            "flaws": len(flawed),
            "flaws_visible": len(visible),
            "clean_controls": len(clean),
            "unanswered": sum(
                not p.answered for c in group for p in (c.first, c.second) if p is not None
            ),
            "tokens_pass1": sum(c.first.tokens for c in group),
            "caught_pass1": sum(_caught(c, both=False) for c in flawed),
            "caught_visible_pass1": sum(_caught(c, both=False) for c in visible),
            "noise_per_flaw_pass1": _ratio(sum(_noise(c.first) for c in flawed), len(flawed)),
            "findings_per_control_pass1": _ratio(
                sum(len(c.first.findings) for c in clean), len(clean)
            ),
        }
        found_all = sum(len(c.first.findings) for c in group)
        matched = sum(f.match is not None for c in group for f in c.first.findings)
        row |= {
            "small_set": len(flawed) < SMALL_SET,
            "findings_pass1": found_all,
            "matched_findings_pass1": matched,
            "in_question_pass1": sum(c.in_question for c in flawed),
            "reached_pass1": sum(c.reached for c in flawed),
        }
        row["precision_pass1"] = _ratio(matched, found_all)
        row["reached_rate_pass1"] = _ratio(row["reached_pass1"], len(flawed))
        row["recall_pass1"] = _ratio(row["caught_pass1"], len(flawed))
        row["recall_visible_pass1"] = _ratio(row["caught_visible_pass1"], len(visible))
        if passes == 2:
            caught_both = sum(_caught(c, both=True) for c in flawed)
            row |= {
                "tokens_pass2": sum(c.second.tokens for c in group if c.second),
                "caught_both": caught_both,
                "caught_visible_both": sum(_caught(c, both=True) for c in visible),
                "recall_both": _ratio(caught_both, len(flawed)),
                "extra_catches": caught_both - row["caught_pass1"],
                "extra_noise_per_flaw": _ratio(sum(_noise(c.second) for c in flawed), len(flawed)),
                "extra_findings_per_control": _ratio(
                    sum(len(c.second.findings) for c in clean if c.second), len(clean)
                ),
            }
            row["recall_visible_both"] = _ratio(row["caught_visible_both"], len(visible))
        report["stages"][name] = row
    report["cases"] = [
        {
            "id": c.id,
            "stage": c.stage,
            "kind": c.kind,
            "visible": c.visible,
            "caught_pass1": _caught(c, both=False) if c.kind == "flaw" else None,
            "caught_both": _caught(c, both=True) if c.kind == "flaw" and c.second else None,
            "in_question": c.in_question if c.kind == "flaw" else None,
            "reached": c.reached if c.kind == "flaw" else None,
            "pass1": _pass_dict(c.first),
            "pass2": _pass_dict(c.second),
        }
        for c in cases
    ]
    return report


def _pass_dict(result: PassResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "answered": result.answered,
        "dropped": result.dropped,
        "tokens": result.tokens,
        "findings": [
            {
                "category": f.category,
                "severity": f.severity,
                "path": f.path,
                "match": f.match,
                "verification": f.verification,
                "evidence": f.evidence,
            }
            for f in result.findings
        ],
    }


def render(report: Mapping[str, Any]) -> str:
    """One Markdown table per question: recall and noise, then the second pass."""

    def cell(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    stages = report["stages"]
    lines = [
        "## Pass one",
        "",
        "| stage | flaws (visible) | recall | recall visible | precision | in question "
        "| reached question | noise / flaw | findings / clean | tokens |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in stages.items():
        lines.append(
            f"| {name} | {r['flaws']} ({r['flaws_visible']}) | {cell(r['recall_pass1'])} | "
            f"{cell(r['recall_visible_pass1'])} | {cell(r['precision_pass1'])} | "
            f"{r['in_question_pass1']} | {r['reached_pass1']} | "
            f"{cell(r['noise_per_flaw_pass1'])} | "
            f"{cell(r['findings_per_control_pass1'])} | {r['tokens_pass1']} |"
        )
    lines += [
        "",
        "Precision is the share of all findings (flaw cases and clean controls) that name a seeded "
        "flaw. In question: a confirmed finding names the flaw, so the gate would show it. Reached "
        "question: the words the gate shows (scenario and fix, no anchor) also hold a term of the "
        "flaw. Both are read offline from the text the gate would show; no gate was run.",
    ]
    lines += [
        f"Small flaw set: {name} has {r['flaws']} seeded flaw(s) (fewer than {SMALL_SET}); "
        "read its rates as counts."
        for name, r in stages.items()
        if name != "all" and r["small_set"]
    ]
    if report["passes"] == 2:
        lines += [
            "",
            "## Pass two against pass one",
            "",
            "| stage | recall one pass | recall two passes | extra catches | extra noise / flaw "
            "| extra findings / clean | extra tokens |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in stages.items():
            lines.append(
                f"| {name} | {cell(r['recall_pass1'])} | {cell(r['recall_both'])} | "
                f"{r['extra_catches']} | {cell(r['extra_noise_per_flaw'])} | "
                f"{cell(r['extra_findings_per_control'])} | {r['tokens_pass2']} |"
            )
    unanswered = stages["all"]["unanswered"]
    if unanswered:
        lines += ["", f"{unanswered} review call(s) gave no readable answer."]
    return "\n".join(lines)


# -- the run --------------------------------------------------------------------------------------


async def run_bench(
    host: Any,
    flaws: Sequence[Flaw],
    objects: Mapping[str, Mapping[str, Any]],
    reviewed: Mapping[str, Reviewed],
    *,
    passes: int,
    controls: int,
) -> tuple[list[CaseResult], str]:
    """Every flaw case, then the clean controls of each stage, one call per pass, in order. Returns
    the cases done and why the run stopped early, if it did."""
    cases: list[CaseResult] = []
    plan: list[tuple[str, str, Flaw | None]] = [(f.id, f.stage, f) for f in flaws]
    for stage in sorted({f.stage for f in flaws}):
        plan += [(f"clean-{stage}-{n}", stage, None) for n in range(1, controls + 1)]
    for case_id, stage, flaw in plan:
        try:
            cases.append(
                await run_case(host, reviewed[stage], case_id, stage, objects[stage], flaw, passes)
            )
        except (BudgetExhausted, StageCapReached) as exc:
            return cases, f"stopped at {case_id}: {type(exc).__name__}"
    return cases, ""


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="logos_eval.review_flaws", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        help="JSON file with one Platform-style model entry; without it, the review model of "
        "deploy/.env, held in memory only",
    )
    parser.add_argument(
        "--objects", type=Path, required=True, help="directory with the clean outputs of one run"
    )
    parser.add_argument("--flaws", type=Path, default=DEFAULT_FLAWS, help="the seeded flaws (JSON)")
    parser.add_argument(
        "--stage", action="append", choices=sorted(STAGES), help="only this stage (repeatable)"
    )
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2, help="review passes")
    parser.add_argument(
        "--controls", type=int, default=DEFAULT_CONTROLS, help="clean reviews per stage"
    )
    parser.add_argument("--out", type=Path, help="write the report as JSON to this file")
    parser.add_argument("--markdown", type=Path, help="write the tables as Markdown to this file")
    parser.add_argument(
        "--budget", type=int, default=DEFAULT_BUDGET, help="most tokens the run may spend"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        flaws = [f for f in load_flaws(args.flaws) if not args.stage or f.stage in args.stage]
        stage_keys = sorted({f.stage for f in flaws})
        objects = {k: base_object(STAGES[k], args.objects) for k in stage_keys}
        reviewed = {k: reviewed_parts(STAGES[k], args.objects) for k in stage_keys}
        for flaw in flaws:  # a flaw that does not apply fails before any model call
            apply_edits(objects[flaw.stage], flaw)
    except (FlawError, OSError, ImportError) as exc:
        print(f"review_flaws: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        config = bench_model(args.model_file)
        host, usage = build_host(config, args.budget)
    except Exception as exc:  # noqa: BLE001 - an unusable model entry is a usage error; its text may hold the key
        print(f"review_flaws: the model entry is not usable: {type(exc).__name__}", file=sys.stderr)
        return 2
    cases, stopped = asyncio.run(
        run_bench(host, flaws, objects, reviewed, passes=args.passes, controls=args.controls)
    )
    report = {**score(cases, args.passes), "tokens": usage.total, "stopped": stopped}
    table = render(report)
    print(table)
    print(f"tokens {report['tokens']}" + (f"  {stopped}" if stopped else ""))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
