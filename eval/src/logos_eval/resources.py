"""Score the experiment-design resource step on the bench cases.

    python -m logos_eval.resources --cases eval/cases [--scout] --label baseline

Each case runs through the real experiment-design engine (``logos_engine.testing.EngineHarness``)
in ``light`` mode up to the ``resources_review`` gate, which opens right after the ``ground`` step
(survey or scout, select, acquire, validate, minimums). The input is one hypothesis (the case claim)
and the case topic as the research-lead brief. The profile comes from the case area. ``--scout``
turns the ``resource_scout`` setting on. The run is cancelled at the gate; later steps never run.
Hub and GitHub lookups are live. Keys stay in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_engine.testing import EngineHarness
from logos_experiment_design.agents.resources.models import ResourcesDoc
from logos_experiment_design.agents.resources.validate import check_minimums
from logos_experiment_design.client import make_client_factory
from logos_experiment_design.contracts import Profile
from logos_experiment_design.engine import build_spec
from logos_experiment_design.packs import Pack, load_pack

from logos_eval.cases import Case, research_case
from logos_eval.env import EnvError, RunEnv, load_run_env
from logos_eval.run import CASE_TIMEOUT_SEC, DOMAINS, EVAL_DIR, load_cases, metric_values
from logos_eval.stats import mean_ci

RESEARCH_TYPE = "comparative_benchmark"
TOKEN_CAP = 600_000
_STOP_PHASES = frozenset({"published", "failed", "cancelled", "paused"})

#: Metric name -> where it sits in a case result (None: the case row itself).
METRICS = (
    ("verified", "resources"),
    ("verified_benchmark", "resources"),
    ("verified_baseline", "resources"),
    ("verified_metric", "resources"),
    ("minimums_met", "resources"),
    ("dataset_recall", "resources"),
    ("dataset_recall_verified", "resources"),
    ("tokens", None),
    ("wall_sec", None),
)


def profile_of(case: Case) -> Profile:
    return Profile(domain=case.area, research_type=RESEARCH_TYPE)


def hypotheses_document(case: Case) -> bytes:
    """The one-hypothesis input of a case: its claim as the statement."""
    hypothesis = {"id": "H1", "statement": case.novelty_claim}
    return json.dumps({"hypotheses": [hypothesis]}).encode()


# -- scoring (code only) ----------------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _windows(text: str) -> set[str]:
    """Every run of adjacent alphanumeric tokens of ``text``, joined: ``swe-bench_lite`` gives
    ``swe``, ``swebench``, ``swebenchlite``, ``bench``, ``benchlite``, ``lite``."""
    tokens = _tokens(text)
    return {"".join(tokens[i:j]) for i in range(len(tokens)) for j in range(i + 1, len(tokens) + 1)}


def dataset_matches(name: str, resource_texts: Sequence[str]) -> bool:
    """A case dataset name is found when its normalised form equals a run of tokens in the name or
    id of a resource. Weak on purpose: the case names are weak too."""
    wanted = "".join(_tokens(name))
    return bool(wanted) and any(wanted in _windows(text) for text in resource_texts)


def _texts(resources: Sequence[Any]) -> list[str]:
    return [text for r in resources for text in (r.name, r.resource_id, r.hf_repo_id or "") if text]


def score_resources(doc: ResourcesDoc, case: Case, pack: Pack) -> dict[str, Any]:
    resources = doc.resources
    verified = [r for r in resources if r.status == "verified"]
    kinds = Counter(r.kind for r in verified)
    shortfalls = check_minimums(resources, pack)
    names = case.datasets.names

    def recall(rs: Sequence[Any]) -> float | None:
        if not names:
            return None
        texts = _texts(rs)
        return sum(dataset_matches(n, texts) for n in names) / len(names)

    return {
        "n_resources": len(resources),
        "verified": len(verified),
        "cited": sum(1 for r in resources if r.status == "cited"),
        # A verified public dataset counts as a benchmark, as ``check_minimums`` counts it.
        "verified_benchmark": kinds["benchmark"] + kinds["dataset"],
        "verified_baseline": kinds["baseline"],
        "verified_metric": kinds["metric"],
        "minimums_met": 0.0 if shortfalls else 1.0,
        "shortfalls": shortfalls,
        "dataset_recall": recall(resources),
        "dataset_recall_verified": recall(verified),
    }


def ground_window(costs: Sequence[Any]) -> tuple[int | None, float | None]:
    """Tokens and seconds of the ``ground`` step, from the engine's ``run.cost`` events. They
    carry cumulative tokens and the engine sends one at the end of each step that spent any, so
    at the resources gate the last is the end of ``ground`` and the one before it the end of
    ``understand``. None when there is only one. ``costs`` are Platform event envelopes."""
    if len(costs) < 2:
        return None, None
    start, end = costs[-2], costs[-1]
    return _total(end.payload) - _total(start.payload), (
        end.occurred_at - start.occurred_at
    ).total_seconds()


def _total(payload: dict[str, Any]) -> int:
    usage = payload.get("usage") or {}
    return sum(sum(counts.values()) for counts in usage.values())


# -- the run ----------------------------------------------------------------------------------


def _journal(workspace: Path, kind: str) -> list[dict[str, Any]]:
    path = workspace / "events.jsonl"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [e["data"] for e in map(json.loads, lines) if e.get("kind") == kind]


async def _until_gate(h: EngineHarness, run_id: str) -> dict[str, Any]:
    """Poll until the resources gate is open or the run has ended."""
    async with asyncio.timeout(CASE_TIMEOUT_SEC):
        while True:
            state = await h.state(run_id)
            if state["phase"] in _STOP_PHASES or state.get("open_gate"):
                return state
            await asyncio.sleep(0.5)


async def run_pipeline(
    case: Case, env: RunEnv, runs_root: Path, *, scout: bool, scout_max: int, token_cap: int
) -> dict[str, Any]:
    settings = {
        "stage_max_tokens": token_cap,
        "resource_scout": scout,
        "resource_scout_max": scout_max,
    }
    profile = profile_of(case)
    async with EngineHarness(
        build_spec(runs_root),
        runs_root,
        client_factory=make_client_factory(),
        settings=settings,
    ) as h:
        ref = h.platform.add_input(HYPOTHESIS_HYPOTHESES, hypotheses_document(case))
        run_id = await h.create(
            "light",
            models={"stage": env.stage.as_request(), "review": env.review.as_request()},
            profile=profile.model_dump(),
            inputs={
                "artifacts": [ref],
                "params": {"case": research_case(case, DOMAINS[case.area])},
            },
        )
        state = await _until_gate(h, run_id)
        workspace = h.runs_root / run_id / "workspace" / run_id
        resources_file = workspace / "stage-03" / "resources.json"
        doc = (
            ResourcesDoc.model_validate_json(resources_file.read_text(encoding="utf-8"))
            if resources_file.is_file()
            else None
        )
        # On a timeout the cost events are incomplete; the ground window is then left out.
        with contextlib.suppress(TimeoutError):
            await h.wait_delivered(run_id)
        costs = h.platform.of_type("run.cost")
        if state["phase"] not in {"failed", "cancelled", "published"}:
            await h.cancel(run_id)
        failure = state.get("failure")
        scout_calls = len(_journal(workspace, "resources.scout.call"))
        scout_fallback = bool(_journal(workspace, "resources.scout.fallback"))
    result: dict[str, Any] = {}
    if failure:
        result["error"] = f"{failure.get('code')}: {failure.get('message')}"[:300]
    tokens, seconds = ground_window(costs)
    result["total_tokens"] = _total(costs[-1].payload) if costs else 0
    result["tokens"] = tokens if tokens is not None else result["total_tokens"]
    result["ground_sec"] = None if seconds is None else round(seconds, 1)
    if doc is None:
        result.setdefault("error", "no resources were collected")
        result["resources"] = None
    else:
        scored = score_resources(doc, case, load_pack(profile))
        scored.update(scout_calls=scout_calls, scout_fallback=scout_fallback)
        scored["resources_found"] = [
            {"id": r.resource_id, "kind": r.kind, "status": r.status, "origin": r.origin}
            for r in doc.resources
        ]
        result["resources"] = scored
    return result


async def run_case(
    case: Case, env: RunEnv, scratch: Path, *, scout: bool, scout_max: int, token_cap: int
) -> dict[str, Any]:
    started = time.monotonic()
    row: dict[str, Any] = {"id": case.id, "area": case.area, "resources": None}
    try:
        row.update(
            await run_pipeline(
                case,
                env,
                scratch / case.id,
                scout=scout,
                scout_max=scout_max,
                token_cap=token_cap,
            )
        )
    except Exception as exc:  # noqa: BLE001 - one failed case must not end the whole bench
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    row.setdefault("tokens", 0)
    row["wall_sec"] = round(time.monotonic() - started, 1)
    return row


# -- report -----------------------------------------------------------------------------------


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, section in METRICS:
        interval = mean_ci(metric_values(rows, name, section))
        if interval is not None:
            summary[name] = {
                "mean": interval.mean, "ci95": [interval.low, interval.high], "n": interval.n
            }  # fmt: skip
    return summary


def _cell(value: Any, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_table(rows: Sequence[dict[str, Any]], summary: dict[str, Any]) -> str:
    head = f"{'case':<22}{'verif':>6}{'bench':>6}{'base':>5}{'metr':>5}{'mins':>5}"
    head += f"{'recall':>8}{'rec_v':>7}{'tokens':>9}{'sec':>6}"
    lines = [head, "-" * len(head)]
    for row in rows:
        v = [metric_values([row], n, s)[0] for n, s in METRICS]
        lines.append(
            f"{row['id']:<22}{_cell(v[0]):>6}{_cell(v[1]):>6}{_cell(v[2]):>5}{_cell(v[3]):>5}"
            f"{_cell(v[4]):>5}{_cell(v[5], 2):>8}{_cell(v[6], 2):>7}{_cell(v[7]):>9}"
            f"{_cell(v[8]):>6}" + (f"  ! {row['error'][:60]}" if row.get("error") else "")
        )
    lines.append("-" * len(head))
    for name, _ in METRICS:
        if name in summary:
            s = summary[name]
            lines.append(
                f"mean {name:<24} {s['mean']:.3f}  95% CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
                f"  n={s['n']}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=EVAL_DIR / "cases")
    parser.add_argument("--scout", action="store_true", help="turn the resource_scout setting on")
    parser.add_argument("--scout-max", type=int, default=25, help="resource_scout_max (scout only)")
    parser.add_argument("--label", default="resources")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument(
        "--token-cap", type=int, default=TOKEN_CAP, help="stage_max_tokens per case"
    )
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        parser.error(f"no cases in {args.cases}")
    try:
        env = load_run_env()
    except EnvError as exc:
        raise SystemExit(f"error: {exc}") from exc

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="logos-eval-res-") as scratch:
        for case in cases:
            row = asyncio.run(
                run_case(
                    case,
                    env,
                    Path(scratch),
                    scout=args.scout,
                    scout_max=args.scout_max,
                    token_cap=args.token_cap,
                )
            )
            rows.append(row)
            print(f"{case.id}: {row['tokens']} tokens, {row['wall_sec']}s")
    summary = summarise(rows)
    label = f"{args.label} [resource_scout={'true' if args.scout else 'false'}]"
    path = args.out / f"resources-{args.label}-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "label": label,
                "timestamp": stamp,
                "settings": {"resource_scout": args.scout, "resource_scout_max": args.scout_max},
                "research_type": RESEARCH_TYPE,
                "token_cap": args.token_cap,
                "total_tokens": sum(r["tokens"] for r in rows),
                "summary": summary,
                "cases": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"label: {label}")
    print(format_table(rows, summary))
    print(f"results: {path}")


if __name__ == "__main__":
    main()
