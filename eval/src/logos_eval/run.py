"""Score the hypothesis engine on the bench cases.

    python -m logos_eval.run --cases eval/cases [--label baseline] [--snapshot FILE]

Each case runs the rapid-review engine to a published result, with the real literature providers
and the real stage and review models from ``deploy/.env``. The search is limited to papers
published before the case's target paper. The case is scored from the workspace files of the run:
the records the search found and the records the screening kept. Keys stay in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_engine.testing import EngineHarness
from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.llm.factory import client_factory
from logos_hypothesis.settings import LITERATURE_SOURCES, HypothesisSettings
from pydantic import ValidationError

from logos_eval.cases import Case, research_case
from logos_eval.env import EnvError, RunEnv, load_run_env
from logos_eval.scoring import score_search
from logos_eval.stats import mean_ci

EVAL_DIR = Path(__file__).resolve().parents[2]
DOMAINS = {"ml": ["machine learning"], "se": ["software engineering"]}
STOP_PHASES = frozenset({"published", "failed", "cancelled", "paused"})
#: Asks only for the pinned selection of the hypotheses; every other action runs.
PERMISSION_POLICY = {"presets": {"hypothesis": "autopilot"}, "presence": "present"}
SNAPSHOT_SCHEMA = "dataset.snapshot/v1"
CASE_TIMEOUT_SEC = 3600.0

#: Metric name -> where it sits in a case result.
METRICS = (
    ("recall_corpus", "search"),
    ("recall_shortlist", "search"),
    ("precision_shortlist", "search"),
    ("tokens", None),
    ("wall_sec", None),
)


@dataclass(frozen=True)
class Plan:
    """What one bench run does, the same for every case."""

    runs_root: Path
    sources: tuple[str, ...]
    #: A dataset snapshot given to every run as its dataset input; None runs on literature alone.
    snapshot: Path | None = None
    #: Extra hypothesis engine settings from ``--set`` (an A/B arm).
    extra: Mapping[str, Any] = field(default_factory=dict)


#: Settings the bench fixes itself; ``--set`` may not change them.
BENCH_OWNED = frozenset(
    {
        "literature_published_before",
        "literature_cache",
        "literature_sources",
        "literature_cache_dir",
        "stage_max_tokens",
    }
)


def _parse_value(text: str) -> Any:
    lowered = text.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text.strip()


def parse_settings(items: Sequence[str]) -> dict[str, Any]:
    """``key=value`` pairs as hypothesis engine settings. Raises ValueError on a malformed pair,
    an unknown or bench-owned key, or a value the settings model rejects."""
    values: dict[str, Any] = {}
    for item in items:
        key, sep, text = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--set takes key=value, got {item!r}")
        if key not in HypothesisSettings.model_fields:
            known = ", ".join(sorted(set(HypothesisSettings.model_fields) - BENCH_OWNED))
            raise ValueError(f"unknown setting {key!r}; known: {known}")
        if key in BENCH_OWNED:
            raise ValueError(f"setting {key!r} is fixed by the bench")
        values[key] = _parse_value(text)
    try:
        HypothesisSettings(**values)
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors())
        raise ValueError(f"invalid value for {fields}") from None
    return values


def settings_suffix(extra: Mapping[str, Any]) -> str:
    return ",".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in extra.items())


def load_cases(directory: Path) -> list[Case]:
    paths = sorted(directory.glob("*.json"))
    return [Case.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]


def _case_settings(
    case: Case,
    cache_dir: Path,
    token_cap: int,
    sources: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        **(extra or {}),
        "literature_published_before": case.published_before.isoformat(),
        "literature_cache": False,
        "literature_sources": list(sources),
        "literature_cache_dir": str(cache_dir),
        "stage_max_tokens": token_cap,
    }


async def _until_ended(h: EngineHarness, run_id: str) -> dict[str, Any]:
    """Approve the selection when the engine asks, until the run has ended. The question for the
    student's claim has no approve option: it takes its default, which is to skip."""
    async with asyncio.timeout(CASE_TIMEOUT_SEC):
        while True:
            state = await h.state(run_id)
            if state["phase"] in STOP_PHASES:
                return state
            gate = state.get("open_gate")
            if gate:
                offered = {o["option_id"] for o in gate["options"]}
                option = "approve" if "approve" in offered else gate["default_option_id"]
                answered = await h.answer(
                    run_id, gate["gate_id"], action="answer", option_id=option
                )
                if answered.status_code != 200:
                    raise RuntimeError(f"the selection was not accepted: {answered.text[:200]}")
            await asyncio.sleep(2)


def _latest(run_dir: Path, name: str) -> Any | None:
    """The newest saved version of a workspace object of the run, or None when it has none."""
    found = list((run_dir / "steps").glob(f"*/{name}.v*.json"))
    if not found:
        return None
    newest = max(found, key=lambda p: int(p.stem.rsplit(".v", 1)[1]))
    return json.loads(newest.read_text(encoding="utf-8"))


def _usage_of(run_dir: Path) -> dict[str, dict[str, int]]:
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return record.get("usage") or {}


async def run_pipeline(case: Case, env: RunEnv, plan: Plan, budget: int) -> dict[str, Any]:
    """Run the engine on one case to its end and score what the search found and what the
    screening kept."""
    settings = _case_settings(case, plan.runs_root / "cache", budget, plan.sources, plan.extra)
    result: dict[str, Any] = {}
    async with EngineHarness(
        build_spec(Kit()),
        plan.runs_root / case.id,
        client_factory=client_factory(),
        settings=settings,
    ) as h:
        inputs: dict[str, Any] = {"params": {"case": research_case(case, DOMAINS[case.area])}}
        if plan.snapshot is not None:
            inputs["artifacts"] = [
                h.platform.add_input(SNAPSHOT_SCHEMA, plan.snapshot.read_bytes(), "in-snapshot")
            ]
        run_id = await h.create(
            "light",
            models={"stage": env.stage.as_request(), "review": env.review.as_request()},
            integrations=env.integrations,
            inputs=inputs,
            permission_policy=PERMISSION_POLICY,
        )
        run_dir = h.runs_root / run_id
        state = await _until_ended(h, run_id)
        records = _latest(run_dir, "records")
        screening = _latest(run_dir, "screening")
        usage = _usage_of(run_dir)
        failure = state.get("failure")
    if failure:
        result["error"] = f"{failure.get('code')}: {failure.get('message')}"[:300]
    if records is None:
        result.setdefault("error", "no records were found")
        result["search"] = None
    else:
        kept = None
        if screening is not None:
            kept_ids = {s["record_id"] for s in screening if s["include"]}
            kept = [r for r in records if r["record_id"] in kept_ids]
        result["search"] = score_search(case.gold_references, records, kept).to_dict()
    result["usage"] = usage
    return result


async def run_case(case: Case, env: RunEnv, plan: Plan, budget: int) -> dict[str, Any]:
    started = time.monotonic()
    row: dict[str, Any] = {"id": case.id, "area": case.area, "search": None}
    usage: dict[str, dict[str, int]] = {}
    try:
        part = await run_pipeline(case, env, plan, budget)
        usage = part.pop("usage")
        row.update(part)
    except Exception as exc:  # noqa: BLE001 - one failed case must not end the whole bench
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    row["usage"] = usage
    row["tokens"] = sum(
        c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in usage.values()
    )
    row["wall_sec"] = round(time.monotonic() - started, 1)
    return row


def metric_values(rows: Sequence[dict[str, Any]], name: str, section: str | None) -> list[Any]:
    out: list[Any] = []
    for row in rows:
        if section is None:
            out.append(row.get(name))
        else:
            out.append((row.get(section) or {}).get(name))
    return out


def summarise(
    rows: Sequence[dict[str, Any]], metrics: Sequence[tuple[str, str | None]] = METRICS
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, section in metrics:
        interval = mean_ci(metric_values(rows, name, section))
        if interval is not None:
            summary[name] = {
                "mean": interval.mean, "ci95": [interval.low, interval.high], "n": interval.n
            }  # fmt: skip
    return summary


def _cell(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_table(rows: Sequence[dict[str, Any]], summary: dict[str, Any]) -> str:
    head = f"{'case':<22}{'recall@corp':>12}{'recall@short':>13}{'prec':>7}"
    head += f"{'tokens':>10}{'sec':>7}"
    lines = [head, "-" * len(head)]
    for row in rows:
        values = [metric_values([row], n, s)[0] for n, s in METRICS]
        lines.append(
            f"{row['id']:<22}{_cell(values[0]):>12}{_cell(values[1]):>13}{_cell(values[2]):>7}"
            f"{_cell(values[3], 0):>10}{_cell(values[4], 0):>7}"
            + (f"  ! {row['error'][:60]}" if row.get("error") else "")
        )
    lines.append("-" * len(head))
    for name, _ in METRICS:
        if name in summary:
            s = summary[name]
            lines.append(
                f"mean {name:<20} {s['mean']:.3f}  95% CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
                f"  n={s['n']}"
            )
    return "\n".join(lines)


async def run_all(
    cases: Sequence[Case],
    env: RunEnv,
    plan: Plan,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Cases in order; the run stops before a case when the spent tokens reach ``max_tokens``.
    A case may use at most what is left."""
    rows: list[dict[str, Any]] = []
    spent = 0
    for case in cases:
        if spent >= max_tokens:
            return rows, True
        row = await run_case(case, env, plan, max_tokens - spent)
        spent += row["tokens"]
        rows.append(row)
        print(f"{case.id}: {row['tokens']} tokens, {row['wall_sec']}s (total {spent})")
    return rows, False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=EVAL_DIR / "cases")
    parser.add_argument("--label", default="run")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument(
        "--max-tokens", type=int, default=1_000_000, help="stop when the tokens used hit this"
    )
    parser.add_argument(
        "--sources", default=",".join(LITERATURE_SOURCES), help="literature sources, comma list"
    )
    parser.add_argument(
        "--snapshot", type=Path, default=None, help="a dataset snapshot given to every run"
    )
    parser.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a hypothesis engine setting for this run, e.g. saturation_k=3 (repeatable)",
    )
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)
    try:
        extra = parse_settings(args.settings)
    except ValueError as exc:
        parser.error(str(exc))
    label = f"{args.label} [{settings_suffix(extra)}]" if extra else args.label

    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        parser.error(f"no cases in {args.cases}")
    if args.snapshot is not None and not args.snapshot.is_file():
        parser.error(f"no snapshot file {args.snapshot}")
    try:
        env = load_run_env()
    except EnvError as exc:
        raise SystemExit(f"error: {exc}") from exc

    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    if not sources or not set(sources) <= set(LITERATURE_SOURCES):
        parser.error(f"--sources takes {', '.join(LITERATURE_SOURCES)}")
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="logos-eval-") as scratch:
        rows, stopped = asyncio.run(
            run_all(
                cases,
                env,
                Plan(Path(scratch), sources, args.snapshot, extra),
                args.max_tokens,
            )
        )
    summary = summarise(rows)
    total = sum(r["tokens"] for r in rows)
    path = args.out / f"{args.label}-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "label": label,
                "settings": extra,
                "timestamp": stamp,
                "max_tokens": args.max_tokens,
                "stopped_by_max_tokens": stopped,
                "total_tokens": total,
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
    print(f"tokens {total} of {args.max_tokens}" + ("  (stopped at the cap)" if stopped else ""))
    print(f"results: {path}")


if __name__ == "__main__":
    main()
