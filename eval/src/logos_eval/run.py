"""Score the hypothesis engine on the bench cases.

    python -m logos_eval.run --cases eval/cases --steps search,screen [--label baseline]

Each case runs through the real engine runtime up to the last chosen step, with the real
literature providers and the real stage and review models from ``deploy/.env``. The search is
limited to papers published before the case's target paper. Keys stay in memory.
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

from logos_engine import UsageMeter, run_agent
from logos_engine.testing import EngineHarness
from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.literature.models import Paper, SearchReport
from logos_hypothesis.literature.novelty import Judge, check_novelty, extract_keywords
from logos_hypothesis.literature.search import build_literature
from logos_hypothesis.llm.factory import build_llm, client_factory
from logos_hypothesis.llm.metered import MeteredLLM
from logos_hypothesis.llm.models import ChatMessage
from logos_hypothesis.llm.parsing import extract_json_object
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.prompts.loader import PromptLoader
from logos_hypothesis.science import novelty_probe
from logos_hypothesis.settings import LITERATURE_SOURCES, HypothesisSettings
from logos_hypothesis.steps import ORDER
from pydantic import ValidationError

from logos_eval.cases import Case
from logos_eval.env import EnvError, RunEnv, load_run_env
from logos_eval.scoring import score_novelty, score_search
from logos_eval.stats import mean_ci

EVAL_DIR = Path(__file__).resolve().parents[2]
STEPS = ("search", "screen", "verify")
PROMPT_DOMAIN = {"ml": "ml", "se": "se"}
DOMAINS = {"ml": ["machine learning"], "se": ["software engineering"]}
_STOP_PHASES = frozenset({"published", "failed", "cancelled", "paused"})
NOVELTY_QUERY_WORDS = 6
NOVELTY_PAPERS = 15
CASE_TIMEOUT_SEC = 3600.0

#: Metric name -> where it sits in a case result.
METRICS = (
    ("recall_corpus", "search"),
    ("recall_shortlist", "search"),
    ("precision_shortlist", "search"),
    ("novelty", "novelty"),
    ("cost_usd", None),
    ("wall_sec", None),
)


@dataclass(frozen=True)
class Price:
    """USD per million tokens. The engine reports tokens; the Platform prices them in a real
    deployment, so the bench needs the price of its models."""

    input: float
    output: float

    def usd(self, usage: dict[str, dict[str, int]]) -> float:
        tokens_in = sum(c.get("input_tokens", 0) for c in usage.values())
        tokens_out = sum(c.get("output_tokens", 0) for c in usage.values())
        return (tokens_in * self.input + tokens_out * self.output) / 1_000_000

    def token_cap(self, usd: float) -> int:
        """Tokens that cost at most ``usd`` even if all are the dearer kind."""
        return max(1, int(usd / max(self.input, self.output, 1e-9) * 1_000_000))


@dataclass(frozen=True)
class Plan:
    """What one bench run does, the same for every case."""

    steps: frozenset[str]
    price: Price
    runs_root: Path
    sources: tuple[str, ...]
    #: Extra hypothesis engine settings from ``--set`` (an A/B arm).
    extra: Mapping[str, Any] = field(default_factory=dict)


#: Settings the bench fixes itself; ``--set`` may not change them.
BENCH_OWNED = frozenset(
    {
        "literature_published_before",
        "literature_cache",
        "literature_sources",
        "literature_cache_dir",
        "prompt_domain",
        "llm_token_cap",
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


def _rows(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def step_file(run_dir: Path, step: str, stage: int, name: str) -> Path:
    return run_dir / "steps" / f"{ORDER.index(step) + 1:02d}-{step}" / f"s{stage:02d}.{name}"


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
        "prompt_domain": PROMPT_DOMAIN[case.area],
        "llm_token_cap": token_cap,
    }


async def _until_stop(h: EngineHarness, run_id: str, last_step: str) -> dict[str, Any]:
    """Poll until the run has done ``last_step`` (``screen``: its gate is open), or has ended."""
    async with asyncio.timeout(CASE_TIMEOUT_SEC):
        while True:
            state = await h.state(run_id)
            if state["phase"] in _STOP_PHASES:
                return state
            if last_step == "screen" and state.get("open_gate"):
                return state
            step = state.get("step_key")
            if last_step == "search" and step and ORDER.index(step) > ORDER.index("search"):
                return state
            await asyncio.sleep(0.5)


def _usage_of(run_dir: Path) -> dict[str, dict[str, int]]:
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return record.get("usage") or {}


async def run_pipeline(case: Case, env: RunEnv, plan: Plan, budget_usd: float) -> dict[str, Any]:
    """Run the engine on one case up to its last chosen step and score what it collected."""
    steps = plan.steps
    last = "screen" if "screen" in steps else "search"
    settings = _case_settings(
        case, plan.runs_root / "cache", plan.price.token_cap(budget_usd), plan.sources, plan.extra
    )
    result: dict[str, Any] = {}
    async with EngineHarness(
        build_spec(Kit()),
        plan.runs_root / case.id,
        client_factory=client_factory(),
        settings=settings,
    ) as h:
        body = {
            "models": {"stage": env.stage.as_request(), "review": env.review.as_request()},
            "integrations": env.integrations,
            "inputs": {"params": {"topic": case.topic, "domains": DOMAINS[case.area]}},
        }
        run_id = await h.create("light", **body)
        run_dir = h.runs_root / run_id
        state = await _until_stop(h, run_id, last)
        corpus = _rows(step_file(run_dir, "search", 4, "candidates.jsonl"))
        shortlist = _rows(step_file(run_dir, "screen", 5, "shortlist.jsonl"))
        if state["phase"] not in {"failed", "cancelled", "published"}:
            await h.cancel(run_id)
        usage = _usage_of(run_dir)
        failure = state.get("failure")
    if failure:
        result["error"] = f"{failure.get('code')}: {failure.get('message')}"[:300]
    if corpus is None:
        result.setdefault("error", "no corpus was collected")
        result["search"] = None
    else:
        shortlist_scored = shortlist if "screen" in steps else None
        result["search"] = score_search(case.gold_references, corpus, shortlist_scored).to_dict()
    result["usage"] = usage
    return result


class _Recording:
    """A literature port that keeps what it returned."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.papers: list[dict[str, Any]] = []

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        report: SearchReport = await self._inner.search(queries, limit=limit, year_min=year_min)
        self.papers.extend(p.to_dict() for p in report.papers)
        return report

    async def follow(self, seed: Paper, edge: str, *, limit: int) -> SearchReport:
        """Citation links, for the novelty probe; a source without them skips the seed."""
        follow = getattr(self._inner, "follow", None)
        if follow is None:
            return SearchReport(skipped=[seed.paper_id or seed.title])
        report: SearchReport = await follow(seed, edge, limit=limit)
        self.papers.extend(p.to_dict() for p in report.papers)
        return report


class _AgentHost:
    """The part of the engine's RunContext that ``run_agent`` uses, for a run outside an engine."""

    engine_key = "hypothesis"

    def __init__(self, llm: Any, usage: UsageMeter) -> None:
        self._llm = llm
        self.usage = usage

    def llm_tools(self, role: str) -> Any:
        return self._llm

    def checkpoint(self) -> None:
        return None

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        return None


def _probe_context(
    case: Case, settings: HypothesisSettings, llm: MeteredLLM, usage: UsageMeter, literature: Any
) -> StageContext:
    """A stage context that carries what ``novelty_probe`` reads: the agent runner, the
    literature, the prompts and the settings."""
    host = _AgentHost(llm, usage)

    async def agent(name: str, **kwargs: Any) -> Any:
        return await run_agent(host, name, role="stage", **kwargs)  # type: ignore[arg-type]

    return StageContext(
        run_id=f"bench-{case.id}",
        attempt=1,
        stage=Step.HYPOTHESIS_GEN,
        topic=case.topic,
        domains=(),
        constraints=(),
        settings=settings,
        llm=llm,
        literature=literature,
        prompts=PromptLoader(PROMPT_DOMAIN[case.area]),
        artifacts=None,  # type: ignore[arg-type] # the probe never reads artifacts
        agent=agent,
    )


_JUDGE_PROMPT = """You judge prior work. Below is a research claim and papers that may be \
related. Decide whether any paper already tests the claim: it reports a study whose result \
supports or contradicts the claim.

Answer with one JSON object: {{"verdict": "tested" | "related" | "new", \
"paper_ids": [ids of the papers that test it, empty unless verdict is "tested"], \
"reason": "one sentence"}}.

Claim: {claim}

Papers:
{papers}
"""


async def run_novelty(case: Case, env: RunEnv, plan: Plan) -> dict[str, Any]:
    """Search for the case's claim without the date filter and ask the stage model whether the
    target paper tests it."""
    usage = UsageMeter()
    llm = MeteredLLM(
        build_llm(model=env.stage.model, base_url=env.stage.base_url, api_key=env.stage.api_key),
        usage,
        "stage",
    )
    settings = HypothesisSettings(
        **{**plan.extra, "literature_cache": False, "literature_sources": list(plan.sources)}
    )
    recorder = _Recording(build_literature(settings, api_keys=env.integrations))
    named: list[str] = []

    async def one_shot(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        item = items[0]
        papers = "\n".join(
            f"- id={p['paper_id']} | {p['title']} ({p['year']}): {p['abstract'][:1200]}"
            for p in item["papers"]
        )
        prompt = _JUDGE_PROMPT.format(claim=case.novelty_claim, papers=papers)
        response = await llm.chat([ChatMessage.user(prompt)], json_mode=True)
        data = extract_json_object(response.text)
        verdict = str(data.get("verdict", ""))
        ids = [str(i) for i in data.get("paper_ids") or []]
        return {item["hypothesis"]["id"]: {"verdict": verdict, "paper_ids": ids, "reason": ""}}

    judge: Judge = one_shot
    probes: dict[str, Any] = {}
    if settings.novelty_probe:
        stage_ctx = _probe_context(case, settings, llm, usage, recorder)
        judge = novelty_probe.probing_judge(
            stage_ctx, one_shot, known_rows=[], year_min=0, record=probes
        )

    async def recording_judge(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        verdicts = await judge(items)
        for row in (verdicts or {}).values():
            named.extend(str(i) for i in row.get("paper_ids") or [])
        return verdicts

    query = " ".join(extract_keywords(case.novelty_claim)[:NOVELTY_QUERY_WORDS])
    report = await check_novelty(
        case.topic,
        [{"id": "claim", "statement": case.novelty_claim}],
        queries=[query],
        literature=recorder,
        judge=recording_judge,
        per_query=NOVELTY_PAPERS,
    )
    verdict = (report["per_hypothesis"][0] or {}).get("verdict")
    scored = score_novelty(case.target, recorder.papers, verdict, named)
    scored["query"] = query
    scored["method"] = "probe" if settings.novelty_probe else "one_shot"
    if settings.novelty_probe:
        scored["probe"] = probes
    return {"novelty": scored, "usage": usage.snapshot()}


def _merge_usage(*parts: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    total: dict[str, dict[str, int]] = {}
    for part in parts:
        for role, counts in part.items():
            slot = total.setdefault(role, {"input_tokens": 0, "output_tokens": 0})
            for key, value in counts.items():
                slot[key] = slot.get(key, 0) + int(value)
    return total


async def run_case(case: Case, env: RunEnv, plan: Plan, budget_usd: float) -> dict[str, Any]:
    steps, price = plan.steps, plan.price
    started = time.monotonic()
    row: dict[str, Any] = {"id": case.id, "area": case.area, "search": None, "novelty": None}
    usages: list[dict[str, dict[str, int]]] = []
    try:
        if steps & {"search", "screen"}:
            part = await run_pipeline(case, env, plan, budget_usd)
            usages.append(part.pop("usage"))
            row.update(part)
        if "verify" in steps:
            part = await run_novelty(case, env, plan)
            usages.append(part.pop("usage"))
            row.update(part)
    except Exception as exc:  # noqa: BLE001 - one failed case must not end the whole bench
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    row["usage"] = _merge_usage(*usages)
    row["cost_usd"] = price.usd(row["usage"])
    row["tokens"] = sum(sum(c.values()) for c in row["usage"].values())
    row["wall_sec"] = round(time.monotonic() - started, 1)
    return row


def metric_values(rows: Sequence[dict[str, Any]], name: str, section: str | None) -> list[Any]:
    out: list[Any] = []
    for row in rows:
        if section is None:
            out.append(row.get(name))
        elif name == "novelty":
            out.append((row.get("novelty") or {}).get("score"))
        else:
            out.append((row.get(section) or {}).get(name))
    return out


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, section in METRICS:
        interval = mean_ci(metric_values(rows, name, section))
        if interval is not None:
            summary[name] = {
                "mean": interval.mean, "ci95": [interval.low, interval.high], "n": interval.n
            }  # fmt: skip
    return summary


def _cell(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_table(rows: Sequence[dict[str, Any]], summary: dict[str, Any]) -> str:
    head = f"{'case':<22}{'recall@corp':>12}{'recall@short':>13}{'prec':>7}{'novelty':>9}"
    head += f"{'usd':>8}{'sec':>7}"
    lines = [head, "-" * len(head)]
    for row in rows:
        values = [metric_values([row], n, s)[0] for n, s in METRICS]
        lines.append(
            f"{row['id']:<22}{_cell(values[0]):>12}{_cell(values[1]):>13}{_cell(values[2]):>7}"
            f"{_cell(values[3], 1):>9}{_cell(values[4], 2):>8}{_cell(values[5], 0):>7}"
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
    max_usd: float,
) -> tuple[list[dict[str, Any]], bool]:
    """Cases in order; the run stops before a case when the spent USD has reached ``max_usd``."""
    rows: list[dict[str, Any]] = []
    spent = 0.0
    for case in cases:
        if spent >= max_usd:
            return rows, True
        row = await run_case(case, env, plan, max_usd - spent)
        spent += row["cost_usd"]
        rows.append(row)
        print(f"{case.id}: ${row['cost_usd']:.2f}, {row['wall_sec']}s (total ${spent:.2f})")
    return rows, False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=EVAL_DIR / "cases")
    parser.add_argument("--steps", default="search,screen", help=f"comma list of {STEPS}")
    parser.add_argument("--label", default="run")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument("--max-usd", type=float, default=3.0, help="stop when the cost hits this")
    parser.add_argument("--usd-per-mtok-in", type=float, default=3.0)
    parser.add_argument("--usd-per-mtok-out", type=float, default=15.0)
    parser.add_argument(
        "--sources", default=",".join(LITERATURE_SOURCES), help="literature sources, comma list"
    )
    parser.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a hypothesis engine setting for this run, e.g. novelty_probe=true (repeatable)",
    )
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)
    try:
        extra = parse_settings(args.settings)
    except ValueError as exc:
        parser.error(str(exc))
    label = f"{args.label} [{settings_suffix(extra)}]" if extra else args.label

    steps = {s.strip() for s in args.steps.split(",") if s.strip()}
    if not steps or not steps <= set(STEPS):
        parser.error(f"--steps takes {', '.join(STEPS)}")
    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        parser.error(f"no cases in {args.cases}")
    try:
        env = load_run_env()
    except EnvError as exc:
        raise SystemExit(f"error: {exc}") from exc

    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    if not sources or not set(sources) <= set(LITERATURE_SOURCES):
        parser.error(f"--sources takes {', '.join(LITERATURE_SOURCES)}")
    price = Price(args.usd_per_mtok_in, args.usd_per_mtok_out)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="logos-eval-") as scratch:
        rows, stopped = asyncio.run(
            run_all(
                cases,
                env,
                Plan(frozenset(steps), price, Path(scratch), sources, extra),
                args.max_usd,
            )
        )
    summary = summarise(rows)
    total = sum(r["cost_usd"] for r in rows)
    path = args.out / f"{args.label}-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "label": label,
                "settings": extra,
                "timestamp": stamp,
                "steps": sorted(steps),
                "price_usd_per_mtok": {"input": price.input, "output": price.output},
                "max_usd": args.max_usd,
                "stopped_by_max_usd": stopped,
                "total_cost_usd": total,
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
    print(
        f"cost ${total:.2f} of ${args.max_usd:.2f}" + ("  (stopped at the cap)" if stopped else "")
    )
    print(f"results: {path}")


if __name__ == "__main__":
    main()
