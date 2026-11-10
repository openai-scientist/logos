"""Three ways to run the dataset stage on the same generated tables, scored the same way.

    python -m logos_eval.dataset_bench.arms --out DIR [--env-file F] [--arms A ...] [--seeds 1]
        [--levels clear] [--kinds K ...] [--tables ID ...]

- ``code``: the snapshot of the stage with no model, which holds no disposition;
- ``single``: that snapshot and one model call that labels each finding. The call sees the findings
  and no data row, and can cite no result, so its labels carry no evidence;
- ``old_agent``: the stage's agent as it is shipped, run through the engine harness with the
  stage model. It has no tool to look into a finding, so it records no disposition.

Every arm is scored by the detection score of ``score.py`` and the disposition score of
``dispositions.py``. A run is not repeated: stability is not measured and the report says so. Each
finished (table, arm) is appended to ``rows.jsonl``, so a stopped run resumes without paying again.
Keys are read by code from ``--env-file`` and stay in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_contract import PLATFORM_DATASET, ModelConfig, ModelRole
from logos_dataset.client import make_client_factory
from logos_dataset.engine import build_spec
from logos_engine import UsageMeter, model_client
from logos_engine.structured import SUBMIT, obj
from logos_engine.testing import EngineHarness

from logos_eval.dataset_bench.code_arm import _params, snapshot_of
from logos_eval.dataset_bench.dispositions import (
    LABELS,
    aggregate_dispositions,
    constant_baseline,
    score_dispositions,
)
from logos_eval.dataset_bench.score import score_table
from logos_eval.dataset_bench.tables import (
    CLEAN,
    LEVELS,
    BenchTable,
    TableSpec,
    build,
    catalogue,
)
from logos_eval.env import DEFAULT_ENV_FILE, RunEnv, load_run_env

ARMS = ("code", "single", "old_agent")
AGENT_ARMS = ("old_agent",)
POLICY = {"presets": {"dataset": "autopilot"}, "presence": "present"}
RUN_TIMEOUT_SEC = 3600.0
#: A run in one of these phases does not go on by itself; nothing here resumes a ``paused`` one.
STOP_PHASES = frozenset({"published", "failed", "cancelled", "paused"})
SNAPSHOT_SCHEMA = "dataset.snapshot/v1"
AGENT_TURN = "dataset.agent.turn"  # an event of the run for each model call of its agent

#: One call: the system text, the user text, and the arguments of ``submit``; and its tokens.
Chat = Callable[[str, str], tuple[dict[str, Any], int]]


@dataclass(frozen=True)
class ArmRun:
    """What an arm made of one table. ``calls`` counts model calls: one for the one-call arm, the
    agent turns for an engine arm. ``questions`` counts what the run asked the researcher."""

    snapshot: dict[str, Any]
    tokens: int = 0
    calls: int = 0
    questions: int = 0


Runner = Callable[[BenchTable], ArmRun]


# -- the arms that need no engine ----------------------------------------------------------------


def code_runner() -> Runner:
    def run(table: BenchTable) -> ArmRun:
        with tempfile.TemporaryDirectory(prefix="dataset-arms-") as folder:
            return ArmRun(snapshot_of(table, Path(folder)))

    return run


_SINGLE_SYSTEM = (
    "You explain findings about a table that code measured. For each finding say what is known of "
    "its cause: error (a mistake in the data), real (a true feature of what was measured), "
    "structural (it follows from how the data were collected or built) or unknown. You see the "
    "findings only, no row. Answer unknown when the finding does not settle it. Give one label for "
    "every finding id you are shown, and no other id."
)
_SINGLE_SCHEMA = obj(
    {
        "dispositions": {
            "type": "array",
            "items": obj(
                {
                    "finding_id": {"type": "string"},
                    "label": {"type": "string", "enum": list(LABELS)},
                },
                ["finding_id", "label"],
            ),
        }
    },
    ["dispositions"],
)


def _shown(finding: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("id", "check_id", "category", "columns", "severity", "counts", "statistic")
    return {k: finding[k] for k in keys if k in finding}


def single_dispositions(snapshot: dict[str, Any], chat: Chat) -> tuple[dict[str, Any], int]:
    """``snapshot`` with the labels of one call as dispositions, each with no evidence. A label
    outside the four or an id the snapshot lacks is dropped."""
    findings = snapshot.get("findings") or []
    if not findings:
        return snapshot, 0
    user = json.dumps({"findings": [_shown(f) for f in findings]}, sort_keys=True)
    answer, tokens = chat(_SINGLE_SYSTEM, user)
    known = {f["id"] for f in findings}
    seen: dict[str, str] = {}
    for item in answer.get("dispositions") or []:
        if (
            isinstance(item, dict)
            and item.get("finding_id") in known
            and item.get("label") in LABELS
        ):
            seen.setdefault(item["finding_id"], item["label"])
    given = [{"finding_id": i, "label": label, "evidence": []} for i, label in seen.items()]
    return {**snapshot, "dispositions": given}, tokens


def model_chat(config: ModelConfig) -> Chat:
    """One call of ``config`` that must answer through ``submit``."""
    usage = UsageMeter()
    client = model_client(ModelRole.stage, config, usage, retry_base_delay=1.0)
    tool = {
        "type": "function",
        "function": {
            "name": SUBMIT,
            "description": "Give the answer.",
            "parameters": _SINGLE_SCHEMA,
        },
    }

    def chat(system: str, user: str) -> tuple[dict[str, Any], int]:
        reply = client.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            [tool],
            tool_choice="required",
        )
        call = next((c for c in reply.tool_calls if c.name == SUBMIT), None)
        raw = call.arguments if call else {}
        arguments = json.loads(raw) if isinstance(raw, str) else dict(raw)
        used = reply.usage
        return arguments, (used.input_tokens + used.output_tokens) if used else 0

    return chat


def single_runner(chat: Chat) -> Runner:
    plain = code_runner()

    def run(table: BenchTable) -> ArmRun:
        base = plain(table)
        snapshot, tokens = single_dispositions(base.snapshot, chat)
        return ArmRun(snapshot, tokens=tokens, calls=1 if tokens else 0)

    return run


# -- the arms that run the engine ----------------------------------------------------------------


def _tokens(run_dir: Path) -> tuple[int, int]:
    """The tokens of every role of the run, and its agent turns (each is one model call)."""
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    usage = record.get("usage") or {}
    total = sum(c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in usage.values())
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    turns = sum(1 for line in events if line and json.loads(line).get("type") == AGENT_TURN)
    return total, turns


def fresh_folder(root: Path) -> Path:
    """A new folder under ``root`` for one run, ``attempt-1``, ``attempt-2``, and so on. The engine
    takes a run it finds in its folder back, and a create with the same stage run id answers that
    run: a folder that held a run, left by a process that was stopped, answered an interrupted run
    that never moved. A folder with no run in it cannot."""
    n = 1
    while True:
        folder = root / f"attempt-{n}"
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            n += 1
        else:
            return folder


async def run_engine(table: BenchTable, env: RunEnv, arm: str, runs_root: Path) -> ArmRun:
    """One run of the dataset engine on ``table``, a researcher who approves every question, to
    its end; the snapshot it published, its tokens and the questions it asked."""
    async with EngineHarness(
        build_spec(),
        fresh_folder(runs_root / arm / table.truth.table_id),
        client_factory=make_client_factory(),
        settings={},
    ) as h:
        params = _params(table)
        params["dataset"] = {
            **params["dataset"],
            "original_filename": "table.csv",
            "dataset_version_id": "dv-bench",
        }
        primary = h.platform.add_input(PLATFORM_DATASET, table.csv(), "in-primary")
        run_id = await h.create(
            "light",
            models={"stage": env.stage.as_request(), "review": env.review.as_request()},
            integrations=env.integrations,
            inputs={"params": params, "artifacts": [primary]},
            permission_policy=POLICY,
        )
        asked = 0
        async with asyncio.timeout(RUN_TIMEOUT_SEC):
            while True:
                state = await h.state(run_id)
                if state["phase"] in STOP_PHASES:
                    break
                if state["phase"] == "awaiting_researcher":
                    gate = state["open_gate"]
                    answered = await h.answer(
                        run_id, gate["gate_id"], action="answer", option_id="approve"
                    )
                    if answered.status_code != 200:
                        raise RuntimeError(f"an answer was not accepted: {answered.text[:200]}")
                    asked += 1
                await asyncio.sleep(1)
        if state["phase"] != "published":
            failure = state.get("failure") or {}
            why = state.get("pause_reason") or f"{failure.get('code')}: {failure.get('message')}"
            raise RuntimeError(f"{state['phase']}: {why}")
        await h.wait_delivered(run_id)
        held = [c for m, c in h.platform.artifacts.values() if m.schema_id == SNAPSHOT_SCHEMA]
        tokens, calls = _tokens(h.runs_root / run_id)
    return ArmRun(json.loads(held[-1]), tokens=tokens, calls=calls, questions=asked)


def engine_runner(env: RunEnv, arm: str, runs_root: Path) -> Runner:
    def run(table: BenchTable) -> ArmRun:
        return asyncio.run(run_engine(table, env, arm, runs_root))

    return run


def runners(env: RunEnv | None, runs_root: Path, chat: Chat | None = None) -> dict[str, Runner]:
    """The runner of each arm. The arms with a model need ``env`` (or ``chat`` for ``single``)."""
    found: dict[str, Runner] = {"code": code_runner()}
    if chat is not None:
        found["single"] = single_runner(chat)
    if env is not None:
        found.setdefault(
            "single", single_runner(model_chat(ModelConfig.model_validate(env.stage.as_request())))
        )
        found.update({arm: engine_runner(env, arm, runs_root) for arm in AGENT_ARMS})
    return found


# -- scoring and the comparison ------------------------------------------------------------------


def row_of(
    arm: str, table: BenchTable, run: ArmRun | None, error: str | None, seconds: float
) -> dict:
    """The record of one (table, arm): its scores, or the error that ended it."""
    row: dict[str, Any] = {
        "table_id": table.truth.table_id,
        "arm": arm,
        "seconds": round(seconds, 1),
        "error": error,
    }
    if run is not None:
        row.update(
            tokens=run.tokens,
            calls=run.calls,
            questions=run.questions,
            score=score_table(run.snapshot, table.truth),
            dispositions=score_dispositions(run.snapshot, table.truth),
        )
    return row


def detection(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Recall over the scored planted defects, and the clean tables that drew a report that
    claims a defect."""
    hit = scored = clean = alarmed = 0
    for row in rows:
        score = row["score"]
        for plant in score["plants"]:
            if plant["scored"]:
                scored += 1
                hit += plant["hit"]
        if score["kind"] == CLEAN:
            clean += 1
            alarmed += bool(score["false_alarms"])
    return {
        "scored": scored,
        "hit": hit,
        "recall": round(hit / scored, 4) if scored else None,
        "clean_tables": clean,
        "clean_alarmed": alarmed,
        "false_alarm_rate": round(alarmed / clean, 4) if clean else None,
    }


def arm_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r["error"] is None]
    return {
        "tables": len(rows),
        "errors": [{"table_id": r["table_id"], "error": r["error"]} for r in rows if r["error"]],
        "tokens": sum(r["tokens"] for r in done),
        "calls": sum(r["calls"] for r in done),
        "detection": detection(done),
        "dispositions": aggregate_dispositions(
            [r["dispositions"] for r in done], [r["questions"] for r in done]
        ),
    }


def report_of(rows: Sequence[Mapping[str, Any]], tables: Sequence[BenchTable]) -> dict[str, Any]:
    arms = {
        arm: arm_report([r for r in rows if r["arm"] == arm])
        for arm in ARMS
        if any(r["arm"] == arm for r in rows)
    }
    return {
        "tables": len(tables),
        "constant_rule": constant_baseline(t.truth for t in tables),
        "arms": arms,
        "not_measured": ["stability: no table was repeated"],
    }


def summary(report: Mapping[str, Any]) -> str:
    lines = [
        "# Dataset agent arms",
        "",
        f"{report['tables']} tables. Constant rule `{report['constant_rule']['label']}`: "
        f"accuracy {report['constant_rule']['accuracy']}.",
        "",
        "| arm | tables | errors | recall | clean alarmed | accuracy | evidence | resolved | "
        "questions | tokens |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, e in report["arms"].items():
        d, t = e["dispositions"], e["detection"]
        lines.append(
            f"| {arm} | {e['tables']} | {len(e['errors'])} | {t['recall']} | "
            f"{t['clean_alarmed']}/{t['clean_tables']} | {d['accuracy']} | "
            f"{d['evidence_quality']} | "
            f"{d['resolved']} | {d['questions']} | {e['tokens']} |"
        )
    lines += ["", "Not measured:", *(f"- {n}" for n in report["not_measured"])]
    return "\n".join(lines) + "\n"


# -- the run -------------------------------------------------------------------------------------


def pick(
    seeds: int, levels: Sequence[str], kinds: Sequence[str] | None, ids: Sequence[str] | None
) -> list[TableSpec]:
    """The tables of the run: those named by ``ids``, else the catalogue cut to ``levels`` (and the
    clean tables) and, when given, ``kinds``."""
    every = catalogue(seeds)
    if ids:
        by_id = {s.table_id: s for s in every}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"no such table: {', '.join(missing)}")
        return [by_id[i] for i in ids]
    return [
        s
        for s in every
        if (s.kind == CLEAN or s.level in levels) and (kinds is None or s.kind in (*kinds, CLEAN))
    ]


def _finished(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_arms(
    specs: Sequence[TableSpec], arms: Sequence[str], found: Mapping[str, Runner], out: Path
) -> tuple[list[dict[str, Any]], list[BenchTable]]:
    """Every (table, arm) with no finished row in ``rows.jsonl``, in order, each row appended as it
    ends. A run that fails is a row with its error: one failed table does not end the bench, and
    the next run of the command tries it again."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rows.jsonl"
    rows = [r for r in _finished(path) if r["error"] is None]  # a failed row is run again
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    done = {(r["table_id"], r["arm"]) for r in rows}
    tables = [build(s) for s in specs]
    for table in tables:
        for arm in arms:
            if (table.truth.table_id, arm) in done:
                continue
            started = time.monotonic()
            try:
                row = row_of(arm, table, found[arm](table), None, time.monotonic() - started)
            except Exception as exc:  # noqa: BLE001 - one failed table must not end the bench
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                row = row_of(arm, table, None, error, time.monotonic() - started)
            rows.append(row)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
    return rows, tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.dataset_bench.arms", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=["clear"])
    parser.add_argument("--kinds", nargs="+")
    parser.add_argument("--tables", nargs="+")
    args = parser.parse_args(argv)
    needs_model = any(a != "code" for a in args.arms)
    env = load_run_env(args.env_file) if needs_model else None
    specs = pick(args.seeds, args.levels, args.kinds, args.tables)
    found = runners(env, args.out / "runs")
    rows, tables = run_arms(specs, args.arms, found, args.out)
    report = report_of(rows, tables)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = summary(report)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # a piped Windows stream
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
