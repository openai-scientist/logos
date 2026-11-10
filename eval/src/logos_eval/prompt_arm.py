"""The prompt-and-model arm: one model, one prompt, a sandbox, none of the harness.

The arm is the opponent of the full pipeline in the planted-table evaluation. It gets the same
table, the same model and the same token budget. A good prompt (``fixtures/prompt_arm/system.md``)
states the scientific rules the stages enforce. The model runs analysis code in the runner's
sandbox and gives one final answer of a fixed shape. ``run_arm`` turns that answer into the three
hand-off objects ``logos_eval.planted_score`` reads and saves them in the folder layout of
``logos_eval.e2e_checks``, so the same scorer applies and cannot tell which arm made the output.

The arm checks provenance only, as the stages do: a hypothesis whose run does not exist or
failed, or whose column is not in the table, is dropped and the reason is recorded. The estimate
in the answer is copied by code from the run; the model writes no number. Every verdict is the
model's own: no code judges it. A limit ends the run on the answer given so far; a run that
never gave a final answer saves an empty one.

    python -m logos_eval.prompt_arm --table T.csv --problem "..." --out DIR [--tokens N]

The command takes the stage model of ``deploy/.env`` as the driver ``logos_eval.e2e`` does, and
analyses in the Docker sandbox of the runner. ``DIR`` is then ready for
``python -m logos_eval.planted score``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from logos_analysis.sandbox import DockerSandbox, Limits, Sandbox, SandboxError
from logos_contract import ModelConfig
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, DatasetSnapshot, EvidenceBundle

from logos_eval.e2e_checks import OBJECTS_DIR, RUN_FILE, git_head, schema_filename
from logos_eval.env import EnvError, load_run_env

SYSTEM_PROMPT = Path(__file__).resolve().parents[2] / "fixtures" / "prompt_arm" / "system.md"
ARM = "prompt_and_llm"
VERDICTS = ("supported", "not_supported", "trivial")
DEFAULT_METRIC = "linear_coefficient"
#: A level is listed in the profile only when this many rows share it, and only for a column with
#: at most ``PROFILE_MAX_LEVELS`` distinct values: the dataset stage shows a model the same.
PROFILE_MIN_CELL = 5
PROFILE_MAX_LEVELS = 30

Message = dict[str, str]


@dataclass(frozen=True)
class Reply:
    """One model answer: its text and the tokens it cost (input and output together)."""

    text: str
    tokens: int


#: The model of the arm. The caller wraps the same gateway model the pipeline uses.
Model = Callable[[Sequence[Message]], Awaitable[Reply]]


class ArmError(RuntimeError):
    """The arm cannot run: the sandbox is missing, or the table is unusable."""


@dataclass(frozen=True)
class ArmLimits:
    """What ends a run. ``tokens`` is the budget the pipeline's run also has."""

    tokens: int
    turns: int = 40
    seconds_per_analysis: float = 120.0


@dataclass
class Run:
    """One analysis the model asked for."""

    id: str
    label: str
    metric: str
    estimate: dict[str, float] | None
    error: dict[str, Any] | None


@dataclass
class ArmRun:
    ended: str  # "final" | "tokens" | "turns"
    tokens: int
    turns: int
    runs: list[Run] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    #: The git commit when the run started; the scorer checks it against the frozen commit.
    commit: str | None = None


# -- what the model is shown ----------------------------------------------------------------------


def profile(frame: pd.DataFrame) -> dict[str, Any]:
    """Counts, ranges and shared levels of the table, computed by code. No row, and no level
    that fewer than ``PROFILE_MIN_CELL`` rows share."""
    columns = []
    for name in frame.columns:
        column = frame[name]
        entry: dict[str, Any] = {
            "name": str(name),
            "missing_share": round(float(column.isna().mean()), 4),
            "distinct": int(column.nunique()),
        }
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            entry |= {"type": "numeric", "min": _number(column.min()), "max": _number(column.max())}
            entry |= {"mean": _number(column.mean()), "sd": _number(column.std())}
        else:
            entry["type"] = "text"
        if entry["distinct"] <= PROFILE_MAX_LEVELS:
            counts = column.value_counts()
            entry["levels"] = {str(k): int(v) for k, v in counts.items() if v >= PROFILE_MIN_CELL}
        columns.append(entry)
    return {
        "rows": len(frame),
        "duplicated_rows": int(frame.duplicated().sum()),
        "columns": columns,
    }


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else round(float(value), 4)


# -- the loop -------------------------------------------------------------------------------------


def _parse(text: str) -> dict[str, Any] | str:
    """The JSON object of a reply, or why it is not one."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        value = json.loads(body)
    except ValueError as exc:
        return f"the reply is not valid JSON ({exc.msg}); reply with one JSON object only"
    if not isinstance(value, dict) or value.get("action") not in ("analyze", "final"):
        return 'the reply must be one JSON object with "action": "analyze" or "final"'
    return value


def _analyze(
    action: Mapping[str, Any], parquet: bytes, sandbox: Sandbox, limits: ArmLimits, runs: list[Run]
) -> str:
    """Run the model's code and record it. Returns the observation text."""
    code = action.get("code")
    if not isinstance(code, str) or not code.strip():
        return 'an "analyze" action needs a "code" string that defines analyze(frame)'
    run_id = f"R{len(runs) + 1}"
    metric = str(action.get("metric") or DEFAULT_METRIC)
    result = sandbox.run(code, parquet, Limits(seconds=limits.seconds_per_analysis))
    if isinstance(result, SandboxError):
        if result.kind == "sandbox_unavailable":
            raise ArmError(f"the sandbox is not available: {result.detail}")
        label = str(action.get("label") or run_id)
        runs.append(Run(run_id, label, metric, None, {"kind": result.kind}))
        return f"{run_id} failed: {result.kind}"
    run = Run(
        run_id,
        str(action.get("label") or run_id),
        metric,
        result.get("estimate"),
        result.get("error"),
    )
    runs.append(run)
    if run.estimate is None:
        return f"{run_id} failed: {json.dumps(run.error)}"
    return f"{run_id} estimate: {json.dumps(run.estimate)}"


async def run_arm(
    model: Model,
    frame: pd.DataFrame,
    out: Path,
    *,
    sandbox: Sandbox,
    limits: ArmLimits,
    problem: str | None = None,
) -> ArmRun:
    """Let ``model`` analyse ``frame`` and save the objects ``planted_score.score`` reads in
    ``out``. The model gets the same research ``problem`` as the pipeline when one is given. The
    scorer is not called here."""
    if frame.empty:
        raise ArmError("the table has no rows")
    parquet = frame.to_parquet()
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT.read_text(encoding="utf-8")},
        {
            "role": "user",
            "content": (f"The research problem:\n{problem}\n\n" if problem else "")
            + "The table profile:\n"
            + json.dumps(profile(frame))
            + f"\nTokens left: {limits.tokens}. Begin.",
        },
    ]
    state = ArmRun(ended="turns", tokens=0, turns=0, commit=git_head())
    answer: dict[str, Any] | None = None
    while state.turns < limits.turns:
        if state.tokens >= limits.tokens:
            state.ended = "tokens"
            break
        reply = await model(messages)
        state.turns += 1
        state.tokens += reply.tokens
        messages.append({"role": "assistant", "content": reply.text})
        parsed = _parse(reply.text)
        if isinstance(parsed, str):
            observation = parsed
        elif parsed["action"] == "final":
            answer, state.ended = parsed, "final"
            break
        else:
            observation = _analyze(parsed, parquet, sandbox, limits, state.runs)
        left = max(limits.tokens - state.tokens, 0)
        messages.append({"role": "user", "content": f"{observation}\nTokens left: {left}."})
    _save(out, build_objects(answer or {}, state, frame), state)
    return state


# -- the answer as hand-off objects ---------------------------------------------------------------


def _strings(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _hypothesis(
    entry: Any, runs: Mapping[str, Run], columns: set[str], issues: list[str]
) -> dict[str, Any] | None:
    """The plan hypothesis of one answer entry, or ``None`` and the reason in ``issues``."""
    if not isinstance(entry, dict):
        issues.append("a hypothesis entry is not an object")
        return None
    name = str(entry.get("id") or "?")
    run = runs.get(str(entry.get("run")))
    exposure, outcome = entry.get("exposure"), entry.get("outcome")
    if run is None or run.estimate is None:
        issues.append(f"{name} dropped: run {entry.get('run')!r} does not exist or failed")
    elif exposure not in columns or outcome not in columns:
        issues.append(f"{name} dropped: {exposure!r} or {outcome!r} is not a column")
    else:
        contrast = _strings(entry.get("contrast")) or None
        program: dict[str, Any] = {
            "experiment_id": run.id,
            "exposure": [exposure],
            "outcome": [outcome],
            "transforms": [t for t in entry.get("transforms") or [] if isinstance(t, dict)],
            "reference_level": entry.get("reference_level"),
        }
        return {
            "id": name,
            "program": program,
            "estimand": {"exposure": {"contrast": contrast}},
            "run": run.id,
            "verdict": entry.get("verdict"),
        }
    return None


def build_objects(answer: Mapping[str, Any], state: ArmRun, frame: pd.DataFrame) -> dict[str, Any]:
    """The plan, the bundle and the snapshot of an answer, keyed by schema id. Problems of the
    answer go to ``state.issues``."""
    columns = {str(c) for c in frame.columns}
    runs = {r.id: r for r in state.runs}
    hypotheses, verdicts, results = [], [], []
    for entry in answer.get("hypotheses") or []:
        hypothesis = _hypothesis(entry, runs, columns, state.issues)
        if hypothesis is None:
            continue
        verdict = hypothesis.pop("verdict")
        run = runs[hypothesis.pop("run")]
        if verdict not in VERDICTS:
            state.issues.append(f"{hypothesis['id']}: verdict {verdict!r} is not {VERDICTS}")
            verdict = "not_computed"
        experiment = run.id
        hypotheses.append(hypothesis)
        verdicts.append(
            {
                "experiment_id": experiment,
                "hypothesis_id": hypothesis["id"],
                "verdict": verdict,
                "gate": None,
            }
        )
        results.append(
            {
                "experiment_id": experiment,
                "estimate": {"metric": run.metric, **(run.estimate or {})},
            }
        )
    findings = []
    for entry in answer.get("data_problems") or []:
        named = [c for c in _strings((entry or {}).get("columns")) if c in columns]
        if not isinstance(entry, dict) or not named:
            state.issues.append("a data problem names no column of the table")
            continue
        findings.append(
            {
                "id": f"P{len(findings) + 1}",
                "check_id": str(entry.get("kind") or "other"),
                "columns": named,
                "text": str(entry.get("text") or ""),
            }
        )
    return {
        HANDOFF_SCHEMAS[AnalysisPlan]: {"hypotheses": hypotheses},
        HANDOFF_SCHEMAS[EvidenceBundle]: {"verdicts": verdicts, "confirmatory_results": results},
        HANDOFF_SCHEMAS[DatasetSnapshot]: {
            "findings": findings,
            "data_checks": [],
            "pair_fitness": [
                {"limitation": {"reason": text}} for text in _strings(answer.get("limitations"))
            ],
        },
    }


def _save(out: Path, objects: Mapping[str, Any], state: ArmRun) -> None:
    folder = out / OBJECTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for schema_id, value in objects.items():
        text = json.dumps(value, indent=2, ensure_ascii=False)
        (folder / schema_filename(schema_id)).write_text(text, encoding="utf-8")
    run = {
        "arm": ARM,
        "commit": state.commit,
        "ended": state.ended,
        "tokens": state.tokens,
        "turns": state.turns,
        "issues": state.issues,
        "runs": [
            {"id": r.id, "label": r.label, "metric": r.metric, "failed": r.estimate is None}
            for r in state.runs
        ],
    }
    (out / RUN_FILE).write_text(json.dumps(run, indent=2), encoding="utf-8")


# -- the command ----------------------------------------------------------------------------------


def gateway_model(config: ModelConfig) -> Model:
    """The model of the arm on the gateway the pipeline uses. The key stays in memory."""
    from logos_contract import ModelRole
    from logos_engine import UsageMeter
    from logos_hypothesis.llm.factory import client_factory
    from logos_hypothesis.settings import HypothesisSettings

    llm = client_factory()(ModelRole.stage, config, UsageMeter(), HypothesisSettings())

    async def call(messages: Sequence[Message]) -> Reply:
        reply = await asyncio.to_thread(llm.complete, [dict(m) for m in messages], [])
        if reply.attempts:  # every try counts, as it does for the pipeline
            tokens = sum(int(a.get("tokens") or 0) for a in reply.attempts)
        elif reply.usage is not None:
            tokens = reply.usage.input_tokens + reply.usage.output_tokens
        else:
            tokens = llm.max_tokens  # nothing reported: charged the ceiling, never under
        return Reply(reply.content, tokens)

    return call


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="logos_eval.prompt_arm", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--table", type=Path, required=True, help="the table to analyse (CSV)")
    parser.add_argument("--problem", required=True, help="the research question, as text")
    parser.add_argument("--out", type=Path, required=True, help="folder for the saved output")
    parser.add_argument(
        "--tokens", type=int, default=2_000_000, help="token budget; give the pipeline's budget"
    )
    parser.add_argument("--turns", type=int, default=40, help="most model replies")
    parser.add_argument(
        "--seconds-per-analysis", type=float, default=120.0, help="time limit of one analysis"
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    model: Model | None = None,
    sandbox: Sandbox | None = None,
) -> int:
    """Run the arm on a table. ``model`` and ``sandbox`` default to the stage model of
    ``deploy/.env`` and the Docker sandbox."""
    args = parse_args(argv)
    if not args.table.is_file():
        print(f"no such file: {args.table}", file=sys.stderr)
        return 2
    try:
        frame = pd.read_csv(args.table)
    except (OSError, ValueError) as exc:
        print(f"prompt_arm: cannot read the table: {type(exc).__name__}", file=sys.stderr)
        return 2
    try:
        if model is None:
            config = ModelConfig.model_validate(load_run_env().stage.as_request())
            model = gateway_model(config)
        limits = ArmLimits(args.tokens, args.turns, args.seconds_per_analysis)
        state = asyncio.run(
            run_arm(
                model,
                frame,
                args.out,
                sandbox=sandbox or DockerSandbox(),
                limits=limits,
                problem=args.problem,
            )
        )
    except (EnvError, ArmError) as exc:
        print(f"prompt_arm: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unusable model entry or a provider failure; its text may hold the key
        print(f"prompt_arm: the model could not be used: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(
        f"ended {state.ended}: {state.turns} turns, {state.tokens} tokens, {len(state.runs)} "
        f"analyses, {len(state.issues)} issues; saved in {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
