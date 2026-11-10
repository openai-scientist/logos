"""Run the coding-agent rival on one table.

    python -m logos_eval.rival --table T.csv --problem "..." --out DIR [--block-dois FILE] \\
        [--tokens N] [--minutes M] < credentials.json

The model and the literature keys come in on standard input as one JSON object, never from the
environment or a file the command reads:

    {"model": {<ModelConfig: provider, base_url, model, api_key, ...>}, "literature_keys": {...}}

``--block-dois`` is a text file with one DOI per line: the papers the literature tool hides.
``DIR`` gets ``answer.json`` (the common bench shape), ``run.json`` (limits, tokens, nudges, the
rerun and the sha256 of the frozen prompt), ``transcript.json`` and the ``workspace`` folder with
the saved scripts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from logos_contract import ModelConfig

from logos_eval.rival.agent import (
    DEFAULT_MINUTES,
    DEFAULT_TOKENS,
    Limits,
    RivalError,
    run_rival,
    save_outcome,
)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.rival", description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", type=Path, required=True, help="the table to analyse (CSV)")
    parser.add_argument("--problem", required=True, help="the research problem, as text")
    parser.add_argument("--out", type=Path, required=True, help="folder for the saved output")
    parser.add_argument("--block-dois", type=Path, help="text file: one blocked DOI per line")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="token budget")
    parser.add_argument("--minutes", type=float, default=DEFAULT_MINUTES, help="wall-clock limit")
    return parser.parse_args(argv)


def read_credentials(stream: TextIO) -> tuple[ModelConfig, dict[str, str]]:
    """The model and the literature keys from standard input. A missing part is an error."""
    try:
        data: dict[str, Any] = json.loads(stream.read())
        config = ModelConfig.model_validate(data["model"])
    except (ValueError, KeyError, TypeError) as exc:
        raise RivalError(
            'standard input must be one JSON object {"model": {...}, "literature_keys": {...}} '
            f"with a valid model entry: {exc}"
        ) from exc
    if not config.api_key:
        raise RivalError("the model entry has no api_key; the key comes in on standard input")
    keys = data.get("literature_keys") or {}
    return config, {str(k): str(v) for k, v in keys.items()}


async def _run(args: argparse.Namespace, stdin: TextIO) -> int:
    from logos_hypothesis.literature.search import build_literature
    from logos_hypothesis.settings import HypothesisSettings

    from logos_eval.prompt_arm import gateway_model

    config, keys = read_credentials(stdin)
    blocked = args.block_dois.read_text(encoding="utf-8").splitlines() if args.block_dois else []
    limits = Limits(max_tokens=args.tokens, max_seconds=args.minutes * 60)
    outcome = await run_rival(
        model=gateway_model(config),
        table=args.table,
        problem=args.problem,
        workspace=args.out / "workspace",
        literature=build_literature(HypothesisSettings(), api_keys=keys),
        blocked_dois=blocked,
        limits=limits,
    )
    save_outcome(outcome, args.out, limits)
    print(f"{outcome.answer['status']} after {outcome.turns} turns, stopped: {outcome.stop}")
    return 0


def main(argv: Sequence[str] | None = None, *, stdin: TextIO | None = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(_run(args, stdin or sys.stdin))
    except RivalError as exc:
        print(f"rival: {exc}", file=sys.stderr)
        return 2
