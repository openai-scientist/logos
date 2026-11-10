"""The coding-agent rival of the bench: same table, model and budget as the pipeline."""

from logos_eval.rival.agent import (
    NUDGES,
    PROMPT_PATH,
    Limits,
    Outcome,
    RivalError,
    prompt_sha256,
    run_rival,
    save_outcome,
)

__all__ = [
    "NUDGES",
    "PROMPT_PATH",
    "Limits",
    "Outcome",
    "RivalError",
    "prompt_sha256",
    "run_rival",
    "save_outcome",
]
