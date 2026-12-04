"""The real models of a bench run, read at runtime from ``deploy/.env``.

Variables: ``LOGOS_STAGE_*`` and ``LOGOS_REVIEW_*`` with the suffixes ``MODEL``, ``BASE_URL`` and
``API_KEY`` (``PROVIDER`` is optional, default ``openai_compatible``). The values live in memory
only: nothing here prints, logs or writes them. An error names variables, never values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[3] / "deploy" / ".env"
#: Keys for the literature sources, read from the same file when present. The first name that
#: has a value wins: the ``LOGOS_``-prefixed name, then the bare name.
INTEGRATION_VARS = {
    "openalex": ("LOGOS_OPENALEX_API_KEY", "OPENALEX_API_KEY"),
    "semantic_scholar": ("LOGOS_SEMANTIC_SCHOLAR_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"),
}
_QUOTES = "\"'"


class EnvError(RuntimeError):
    pass


def parse_env(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in _QUOTES:
            value = value[1:-1]
        values[key] = value
    return values


@dataclass(frozen=True)
class ModelEnv:
    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    #: How long the model reasons per call; empty sends none and the provider's default applies.
    reasoning_effort: str = ""

    def extra(self) -> dict[str, Any]:
        """The profile's ``extra``: the reasoning effort the env file names, else nothing."""
        return {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

    def as_request(self) -> dict[str, Any]:
        """The model entry of a run-create request."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": self.api_key,
        }


@dataclass(frozen=True)
class RunEnv:
    stage: ModelEnv
    review: ModelEnv
    integrations: dict[str, str] = field(repr=False)


def _model(values: dict[str, str], role: str) -> ModelEnv:
    prefix = f"LOGOS_{role}_"
    missing = [s for s in ("MODEL", "BASE_URL", "API_KEY") if not values.get(prefix + s)]
    if missing:
        present = sorted(k for k in values if k.startswith(prefix))
        raise EnvError(
            f"deploy/.env lacks {', '.join(prefix + s for s in missing)} "
            f"(variables with this prefix: {', '.join(present) or 'none'})"
        )
    return ModelEnv(
        provider=values.get(prefix + "PROVIDER") or "openai_compatible",
        model=values[prefix + "MODEL"],
        base_url=values[prefix + "BASE_URL"],
        api_key=values[prefix + "API_KEY"],
        reasoning_effort=values.get(prefix + "REASONING_EFFORT", ""),
    )


def _integrations(values: dict[str, str]) -> dict[str, str]:
    found = {}
    for name, names in INTEGRATION_VARS.items():
        value = next((values[v] for v in names if values.get(v)), "")
        if value:
            found[name] = value
    return found


def load_run_env(path: Path = DEFAULT_ENV_FILE) -> RunEnv:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EnvError(f"cannot read {path.name}: {type(exc).__name__}") from exc
    values = parse_env(text)
    return RunEnv(
        stage=_model(values, "STAGE"),
        review=_model(values, "REVIEW"),
        integrations=_integrations(values),
    )
