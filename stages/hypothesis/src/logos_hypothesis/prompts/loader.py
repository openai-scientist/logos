"""Prompt loading and strict rendering.

Prompt assets ship inside the package and are read through :mod:`importlib.resources`, so
they work from an installed wheel as well as from a source checkout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from typing import Any

import yaml

_ENTRY_FIELDS = {"system", "user", "json_mode", "max_tokens", "temperature"}
_VAR_RE = re.compile(r"\{\{(\w+)\}\}")
_INCLUDE_RE = re.compile(r"\{\{>\s*(\w+)\s*\}\}")
_MAX_INCLUDE_DEPTH = 5


class PromptError(Exception):
    """Invalid prompt file, unknown key or missing template variable."""


@dataclass(frozen=True)
class RenderedPrompt:
    system: str
    user: str
    json_mode: bool = False
    max_tokens: int | None = None
    #: ``None`` uses the model's temperature (``ModelConfig.extra``).
    temperature: float | None = None


def _read_package_yaml(*parts: str) -> dict[str, Any]:
    node = resources.files("logos_hypothesis.prompts")
    for part in parts:
        node = node / part
    try:
        data = yaml.safe_load(node.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PromptError(f"cannot load packaged prompt file {'/'.join(parts)}: {exc}") from exc
    if not isinstance(data, dict):
        raise PromptError(f"packaged prompt file {'/'.join(parts)} must contain a mapping")
    return data


def _validate_entry(key: str, entry: Any, origin: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise PromptError(f"{origin}: prompt {key!r} must be a mapping")
    unknown = set(entry) - _ENTRY_FIELDS
    if unknown:
        raise PromptError(f"{origin}: prompt {key!r} has unknown fields {sorted(unknown)}")
    temperature = entry.get("temperature")
    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0 <= temperature <= 1
    ):
        raise PromptError(f"{origin}: prompt {key!r} temperature must be a number in [0, 1]")
    return dict(entry)


class PromptLoader:
    """Resolves the stage prompts and the hypothesis role prompts."""

    def __init__(self) -> None:
        base = _read_package_yaml("stages.yaml")
        self._prompts: dict[str, dict[str, Any]] = {}
        for section in ("stages", "sub_prompts"):
            for key, entry in (base.get(section) or {}).items():
                self._prompts[key] = _validate_entry(key, entry, "stages.yaml")
        self._blocks: dict[str, str] = {
            str(k): str(v) for k, v in (base.get("blocks") or {}).items()
        }

        roles_file = _read_package_yaml("hypothesis_roles.yaml")
        roles = (roles_file.get("roles") or {}).get("ml")
        if not roles:
            raise PromptError("hypothesis_roles.yaml has no roles")
        self._roles: dict[str, dict[str, Any]] = {
            name: _validate_entry(name, entry, "hypothesis_roles.yaml")
            for name, entry in roles.items()
        }

    # -- introspection ----------------------------------------------------

    def keys(self) -> list[str]:
        return sorted(self._prompts)

    def role_names(self) -> list[str]:
        return list(self._roles)

    def _entry(self, key: str) -> dict[str, Any]:
        try:
            return self._prompts[key]
        except KeyError:
            raise PromptError(f"unknown prompt key {key!r}") from None

    def dataset_variables(self, block: str | None) -> dict[str, str]:
        """``dataset_block`` and ``dataset_schema`` for the prompts that take them: both empty
        without a dataset, so those prompts render exactly as in a literature-only run."""
        if block is None:
            return {"dataset_block": "", "dataset_schema": ""}
        return {
            "dataset_block": f"{self._blocks['dataset_intro']}{block}\n\n",
            "dataset_schema": f"{self._blocks['dataset_fields']}\n",
        }

    def with_exploration(self, shown: dict[str, str], block: str) -> dict[str, str]:
        """``shown`` plus the patterns of the exploration rows and the verdicts of earlier rounds
        (tables rendered by code); unchanged when there is nothing to show."""
        if not block:
            return shown
        return {**shown, "dataset_block": f"{shown['dataset_block']}{block}"}

    def with_suggestions(self, shown: dict[str, str], block: str) -> dict[str, str]:
        """``shown`` (from ``dataset_variables``) plus the suggested public datasets and the rules
        for ``next_run_directions``; unchanged when there is nothing to suggest."""
        if not block:
            return shown
        return {
            "dataset_block": f"{shown['dataset_block']}{self._blocks['suggestions_intro']}"
            f"{block}\n\n",
            "dataset_schema": f"{shown['dataset_schema']}{self._blocks['suggestions_fields']}\n",
        }

    def dataset_rubric(self, scope: str | None) -> str:
        """The literature screen's relevance scale for a dataset run; empty without a dataset."""
        if scope is None:
            return ""
        return f"{self._blocks['dataset_rubric']}{scope}\n"

    # -- rendering --------------------------------------------------------

    def _expand(self, template: str, depth: int = 0) -> str:
        if depth > _MAX_INCLUDE_DEPTH:
            raise PromptError("prompt blocks are nested too deeply (cycle?)")

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in self._blocks:
                raise PromptError(f"unknown prompt block {name!r}")
            return self._expand(self._blocks[name].rstrip("\n"), depth + 1)

        return _INCLUDE_RE.sub(replace, template)

    def _substitute(self, template: str, variables: dict[str, str], where: str) -> str:
        expanded = self._expand(template)
        missing = sorted({n for n in _VAR_RE.findall(expanded) if n not in variables})
        if missing:
            raise PromptError(f"{where}: missing template variables {missing}")
        return _VAR_RE.sub(lambda m: variables[m.group(1)], expanded)

    def _render_entry(
        self, entry: dict[str, Any], variables: dict[str, Any], where: str
    ) -> RenderedPrompt:
        values = {k: str(v) for k, v in variables.items()}
        return RenderedPrompt(
            system=self._substitute(
                str(entry.get("system", "")), values, f"{where}.system"
            ).strip(),
            user=self._substitute(str(entry.get("user", "")), values, f"{where}.user").strip(),
            json_mode=bool(entry.get("json_mode", False)),
            max_tokens=entry.get("max_tokens"),
            temperature=entry.get("temperature"),
        )

    def render(self, key: str, **variables: Any) -> RenderedPrompt:
        """Render a stage or sub-prompt; every template variable must be supplied."""
        return self._render_entry(self._entry(key), variables, key)

    def render_role(self, role: str, **variables: Any) -> RenderedPrompt:
        """Render one hypothesis-perspective role prompt (always requests JSON)."""
        try:
            entry = self._roles[role]
        except KeyError:
            raise PromptError(f"unknown hypothesis role {role!r}") from None
        rendered = self._render_entry(entry, variables, f"role:{role}")
        return RenderedPrompt(
            rendered.system,
            rendered.user,
            True,
            entry.get("max_tokens", 6144),
            rendered.temperature,
        )
