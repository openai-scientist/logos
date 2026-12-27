"""The ED standard: the defaults the design core fills, read from a versioned TOML file.

The file holds only what is a reasonable default (level 2 of the specification): metrics offered
by outcome kind, the model menu, the arms a method comparison may compare, the texts of every
scheme and test, and the sensitivity analyses by question type. What the field agrees on (level
1: learning inside folds, time and group splits, a baseline, a rule fixed before results) lives in
code (``fill.py``, ``decide.py``) and is not configurable."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

CURRENT = "ed-1.3"


@dataclass(frozen=True)
class Arm:
    id: str
    factor: str
    label: str
    needs: str | None
    learns: bool


@dataclass(frozen=True)
class Standard:
    id: str
    data: dict[str, Any]

    @property
    def defaults(self) -> dict[str, Any]:
        return self.data["defaults"]

    def metrics(self, kind: str) -> dict[str, Any]:
        return self.data["metrics"].get(kind, {})

    def higher_is_better(self, metric: str) -> bool:
        return bool(self.data["metrics"]["higher_is_better"].get(metric, True))

    def metric_why(self, metric: str) -> str:
        return self.data["metrics"]["why"].get(metric, "")

    @property
    def models(self) -> dict[str, Any]:
        return self.data["models"]

    def arm(self, arm_id: str) -> Arm | None:
        raw = self.data["arms"].get(arm_id)
        if raw is None:
            return None
        return Arm(
            id=arm_id,
            factor=raw["factor"],
            label=raw["label"],
            needs=raw.get("needs"),
            learns=bool(raw.get("learns", False)),
        )

    def arms(self) -> list[Arm]:
        return [a for a in (self.arm(k) for k in self.data["arms"]) if a is not None]

    def scheme_why(self, scheme: str, file_order: bool = False) -> str:
        """Why ``scheme``; ``file_order``: a rolling scheme on rows whose order is the file's,
        not a known time (``DataFacts.file_order_only``), where the standard says it."""
        why = self.data["schemes"]["why"]
        if file_order and scheme.startswith("rolling") and f"{scheme}_file_order" in why:
            return why[f"{scheme}_file_order"]
        return why[scheme]

    def locked_why(self, key: str) -> str:
        return self.data["schemes"]["locked"][key]

    def multiplicity(self, level: str) -> str:
        return self.data["multiplicity"][level]

    def sensitivity(self, question_type: str, level: str = "exploration") -> list[str]:
        found = list(self.data["sensitivity"].get(question_type, []))
        if level == "confirmation":
            swap = self.data["sensitivity"].get("confirmation_replaces", {})
            found = [swap.get(item, item) for item in found]
        return found

    @property
    def budgets(self) -> dict[str, int]:
        return {k: int(v) for k, v in self.data["budgets"].items()}

    def sensitivity_why(self, key: str) -> str:
        return self.data["sensitivity"]["why"][key]

    def sensitivity_as_method(self, key: str) -> str | None:
        """The check as the method of a result, a noun phrase ("a rerun with seeds never used
        during development"); None when the standard names none."""
        return self.data["sensitivity"].get("as_method", {}).get(key)

    @property
    def execution(self) -> dict[str, Any]:
        """How the run function is built, run and checked (B5, Execution)."""
        return {k: v for k, v in self.data["execution"].items() if k != "classes"}

    def best_at(self, metric: str) -> float | None:
        """The best value of a metric with no better side (a calibration slope is best at 1);
        None for a metric read as higher or lower is better."""
        value = self.data["metrics"].get("best_at", {}).get(metric)
        return None if value is None else float(value)

    def arm_in_treatment(self, arm_id: str) -> str | None:
        """How an arm's level is said after a model's name ("Logistic regression with balanced
        class weights"); None when the standard gives no phrase."""
        raw = self.data["arms"].get(arm_id) or {}
        return raw.get("in_treatment")

    def metric_name(self, metric: str) -> str:
        """How a metric is named in prose (ed-1.3 and later name each; earlier, its key)."""
        names = self.data["metrics"].get("names", {})
        return str(names.get(metric) or metric.replace("_", " "))

    def model_class(self, model: str) -> str | None:
        """The library class name pattern a model of the matrix is built with."""
        return self.data["execution"]["classes"].get(model)

    def search_space(self, model: str) -> dict[str, list[Any]]:
        return dict(self.data.get("search_spaces", {}).get(model, {}))

    @property
    def ablation_components(self) -> dict[str, dict[str, Any]]:
        """What an ablation may remove from the full pipeline (v1.1; none in v1.0)."""
        return {k: dict(v) for k, v in self.data.get("ablation", {}).get("components", {}).items()}

    @property
    def leakage(self) -> dict[str, str]:
        return dict(self.data["leakage"])

    def deviation_problem(self, field: str, value: Any, *, scheme: str) -> str | None:
        """Why a deviation may not set ``field`` to ``value``, or None when it may."""
        rules = self.data.get("deviations", {})
        why = rules.get("why", {})
        if field in rules.get("ranges", {}):
            low, high = rules["ranges"][field]
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                return f"{why['range']} ({low} to {high})"
        if field in rules.get("values", {}) and value not in rules["values"][field]:
            return f"{why['value']} ({', '.join(rules['values'][field])})"
        return None

    def step(self, step: str) -> dict[str, Any]:
        """What a step teaches: what to know, what to enter, where to find it (spec 6a)."""
        return dict(self.data["steps"][step])

    @property
    def steps(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self.data["steps"].items()}

    @property
    def alpha(self) -> float:
        """The level each primary test is held to before a family shares it out."""
        return float(self.data.get("diagnosis", {}).get("alpha", 0.05))

    def at_level(self, alpha: float | None) -> Standard:
        """This standard with the study's own level, when the study set one."""
        if alpha is None or alpha == self.alpha:
            return self
        diagnosis = {**self.data.get("diagnosis", {}), "alpha": float(alpha)}
        return Standard(id=self.id, data={**self.data, "diagnosis": diagnosis})


@cache
def load(standard_id: str = CURRENT) -> Standard:
    """The standard of that id; an unknown id is refused."""
    name = f"{standard_id}.toml"
    files = resources.files("logos_design").joinpath("standards")
    path = files.joinpath(name)
    if not path.is_file():
        raise KeyError(f"unknown ED standard {standard_id}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("id") != standard_id:
        raise ValueError(f"the file of {standard_id} names {data.get('id')}")
    return Standard(id=standard_id, data=data)


def standard_of(protocol: Any) -> Standard:
    """The standard a Protocol was made under, at the level it holds: a Protocol made before a
    study could set its level reads the standard's."""
    return load(protocol.standard).at_level(getattr(protocol, "alpha", None))
