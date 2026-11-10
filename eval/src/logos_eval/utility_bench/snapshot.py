"""The snapshot the dataset stage publishes for a case, with no model in the run.

It is the arm of the dataset bench (the real prelude, the real table ops and firewall) given the
question of the case: the exposure, the outcome, the covariates and, when the question is about a
group, the population. A requirement of the population carries its levels only when the stage's
requirement has a field for them; a stage that does not yet read levels gets the column alone.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from logos_contract import PLATFORM_DATASET
from logos_contract.runs import ArtifactRef
from logos_dataset.handoff import build_snapshot
from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.question import Requirement
from logos_engine import InputFile
from logos_engine.harness import Workspace, bound_workspace

from logos_eval.dataset_bench.code_arm import _ARTIFACT, _FILENAME, _MAP_QUESTION
from logos_eval.dataset_bench.code_arm import _Host as _BenchHost
from logos_eval.utility_bench.cases import Case

DOMAIN = "se"


class Host(_BenchHost):
    """The files of one run, in memory, as the dataset bench keeps them, and the progress events:
    a wide table makes a computation last past the interval and the stage says so."""

    def emit(self, *args: Any, **kwargs: Any) -> None:
        return None


def question_of(case: Case) -> str:
    return f"How does {case.exposure} relate to {case.outcome}?"


def requirements_of(case: Case) -> list[dict[str, Any]]:
    wanted: list[dict[str, Any]] = [
        {"label": "exposure", "kind": "exposure", "columns": [case.exposure]},
        {"label": "outcome", "kind": "outcome", "columns": [case.outcome]},
        {"label": "covariate", "kind": "covariate", "columns": list(case.covariates)},
    ]
    if case.population_levels:
        population: dict[str, Any] = {
            "label": "population",
            "kind": "population",
            "columns": [case.population_column],
        }
        if "levels" in Requirement.model_fields:
            population["levels"] = list(case.population_levels)
        wanted.append(population)
    return [{**r, "coverage": "exact"} for r in wanted]


def snapshot_of(case: Case) -> dict[str, Any]:
    """The snapshot of ``case`` as JSON, built by the stage's own code."""
    return table_snapshot(case.frame, case.case_id, question_of(case), requirements_of(case))


def table_snapshot(
    frame: pd.DataFrame, name: str, question: str, requirements: list[dict[str, Any]]
) -> dict[str, Any]:
    """The snapshot of any table and question, built by the stage's own code."""
    content = frame.to_csv(index=False).encode()
    params = {
        "case": {
            "intent": {"kind": "explain", "text": "Find what explains the outcome of this table"},
            "problem": {"text": question, "source": "researcher"},
            "context": "",
            "domains": [DOMAIN],
            "clarifications": [],
            "dataset_version_id": "dv-utility",
        },
        "dataset": {"original_filename": _FILENAME, "name": name},
    }
    with tempfile.TemporaryDirectory(prefix="utility-bench-") as held:
        path = Path(held) / f"{name}.csv"
        path.write_bytes(content)
        ref = ArtifactRef(
            artifact_id=_ARTIFACT,
            schema=PLATFORM_DATASET,
            version=1,
            sha256=hashlib.sha256(content).hexdigest(),
            download_url="http://bench.invalid/table",
        )
        host = Host(DatasetSettings(), params, [InputFile(ref=ref, path=path)])
        ws = Workspace(host)  # type: ignore[arg-type]  # the prelude reads and writes files only
        with bound_workspace(ws):
            for step in PRELUDE:
                step(host, ws)  # type: ignore[arg-type]
            tool = next(t.tool for t in dataset_tools() if t.tool.name == _MAP_QUESTION)
            answer = tool.run(  # type: ignore[operator]
                host,  # type: ignore[arg-type]
                tool.args(question=question, requirements=requirements),
            )
            if "error" in answer:
                raise RuntimeError(f"{name}: the question map was refused: {answer}")
            snapshot = build_snapshot(ws)
    return snapshot.model_dump(mode="json", by_alias=True)
