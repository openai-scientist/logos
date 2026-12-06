"""Which columns of a program the validation source pairs, by the snapshot's harmonisation."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import programs
from logos_experiment_design.workspace import mapping, validation_sources_of, variables_of


def covariate_columns(program: dict[str, Any]) -> set[str]:
    """The columns that only adjust the estimate: the covariates, and the sources of a transform
    that makes a covariate, unless the exposure, the outcome or a filter reads them too."""
    covariates = set(program.get("covariates") or [])
    sources = {
        v
        for t in program.get("transforms") or []
        if t.get("into") in covariates
        for v in t["variables"]
    }
    ends = {
        *(program.get("outcome") or []),
        *(program.get("exposure") or []),
        *(f["variable"] for f in program.get("population") or []),
    }
    return (covariates | sources) - ends


def unpaired(ws: Workspace, hid: str, source_id: str | None = None) -> tuple[list[str], list[str]]:
    """The columns the program of ``hid`` reads that the harmonisation of a validation source
    pairs with no validation column: (the ones the analysis cannot run without, the covariates).
    The source is ``source_id``, else the first. Both are empty when no program exists or the
    source carries no harmonisation."""
    program = mapping(ws, "programs").get(hid)
    sources = validation_sources_of(ws)
    source = next((s for s in sources if s["id"] == source_id), None) if source_id else None
    source = source or (sources[0] if sources else None)
    harmonisation = source.get("harmonisation") if source else None
    if program is None or not harmonisation:
        return [], []
    paired = {p["primary_column"] for p in harmonisation["pairs"]}
    covariates = covariate_columns(program)
    lost = [c for c in programs.read_columns(program, variables_of(ws)) if c not in paired]
    return [c for c in lost if c not in covariates], [c for c in lost if c in covariates]
