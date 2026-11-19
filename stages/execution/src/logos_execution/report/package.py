"""The replication package and the replicator's comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from logos_analysis.program import program_sha256
from logos_contract.artifacts.experiment_design import IndexedExperiment
from logos_contract.envelope import result_sha256
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock

LIBRARIES = ("logos-analysis", "logos-tables", "numpy", "pandas", "statsmodels")


def _library_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _field(entry: Any, name: str) -> Any:
    return entry[name] if isinstance(entry, Mapping) else getattr(entry, name)


def _programs(plan: AnalysisPlan) -> list[dict[str, Any]]:
    """Every program of the plan with two digests that are not the same thing. ``program_sha256``
    covers the whole program, the words on where its smallest effect of interest came from
    included: it is the digest the lock hashes. ``computation_sha256`` covers what the program
    computes, those words left out: it is the digest a first answer on the exploration rows
    records in the plan (``first_answer.program_sha256``) and the one to compare with it. Both
    are digests of the program and of the installed analysis library version."""
    listed: list[dict[str, Any]] = []
    for hypothesis in plan.hypotheses:
        programs = [hypothesis["program"]]
        for fork in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []:
            programs.append(fork["program"])
        for program in programs:
            model = IndexedExperiment.model_validate(program)
            listed.append(
                {
                    "experiment_id": program["experiment_id"],
                    "program": program,
                    "program_sha256": program_sha256(model),
                    "computation_sha256": program_sha256(
                        model.model_copy(update={"sesoi_source": None})
                    ),
                }
            )
    return listed


def replication_package(
    plan: AnalysisPlan,
    lock: Lock,
    snapshot: DatasetSnapshot,
    file_sha256s: Mapping[str, str],
    split_digest: str,
    envelope_entries: Sequence[Any],
    seeds: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything a third party needs to rerun the confirmatory analysis and compare it with the
    envelope: the lock, every program with its digest, the seeds, the sha256 of each source file,
    the split digest, the library versions and the sha256 of each envelope result.
    ``file_sha256s`` maps a source id to its file digest."""
    return {
        "lock": {
            "id": lock.id,
            "spec_hash": lock.spec_hash,
            "program_hash": lock.program_hash,
            "golden_outputs_hash": lock.golden_outputs_hash,
            "split_digest": lock.split_digest,
        },
        "snapshot_id": snapshot.id,
        "programs": _programs(plan),
        "seeds": dict(seeds),
        "file_sha256": dict(file_sha256s),
        "split_digest": split_digest,
        "library_versions": {name: _library_version(name) for name in LIBRARIES},
        "envelope_result_sha256": {
            _field(entry, "entry_id"): _field(entry, "result_sha256") for entry in envelope_entries
        },
    }


def replicator_report(
    package: Mapping[str, Any], rerun_results: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Per envelope entry, the digest then (from the package) and now (of the rerun result). A
    missing rerun result has no digest now and is not equal."""
    entries = []
    for entry_id, then in package["envelope_result_sha256"].items():
        rerun = rerun_results.get(entry_id)
        now = None if rerun is None else result_sha256(rerun)
        entries.append({"entry_id": entry_id, "then": then, "now": now, "equal": now == then})
    return {"entries": entries, "all_equal": bool(entries) and all(e["equal"] for e in entries)}
