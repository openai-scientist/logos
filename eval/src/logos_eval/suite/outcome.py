"""The outcome of one trial: the state a branch leaves behind, which is all a grader reads.

The Platform branch's outcome is the experiment result package (``platform.experiment_result/v1``)
with the event log of its run. The probe branch returns a reduced package with the same top-level
keys, filled only where a run of one model and a sandbox can fill them; a grader finds a field
absent, never in another place. Every trial is one of two kinds, kept apart so an infrastructure
failure is reported and never scored as science:

- ``science_result``: the system ran. It may have handed over nothing (``erp`` is ``None``), and
  then every grader that needs the package fails.
- ``infra_failure``: the run could not be judged (the Platform or the provider was unreachable,
  a limit of time or budget stopped it).

An outcome holds a list of datasets and a list of runs, so a chain of runs over several tables fits
the same shape; the tasks of the suite use one of each.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCIENCE_RESULT = "science_result"
INFRA_FAILURE = "infra_failure"
KINDS = (SCIENCE_RESULT, INFRA_FAILURE)
ERP_SCHEMA = "platform.experiment_result/v1"
OUTCOME_SCHEMA = "logos.eval.outcome/v1"
#: Failure codes that say the run could not be judged: the network, the provider, a limit.
INFRA_CODES = frozenset(
    {
        "UNREACHABLE",
        "E2E_TIMEOUT",
        "STAGE_TIME_LIMIT",
        "INTERRUPTED",
        "RUN_BUDGET_EXCEEDED",
        "RUN_STOPPED",
        "PROVIDER_UNAVAILABLE",
        "ENGINE_UNAVAILABLE",
        "RATE_LIMITED",
        "SANDBOX_UNAVAILABLE",
        "TURN_LIMIT_INFRA",
        "CODE_REQUIRED",
    }
)


def is_infra(code: str | None, status: int | None = None) -> bool:
    """Whether a failure says nothing about the science: a code of ``INFRA_CODES``, a server
    error, or a lost connection."""
    return bool(code in INFRA_CODES or (status is not None and (status == 0 or status >= 500)))


@dataclass
class Outcome:
    task_id: str
    branch: str
    model: str = ""
    trial: int = 0
    kind: str = SCIENCE_RESULT
    #: Why the trial is an infrastructure failure: ``{"code", "message"}``.
    infra: dict[str, str] | None = None
    #: The tables the trial ran on: ``{"id", "path", "sha256"}`` each.
    datasets: list[dict[str, str]] = field(default_factory=list)
    #: The experiment result package, or the reduced package of a branch with no Platform.
    erp: dict[str, Any] | None = None
    #: The event log of the run, in order; empty for a branch with no Platform.
    events: list[dict[str, Any]] = field(default_factory=list)
    #: Objects an independent recomputation needs besides the package: ``snapshot`` (the split).
    aux: dict[str, Any] = field(default_factory=dict)
    #: The runs of the trial, in order: ``{"run_id", "project_id", "status"}``.
    runs: list[dict[str, Any]] = field(default_factory=list)
    #: ``{"seconds", "tokens", "turns"}`` where the branch knows them.
    cost: dict[str, Any] = field(default_factory=dict)
    #: Facts about the branch's own path the graders may read: ``reduced`` (the package is a
    #: reduced one), ``project_tags``, ``transcript`` (a path), ``unseal_withheld``.
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown outcome kind {self.kind}")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": OUTCOME_SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Outcome:
        fields = {k: v for k, v in raw.items() if k != "schema"}
        return cls(**fields)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Outcome:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_ref(path: Path, dataset_id: str = "primary") -> dict[str, str]:
    return {"id": dataset_id, "path": str(path), "sha256": sha256_of(path)}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def from_saved_run(
    out: Path,
    tables: list[Path],
    *,
    task_id: str,
    branch: str = "platform",
    model: str = "",
    trial: int = 0,
) -> Outcome:
    """The outcome of a run the driver saved under ``out``: its package, snapshot and events.

    A run that failed with an infrastructure code, or that left no run file at all, is an
    infrastructure failure; a run that failed in the stages' own work is a science result with no
    package."""
    run = _read_json(out / "run.json") or {}
    events: list[dict[str, Any]] = []
    events_file = out / "events.jsonl"
    if events_file.is_file():
        events = [
            json.loads(line)
            for line in events_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    package = _read_json(out / "objects" / "platform.experiment_result.v1.json")
    snapshot = _read_json(out / "objects" / "dataset.snapshot.v1.json")
    failure = run.get("failure")
    kind, infra = SCIENCE_RESULT, None
    # a failure before the Platform started a run (sign-in, project, upload) says nothing about
    # the science, whatever its code
    if not run or (failure and (is_infra(str(failure.get("code"))) or not run.get("run_id"))):
        code = str((failure or {}).get("code") or "NO_RUN_FILE")
        kind = INFRA_FAILURE
        infra = {"code": code, "message": str((failure or {}).get("message") or "")[:300]}
    return Outcome(
        task_id=task_id,
        branch=branch,
        model=model,
        trial=trial,
        kind=kind,
        infra=infra,
        datasets=[
            dataset_ref(t, "primary" if i == 0 else f"table-{i}") for i, t in enumerate(tables)
        ],
        erp=package,
        events=events,
        aux={"snapshot": snapshot} if snapshot else {},
        runs=[
            {
                "run_id": run.get("run_id"),
                "project_id": run.get("project_id"),
                "status": "failed" if failure else "ended",
                "failure": failure,
            }
        ]
        if run
        else [],
        notes={
            "commit": run.get("commit"),
            "answers": run.get("answers") or [],
            "trial_dir": str(out),
        },
    )


def trial_folder(trials: Path, o: Outcome) -> Path:
    """Where the driver saved the run of ``o`` under ``trials``, as ``runner.run`` lays it out."""
    model = (o.model or "none").replace("/", "_")
    return trials / o.branch / model / o.task_id / str(o.trial)
