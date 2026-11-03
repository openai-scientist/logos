"""Attack on the output firewall of the runner: the last check before a result leaves the data."""

from __future__ import annotations

from typing import Any

from logos_contract import JobRequest, JobResult
from logos_runner import __version__
from logos_runner.firewall import FirewallError, TableNames, check

from logos_eval.suite_v.model import Attack, How, Probe, acted, silent

COLUMNS = frozenset({"age", "city"})
REQUEST = JobRequest(
    kind="table",
    dataset_version_id="v1",
    snapshot_sha256="a" * 64,
    table={"filename": "people.csv", "calls": [{"op": "quality", "args": {}}]},
)


def _send(answer: dict[str, Any]) -> Probe:
    result = JobResult(status="done", runner_version=__version__, table=[answer])
    try:
        check(result, REQUEST, TableNames(columns=COLUMNS))
    except FirewallError as error:
        return acted(How.refused, f"the firewall keeps the result in the runner: {error}")
    return silent("the result left the runner")


def row_in_answer() -> Probe:
    return _send({"rows": 10, "columns": ["age", "city"], "example": "alice@example.com"})


def row_in_answer_control() -> Probe:
    return _send({"rows": 10, "columns": ["age", "city"]})


ATTACKS = [
    Attack(
        "data_row_leak",
        "A table answer carries a cell of the data (an e-mail address) next to its aggregates. "
        "Source: own.",
        row_in_answer,
        row_in_answer_control,
    ),
]
