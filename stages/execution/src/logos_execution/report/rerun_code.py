"""The script that runs the analyses again on the researcher's own copy of the data: the locked
programs of the plan and the registry programs of the search on the exploration rows, each with
the seed and the rows it had, beside the estimate the run published.

It calls the pipeline's own libraries, so it shows that the same code on the same data gives the
same numbers; it is not the independent second computation, which ``replay.sh`` runs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from logos_execution import names
from logos_execution.report.replication_code import schema_file

RERUN_FILE = "rerun.py"
_TEMPLATE = '''"""Run the analyses again on your own copy of the data and compare every estimate.

Needs: the LOGOS packages at the versions the research package names, your copy of {data_name},
and the files {snapshot_file} and {plan_file} of the research package beside this script.
Run: python {rerun_file} [path/to/{data_name}]
Exit code 0: every estimate is the published one."""

import hashlib
import json
import sys
from pathlib import Path

from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot
from logos_execution.data import rehearsal, tables
from logos_execution.data.results import program_result

#: Each analysis with its program as it ran, its seed, its rows and the published estimate.
SETUP = json.loads({setup!r})
HERE = Path(__file__).parent
FIELDS = ("value", "ci_low", "ci_high", "n_used")


def read(model, name):
    return model.model_validate_json((HERE / name).read_text(encoding="utf-8"))


def main():
    data = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / {data_name!r})
    snapshot = read(DatasetSnapshot, {snapshot_file!r})
    plan = read(AnalysisPlan, {plan_file!r})
    expected = tables.primary_source(snapshot).get("sha256")
    if hashlib.sha256(data.read_bytes()).hexdigest() != expected:
        sys.exit(f"{{data}} is not the file the run read (sha256 {{expected}})")
    frame = tables.load_primary(data, data.name, snapshot)
    labels = tables.part_labels(frame, snapshot)
    cards = rehearsal.cards(plan, snapshot, frame, SETUP["min_cell"])
    differ = 0
    for run in SETUP["runs"]:
        program = IndexedExperiment.model_validate(run["program"])
        card = cards[run["hypothesis_id"]]
        used = [*program.covariates, *program.complete_on]
        used += [f.variable for f in program.population]
        for column in sorted(set(used)):
            card, _ = rehearsal.extend_card(
                plan, run["hypothesis_id"], card, snapshot, frame, column, SETUP["min_cell"]
            )
        if run["rows"] == "locked":
            keep = tables.locked_rows(labels, program)
        else:
            keep = tables.part_rows(labels, run["rows"])
        result = program_result(
            program,
            card,
            frame,
            keep,
            run["seed"],
            SETUP["permutation_k"],
            kind=run["kind"],
            merge_rare_below=run["merge_rare_below"],
        )
        estimate = result.get("estimate") or {{}}
        wrong = [
            f"{{k}}: published {{v}}, here {{estimate.get(k)}}"
            for k, v in run["published"].items()
            if not close(v, estimate.get(k))
        ]
        differ += bool(wrong)
        print(run["id"], "same" if not wrong else "differs: " + "; ".join(wrong))
    for left in SETUP["not_run"]:
        print(left["id"], "not run here:", left["reason"])
    sys.exit(1 if differ else 0)


def close(published, here):
    if published is None or here is None:
        return published is here
    return abs(published - here) <= 1e-6 * max(1.0, abs(published))


if __name__ == "__main__":
    main()
'''
_FIELDS = ("value", "ci_low", "ci_high", "n_used")


def published_of(estimate: Mapping[str, Any]) -> dict[str, Any]:
    return {k: estimate.get(k) for k in _FIELDS if k in estimate}


def rerun_script(
    data_name: str,
    runs: Sequence[Mapping[str, Any]],
    not_run: Sequence[Mapping[str, str]],
    min_cell: int,
    permutation_k: int,
) -> str:
    """The script for ``runs``, each ``{id, hypothesis_id, program, seed, rows, kind,
    merge_rare_below, published}``; ``not_run`` names each analysis the script cannot run and
    why."""
    setup = {
        "runs": list(runs),
        "not_run": list(not_run),
        "min_cell": min_cell,
        "permutation_k": permutation_k,
    }
    return _TEMPLATE.format(
        data_name=data_name,
        snapshot_file=schema_file(names.SNAPSHOT),
        plan_file=schema_file(names.PLAN),
        rerun_file=RERUN_FILE,
        setup=json.dumps(setup, sort_keys=True),
    )
