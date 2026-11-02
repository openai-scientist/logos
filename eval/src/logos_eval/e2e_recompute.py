"""Run the independent recomputation on a saved end-to-end run.

``python -m logos_eval.e2e_recompute --out <folder> --csv <file>`` runs
``eval/recompute/recompute.py`` in a separate process on the objects the driver saved in
``<folder>/objects`` and writes ``<folder>/recompute_report.json``, which the proof reads. The
child process is isolated (``-I``, no project install), so it imports no ``logos_*`` module and
shares no code with the pipeline. This helper builds the command and maps file names, then writes
the proof again from the report, so the proof never says ``unproven`` beside a report that matches.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Lock,
)

from logos_eval.e2e_checks import (
    OBJECTS_DIR,
    RECOMPUTE_REPORT,
    build_proof,
    schema_filename,
    write_proof,
)

SCRIPT = Path(__file__).resolve().parents[2] / "recompute" / "recompute.py"
LIBRARIES = ("statsmodels", "pandas", "scipy")
#: The script's option for each object, and the class whose saved file it reads.
_OBJECT_FLAGS = {
    "snapshot": DatasetSnapshot,
    "plan": AnalysisPlan,
    "lock": Lock,
    "bundle": EvidenceBundle,
}


def command(out: Path, csv_path: Path) -> list[str]:
    """The command of the separate process: only the three libraries, isolated mode, no workspace
    project."""
    argv = ["uv", "run", "--no-project"]
    for library in LIBRARIES:
        argv += ["--with", library]
    argv += ["python", "-I", str(SCRIPT), "--csv", str(csv_path)]
    for flag, cls in _OBJECT_FLAGS.items():
        name = schema_filename(HANDOFF_SCHEMAS[cls])
        argv += [f"--{flag}", str(out / OBJECTS_DIR / name)]
    return argv + ["--out", str(out / RECOMPUTE_REPORT)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--frozen", help="the frozen commit, or a file that holds it")
    args = parser.parse_args(argv)
    inputs = [args.csv] + [
        args.out / OBJECTS_DIR / schema_filename(HANDOFF_SCHEMAS[cls])
        for cls in _OBJECT_FLAGS.values()
    ]
    absent = [str(path) for path in inputs if not path.is_file()]
    if absent:
        print(f"missing input files: {', '.join(absent)}", file=sys.stderr)
        return 2
    code = subprocess.run(command(args.out, args.csv), check=False).returncode  # noqa: S603
    if not (args.out / RECOMPUTE_REPORT).is_file():
        print(f"the recomputation wrote no {RECOMPUTE_REPORT}", file=sys.stderr)
        return code or 2
    proof = build_proof(args.out, args.csv, args.frozen)
    write_proof(args.out, proof)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
