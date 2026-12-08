"""The code rows of the result package: the command that replays the confirmatory estimates by the
second computation, and the digest of that computation's code.

The pipeline's own code has a digest of its installed source files, beside the lockfile digest of
the environment."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import logos_analysis.registry as analysis_registry
import logos_recompute.core as recompute_core

from logos_execution import names

#: The option of the second computation for each object it reads, and the schema of that object.
_OBJECTS = (
    ("snapshot", names.SNAPSHOT),
    ("plan", names.PLAN),
    ("lock", names.LOCK),
    ("bundle", names.BUNDLE),
)
REPORT_FILE = "recompute_report.json"
PROGRAMS_ID = "locked-programs"
SECOND_ID = "second-computation"
PIPELINE_ID = "pipeline-source"
PIPELINE_PACKAGES = ("logos_analysis", "logos_execution", "logos_tables")
#: The libraries that compute an estimate, which the two computations may share.
STATISTICS_LIBRARIES = ("statsmodels", "scipy", "sklearn", "lifelines")


def schema_file(schema_id: str) -> str:
    return schema_id.replace("/", ".") + ".json"


def replay_command(data_name: str) -> str:
    """The command that replays the locked estimates with the second computation."""
    flags = " ".join(f"--{flag} {schema_file(schema)}" for flag, schema in _OBJECTS)
    return f"python -I -m logos_recompute.core --csv {data_name} {flags} --out {REPORT_FILE}"


def replication_code(
    programs_sha: str, primary_source: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """The two code rows. The command names each file relative to the package; the data file is
    the researcher's own, which the package does not hold, so its name and digest are stated."""
    data_name = str((primary_source or {}).get("filename") or "<the primary data file>")
    data_sha = (primary_source or {}).get("sha256")
    command = replay_command(data_name)
    code_bytes = Path(recompute_core.__file__).read_bytes()
    return [
        {
            "code_id": PROGRAMS_ID,
            "entrypoint": (
                "replays each locked program with the second computation; exit code 0 means every "
                f"program matched. Needs the researcher's own copy of {data_name}"
                + (f" (sha256 {data_sha})" if data_sha else "")
                + "; the data is not in the package. sha256 is the digest of the locked programs"
            ),
            "command": command,
            "sha256": programs_sha,
        },
        {
            "code_id": SECOND_ID,
            "entrypoint": "logos_recompute.core: the code of the second computation, not of the "
            "pipeline; sha256 is the digest of its source file",
            "command": "python -I -m logos_recompute.core",
            "sha256": hashlib.sha256(code_bytes).hexdigest(),
        },
        {
            "code_id": PIPELINE_ID,
            "kind": "pipeline",
            "entrypoint": "the source files of " + ", ".join(PIPELINE_PACKAGES) + " as installed, "
            "in sorted path order, each as its path and its bytes with line feeds for line "
            "endings; sha256 is their digest",
            "command": "none: the pipeline is the stage itself",
            "sha256": pipeline_digest(),
        },
    ]


def _lf(data: bytes) -> bytes:
    """``data`` with every line ending as a line feed, so a checkout with other line endings
    hashes the same."""
    return data.replace(b"\r\n", b"\n")


def pipeline_digest() -> str:
    """The sha256 over the installed source files of the pipeline's packages, in sorted path
    order. Each file counts as its path below its package directory and its bytes with line
    endings as line feeds."""
    digest = hashlib.sha256()
    files: list[tuple[str, Path]] = []
    for name in PIPELINE_PACKAGES:
        spec = importlib.util.find_spec(name)
        for root in (spec.submodule_search_locations or []) if spec else []:
            files += [
                (f"{name}/{p.relative_to(root).as_posix()}", p) for p in Path(root).rglob("*.py")
            ]
    for label, path in sorted(files):
        digest.update(label.encode() + b"\0" + _lf(path.read_bytes()) + b"\0")
    return digest.hexdigest()


def independence_words() -> str:
    """The libraries each of the two computations of a result imports, read from their source, and
    what the second rebuilds on its own."""

    def libraries(files: list[Path]) -> set[str]:
        found: set[str] = set()
        for file in files:
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                names_ = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else []
                )
                found |= {n.split(".")[0] for n in names_} & set(STATISTICS_LIBRARIES)
        return found

    pipeline = libraries(sorted(Path(analysis_registry.__file__).parent.glob("*.py")))
    second = libraries([Path(recompute_core.__file__)])
    used = (
        f"both paths use {' and '.join(sorted(pipeline))}"
        if pipeline == second
        else f"the pipeline uses {' and '.join(sorted(pipeline))} and the second path "
        f"{' and '.join(sorted(second))}"
    )
    return (
        f"{used}; the second path rebuilds the analysed rows and each estimate on its own from the "
        "locked plan and the raw file, and imports no code of the pipeline"
    )
