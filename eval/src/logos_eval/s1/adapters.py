"""One adapter per system under test: ``adapter(dataset_paths, answers, connection) -> report``.

The bench measures a finished system as a product: a black box behind the public API of the
platform, tied to a commit or tag, run by hand and never in CI. So an adapter never imports the
system. It gets ``connection`` (the platform's base URL and credentials, read from the
environment by ``run``), uploads the files, drives the run through the API and turns what comes
back into a report. ``dataset_paths`` maps the file names of one dataset of the key to the files;
``answers`` is that dataset's entry of the key; the report is what ``score`` reads, with the time,
tokens and money of the run under ``run``. The adapter turns the system's words into item ids
(``mapping``, one table for every system), so a change here is a change of the scorer.

``logos`` is the platform (``api``), ``logos_checks`` the same without an agent turn (a control
arm of the platform, not a baseline), ``plain_agent`` the same model with only a code interpreter
(``plain``), ``library`` the plain library baseline: the alerts of ydata-profiling. ``fake`` is no
system."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from logos_eval.s1 import api, mapping, meter, person, plain, tables
from logos_eval.s1.key import BenchError, dataset_paths

Adapter = Callable[[dict[str, Path], dict[str, Any], dict[str, str]], dict[str, Any]]

#: the profiler and the Python it runs on, apart from the workspace's own environment
PROFILER = ("--python", "3.12", "--with", "ydata-profiling==4.18.4", "--with", "setuptools<81")


def fake(
    dataset_paths: dict[str, Path], answers: dict[str, Any], connection: dict[str, str]
) -> dict[str, Any]:
    """Not a system: repeats the key, to show the bench runs from end to end."""
    return {
        "findings": [
            {"kind": item["id"], "columns": [], "numbers": item["truth"]}
            for item in answers["items"]
            if item["level"] != "must_not"
        ],
        "handoff": {},
    }


def library(
    dataset_paths: dict[str, Path], answers: dict[str, Any], connection: dict[str, str]
) -> dict[str, Any]:
    """ydata-profiling on each file in a clean process; its alerts are the findings."""
    files = {tables.basename(name): path for name, path in dataset_paths.items()}
    script = Path(__file__).with_name("profile_alerts.py")
    with tempfile.TemporaryDirectory() as folder:
        given = []
        for file, path in files.items():
            copy = Path(folder) / tables.table_name(file)
            copy.write_bytes(tables.csv_bytes(path))
            given.append(f"{file}={copy}")
        out = Path(folder) / "alerts.json"
        # fmt: off
        done = subprocess.run(
            ["uv", "run", "--no-project", *PROFILER, "python", "-I", str(script), str(out), *given],
            cwd=folder, capture_output=True, text=True, errors="replace", timeout=1800,
        )
        # fmt: on
        if done.returncode:
            raise RuntimeError(f"ydata-profiling failed: {done.stderr.strip()[-600:]}")
        reported = json.loads(out.read_text(encoding="utf-8"))
    return {
        "findings": mapping.map_findings(reported, list(files)),
        "handoff": {},
        "run": {"models": [], "reported": reported},
    }


def topic_of(answers: dict[str, Any]) -> tuple[str, str] | None:
    """(title, design) of the research topic an entry of the key is, if it is one."""
    return (answers["title"], answers["design"]) if "title" in answers else None


def logos(
    dataset_paths: dict[str, Path], answers: dict[str, Any], connection: dict[str, str]
) -> dict[str, Any]:
    return api.run_dataset(dataset_paths, connection, topic=topic_of(answers))


def logos_checks(
    dataset_paths: dict[str, Path], answers: dict[str, Any], connection: dict[str, str]
) -> dict[str, Any]:
    return api.run_dataset(dataset_paths, connection, turn=False, topic=topic_of(answers))


def plain_agent(
    dataset_paths: dict[str, Path], answers: dict[str, Any], connection: dict[str, str]
) -> dict[str, Any]:
    return plain.run_dataset(dataset_paths, topic=topic_of(answers))


ADAPTERS: dict[str, Adapter] = {
    "fake": fake,
    "library": library,
    "logos": logos,
    "logos_checks": logos_checks,
    "plain_agent": plain_agent,
}


def prepare(
    system: str, answers: dict[str, Any], raw: Path, connection: dict[str, str]
) -> dict[str, str]:
    """Refuse a run that cannot be honest, before it spends anything, and return the hashes of
    what the run depends on beside the scorer and the key."""
    hashes = {"mapping_sha256": mapping.mapping_hash()}
    platform = system in ("logos", "logos_checks")
    if platform and not {"url", "token"} <= connection.keys():
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    if system not in ("logos", "plain_agent"):
        return hashes
    meter.prices()
    for spec in answers["datasets"].values():
        paths = dataset_paths(spec, raw)
        name = mapping.dataset_of([tables.basename(f) for f in paths]) or "unknown"
        person.verify(name, tables.documents(paths))
    hashes["script_sha256"] = person.script_hash()
    if system == "plain_agent":
        if missing := [name for name in plain.SETTINGS if not os.environ.get(name)]:
            raise BenchError(f"set {', '.join(missing)}")
        hashes["prompt_sha256"] = plain.prompt_hash()
    return hashes
