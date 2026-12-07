"""One adapter per system under test: ``adapter(dataset_paths, answers, connection) -> report``.

The bench measures a finished system as a product: a black box behind the public API of the
platform, tied to a commit or tag, run by hand and never in CI. So an adapter never imports the
system. It gets ``connection`` (the platform's base URL and credentials, read from the
environment by ``run``), uploads the files, drives the run through the API and turns what comes
back into a report. ``dataset_paths`` maps the file names of one dataset of the key to the files;
``answers`` is that dataset's entry of the key; the report is what ``score`` reads. The adapter
turns the system's words into item ids, so a change here is a change of the scorer.

Only ``fake`` exists. The adapter of the platform is written when the Data workspace is done."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

Adapter = Callable[[dict[str, Path], dict[str, Any], dict[str, str]], dict[str, Any]]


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


ADAPTERS: dict[str, Adapter] = {"fake": fake}
