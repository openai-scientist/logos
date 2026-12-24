"""eval/metrics.md against the code: every metric the batch report prints has one definition with
its six fields, and every code name a definition gives exists."""

from __future__ import annotations

import importlib
import re

from logos_eval import batch

FIELDS = ("Measures", "Formula", "Denominator", "Evidence source", "Not scorable when", "Reading")


def _definitions() -> dict[str, str]:
    text = batch.METRICS.read_text(encoding="utf-8")
    parts = re.split(r"^### (.+)$", text, flags=re.M)
    return {name.strip(): body for name, body in zip(parts[1::2], parts[2::2], strict=True)}


def test_every_metric_the_report_prints_has_one_definition_with_six_fields():
    held = _definitions()
    printed = {
        *batch.PROPERTIES,
        "execution", "integrity", "quality",
        "completion rate", "scorable rate", "valid package rate", "scorable among completed",
        "pass^3", "main measure",
        "tokens", "cost", "time",
        *batch.PROCESS.values(), "handoff faults", "failed turns", "failure causes",
        "USD per product handed on",
    }  # fmt: skip
    assert printed <= set(held), sorted(printed - set(held))
    for name, body in held.items():
        found = re.findall(r"^- \*\*(.+?):\*\*", body, flags=re.M)
        assert found == list(FIELDS), (name, found)


def test_every_code_name_in_the_definitions_exists():
    text = batch.METRICS.read_text(encoding="utf-8")
    names = set(re.findall(r"`(logos_eval(?:\.\w+)+)`", text))
    assert names
    for name in sorted(names):
        module, _, attribute = name.rpartition(".")
        assert hasattr(importlib.import_module(module), attribute), name


def test_the_manifest_holds_the_hash_of_the_definitions(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "FAULTS", tmp_path / "none.jsonl")
    held = batch.manifest([])
    assert len(held["files"]["eval/metrics.md"]) == 64
