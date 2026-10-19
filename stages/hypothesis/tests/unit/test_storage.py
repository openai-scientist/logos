from __future__ import annotations

from pathlib import Path

import pytest

from logos_hypothesis.storage.artifacts import ArtifactStore


def test_artifact_paths_cannot_escape_the_stage_directory(tmp_path: Path) -> None:
    art = ArtifactStore(tmp_path / "run")
    with pytest.raises(ValueError, match="escapes"):
        art.path(1, "../../secrets.txt")
    art.write_text(1, "ok/inner.txt", "x")
    assert art.read_text(1, "ok/inner.txt") == "x"


def test_json_and_jsonl_roundtrip_with_unicode(tmp_path: Path) -> None:
    art = ArtifactStore(tmp_path / "run")
    art.write_json(2, "a.json", {"t": "Đề tài"})
    art.write_jsonl(2, "b.jsonl", [{"i": 1}, {"i": 2}])
    assert art.read_json(2, "a.json") == {"t": "Đề tài"}
    assert art.read_jsonl(2, "b.jsonl") == [{"i": 1}, {"i": 2}]
    assert art.list_files(2) == ["a.json", "b.jsonl"]
