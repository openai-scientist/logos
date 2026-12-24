import json
from pathlib import Path

import pytest

from logos_eval.archive import Clash, keep


def test_an_archived_file_is_kept_and_never_overwritten(tmp_path: Path) -> None:
    source, target = tmp_path / "a.json", tmp_path / "kept" / "a.json"
    source.write_text("one", encoding="utf-8")
    index: dict[str, dict] = {}
    assert keep(source, target, index) == "added"
    assert keep(source, target, index) == "kept"
    source.write_text("two", encoding="utf-8")
    with pytest.raises(Clash):
        keep(source, target, index)
    assert target.read_text(encoding="utf-8") == "one"


def _bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ledger with one closed run, its folder and its score, and a batch file."""
    from logos_eval import archive

    bench, batches = tmp_path / "bench", tmp_path / "batches"
    (bench / "runs" / "r1").mkdir(parents=True)
    (bench / "runs" / "r1" / "run.json").write_text("{}", encoding="utf-8")
    (bench / "scores" / "runs" / "r1").mkdir(parents=True)
    (bench / "scores" / "runs" / "r1" / "score-a-1.json").write_text("{}", encoding="utf-8")
    (bench / "ledgers").mkdir()
    ledger = {"runs": [{"run": "r1", "arm": "logos", "desk": "d", "closed": "t"}]}
    (bench / "ledgers" / "b.json").write_text(json.dumps(ledger), encoding="utf-8")
    batches.mkdir()
    plan = {"retention": "five years", "owner": "the bench owner"}
    (batches / "b.json").write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(archive, "BENCH", bench)
    monkeypatch.setattr(archive, "BATCHES", batches)
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    return tmp_path / "kept"


def test_the_archive_keeps_retention_owner_and_scores_and_mirrors_a_backup(tmp_path, monkeypatch):
    from logos_eval import archive

    to = _bench(tmp_path, monkeypatch)
    assert archive.main(["b", "--to", str(to), "--backup", str(tmp_path / "second")]) == 0
    index = json.loads((to / "b" / "index.json").read_text(encoding="utf-8"))
    assert (index["retention"], index["owner"]) == ("five years", "the bench owner")
    assert any("scores/runs/r1/score-a-1.json" in name for name in index["files"])
    assert (tmp_path / "second" / "b" / "runs" / "r1" / "run.json").is_file()


def test_the_restore_test_finds_a_file_that_changed_or_went_missing(tmp_path, monkeypatch):
    from logos_eval import archive

    to = _bench(tmp_path, monkeypatch)
    archive.main(["b", "--to", str(to)])
    assert archive.main(["verify", "b", "--to", str(to)]) == 0
    (to / "b" / "runs" / "r1" / "run.json").write_text("changed", encoding="utf-8")
    found = archive.verify(to / "b")
    assert found["differ"] and not found["missing"]
    (to / "b" / "runs" / "r1" / "run.json").unlink()
    assert archive.verify(to / "b")["missing"]


def test_a_second_backup_rewrites_the_index_and_keeps_the_evidence(tmp_path: Path) -> None:
    from logos_eval.archive import mirror

    home = tmp_path / "evidence" / "small"
    (home / "runs").mkdir(parents=True)
    (home / "runs" / "a.json").write_text("one", encoding="utf-8")
    (home / "index.json").write_text("first", encoding="utf-8")
    backup = tmp_path / "backup"
    mirror(home, backup)
    (home / "index.json").write_text("second", encoding="utf-8")
    (home / "runs" / "b.json").write_text("two", encoding="utf-8")
    copied = mirror(home, backup)["copied"]
    assert (backup / "small" / "index.json").read_text(encoding="utf-8") == "second"
    assert copied == {"rewritten": 1, "kept": 1, "added": 1}
