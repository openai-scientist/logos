import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_development_gold_matches_controlled_source_and_manifest():
    corpus = json.loads((ROOT / "fixture-development.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "fixture-manifest.json").read_text(encoding="utf-8"))
    assert len(corpus["cases"]) == 60
    assert not module("verify_corpus").validate(corpus)
    assert not module("validate_split").errors(manifest["cases"])
    assert len({case["id"] for case in manifest["cases"]}) == 100
    comparisons = [case for case in corpus["cases"] if case["kind"] == "comparison"]
    assert len(comparisons) == 6
    assert all(len(case["gold"]["comparison_sources"]) == 2 for case in comparisons)


def test_capture_join_does_not_invent_judgments():
    corpus = {"cases": [{"id": "a", "group": "g", "language": "en", "kind": "answer", "gold": {}}]}
    captured = [{"id": "a", "result": {"answer": "x", "citations": []}, "error": None}]
    joined = module("prepare_score").prepare(corpus, captured)
    assert joined["cases"][0]["observation"]["claims"] == []
    assert "correct_refusal" not in joined["cases"][0]["observation"]
