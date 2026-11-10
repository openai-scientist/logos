import pandas as pd

from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.table_model import evaluate_join


def info(id_, role="primary"):
    return SourceInfo(id=id_, role=role, filename=f"{id_}.csv", sha256="0" * 64, rows=0, columns=0)


def test_validation_source_is_never_joined():
    frame = pd.DataFrame({"id": ["a", "b"]})
    verdict = evaluate_join(frame, frame, info("a"), info("b", "validation"), "id")
    assert not verdict.allowed
    assert verdict.reason == "a validation source is never joined; harmonise it instead"


def test_row_sequence_key_is_refused():
    left = pd.DataFrame({"id": [1, 2, 3]})
    right = pd.DataFrame({"id": [3, 2, 1, 7]})
    verdict = evaluate_join(left, right, info("a"), info("b", "enrichment"), "id")
    assert not verdict.allowed
    assert "row numbering, not an identifier across sources" in verdict.reason


def test_missing_key_column_is_refused():
    left = pd.DataFrame({"id": ["a", "b"]})
    verdict = evaluate_join(left, pd.DataFrame({"z": [1]}), info("a"), info("b"), "id")
    assert not verdict.allowed and "missing" in verdict.reason


def test_join_keys_compare_as_a_level_reads_them():
    left = pd.DataFrame({"id": [101.0, 205.0, 309.0]})
    right = pd.DataFrame({"id": ["101", "205", "777"]})
    verdict = evaluate_join(left, right, info("a"), info("b", "enrichment"), "id")
    assert verdict.allowed and verdict.match_rate == 0.6667
    assert (verdict.orphans_left, verdict.orphans_right) == (1, 1)


def test_join_cardinality_and_orphans():
    left = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    right = pd.DataFrame({"id": ["a", "a", "b", "z"]})
    verdict = evaluate_join(left, right, info("a"), info("b", "enrichment"), "id")
    assert verdict.allowed and verdict.cardinality == "1:n"
    assert verdict.match_rate == 0.5
    assert (verdict.orphans_left, verdict.orphans_right) == (2, 1)
    swapped = evaluate_join(right, left, info("b"), info("a"), "id")
    assert swapped.cardinality == "n:1"
    both = evaluate_join(right, right, info("b"), info("b", "enrichment"), "id")
    assert both.cardinality == "n:m"
