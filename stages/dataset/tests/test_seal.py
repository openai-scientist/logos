"""The seal (at the data core): the outcome is refused before a seal decision; after it, only
the exploration rows the seal fixed are read, and every read is a recorded look."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Look
from logos_data.record import MemoryRecord
from logos_dataset.layers import ingest
from logos_dataset.seal import (
    NotSealed,
    SealGate,
    confirmation_mask,
    decide,
    rows_digest,
    seal_mask,
)


def _ingested(tmp_path, frame):
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    return ingest(path, record), record


def _table(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "t": np.arange(n),
            "unit": rng.integers(0, 60, n),
            "x": rng.normal(size=n).round(4),
            "y": rng.choice(["a", "b"], n),
        }
    )


def test_the_gate_refuses_before_a_seal_and_reads_only_the_exploration_rows_after(tmp_path):
    ingested, record = _ingested(tmp_path, _table())
    frame = ingested.frame
    with pytest.raises(NotSealed):
        SealGate(frame, None, record).exploration("outcome_profile", ["y"])
    assert record.count(Look) == 0

    seal = record.append(decide(frame, ingested.version, "random", 0.2))
    gate = SealGate(frame, seal, record)
    first = gate.exploration("outcome_profile", ["y"])
    positions = frame.index.get_indexer(first.index)
    assert rows_digest(positions) == seal.exploration_digest
    assert len(first) == seal.exploration_rows == 400
    gate.exploration("outcome_relation", ["y", "x"], comparisons=2)
    looks = list(record.items(Look))
    assert [(k.check, k.sequence, k.rows_digest) for k in looks] == [
        ("outcome_profile", 0, seal.exploration_digest),
        ("outcome_relation", 1, seal.exploration_digest),
    ]


def test_tail_by_order_keeps_exactly_the_last_fifth(tmp_path):
    ingested, _ = _ingested(tmp_path, _table())
    seal = decide(ingested.frame, ingested.version, "tail_by_order", 0.2)
    mask = confirmation_mask(ingested.frame, "tail_by_order", 0.2, seal.seed, [])
    assert np.flatnonzero(mask).tolist() == list(range(400, 500))
    assert seal.confirmation_digest == rows_digest(np.arange(400, 500))


@pytest.mark.parametrize(
    ("method", "columns"),
    [
        ("none", []),
        ("random", []),
        ("tail_by_order", ["t"]),
        ("by_time", ["t"]),
        ("by_group", ["unit"]),
    ],
)
def test_every_method_splits_the_rows_into_two_parts(tmp_path, method, columns):
    ingested, _ = _ingested(tmp_path, _table())
    frame = ingested.frame
    seal = decide(frame, ingested.version, method, 0.2, columns)
    mask = confirmation_mask(frame, method, seal.fraction, seal.seed, seal.columns)
    assert seal.exploration_rows + seal.confirmation_rows == len(frame)
    assert int(mask.sum()) == seal.confirmation_rows
    if method == "none":
        assert seal.confirmation_rows == 0 and seal.label == "exploratory"
    else:
        assert 0.15 * len(frame) <= seal.confirmation_rows <= 0.3 * len(frame)
    if method == "by_time":
        assert frame["t"][mask].min() > frame["t"][~mask].max()
    if method == "by_group":
        assert not set(frame["unit"][mask]) & set(frame["unit"][~mask])


def test_the_same_content_under_another_name_or_source_cannot_be_sealed_again(tmp_path):
    from logos_dataset.seal import SealError
    from logos_dataset.study import check

    record = MemoryRecord()
    first = tmp_path / "a.csv"
    _table().to_csv(first, index=False)
    sealed = check(first, record, outcome="y", seal_text="random:0.2")
    copy = tmp_path / "b.csv"
    copy.write_bytes(first.read_bytes())
    looks = record.count(Look)
    for kw in ({}, {"source": "elsewhere"}):
        with pytest.raises(SealError):
            check(copy, record, outcome="y", seal_text="none", **kw)
    assert record.count(Look) == looks  # the refused runs read no outcome
    again = check(copy, record, outcome="y")  # no seal asked: the content's seal holds
    assert again.seal.exploration_digest == sealed.seal.exploration_digest
    rows = {k.rows_read for k in record.items(Look)}
    assert rows == {sealed.seal.exploration_rows}


def test_the_gate_takes_only_the_seal_recorded_for_the_content(tmp_path):
    from logos_dataset.seal import SealError
    from logos_dataset.study import check

    record = MemoryRecord()
    path = tmp_path / "a.csv"
    _table().to_csv(path, index=False)
    check(path, record, outcome="y", seal_text="random:0.2")
    ingested = ingest(path, record)
    other = decide(ingested.frame, ingested.version, "tail_by_order", 0.2)
    looks = record.count(Look)
    with pytest.raises(SealError):
        SealGate(ingested.frame, other, record).exploration("outcome_profile", ["y"])
    unrecorded = decide(ingested.frame, ingested.version, "random", 0.2)
    with pytest.raises(SealError):
        SealGate(ingested.frame, unrecorded, MemoryRecord()).exploration("outcome_profile", ["y"])
    assert record.count(Look) == looks


def test_a_group_is_its_value_without_edge_spaces(tmp_path):
    from logos_dataset.seal import group_codes

    frame = pd.DataFrame({"unit": ["12", "12 ", " 12", "7", "7 "], "x": range(5)})
    assert len(set(group_codes(frame, ["unit"]))) == 2


# synthetic, so it runs with the quick tests, unlike the real tables of test_generality
def test_a_unit_whose_attribute_varies_is_named_and_asked_never_sealed_by_its_configuration(
    tmp_path,
):
    from tests.test_generality import _check, schools

    frame = schools(np.random.default_rng(11), True)
    bare = _check(tmp_path, frame, "bare")
    found = bare.profile.recommendation
    assert found.method != "by_group" and found.columns == []
    (unit,) = [f for f in bare.profile.findings if f.kind == "unit_candidate"]
    assert unit.columns == ["school_id"] and unit.id in found.based_on
    assert unit.statistics["attributes_held"] == ["region"]
    assert unit.statistics["attributes_needed"] == 2
    assert unit.statistics["units_varying"]["school_type"] == 6
    assert "school_id" in found.reason and "region" in found.reason
    assert bare.profile.units == []  # a candidate that did not hold names no unit
    declared = _check(tmp_path, frame, "declared", {"school_id": "unit"}).profile.recommendation
    assert (declared.method, declared.columns) == ("by_group", ["school_id"])


def test_an_order_cut_with_classes_is_one_cut_for_every_row(tmp_path):
    # a rare class early in the file: cut within each class, its tail would start earlier
    y = ["yes" if i % 9 == 0 and i < 450 else "no" for i in range(900)]
    frame = pd.DataFrame({"y": y, "x": range(900)})
    frame.to_csv(tmp_path / "t.csv", index=False)
    version = ingest(tmp_path / "t.csv", MemoryRecord()).version
    seal = decide(frame, version, "tail_by_order", 0.2, strata="y")
    mask = seal_mask(frame, seal)
    first = int(np.argmax(mask))
    assert mask[first:].all() and not mask[:first].any()
    # the seal says how it was cut, and one sealed within classes before still gives its rows
    assert seal.strata is None
    older = seal.model_copy(update={"strata": "y"})
    assert not np.array_equal(seal_mask(frame, older), mask)


@pytest.mark.parametrize(
    ("method", "columns", "strata", "digest"),
    [
        ("random", [], None, "2664e1c003772505"),
        ("random", [], "y", "9f1196f6a47a7d5e"),
        ("by_group", ["unit"], None, "d4076cc4cee950aa"),
    ],
)
def test_the_rows_a_seed_keeps_aside_never_change(method, columns, strata, digest):
    """A seal is read again from its method and its seed: a new way to draw would open sealed
    rows of every study sealed before it, so the rows drawn once are written here."""
    n = 200
    frame = pd.DataFrame({"unit": np.arange(n) * 7 % 31, "y": np.where(np.arange(n) % 3, "a", "b")})
    mask = confirmation_mask(frame, method, 0.2, 20_261, columns, strata)
    assert rows_digest(np.flatnonzero(mask))[:16] == digest
