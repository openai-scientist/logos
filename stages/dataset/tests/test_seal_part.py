"""The part of each row of a published version follows the parent row it came from: a recipe that
drops rows would shift a part computed again on the published table."""

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset.layers import ingest
from logos_dataset.rebuild import build_from_table, table_bytes
from logos_dataset.seal import (
    NotSealed,
    PartGate,
    SealBroken,
    confirmation_mask,
    decide,
    published_part,
    rows_digest,
    seal_mask,
)
from logos_dataset.steps import apply_recipe, code_runner

DROP_COPIES = [
    {"kind": "drop_duplicates", "step_class": "rows", "columns": ["unit", "x"], "params": {}}
]


def _sealed(tmp_path, copies=40):
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame(
        {
            "unit": rng.integers(0, 80, n),
            "x": rng.normal(size=n).round(3),
            "y": rng.choice(["a", "b"], n),
        }
    )
    frame = pd.concat([frame, frame.sample(copies, random_state=1)], ignore_index=True)
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    ingested = ingest(path, MemoryRecord())
    return ingested.frame, decide(ingested.frame, ingested.version, "random", 0.25)


def test_each_published_row_keeps_the_part_of_the_parent_row_it_came_from(tmp_path):
    parent, seal = _sealed(tmp_path)
    child, _ = build_from_table(table_bytes(parent), DROP_COPIES, ["y"])

    part, facts = published_part(parent, seal, DROP_COPIES, ["y"], child)

    labels = apply_recipe(parent, DROP_COPIES, ["y"]).index
    assert np.array_equal(part, seal_mask(parent, seal)[parent.index.get_indexer(labels)])
    assert facts["rows"] == len(child) and facts["confirmation_rows"] == int(part.sum())
    assert facts["exploration_digest"] == rows_digest(np.flatnonzero(~part))
    # computed again on the published table, the part would differ for many rows
    again = confirmation_mask(child, seal.method, seal.fraction, seal.seed, seal.columns)
    assert (again != part).sum() > 0


def test_rows_are_followed_through_a_step_written_as_code(tmp_path):
    parent, seal = _sealed(tmp_path)
    code = "def step(df):\n    return df.drop(index=[0, 7, 300])\n"
    recipe = [{"kind": "code", "step_class": "rows", "columns": [], "params": {"code": code}}]

    def sandbox(table, code, parts):
        space: dict = {}
        exec(code, space)  # noqa: S102 - the test's own code
        return [space["step"](table.copy()), *(space["step"](table.loc[p]) for p in parts)]

    with code_runner(sandbox):
        child, _ = build_from_table(table_bytes(parent), recipe, ["y"])
    # what the sandbox returned is kept: the part is followed with no sandbox at hand
    part, facts = published_part(parent, seal, recipe, ["y"], child)

    kept = np.delete(seal_mask(parent, seal), [0, 7, 300])
    assert np.array_equal(part, kept) and facts["confirmation_rows"] == int(kept.sum())


def test_copies_split_across_the_two_parts_are_counted(tmp_path):
    parent, seal = _sealed(tmp_path)
    child, _ = build_from_table(table_bytes(parent), [], ["y"])

    part, facts = published_part(parent, seal, [], ["y"], child)

    rows = parent.astype(str).agg("|".join, axis=1)
    split = sum(
        1
        for _, group in pd.Series(part).groupby(rows.to_numpy())
        if len(group) > 1 and group.nunique() > 1
    )
    assert split > 0
    assert facts["split_duplicate_groups"] == split


def test_a_part_that_cannot_be_followed_is_none(tmp_path):
    parent, seal = _sealed(tmp_path)
    child, _ = build_from_table(table_bytes(parent), DROP_COPIES, ["y"])

    assert published_part(parent, seal, [], ["y"], child) is None  # not the recipe of the child
    assert published_part(parent.iloc[1:], seal, [], ["y"], child) is None  # not the sealed content


def test_the_gate_opens_only_the_exploration_rows_recorded(tmp_path):
    parent, seal = _sealed(tmp_path)
    child, _ = build_from_table(table_bytes(parent), DROP_COPIES, ["y"])
    part, facts = published_part(parent, seal, DROP_COPIES, ["y"], child)

    rows = PartGate(child, part, facts).exploration()

    assert len(rows) == facts["rows"] - facts["confirmation_rows"]
    assert np.array_equal(rows.index.to_numpy(), np.flatnonzero(~part))
    tampered = part.copy()
    tampered[np.flatnonzero(part)[0]] = False
    with pytest.raises(SealBroken):
        PartGate(child, tampered, facts).exploration()
    with pytest.raises(NotSealed):
        PartGate(child, None, None).exploration()
