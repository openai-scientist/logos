"""The adjustment table of a pair, on a table whose truth is planted: a third column sets both the
exposure and the outcome, and the exposure does nothing."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from logos_contract import PLATFORM_DATASET
from logos_engine.harness import Actor, Workspace
from logos_tables.split import PART_NAMES, split_labels

from logos_hypothesis import adjustment_evidence
from logos_hypothesis.hypotheses import EXPLORATION_SCANS
from logos_hypothesis.settings import HypothesisSettings

SHA = "cd" * 32
FRACTIONS = {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15}


def _planted(tmp_path):
    rng = np.random.default_rng(11)
    rows = 3000
    cause = rng.normal(size=rows)
    exposure = cause + 0.5 * rng.normal(size=rows)
    frame = pd.DataFrame(
        {
            "cause": cause,
            "bystander": rng.normal(size=rows),
            "x": exposure,
            "y": 4.0 * cause + rng.normal(size=rows),  # x has no effect on y
        }
    )
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    return path


def test_a_column_that_sets_both_moves_the_estimate_to_zero_and_a_bystander_moves_nothing(tmp_path):
    ctx = SimpleNamespace(
        settings=HypothesisSettings(),
        params={"dataset": {"original_filename": "t.csv"}},
        write=lambda name, value: None,
        inputs=[
            SimpleNamespace(
                ref=SimpleNamespace(schema_id=PLATFORM_DATASET, sha256=SHA), path=_planted(tmp_path)
            )
        ],
    )
    ws = Workspace(ctx)
    ws.put(
        "snapshot",
        {
            "dictionary": [
                {"column": c, "role": r}
                for c, r in [("cause", "other"), ("bystander", "other"), ("x", "exposure")]
            ]
            + [{"column": "y", "role": "outcome"}],
            "question_map": [
                {"kind": "exposure", "column": "x"},
                {"kind": "outcome", "column": "y"},
            ],
            "sources": [{"role": "primary", "sha256": SHA, "filename": "t.csv"}],
            "split": {"kind": "three_way", "fractions": FRACTIONS},
        },
        Actor.code,
    )
    adjustment_evidence.prelude(ctx, ws)
    (pair,) = ws.get(adjustment_evidence.OBJECT)["pairs"]
    by_column = {c["column"]: c for c in pair["columns"]}
    assert pair["crude"]["low"] > 1.0
    assert abs(by_column["cause"]["with_column"]["estimate"]) < 0.3
    assert by_column["cause"]["moves"] is True
    assert by_column["cause"]["relates_to_exposure"] and by_column["cause"]["relates_to_outcome"]
    assert by_column["bystander"]["moves"] is False
    assert not by_column["bystander"]["relates_to_outcome"]
    # the rows it read are the exploration part, and the read is logged for the project record
    (scan,) = ws.get(EXPLORATION_SCANS)
    labels = split_labels(3000, SHA, FRACTIONS, None, None, [])
    code = next(c for c, name in PART_NAMES.items() if name == "exploration")
    assert scan["rows"] == int((labels == code).sum())
    assert scan["part"] == "exploration" and scan["status"] == "answered"
