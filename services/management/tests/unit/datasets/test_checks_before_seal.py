"""The first checks of a Workspace opened on an outcome, with no seal decided and no outcome named
in the request (what starting a Run asks): the outcome is neither read nor taken for a feature."""

import numpy as np
import pandas as pd
from logos_data.objects import Finding, Look

from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord


def _table() -> bytes:
    rng = np.random.default_rng(6)
    x = rng.normal(size=400).round(4)
    frame = pd.DataFrame({"x": x, "z": rng.normal(size=400).round(4)})
    frame["after"] = (frame["x"] * 2 + rng.normal(0, 0.1, 400)).round(4)
    frame["y"] = (frame["after"] * 3).round(4)
    return pd.concat([frame, frame.iloc[:6]]).to_csv(index=False).encode()


def test_the_outcome_waits_for_the_seal_and_is_no_feature_before_it():
    record = WorkspaceRecord([], {})
    record.outcome, record.purpose = "y", "predict_or_test"
    service.run_checks(
        record, _table(), "t.csv", "v1", outcome=None, positive=None, allow_unsealed=True
    )
    assert not list(record.items(Look))
    told = [f for f in record.items(Finding) if f.kind not in ("clear", "skipped")]
    assert told and not [f for f in told if "y" in f.columns]

    service.seal(record, "random", 0.2, [])
    looks = list(record.items(Look))
    assert looks and all(look.seal != "unsealed" for look in looks)
    copies = {tuple(f.columns) for f in record.items(Finding) if f.kind == "exact_duplicates"}
    assert len(copies) == 1
