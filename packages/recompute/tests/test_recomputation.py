"""The recompute package imports nothing of the pipeline, and its input checks tell a file that is
not the snapshot's from one the snapshot says nothing about."""

import ast
import hashlib
from pathlib import Path

from logos_recompute import MATCH, MISMATCH, UNPROVEN, Recomputation

SOURCE = Path(__file__).resolve().parents[1] / "src" / "logos_recompute"
CSV = b"a,b\n1,2\n3,4\n5,6\n"


def modules(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add((node.module or "").split(".")[0])
    return found


def test_the_package_imports_no_other_package_of_the_workspace():
    imported = set().union(*(modules(p) for p in SOURCE.glob("*.py")))
    assert "numpy" in imported, "the parser found no import: the check would pass on any file"
    assert not [m for m in imported if m.startswith("logos_") and m != "logos_recompute"]
    # positive control: the matcher finds a pipeline import when one is written
    probe = Path(__file__).with_name("_probe.py")
    probe.write_text("from logos_contract import x\n", encoding="utf-8")
    try:
        assert modules(probe) == {"logos_contract"}
    finally:
        probe.unlink()


def _unseen_level_case(covariate: str | None):
    """An exploration part that never shows q = 0 (or the covariate level z), and a confirmation
    part with one such row among 20 complete ones."""
    import numpy as np
    import pandas as pd

    from logos_recompute.core import CONFIRMATION, EXPLORATION, Release

    explore = pd.DataFrame(
        {
            "q": [1, 2, 3, 4, 5] * 12,
            "x": ["a", "b"] * 30,
            "c": ["u", "v", "w"] * 20,
        }
    )
    confirm = pd.DataFrame(
        {"q": [1, 2, 3, 4] * 5 + [0], "x": ["a", "b"] * 10 + ["a"], "c": ["u", "v", "w"] * 7}
    )
    if covariate:
        confirm.loc[20, "c"] = "z"
    table = pd.concat([explore, confirm], ignore_index=True)
    labels = np.array([EXPLORATION] * len(explore) + [CONFIRMATION] * len(confirm))
    columns = [{"name": n, "kind": k} for n, k in (("q", "numeric"), ("x", "categorical"))]
    columns.append({"name": "c", "kind": "categorical"})
    args = {"columns": columns, "min_cell": 5, "max_levels": 10}
    release = Release(explore, args, {"q": "ordinal"})
    return table, labels, release


def test_a_score_or_level_the_exploration_release_never_showed_is_kept_or_counted():
    from logos_recompute.core import analysed_frame

    base = {"exposure": ["x"], "covariates": []}
    # an ordinal outcome read through a one-column scale_mean keeps a score only confirmation holds
    scale = {"kind": "scale_mean", "variables": ["q"], "into": "q_score"}
    table, labels, release = _unseen_level_case(None)
    frame, _, dropped = analysed_frame(
        {**base, "outcome": ["q_score"], "transforms": [scale]}, table, labels, release
    )
    assert (len(frame), dropped) == (21, 0)
    # a categorical covariate level the release never showed is dropped, and counted
    table, labels, release = _unseen_level_case("z")
    frame, _, dropped = analysed_frame(
        {**base, "outcome": ["q_score"], "covariates": ["c"], "transforms": [scale]},
        table,
        labels,
        release,
    )
    assert (len(frame), dropped) == (20, 1)


def test_a_program_reads_the_rows_complete_on_the_columns_its_forks_use():
    import numpy as np
    import pandas as pd

    from logos_recompute.core import CONFIRMATION, Release, analysed_frame

    table = pd.DataFrame(
        {"y": np.arange(1.0, 21.0), "x": ["a", "b"] * 10, "c": [np.nan] * 4 + list(range(16))}
    )
    labels = np.full(len(table), CONFIRMATION)
    columns = [{"name": "y", "kind": "numeric"}, {"name": "x", "kind": "categorical"}]
    columns.append({"name": "c", "kind": "numeric"})
    release = Release(table, {"columns": columns, "min_cell": 1, "max_levels": 10})
    main = {"outcome": ["y"], "exposure": ["x"], "covariates": []}
    fork = {**main, "covariates": ["c"]}
    assert len(analysed_frame(main, table, labels, release)[0]) == 20
    shared = {**main, "complete_on": ["c"]}
    same = analysed_frame(shared, table, labels, release)[0]
    assert same.index.equals(analysed_frame(fork, table, labels, release)[0].index)


def test_a_locked_ordered_label_score_recovers_the_planted_slope():
    import numpy as np
    import pandas as pd

    from logos_recompute.core import CONFIRMATION, Release, analysed_frame

    table = pd.DataFrame({"y": [3.0, 6.0, 12.0, 99.0] * 6, "x": ["low", "2.0", "high", "?"] * 6})
    labels = np.full(len(table), CONFIRMATION)
    columns = [{"name": "y", "kind": "numeric"}, {"name": "x", "kind": "categorical"}]
    release = Release(table, {"columns": columns, "min_cell": 1, "max_levels": 10})
    program = {
        "outcome": ["y"],
        "exposure": ["x"],
        "covariates": [],
        "transforms": [
            {
                "kind": "scale_mean",
                "variables": ["x"],
                "into": "x",
                "scores": {"low": 1.0, "2.0": 2.0, "high": 4.0},
            }
        ],
    }
    frame, _, _ = analysed_frame(program, table, labels, release)
    assert len(frame) == 18
    assert set(frame["x"]) == {1.0, 2.0, 4.0}
    np.testing.assert_allclose(np.polyfit(frame["x"], frame["y"], 1)[0], 3.0)


def test_a_zero_read_as_unmeasured_goes_only_where_an_earlier_column_is_above_zero():
    import numpy as np
    import pandas as pd

    from logos_recompute.core import CONFIRMATION, Release, analysed_frame

    table = pd.DataFrame(
        {
            "g1": [0, 0, 5, 6, 7, 8] * 4,
            "g3": [0, 0, 0, 4, 5, 6] * 4,
            "x": ["a", "b"] * 12,
        }
    )
    labels = np.full(len(table), CONFIRMATION)
    columns = [{"name": n, "kind": "numeric"} for n in ("g1", "g3")]
    columns.append({"name": "x", "kind": "categorical"})
    release = Release(table, {"columns": columns, "min_cell": 1, "max_levels": 10})
    main = {"outcome": ["g3"], "exposure": ["x"], "covariates": []}
    rule = {"variable": "g3", "value": 0, "when_above": ["g1"], "source": "outcome_floor:g3"}
    assert len(analysed_frame(main, table, labels, release)[0]) == 24
    # the zero of g3 where g1 is 5 goes; the zeros where g1 is 0 stay
    left = analysed_frame({**main, "drop_rows": [rule]}, table, labels, release)[0]
    assert len(left) == 20


def recompute(tmp_path, sha=None, rows=None):
    path = tmp_path / "t.csv"
    path.write_bytes(CSV)
    source = {"id": "primary", "role": "primary", "sha256": sha, "rows": rows}
    snapshot = {"sources": [source], "split": {"fractions": {"confirmation": 1.0}}}
    return Recomputation(path, snapshot, {"hypotheses": []}, {})


def test_a_file_that_is_not_the_snapshots_fails_its_input_check(tmp_path):
    right = hashlib.sha256(CSV).hexdigest()
    assert recompute(tmp_path, right, 3).failed_checks() == []
    assert recompute(tmp_path, "0" * 64, 3).failed_checks() == ["file_sha256"]
    assert recompute(tmp_path, right, 4).failed_checks() == ["file_rows"]


def test_an_input_the_snapshot_does_not_state_is_unproven_and_blocks_nothing(tmp_path):
    right = hashlib.sha256(CSV).hexdigest()
    found = recompute(tmp_path, right, None)
    statuses = {c["name"]: c["status"] for c in found.checks}
    assert statuses["file_rows"] == UNPROVEN and statuses["file_sha256"] == MATCH
    assert found.failed_checks() == []
    assert MISMATCH not in statuses.values()


def test_a_snapshot_without_the_digest_that_seeds_the_split_is_unproven(tmp_path):
    import pytest

    from logos_recompute import Unproven

    with pytest.raises(Unproven):
        recompute(tmp_path, None, 3)


def test_two_published_results_for_one_program_are_unproven(tmp_path):
    from logos_recompute import run

    path = tmp_path / "t.csv"
    path.write_bytes(CSV)
    source = {"id": "primary", "role": "primary", "sha256": hashlib.sha256(CSV).hexdigest()}
    snapshot = {"sources": [source], "split": {"fractions": {"confirmation": 1.0}}}
    plan = {"hypotheses": [{"program": {"experiment_id": "A1", "family": "pearson"}}]}
    result = {"experiment_id": "A1", "hypothesis_id": "H1"}
    bundle = {"confirmatory_results": [result, {**result}]}
    found = run(path, snapshot, plan, {}, bundle)
    assert [(e["experiment_id"], e["status"]) for e in found["programs"]] == [("A1", UNPROVEN)]
    assert found["summary"][UNPROVEN] == 1 and not found["ok"]
