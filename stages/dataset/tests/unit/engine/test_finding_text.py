"""Each finding of the screening says in words what code measured."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_tables.screening.registry import CHECKS

from logos_dataset import finding_text, screen
from logos_dataset.workspace import findings_of
from tests.support import prepared


def _entry(check_id: str, columns: list[str], counts: dict, statistic: dict | None) -> dict:
    return {
        "check_id": check_id,
        "category": "completeness",
        "severity": "major",
        "columns": columns,
        "counts": counts,
        "statistic": statistic,
    }


def test_a_gate_states_what_the_table_shows_and_leaves_the_cause_to_the_researcher():
    entry = {
        **_entry(
            "gated_missing",
            ["JobSat", "MainBranch"],
            {"n_missing": 26394, "n_closed": 13000, "n_rows": 49191},
            {"name": "gated_share", "value": 0.492},
        ),
        "levels": ["I code primarily as a hobby", "I am learning to code"],
    }
    text = finding_text.sentence(entry)
    assert "No row whose MainBranch is I code primarily as a hobby" in text
    assert "has a value of JobSat" in text
    assert "13,000" in text and "49.2%" in text
    assert "researcher says whether those people were not asked" in text
    # the cause stays unstated: the table cannot show that the form did not ask them
    assert "were not asked." not in text.replace("whether those people were not asked.", "")


AUC = {"name": "missing_auc", "value": 0.7251, "df": 2, "p_value": 0.0}
ICC = {"name": "icc", "value": 0.42}
CEILING = {"name": "ceiling_share", "value": 0.31}
FLOOR = {"name": "floor_share", "value": 0.2}


@pytest.mark.parametrize(
    ("entry", "words"),
    [
        (
            _entry("missing_model", ["JobSat", "Age"], {"n_rows": 900, "n_missing": 300}, AUC),
            ["JobSat", "Age", "300 of 900 rows", "0.73", "bias"],
        ),
        (
            _entry("cluster_icc", ["Country", "WorkExp"], {"n_units": 80, "n_rows": 900}, ICC),
            ["Country", "WorkExp", "80 values", "0.42", "not independent"],
        ),
        (
            _entry("floor_ceiling", ["JobSat"], {"n_rows": 900, "n_at_end": 279}, CEILING),
            ["JobSat", "279 of 900 rows", "31.0%", "highest"],
        ),
        (
            _entry("floor_ceiling", ["JobSat"], {"n_rows": 900, "n_at_end": 180}, FLOOR),
            ["180 of 900 rows", "lowest"],
        ),
    ],
)
def test_a_major_finding_says_what_was_measured_and_why_it_matters(entry, words):
    text = finding_text.sentence(entry)
    assert all(word in text for word in words), text
    assert not any(term in text for term in ("missing_model", "cluster_icc", "floor_ceiling"))


def test_a_count_under_the_minimum_cell_reads_as_some():
    entry = _entry("missing_model", ["y", "x"], {"n_rows": 900, "n_missing": None}, AUC)
    text = finding_text.sentence(entry)
    assert "some of 900 rows" in text
    assert "None" not in text  # the count that went is not printed


def test_a_large_group_names_a_few_columns_and_counts_the_others():
    columns = [f"c{i}" for i in range(120)]
    stat = {"name": "jaccard", "value": 0.9}
    entry = _entry("co_missing", columns, {"n_both": 40, "n_either": 60}, stat)
    text = finding_text.sentence(entry)
    assert "c0, c1, c2 and 117 more columns" in text and "c3" not in text


def test_every_check_of_the_registry_has_a_sentence():
    assert set(finding_text.SENTENCES) == {check.id for check in CHECKS}


def test_every_finding_of_the_screening_is_stored_with_its_sentence(tmp_path):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({name: rng.normal(size=800) for name in "xyzw"})
    frame.loc[frame["y"] > 0.5, "z"] = np.nan
    frame.loc[frame["x"] > 0.5, "w"] = np.nan
    primary = frame.to_csv(index=False).encode()
    _, ws = prepared(tmp_path, validation=False, primary=primary)
    screened = [f for f in findings_of(ws) if f["id"].startswith(screen.PREFIX)]
    assert {"little_mcar", "missing_model"} <= {f["check_id"] for f in screened}
    assert all(f.get("text") for f in screened)
