"""The roles of the columns: only those of ``ROLES`` are taken; a role changed runs the profile and
the checks again and leaves stale what the old roles made; the handoff carries the constraints
the roles name; a Workspace that describes a population reaches analysis with no outcome; and a
text file is read with the header it was first read with, every time."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Verification
from logos_data.record import MemoryRecord
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.dictionary import (
    ROLES,
    confirm_role,
    declare_one_row_per_case,
    propose_meaning,
    roles_of,
)
from logos_dataset.intake import build_intake, reconstructs
from logos_dataset.rebuild import tier1
from logos_dataset.study import check, recheck
from tests.bank_like import checked_once


def _survey(n=600, seed=4):
    rng = np.random.default_rng(seed)
    strata = rng.choice(["urban", "rural"], n, p=[0.8, 0.2])
    weight = np.where(strata == "rural", rng.uniform(3, 8, n), rng.uniform(0.2, 1.5, n))
    return pd.DataFrame(
        {
            "resp": np.arange(n),
            "stratum": strata,
            "psu": rng.integers(1, 40, n),
            "weight": weight.round(4),
            "score": rng.normal(50, 10, n).round(1),
            "hours": rng.gamma(2.0, 3.0, n).round(1),
        }
    )


def _checked(tmp_path, frame, **kw):
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = checked_once(path, **kw)
    return Cleaning(record, next(iter(record.items(DatasetVersion))))


def _meant(cleaning, roles):
    for column, role in roles.items():
        propose_meaning(cleaning, column=column, meaning=f"the {column}", role=role, by="agent")


def test_a_role_outside_the_roles_is_refused_with_the_roles(tmp_path):
    cleaning = _checked(tmp_path, _survey())
    with pytest.raises(CleaningError, match="a role is one of outcome, measure"):
        propose_meaning(cleaning, column="score", meaning="a score", role="feature", by="agent")
    _meant(cleaning, {"score": "measure"})
    with pytest.raises(CleaningError, match=", ".join(ROLES)):
        confirm_role(cleaning, "score", "predictor", "ana")
    assert roles_of(cleaning.record, cleaning.version.id) == {"score": "measure"}


def test_a_role_changed_runs_the_checks_again_and_the_old_findings_go_stale(tmp_path):
    cleaning = _checked(tmp_path, _survey())
    far = [f for f in cleaning.findings() if "weight" in f.columns and "outlier" in f.kind]
    far += [f for f in cleaning.findings() if f.kind == "extreme_values" and "weight" in f.columns]
    assert far  # the weights read as a measure: their long tail is far values
    _meant(cleaning, {"weight": "other"})
    confirm_role(cleaning, "weight", "weight", "ana")
    again = recheck(Cleaning(cleaning.record, cleaning.version))
    assert {f.id for f in far} <= set(again.stale)
    assert any(f.check == "weights" and f.kind == "clear" for f in again.findings)
    far_checks = ("extreme_values", "mcd", "isolation_forest")
    assert not [f for f in again.findings if "weight" in f.columns and f.check in far_checks]
    # the same roles once more give the same findings
    once_more = recheck(Cleaning(cleaning.record, cleaning.version))
    assert {f.id for f in once_more.findings} == {f.id for f in again.findings}


def _kinds(document):
    return {c["kind"]: c for c in document["constraints"]}


def test_the_handoff_carries_the_constraints_of_the_roles(tmp_path):
    frame = _survey()
    frame["wave"] = np.repeat([1, 2, 3], len(frame) // 3)
    cleaning = _checked(tmp_path, frame)
    assert "weights" not in _kinds(handoff.handoff(cleaning))
    _meant(cleaning, {"weight": "weight", "stratum": "stratum", "psu": "cluster"})
    _meant(cleaning, {"wave": "time", "resp": "unit"})
    document = handoff.handoff(cleaning)
    assert handoff.schema_errors(document) == []
    kinds = _kinds(document)
    assert kinds["weights"]["columns"] == ["weight"] and kinds["weights"]["binding"]
    design = kinds["survey_design"]
    assert design["value"] == {"stratum": ["stratum"], "cluster": ["psu"]}
    assert design["columns"] == ["stratum", "psu"]
    assert kinds["time_index"]["columns"] == ["wave"]
    assert kinds["keep_row_order"]["columns"] == ["wave"]
    assert kinds["split_by_group"]["columns"] == ["resp"]
    assert kinds["split_by_group"]["value"] == {"repeats": False}  # one row to each
    # the column naming the unit is no predictor of it
    banned = [c for c in document["constraints"] if c["kind"] == "forbidden_column"]
    assert [c["columns"] for c in banned] == [["resp"]]
    assert banned[0]["value"] == {"why": handoff.NAMES_A_UNIT}
    # a role changed hands on the new one only
    confirm_role(cleaning, "weight", "measure", "ana")
    assert "weights" not in _kinds(handoff.handoff(cleaning))


def _verified(cleaning):
    head = cleaning.head()
    cleaning.record.append(
        Verification(
            clean_version=head.id,
            conditions=[],
            rebuilt_sha256=head.tier2_sha256,
            limitations=[],
            clean=True,
            label="clean",
            based_on=[head.id],
        )
    )
    return head


def _analysis(cleaning, head, purpose):
    levels = handoff.readiness(cleaning, head, purpose)["levels"]
    return next(x for x in levels if x["level"] == "analysis")


def test_a_description_reaches_analysis_with_no_outcome_once_its_unit_is_settled(tmp_path):
    cleaning = _checked(tmp_path, _survey())
    head = _verified(cleaning)
    assert not _analysis(cleaning, head, "predict_or_test")["reached"]
    described = _analysis(cleaning, head, "describe")
    assert not described["reached"]
    assert {c["name"]: c["holds"] for c in described["conditions"]} == {
        "verified_clean": True,
        "unit_settled": False,
        "phase_exits_met": True,
    }
    _meant(cleaning, {"resp": "other"})
    confirm_role(cleaning, "resp", "unit", "ana")
    assert _analysis(cleaning, head, "describe")["reached"]
    assert handoff.readiness(cleaning, head, "describe")["level"] == "analysis"
    # with a weight, its check must have run
    _meant(cleaning, {"weight": "other"})
    confirm_role(cleaning, "weight", "weight", "ana")
    weighted = _analysis(cleaning, head, "describe")
    assert {c["name"]: c["holds"] for c in weighted["conditions"]}["weights_checked"] is False
    recheck(Cleaning(cleaning.record, cleaning.version))
    assert _analysis(cleaning, head, "describe")["reached"]


def test_each_row_one_case_settles_the_unit_and_exploring_asks_for_no_outcome(tmp_path):
    cleaning = _checked(tmp_path, _survey())
    head = _verified(cleaning)
    declare_one_row_per_case(cleaning, "agent:data")
    assert _analysis(cleaning, head, "describe")["reached"]
    for purpose in ("explore", "prepare_for_others"):
        assert _analysis(cleaning, head, purpose)["reached"]
    document = handoff.handoff(cleaning, purpose="describe")
    assert handoff.schema_errors(document) == [] and document["readiness"]["level"] == "analysis"


def _years_table(rows=219):
    """A table as the World Bank writes it: the names of the year columns are numbers."""
    rng = np.random.default_rng(1)
    years = [str(y) for y in range(1960, 1970)]
    head = ["Country Name", "Country Code", *years]
    lines = [",".join(head)]
    for i in range(rows):
        values = [f"{v:.3f}" if rng.random() > 0.1 else "" for v in rng.uniform(1, 7, len(years))]
        lines.append(",".join([f"Country {i}", f"C{i:03d}", *values]))
    return ("\n".join(lines) + "\n").encode()


def test_a_header_of_years_is_read_as_said_and_every_reading_again_keeps_it(tmp_path):
    data = _years_table()
    guessed = build_intake(data, "fertility.csv")
    assert len(guessed.frame) == 220  # the guess reads the names of the years as a row
    intake = build_intake(data, "fertility.csv", header=True)
    assert len(intake.frame) == 219
    assert list(intake.frame.columns)[:3] == ["Country Name", "Country Code", "1960"]
    assert reconstructs(intake, data, "fertility.csv", header=True)
    assert not reconstructs(intake, data, "fertility.csv")
    path = tmp_path / "fertility.csv"
    path.write_bytes(data)
    record = MemoryRecord()
    check(path, record, header=True)
    version = next(iter(record.items(DatasetVersion)))
    assert version.reader_options["header"] is True and version.rows == 219
    assert len(tier1(record, version).frame) == 219
