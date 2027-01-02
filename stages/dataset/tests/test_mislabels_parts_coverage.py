"""Label issues read the outcome only after the seal, on the exploration rows, with a look; the
part ledger spans projects; the coverage card gives every kind of error a state."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Look, Seal
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.findings import CHECKS, analysis
from logos_dataset.seal import NotSealed
from logos_dataset.study import check
from tests.bank_like import checked_bank

N = 1500


def _flipped(tmp_path, seal_text):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(N, 4))
    clean = np.where(x[:, 0] + x[:, 1] - 0.8 * x[:, 2] > 0, "yes", "no")
    flipped = rng.choice(N, int(0.05 * N), replace=False)
    y = clean.copy()
    y[flipped] = np.where(clean[flipped] == "yes", "no", "yes")
    frame = pd.DataFrame(x.round(4), columns=["a", "b", "c", "d"]).assign(y=y)
    path = tmp_path / "labels.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", seal_text=seal_text)
    return record, next(iter(record.items(DatasetVersion))), flipped


def test_the_label_check_starts_no_other_process(tmp_path, monkeypatch):
    """A fork while another thread is inside a parallel matrix product never returns, and takes
    every thread of the server with it."""
    import cleanlab.filter

    asked = {}
    real = cleanlab.filter.find_label_issues

    def seen(**options):
        asked.update(options)
        return real(**options)

    monkeypatch.setattr(cleanlab.filter, "find_label_issues", seen)
    record, version = checked_bank(tmp_path)
    Cleaning(record, version).find_label_issues()
    assert asked["n_jobs"] == 1


def test_label_issues_before_the_seal_are_refused(tmp_path):
    record, version, _ = _flipped(tmp_path, None)
    looks = record.count(Look)
    with pytest.raises(NotSealed):
        Cleaning(record, version, outcome="y").find_label_issues()
    assert record.count(Look) == looks


def test_confident_learning_finds_most_flipped_labels_on_the_exploration_rows(tmp_path):
    record, version, flipped = _flipped(tmp_path, "random:0.2")
    cleaning = Cleaning(record, version)
    seal = next(iter(record.items(Seal)))
    looks = record.count(Look)
    found = cleaning.find_label_issues()
    assert record.count(Look) == looks + 1
    look = list(record.items(Look))[-1]
    assert look.check == "label_issues" and look.rows_read == seal.exploration_rows
    part = set(cleaning.exploration(cleaning.frame).index)  # tier 1 rows are numbered 0..n-1
    in_part = {int(i) for i in flipped} & part
    hits = set(found.positions.tolist())
    assert hits <= part
    assert len(hits & in_part) > 0.5 * len(in_part)
    finding = found.finding
    assert finding.status == "signal" and finding.reads_outcome and finding.part == "exploration"
    assert finding.counts["n_issues"] == len(hits)
    assert finding in cleaning.findings()
    assert len(cleaning.frame) == N  # nothing was dropped


def test_the_coverage_card_gives_every_kind_of_error_one_of_three_states(tmp_path):
    record, version = checked_bank(tmp_path)
    card = Cleaning(record, version).coverage()
    states = {e["kind"]: e["state"] for e in card.entries}
    assert set(states) == set(CATALOGUE)
    assert set(states.values()) <= {"checked", "not_applicable", "unchecked"}
    assert states["disguised_missing"] == "checked"
    assert states["careless_responding"] == "not_applicable"  # no block of questions
    assert states["unit_errors"] == "checked"  # unit_scale reads every measure
    # an age of 200 or pounds among kilograms pass every check of the library: the card says so
    assert states["out_of_range"] == "unchecked"
    named = {e["kind"]: e["name"] for e in card.entries}
    assert "power of ten" in named["unit_errors"]
    assert states["label_errors"] == "unchecked"  # not run yet: shown, not dropped
    checked = next(e for e in card.entries if e["kind"] == "disguised_missing")
    assert checked["checks"] == ["missing_words", "end_codes"]
    reasons = next(e for e in card.entries if e["kind"] == "careless_responding")["reasons"]
    assert reasons == ["no_item_block"]


def test_a_look_is_named_by_what_its_check_reads_and_leakage_is_the_declared_exception(tmp_path):
    record, version, _ = _flipped(tmp_path, "random:0.2")
    cleaning = Cleaning(record, version)
    cleaning.find_label_issues()
    names = {check: analysis(check) for check in CHECKS}
    assert set(names.values()) == {"ida", "eda", "leakage_screening"}
    assert [c for c, name in names.items() if name == "leakage_screening"] == ["leakage"]
    # what a check of the library really read, not what a list says of it
    found = [f for f in cleaning.findings() if f.kind != "skipped"]
    against = {f.check for f in found if f.reads_outcome and len(f.columns) > 1}
    assert "outcome_relation" in against
    assert all(names[c] != "ida" for c in against)
    assert all(f.reads_outcome for f in found if names[f.check] != "ida")
    # the agent's own finding is read the same way
    assert analysis("agent:mine", ["age", "y"], True) == "eda"
    assert analysis("agent:mine", ["age", "job"], False) == "ida"
