"""Label issues read the outcome only after the seal, on the exploration rows, with a look; the
part ledger spans projects; the coverage card gives every kind of error a state."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Look, Seal
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.parts import MemoryPartLedger, open_part, part_views, seal_parts, spent
from logos_dataset.seal import NotSealed
from logos_dataset.study import check
from tests.bank_like import bank_like, checked_bank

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


def test_a_part_opened_by_one_project_is_spent_for_every_project_on_the_same_file(tmp_path):
    ledger = MemoryPartLedger()
    frame = bank_like()  # a stratified seal is rebuilt from the table it sealed
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    record_a, _ = checked_bank(tmp_path / "a", name="bank.csv")
    record_b, _ = checked_bank(tmp_path / "b", name="copy-of-bank.csv")
    seal_a, seal_b = next(iter(record_a.items(Seal))), next(iter(record_b.items(Seal)))
    seal_parts(ledger, seal_a, "project-a", frame=frame)
    seal_parts(ledger, seal_b, "project-b", frame=frame)
    assert not spent(ledger, seal_a, frame=frame)
    open_part(ledger, seal_b, "project-b", "confirmation", frame=frame)
    seen_by_a = {v.part: v for v in part_views(ledger, seal_a, "project-a", frame=frame)}
    assert seen_by_a["confirmation"].state == "opened"
    assert seen_by_a["confirmation"].opened_by_projects == 1
    assert not seen_by_a["confirmation"].opened_here
    assert seen_by_a["confirmation"].projects_sharing == 2
    assert seen_by_a["exploration"].state == "sealed"
    assert spent(ledger, seal_a, frame=frame)


def test_the_coverage_card_gives_every_kind_of_error_one_of_three_states(tmp_path):
    record, version = checked_bank(tmp_path)
    card = Cleaning(record, version).coverage()
    states = {e["kind"]: e["state"] for e in card.entries}
    assert set(states) == set(CATALOGUE)
    assert set(states.values()) <= {"checked", "not_applicable", "unchecked"}
    assert states["disguised_missing"] == "checked"
    assert states["careless_responding"] == "not_applicable"  # no block of questions
    assert states["unit_errors"] == "checked"  # unit_scale reads every measure
    assert states["label_errors"] == "unchecked"  # not run yet: shown, not dropped
    checked = next(e for e in card.entries if e["kind"] == "disguised_missing")
    assert checked["checks"] == ["missing_words", "end_codes"]
    reasons = next(e for e in card.entries if e["kind"] == "careless_responding")["reasons"]
    assert reasons == ["no_item_block"]


def test_a_kind_the_library_leaves_unchecked_is_checked_by_the_agents_own_run(tmp_path):
    from logos_dataset.cleaning import CleaningError
    from logos_dataset.runs import add_run

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    run = add_run(
        record, command="python3 units.py", image="img", status="ok", version_id=version.id,
        output={"columns_on_two_scales": 0},
    )  # fmt: skip
    with pytest.raises(CleaningError, match="no kind of error"):
        cleaning.add_finding(
            name="units", kind="unit_scale_screen", columns=[], evidence_id=run.id,
            reason="no column holds two scales", covers="units",
        )  # fmt: skip
    cleaning.add_finding(
        name="units", kind="unit_scale_screen", columns=[], evidence_id=run.id,
        reason="no column holds two scales", covers="unit_errors",
    )  # fmt: skip
    entry = next(e for e in cleaning.coverage().entries if e["kind"] == "unit_errors")
    assert entry["state"] == "checked" and entry["checks"] == ["agent:units"]
    # a finding of the agent that names no kind changes no state of the card
    others = {
        e["kind"]: e["state"] for e in cleaning.coverage().entries if e["kind"] != "unit_errors"
    }
    assert others["label_errors"] == "unchecked"


def test_opening_one_split_spends_the_rows_it_shares_with_another_split_of_the_file(tmp_path):
    ledger = MemoryPartLedger()
    frame = bank_like()  # a stratified seal is rebuilt from the table it sealed
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    record_a, _ = checked_bank(tmp_path / "a")  # the last 20% of the rows kept aside
    path = tmp_path / "b" / "bank.csv"
    bank_like().to_csv(path, index=False)
    record_b = MemoryRecord()
    check(path, record_b, outcome="y", positive="yes", seal_text="tail_by_order:0.3")
    seal_a, seal_b = next(iter(record_a.items(Seal))), next(iter(record_b.items(Seal)))
    assert seal_a.raw_sha256 == seal_b.raw_sha256
    assert seal_a.confirmation_digest != seal_b.confirmation_digest
    seal_parts(ledger, seal_a, "project-a", frame=frame)
    seal_parts(ledger, seal_b, "project-b", frame=frame)
    open_part(ledger, seal_a, "project-a", "confirmation", frame=frame)
    # the last 20% are part of B's last 30%: those rows, and only those, are spent for B
    seen_by_b = {v.part: v for v in part_views(ledger, seal_b, "project-b", frame=frame)}
    assert seen_by_b["confirmation"].state == "opened"
    assert not seen_by_b["confirmation"].opened_here
    assert seen_by_b["confirmation"].rows_opened == seal_a.confirmation_rows
    assert seal_a.confirmation_rows < seal_b.confirmation_rows
    assert seen_by_b["exploration"].state == "sealed"
    assert spent(ledger, seal_b, frame=frame)
