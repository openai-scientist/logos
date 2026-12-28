"""A table declared with two outcomes (heating and cooling, as in Energy Efficiency): every column
of role outcome is protected. Permuting the second outcome's values changes no output that does
not pass the gate; reading it before the seal is refused and after it each read is a Look naming
it; declaring it late turns the runs before into looks; the handoff forbids it as a predictor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import CleanVersion, DatasetVersion, Limitation, Look
from logos_data.record import MemoryRecord
from logos_dataset import cards, notebook, suite
from logos_dataset.cleaning import LATE_LOOK, LATE_OUTCOME, Cleaning
from logos_dataset.explore import Exploration, ExploreRefused
from logos_dataset.handoff import OTHER_OUTCOME, constraints
from logos_dataset.profile import profile
from logos_dataset.runs import add_run
from logos_dataset.seal import NOT_STRATIFIED, NotSealed, SealGate
from logos_dataset.steps import OutcomeUsed, code_runner, fresh
from logos_dataset.study import check, recheck
from logos_dataset.verify import READ_LIMITATION_TEXT, verify
from tests.bank_like import checked_once

N = 400


def _table(permuted: bool) -> pd.DataFrame:
    """Features with planted copies; heating follows x1; cooling grows along the row order and
    with x2, so any check that read it (a drift, a copy, a relation) would see a permutation."""
    rng = np.random.default_rng(7)
    x1 = rng.uniform(0, 10, N).round(2)
    x2 = rng.uniform(0, 5, N).round(2)
    x1[N // 2 : N // 2 + 20] = x1[:20]  # rows that copy each other in every feature
    x2[N // 2 : N // 2 + 20] = x2[:20]
    city = rng.choice(["hanoi", "hue", "danang"], N).astype(object)
    city[N // 2 : N // 2 + 20] = city[:20]
    heating = (3 * x1 + rng.normal(0, 1, N)).round(2)
    heating[N // 2 : N // 2 + 20] = heating[:20]
    cooling = (np.arange(N) / 10 + x2).round(2)
    cooling[N // 2 : N // 2 + 20] = cooling[:20]  # the copies are whole rows: with cooling too
    if permuted:
        cooling = np.random.default_rng(99).permutation(cooling)
    return pd.DataFrame({"x1": x1, "x2": x2, "city": city, "heating": heating, "cooling": cooling})


def _declared(tmp_path, frame: pd.DataFrame, name: str, seal: str | None = None) -> Cleaning:
    path = tmp_path / name
    frame.to_csv(path, index=False)
    record = checked_once(path, outcome="heating")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    cleaning.declare_outcome("cooling")
    if seal is not None:
        check(path, record, outcome="heating", seal_text=seal)
        cleaning = Cleaning(record, cleaning.version)
    return cleaning


def _findings(found) -> list[tuple]:
    return sorted(
        (f.check, f.kind, tuple(f.columns), repr(f.counts), repr(f.statistics)) for f in found
    )


def _outputs(cleaning: Cleaning) -> dict:
    """Every output that does not pass the gate, with nothing of the data version's identity."""
    prof = profile(cleaning.ingested, cleaning.protected, cleaning.p)
    rechecked = recheck(cleaning)
    step = cleaning.propose(
        "to_missing", ["city"], {"values": ["hue"], "reason": "not_applicable"}, reason="r", by="a"
    )
    preview = cleaning.preview(step.id)
    duplicates = cleaning.propose("drop_duplicates", None, None, reason="r", by="a")
    entry = cleaning.step_dicts()[-1]
    frame = cleaning.exploration(cleaning.frame)
    card = cards.proposal_card(
        entry,
        source="working_revision",
        outcome=cleaning.protected,
        impact=cards.measured(frame, frame.drop_duplicates(entry["columns"]), entry["columns"],
                              cleaning.protected, cleaning.p.min_cell),
    )  # fmt: skip
    feature = Exploration(cleaning).propose_feature(
        "ratio", "x_ratio", ["x1", "x2"], reason="r", by="a"
    )
    return {
        "columns": [(c.name, c.role_suggested, c.distinct, c.missing) for c in prof.columns],
        "profile": _findings(prof.findings),
        "recommendation": (prof.recommendation.method, prof.recommendation.columns),
        "suite": _findings(rechecked.findings),
        "preview": {k: v for k, v in preview.items() if k != "step"},
        "duplicates": duplicates.columns,
        "card": {k: v for k, v in card.items() if k != "id"},
        "feature": feature.locality,
        "sandbox": cleaning.frame.drop(columns=cleaning.protected).to_csv(index=False),
    }


def test_permuting_the_second_outcome_changes_no_output_that_does_not_pass_the_gate(
    tmp_path, monkeypatch
):
    # the checks' seed comes from the file's hash, which a permutation changes: one seed for both
    monkeypatch.setattr(suite, "seed_of", lambda _sha: 11)
    plain = _declared(tmp_path, _table(False), "a.csv")
    permuted = _declared(tmp_path, _table(True), "b.csv")
    assert plain.outcome == "heating" and plain.protected == ["heating", "cooling"]
    assert _outputs(plain) == _outputs(permuted)
    # the second outcome is no part of what the checks read, but it is listed as an outcome
    columns = {c.name: c for c in profile(plain.ingested, plain.protected, plain.p).columns}
    assert columns["cooling"].role_confirmed == "outcome" and columns["cooling"].distinct is None


def test_the_second_outcome_is_read_only_through_the_gate_after_the_seal(tmp_path):
    cleaning = _declared(tmp_path, _table(False), "a.csv")
    with pytest.raises(NotSealed):
        SealGate(cleaning.frame, cleaning.seal, cleaning.record).exploration("x", ["cooling"])
    with pytest.raises(ExploreRefused, match="cooling"):
        Exploration(cleaning).propose_feature(
            "ratio", "c_ratio", ["cooling", "x1"], reason="r", by="a"
        )
    with pytest.raises(OutcomeUsed):
        cleaning.propose("convert_units", ["cooling", "x1"], {"factor": 2}, reason="r", by="a")

    sealed = _declared(tmp_path, _table(False), "s.csv", seal="tail_by_order:0.2")
    before = sealed.record.count(Look)
    read = SealGate(sealed.frame, sealed.seal, sealed.record).exploration("x", ["cooling"])
    assert len(read) == N - int(round(N * 0.2))
    look = list(sealed.record.items(Look))[-1]
    assert sealed.record.count(Look) == before + 1 and look.columns == ["cooling"]


def test_a_second_outcome_declared_after_a_run_lowers_the_claim_as_the_first(tmp_path):
    path = tmp_path / "t.csv"
    _table(False).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="heating")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    run = add_run(record, command="python3 a.py", image="img", status="ok",
                  version_id=cleaning.version.id)  # fmt: skip
    _, looks = cleaning.declare_outcome("cooling")
    assert [(k.check, k.columns, k.based_on) for k in looks] == [(LATE_LOOK, ["cooling"], [run.id])]
    late = [x for x in record.items(Limitation) if x.kind == LATE_OUTCOME]
    assert len(late) == 1 and "cooling" in late[0].text
    # declared again: nothing new
    assert cleaning.declare_outcome("cooling")[1] == []
    assert cleaning.outcome == "heating"


def test_the_handoff_forbids_each_other_outcome_as_a_predictor(tmp_path):
    cleaning = _declared(tmp_path, _table(False), "a.csv")
    handed = constraints(cleaning)
    outcomes = [c for c in handed if c["kind"] == "outcome"]
    assert [c["columns"] for c in outcomes] == [["heating"]]
    (other,) = [c for c in handed if c["kind"] == "forbidden_column"]
    assert other["columns"] == ["cooling"] and other["binding"]
    assert other["value"] == {"why": OTHER_OUTCOME, "outcome": "heating"}


def test_a_seal_that_keeps_no_share_of_a_class_of_the_second_outcome_is_a_limitation(tmp_path):
    frame = _table(False)
    frame["grade"] = np.where(np.arange(N) >= N - 30, "z", np.where(np.arange(N) % 2, "a", "b"))
    path = tmp_path / "g.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="heating")
    Cleaning(record, next(iter(record.items(DatasetVersion)))).declare_outcome("grade")
    check(path, record, outcome="heating", seal_text="tail_by_order:0.2")
    limits = [x for x in record.items(Limitation) if x.kind == NOT_STRATIFIED]
    assert [x.columns for x in limits] == [["grade"]]


# ---- every path that builds the table again hides every outcome --------------------------------

DEDUP = "def step(df):\n    return df[~df.duplicated()]\n"


class Seeing:
    """Runs ``step(df)`` in this process, as the sandbox does, and keeps the columns it saw."""

    def __init__(self) -> None:
        self.columns: list[set[str]] = []

    def __call__(self, table: pd.DataFrame, code: str, parts: list[list[int]]) -> list:
        self.columns.append(set(table.columns))
        space: dict = {}
        exec(code, space)  # noqa: S102 - the test's own code
        step = space["step"]
        return [step(table.copy()), *(step(table.loc[p].copy()) for p in parts)]


def _copies_differ_in_cooling() -> pd.DataFrame:
    """The copied rows differ from their originals in cooling only: a step that sees cooling
    finds no copy, one that does not finds twenty."""
    frame = _table(False)
    frame.loc[N // 2 : N // 2 + 19, "cooling"] += 1.0
    return frame


def _condition(result, name: str) -> dict:
    return next(c for c in result.conditions if c["name"] == name)


def test_a_code_step_sees_no_outcome_declared_later_in_verify_and_its_hash_is_rebuilt(tmp_path):
    cleaning = _declared(tmp_path, _copies_differ_in_cooling(), "d.csv")
    sandbox = Seeing()
    with code_runner(sandbox):
        step = cleaning.propose_code(DEDUP, reason="copied rows", by="agent:assistant")
        cleaning.approve(step.id, "ana")
        head = cleaning.head()
        result = verify(cleaning, head)
    assert head.outcomes == ["heating", "cooling"] and head.rows == N - 20
    assert len(sandbox.columns) >= 2  # proposed, then run again by verify
    assert all(not {"heating", "cooling"} & seen for seen in sandbox.columns)
    rebuild = _condition(result, "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_sha256"] == head.tier2_sha256


def test_a_step_on_the_second_outcome_is_rebuilt_elsewhere_to_the_same_hash(tmp_path):
    cleaning = _declared(tmp_path, _table(False), "c.csv")
    step = cleaning.propose("cast", ["cooling"], {"to": "text"}, reason="r", by="a")
    assert step.step_class == "outcome"
    cleaning.approve(step.id, "ana")
    head = cleaning.head()
    rebuild = _condition(verify(cleaning, head), "rebuild")
    assert rebuild["holds"] and rebuild["tier1_matches"]
    assert rebuild["rebuilt_sha256"] == head.tier2_sha256


def test_a_file_that_reads_differently_now_is_a_stated_limit(tmp_path):
    cleaning = _declared(tmp_path, _table(False), "r.csv")
    same = verify(cleaning, cleaning.head())
    assert READ_LIMITATION_TEXT not in [x.get("text") for x in same.limitations]
    other = cleaning.head().model_copy(update={"tier1_sha256": "0" * 64})
    result = verify(cleaning, other)
    assert _condition(result, "rebuild")["holds"]
    assert READ_LIMITATION_TEXT in [x.get("text") for x in result.limitations]


def test_a_clean_version_recorded_before_outcomes_hides_its_one_outcome(tmp_path):
    head = _declared(tmp_path, _table(False), "o.csv").head()
    old = head.model_dump(mode="json", exclude={"outcomes"})
    assert CleanVersion.model_validate(old).outcome_columns() == ["heating"]
    none = CleanVersion.model_validate({**old, "outcome": None})
    assert none.outcome_columns() == []
    assert head.outcome_columns() == ["heating", "cooling"]


def test_verify_reads_a_csv_whose_header_is_years_with_the_header_it_was_read_with(tmp_path):
    path = tmp_path / "years.csv"
    body = "\n".join(f"{i},{i * 2},{i % 3}" for i in range(50))
    path.write_text(f"2019,2020,2021\n{body}\n", encoding="utf-8")
    record = MemoryRecord()
    check(path, record, header=True)
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    assert len(cleaning.frame) == 50
    rebuild = _condition(verify(cleaning, cleaning.head()), "rebuild")
    assert rebuild["holds"] and rebuild["tier1_matches"]


def test_the_notebook_keeps_every_outcome_from_its_steps():
    data = _copies_differ_in_cooling().to_csv(index=False).encode()
    entry = {"kind": "code", "step_class": "rows", "columns": [], "params": {"code": DEDUP}}
    step = {**entry, "id": "s1", "reason": "copies", "state": "approved", "reviewer": "ana"}
    study = notebook.Study(
        title="t",
        origin=notebook.Origin("uploaded", "d.csv", "d.csv", "v1", "ana", "0" * 64, {}, []),
        row=notebook.RowMeaning(None, [], "not said"),
        outcome="heating",
        stages=[notebook.Stage("revision 2", [step], "0" * 64, {})],
        published=False,
        outcomes=["heating", "cooling"],
    )
    sandbox = Seeing()
    with code_runner(sandbox), fresh():
        notebook.replay(data, study, min_cell=5)
    assert step["impact"]["rows_dropped"] == 20
    assert all(not {"heating", "cooling"} & seen for seen in sandbox.columns)
    code = "".join(
        "".join(c["source"]) for c in notebook.build(study)["cells"] if c["cell_type"] == "code"
    )
    assert "OUTCOME = 'heating'" in code and "OUTCOMES = ['heating', 'cooling']" in code
    assert f"df = apply_step(df, {notebook.recipe_entry(step)!r}, OUTCOMES)" in code
