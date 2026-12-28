"""The integrity rules of the Dataset Workspace hold in code, whatever path a request takes: layer 2
learns no parameter, every read of the outcome is counted and the correction counts them, a seal
is drawn once per set of rows, cleaning is blind, leakage is checked for real, readiness promises
no more than the evidence, and ``to_missing`` keeps what it empties."""

import numpy as np
import pandas as pd
import pytest

from logos_data.facts import facts
from logos_data.objects import Constraint, DatasetVersion, Look, Seal, Step
from logos_data.params import Params
from logos_data.reads import sealing
from logos_data.record import MemoryRecord
from logos_dataset import handoff
from logos_dataset.cleaning import AFTER_SEEING, LEARNS, Cleaning, CleaningError
from logos_dataset.explore import Exploration
from logos_dataset.layers import frame_sha256
from logos_dataset.rebuild import readable_from_bytes, rebuild_elsewhere
from logos_dataset.runs import add_run
from logos_dataset.seal import (
    NOT_STRATIFIED,
    UNITS_SPLIT,
    SealBroken,
    SealError,
    SealGate,
    seal_mask,
)
from logos_dataset.steps import StepRefused, cell_key, missing_flag
from logos_dataset.study import check
from logos_dataset.verify import verify
from tests.bank_like import checked_once

FAST = Params(permutations=40)


def _table(n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "income": np.where(rng.random(n) < 0.1, np.nan, rng.normal(50, 10, n).round(1)),
            "pdays": np.where(rng.random(n) < 0.8, 999, rng.integers(0, 27, n)),
            "y": np.where(rng.random(n) < 0.3, "yes", "no"),
        }
    )


def _checked(tmp_path, frame, seal="random:0.2", name="t.csv", record=None):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    settings = {"outcome": "y", "positive": "yes", "seal_text": seal, "p": FAST}
    if record is None:
        record = checked_once(path, **settings)
    else:  # one more file of a study, or a check a test changed: nothing is kept
        check(path, record, **settings)
    version = list(record.items(DatasetVersion))[-1]
    return record, Cleaning(record, version, p=FAST)


def _clean_verdict(cleaning):
    """A verification that found the head clean (the tables here are not, by design)."""
    from logos_data.objects import Verification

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


def _condition(state, level, name):
    found = next(x for x in state["levels"] if x["level"] == level)
    return next(c for c in found["conditions"] if c["name"] == name)


# ---- layer 2 learns nothing -------------------------------------------------------------------


def test_a_mean_fill_never_enters_the_recipe_and_is_handed_on_as_a_binding_fold(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    fill = cleaning.propose("fill_mean", ["income"], reason="fill the gaps", by="ana")
    assert fill.state == "in_fold" and fill.locality["label"] == LEARNS
    assert cleaning.head().recipe == []
    (fold,) = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert fold.value["binding"] is True and fold.columns == ["income"]
    assert fill.id in fold.based_on
    handed = {c["kind"]: c for c in handoff.constraints(cleaning)}
    assert handed["learn_in_fold"]["binding"] is True
    with pytest.raises(CleaningError, match="in_fold"):
        cleaning.approve(fill.id, "binh", "approve it anyway")
    assert cleaning.head().recipe == []
    # a step that waits for the folds is no fault of the clean version
    (steps,) = [c for c in verify(cleaning, cleaning.head()).conditions if c["name"] == "steps"]
    assert steps["holds"] and "learning" not in steps


def test_verify_fails_a_learning_step_in_the_recipe_even_when_a_person_approved_it(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    # a learning step approved by a person, as an older revision could hold it
    step = Step(
        id="olderstep01",
        kind="fill_mean",
        step_class="value",
        columns=["income"],
        reason="fill",
        proposed_by="ana",
        state="approved",
        reviewer="binh",
        review_reason="the design stage refits it",
        locality={"local": False, "reason": "learns_from_other_rows", "label": LEARNS},
    )
    cleaning = Cleaning(record, cleaning.version, steps=[step.model_dump()])
    version = cleaning.head()
    assert [e["kind"] for e in version.recipe] == ["fill_mean"]
    result = verify(cleaning, version)
    steps = next(c for c in result.conditions if c["name"] == "steps")
    assert steps["holds"] is False
    assert steps["failing"] == [{"step": step.id, "reason": "learns_from_the_data"}]
    assert result.clean is False
    # the coverage card is no condition that always holds: its gaps are limitations
    assert "coverage" not in [c["name"] for c in result.conditions]
    assert any(x["kind"] == "coverage" for x in result.limitations)


# ---- every read of the outcome is a look --------------------------------------------------------


def test_the_correction_counts_every_look_whatever_m_the_run_prints(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    SealGate(cleaning.frame, cleaning.seal, record).exploration("agent_sandbox", ["y"])
    runs = []
    for i in range(2):  # two runs on the one load: two looks, as the sandbox records them
        run = add_run(
            record,
            command=f"python3 a{i}.py",
            image="img",
            status="ok",
            version_id=cleaning.version.id,
            output={"p_value": 0.01, "method": "none", "m": 1},
            reads_outcome=True,
        )
        SealGate(cleaning.frame, cleaning.seal, record).exploration(
            "agent_run", ["y"], based_on=[run.id]
        )
        runs.append(run)
    looks = [k for k in record.items(Look) if k.seal == cleaning.seal.id]
    assert [k.check for k in looks][-3:] == ["agent_sandbox", "agent_run", "agent_run"]
    explore = Exploration(cleaning)
    pattern = explore.add_pattern(
        description="a pattern", run=runs[-1].id, columns=["age"], size=3, by="agent:x"
    )
    corrected = explore.correct(pattern.id, runs[-1].id)
    counted = sum(k.comparisons for k in looks)
    assert corrected.correction["m"] == counted >= len(looks) > 1
    assert corrected.correction["method"] == "benjamini_hochberg"
    assert corrected.correction["reported"] == {"method": "none", "m": 1}  # information only
    assert corrected.correction["adjusted"] == [pytest.approx(min(1.0, 0.01 * counted))]


def test_a_test_of_structure_is_corrected_in_its_own_family_not_against_the_outcome_looks(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    SealGate(cleaning.frame, cleaning.seal, record).exploration("eda_outcome", ["y"], 40)
    structure = [
        add_run(
            record,
            command=f"clusters {i}",
            image="img",
            status="ok",
            version_id=cleaning.version.id,
            output={"tests": [{"p_value": 0.004}]},
        )  # fmt: skip
        for i in range(3)
    ]
    explore = Exploration(cleaning)
    pattern = explore.add_pattern(
        description="groups", run=structure[-1].id, columns=["age"], size=3, by="agent:x"
    )
    corrected = explore.correct(pattern.id, structure[-1].id).correction
    # three tests of structure, not the forty comparisons of the outcome's look
    assert corrected["family"] == "structure" and corrected["m"] == 3
    assert corrected["adjusted"] == [pytest.approx(0.012)]


def test_a_run_with_no_p_value_corrects_nothing(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    run = add_run(
        record, command="c", image="img", status="ok", version_id=cleaning.version.id,
        output={"method": "bonferroni", "m": 40},
    )  # fmt: skip
    explore = Exploration(cleaning)
    pattern = explore.add_pattern(
        description="a pattern", run=run.id, columns=["age"], size=3, by="agent:x"
    )
    with pytest.raises(CleaningError, match="p_value"):
        explore.correct(pattern.id, run.id)


# ---- one seal per set of rows -------------------------------------------------------------------


def test_a_seal_changes_while_nothing_read_the_outcome_and_is_kept_after(tmp_path):
    from logos_dataset.seal import seal_of

    frame = _table()
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    first = check(path, record, seal_text="random:0.2", p=FAST).seal
    assert record.count(Look) == 0  # no outcome yet: nothing read it
    changed = check(path, record, seal_text="tail_by_order:0.2", p=FAST).seal
    assert changed.method == "tail_by_order" and first.id in changed.based_on
    version = list(record.items(DatasetVersion))[-1]
    assert seal_of(record, version, Cleaning(record, version, p=FAST).frame).id == changed.id
    cleaning = Cleaning(record, version, p=FAST)
    SealGate(cleaning.frame, changed, record).exploration("x", ["y"])  # the first look
    with pytest.raises(SealError, match="already sealed"):
        check(path, record, seal_text="random:0.3", p=FAST)


def test_reading_the_rows_again_shuffled_draws_no_new_seal(tmp_path):
    frame = _table()
    record, first = _checked(tmp_path, frame)
    path = tmp_path / "shuffled.csv"
    frame.sample(frac=1, random_state=3).to_csv(path, index=False)
    for text in ("random:0.2", "random:0.3", "tail_by_order:0.2"):
        with pytest.raises(SealError, match="already sealed"):
            check(path, record, outcome="y", positive="yes", seal_text=text, p=FAST)
    check(path, record, outcome="y", positive="yes", p=FAST)
    again = Cleaning(record, list(record.items(DatasetVersion))[-1], p=FAST)
    assert again.version.id != first.version.id
    assert again.seal is not None and again.seal.id == first.seal.id
    assert record.count(Seal) == 1
    with pytest.raises(SealBroken):  # the seal's rows are fixed on the order it was drawn on
        SealGate(again.frame, again.seal, record).exploration("x", ["y"])


def test_the_seal_is_that_of_the_data_now_read(tmp_path):
    """Data taken in after a seal has its own: a package named the rows of the table before."""
    record, first = _checked(tmp_path, _table())
    data = tmp_path / "taken.csv"
    _table(700, seed=2).to_csv(data, index=False)
    check(data, record, outcome="y", positive="yes", p=FAST)
    assert facts(record)["seal"] is None  # the one before says nothing of these rows
    taken = check(data, record, outcome="y", positive="yes", seal_text="random:0.2", p=FAST).seal
    assert facts(record)["seal"]["id"] == taken.id and facts(record)["seal"]["rows"] == 700
    items = list(record.items())
    assert sealing(items, first.version).seal.id == first.seal.id


def test_rows_read_under_the_seal_of_a_version_before_do_not_confirm(tmp_path):
    """A corrected cell makes a new version: its seal kept rows the first one had shown."""
    frame = _table()
    record, first = _checked(tmp_path, frame)
    frame.loc[0, "age"] = 17
    path = tmp_path / "corrected.csv"
    frame.to_csv(path, index=False)
    seal = check(path, record, outcome="y", positive="yes", seal_text="random:0.3", p=FAST).seal
    read = sealing(list(record.items()))
    assert read.seal.id == seal.id != first.seal.id
    assert {k.seal for k in read.looks_before_seal} == {first.seal.id}
    assert read.claim_level == "exploratory" and facts(record)["seal"]["late"]


def _visits(n_patients: int = 150, visits: int = 4, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_patients * visits
    return pd.DataFrame(
        {
            "patient": np.repeat(np.arange(1000, 1000 + n_patients), visits),
            "sex": np.repeat(rng.choice(["f", "m"], n_patients), visits),
            "birth_year": np.repeat(rng.integers(1940, 2000, n_patients), visits),
            "glucose": rng.normal(100, 15, n).round(1),
            "y": np.where(rng.random(n) < 0.3, "yes", "no"),
        }
    )


def test_a_random_seal_over_repeated_units_is_a_limitation_and_never_confirmation(tmp_path):
    from logos_dataset.dictionary import propose_meaning

    record, cleaning = _checked(tmp_path, _visits(), seal="random:0.2")
    (limited,) = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    assert "patient" in limited.columns
    propose_meaning(cleaning, column="patient", meaning="the patient", role="unit", by="ana")
    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], True, "known before", "ana")
    state = handoff.readiness(cleaning, _clean_verdict(cleaning))
    assert state["level"] != "confirmation"
    kept = _condition(state, "confirmation", "units_kept_together")
    assert kept["holds"] is False and "by_group" in kept["why"]

    (tmp_path / "grouped").mkdir()
    _, grouped = _checked(tmp_path / "grouped", _visits(), seal="by_group:0.2:patient")
    assert not [x for x in grouped.limitations() if x.kind == UNITS_SPLIT]


def test_a_unit_split_follows_the_roles_settled_after_the_seal(tmp_path):
    from logos_dataset.dictionary import propose_meaning

    record, cleaning = _checked(tmp_path, _visits(), seal="random:0.2")
    (limited,) = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    first, *rest = limited.columns
    for column in rest:  # settled as measured on the unit, never naming it
        propose_meaning(cleaning, column=column, meaning="measured", role="measure", by="ana")
    (narrowed,) = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    assert narrowed.columns == [first] and narrowed.id == limited.id
    assert all(c not in narrowed.text for c in rest)
    propose_meaning(cleaning, column=first, meaning="measured", role="measure", by="ana")
    assert not [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    state = handoff.readiness(cleaning, _clean_verdict(cleaning))
    assert _condition(state, "confirmation", "units_kept_together")["holds"] is True


# ---- blind cleaning -----------------------------------------------------------------------------


def test_a_step_proposed_after_a_look_is_labelled_and_its_review_needs_a_reason(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    blind = cleaning.propose(
        "clip", ["age"], {"upper": 85}, reason="a cap the codebook gives", by="ana"
    )
    assert blind.label is None and blind.looks == 0  # the suite's own reads are no look of ana
    SealGate(cleaning.frame, cleaning.seal, record).exploration("eda_outcome", ["y", "age"])
    seen = cleaning.propose(
        "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
        reason="999 is no number of days", by="ana",
    )  # fmt: skip
    assert seen.label == AFTER_SEEING and seen.looks == 1
    with pytest.raises(CleaningError, match="reason"):
        cleaning.approve(seen.id, "binh")
    with pytest.raises(CleaningError, match="reason"):
        cleaning.approve(seen.id, "binh", "   ")
    review = cleaning.approve(seen.id, "binh", "the codebook says 999 is never contacted")
    assert review.step.state == "approved"
    assert cleaning.approve(blind.id, "binh").step.state == "approved"


# ---- leakage ------------------------------------------------------------------------------------


def _leaky(n: int = 600, seed: int = 5) -> pd.DataFrame:
    """``paid_on`` is filled only after a sale: on positive rows only, missing on 70% of rows."""
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < 0.3
    return pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "campaign": rng.integers(1, 8, n),
            "paid_on": np.where(positive, rng.integers(1, 28, n), np.nan),
            "y": np.where(positive, "yes", "no"),
        }
    )


def test_a_column_filled_only_after_the_event_is_caught_with_its_effect_size(tmp_path):
    record, cleaning = _checked(tmp_path, _leaky())
    assert cleaning.frame["paid_on"].isna().mean() > 0.65
    signals = [f for f in cleaning.findings() if f.kind == "leakage_signal"]
    (paid,) = [f for f in signals if f.columns[0] == "paid_on"]
    missing = paid.statistics["missing"]
    assert missing["effect"] == "auc" and missing["value"] < 0.01  # missing means negative
    assert missing["p_adjusted"] <= FAST.leakage_q and paid.reads_outcome
    (look,) = [k for k in record.items(Look) if k.check == "leakage"]
    assert look.seal == cleaning.seal.id and look.rows_read == cleaning.seal.exploration_rows
    card = {e["kind"]: e for e in cleaning.coverage(keep=False).entries}
    assert card["leakage"]["state"] == "checked" and card["leakage"]["checks"] == ["leakage"]
    # every column is asked, whatever its p value; the one that leaks first
    asked = [q["column"] for q in handoff.timing_questions(cleaning)]
    assert asked[0] == "paid_on" and sorted(asked) == ["age", "campaign", "paid_on"]
    first = handoff.timing_questions(cleaning)[0]
    assert paid.id in first["based_on"] and "auc" in first["why"]


def test_a_strong_honest_predictor_is_no_leak_and_a_deciding_code_is(tmp_path):
    """On many rows every related column is significant; only a column that decides the outcome
    on a group of rows (here -1 written for whoever did not come) is a leakage signal."""
    rng = np.random.default_rng(3)
    n = 4000
    lead = rng.integers(0, 60, n)
    came = rng.random(n) > 1 / (1 + np.exp(-(lead - 30) / 8))
    frame = pd.DataFrame(
        {
            "lead_days": lead,
            "age": rng.integers(18, 90, n),
            "minutes_waited": np.where(came, rng.integers(0, 90, n), -1),
            "y": np.where(came, "no", "yes"),
        }
    )
    _, cleaning = _checked(tmp_path, frame)
    reference = next(f for f in cleaning.findings() if f.kind == "leakage_reference")
    assert reference.statistics["columns"]["lead_days"]["values"]["p_adjusted"] < 1e-6
    signals = {f.columns[0]: f for f in cleaning.findings() if f.kind == "leakage_signal"}
    assert sorted(signals) == ["minutes_waited"]
    pure = signals["minutes_waited"].statistics["pure"]
    assert pure["complete"] and pure["p_adjusted"] <= FAST.leakage_q  # -1 sits below every wait
    # the honest predictor is still asked first among the rest: ranking is by effect size
    asked = [q["column"] for q in handoff.timing_questions(cleaning)]
    assert asked.index("lead_days") < asked.index("age")


def test_leakage_not_checked_is_stated_and_lowers_nothing(tmp_path, monkeypatch):
    from logos_dataset import suite

    def broken(*args, **kwargs):
        raise RuntimeError("the leakage check failed")

    monkeypatch.setattr(suite, "_leakage", broken)
    _, cleaning = _checked(tmp_path, _table(), record=MemoryRecord())
    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], True, "known before", "ana")
    state = handoff.readiness(cleaning, _clean_verdict(cleaning))
    assert _condition(state, "analysis", "leakage_checked")["holds"] is False
    assert _condition(state, "analysis", "outcome_checked")["holds"] is True
    assert state["level"] != "exploration"


def test_not_knowing_about_one_column_is_told_and_lowers_nothing(tmp_path):
    _, cleaning = _checked(tmp_path, _table(), seal="tail_by_order:0.2")
    for q in handoff.timing_questions(cleaning):
        handoff.answer_timing(cleaning, q["column"], True, "known before", "ana")
    head = _clean_verdict(cleaning)
    before = handoff.readiness(cleaning, head)
    cleaning.add_limitation("unanswered_question", "Unknown: how income was asked", ["income"])
    after = handoff.readiness(cleaning, head)
    assert after["level"] == before["level"] == "confirmation"
    document = handoff.handoff(cleaning)
    assert ["income"] in [x["columns"] for x in document["limitations"]]
    # a document published while a column was held lower is still read
    held = {"columns": ["income"], "views": [], "level": "exploration", "limitation": "l",
            "why": "w"}  # fmt: skip
    assert not handoff.schema_errors(
        {**document, "readiness": {**document["readiness"], "scoped": [held]}}
    )
    with pytest.raises(CleaningError):
        cleaning.add_limitation("unanswered_question", "x", ["nope"])


# ---- to_missing keeps what it empties -----------------------------------------------------------


def test_to_missing_needs_a_reason_and_keeps_the_codes_in_a_flag_column(tmp_path):
    record, cleaning = _checked(tmp_path, _table())
    with pytest.raises(StepRefused, match="reason"):
        cleaning.propose("to_missing", ["pdays"], {"values": [999]}, reason="r", by="ana")
    with pytest.raises(StepRefused, match="reason"):
        cleaning.propose(
            "to_missing", ["pdays"], {"values": [999], "reason": "because"}, reason="r", by="ana"
        )
    step = cleaning.propose(
        "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
        reason="999 is no number of days", by="ana",
    )  # fmt: skip
    cleaning.approve(step.id, "binh")
    version = cleaning.head()
    clean = cleaning.tier2(version)
    flag = missing_flag("pdays", "not_applicable")
    raw = cleaning.frame["pdays"]
    assert clean["pdays"].isna().sum() == (raw == 999).sum() > 0
    assert clean[flag].tolist() == (raw == 999).tolist()
    # the cell, its flag and the step's code give layer 1 back
    restored = clean["pdays"].map(cell_key).where(~clean[flag].astype(bool), "999")
    assert restored.tolist() == raw.map(cell_key).tolist()
    data = record.raw(cleaning.version.raw_sha256)
    name = str(cleaning.version.reader_options["file_name"])
    built = rebuild_elsewhere(data, name, version.recipe, version.outcome)
    assert built["tier2_sha256"] == version.tier2_sha256 == frame_sha256(clean)
    assert readable_from_bytes(data, name).frame["pdays"].tolist() == raw.tolist()


# ---- a stratified seal --------------------------------------------------------------------------


def test_a_rare_outcome_keeps_its_share_in_the_confirmation_part(tmp_path):
    rng = np.random.default_rng(6)
    n = 1000
    frame = pd.DataFrame(
        {"age": rng.integers(18, 90, n), "y": np.where(np.arange(n) % 9 == 0, "yes", "no")}
    )
    assert abs((frame["y"] == "yes").mean() - 0.11) < 0.005
    _, cleaning = _checked(tmp_path, frame, seal="random:0.2")
    seal = cleaning.seal
    assert seal.strata == "y"
    confirm = seal_mask(cleaning.frame, seal)
    sides = [cleaning.frame["y"][confirm], cleaning.frame["y"][~confirm]]
    positives = [int((part == "yes").sum()) for part in sides]
    expected = int(round((frame["y"] == "yes").sum() * 0.2))
    assert positives[0] == expected  # the class share, within rounding
    assert abs(len(sides[0]) - round(n * 0.2)) <= 1
    assert not [x for x in cleaning.limitations() if x.kind == NOT_STRATIFIED]
    # a cut by order is one cut for every row: the seal says it is not stratified
    (tmp_path / "order").mkdir()
    _, cleaning = _checked(tmp_path / "order", frame, seal="tail_by_order:0.2")
    assert cleaning.seal.strata is None
    assert not [x for x in cleaning.limitations() if x.kind == NOT_STRATIFIED]


def test_a_class_too_small_to_split_leaves_the_seal_unstratified_with_a_limitation(tmp_path):
    frame = _table()
    frame.loc[:1, "y"] = "maybe"  # two rows: no row of it fits the confirmation part
    _, cleaning = _checked(tmp_path, frame, seal="random:0.2")
    assert cleaning.seal.strata is None
    (limited,) = [x for x in cleaning.limitations() if x.kind == NOT_STRATIFIED]
    assert limited.columns == ["y"] and "maybe" not in limited.text


# ---- what a clean version changed ---------------------------------------------------------------


def test_copies_a_step_drops_are_fixed_whether_or_not_it_names_them(tmp_path):
    frame = _table()
    frame = pd.concat([frame, frame.iloc[:6]], ignore_index=True)  # six exact copies
    record, cleaning = _checked(tmp_path, frame)
    copies = next(
        f for f in cleaning.findings() if f.check == "exact_duplicates" and f.kind != "clear"
    )
    silent = cleaning.propose("drop_duplicates", reason="drop copies", by="ana")
    cleaning.approve(silent.id, "binh")
    version = cleaning.head()
    result = verify(cleaning, version)
    findings = next(c for c in result.conditions if c["name"] == "findings")
    # counted again on layer 2: none is left, and a step on these very columns took them
    assert findings["rechecked"][copies.id] == 0 and findings["fixed_ids"] == [copies.id]
    assert copies.id not in {x["id"] for x in result.limitations if x["kind"] == "finding"}
    (change,) = next(c for c in result.conditions if c["name"] == "steps")["changes"]
    dropped = int(cleaning.frame.drop(columns=["y"]).duplicated().sum())
    assert change["rows_dropped"] == dropped >= 6 and change["cells_changed"] == 0
    text = f"changed: {dropped} rows dropped, 0 cells changed, 0 columns dropped by 1 steps"
    assert text in result.label

    (tmp_path / "named").mkdir()
    record, cleaning = _checked(tmp_path / "named", frame)
    copies = next(
        f for f in cleaning.findings() if f.check == "exact_duplicates" and f.kind != "clear"
    )
    named = cleaning.propose(
        "drop_duplicates", reason="drop copies", by="ana", findings=[copies.id]
    )
    cleaning.approve(named.id, "binh")
    version = cleaning.head()
    findings = next(c for c in verify(cleaning, version).conditions if c["name"] == "findings")
    assert findings["fixed"] == 1


# ---- effect sizes, never a silent cut -----------------------------------------------------------


def test_timing_questions_follow_the_effect_size_and_capped_columns_are_listed(tmp_path):
    rng = np.random.default_rng(8)
    n = 2000
    positive = rng.random(n) < 0.3
    frame = pd.DataFrame(
        {
            # a small effect on every row: the smaller p value
            "weak": (rng.normal(0, 1, n) + 0.3 * positive).round(3),
            # a large effect on forty rows only: the larger p value
            "strong": np.where(
                np.isin(np.arange(n), rng.choice(n, 40, replace=False)),
                (3 * positive + rng.normal(0, 0.5, n)).round(3),
                np.nan,
            ),
            "noise": rng.normal(0, 1, n).round(3),
            "y": np.where(positive, "yes", "no"),
        }
    )
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    capped = Params(permutations=40, max_candidates=1)
    check(path, record, outcome="y", positive="yes", seal_text="random:0.2", p=capped)
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))), p=capped)
    (reference,) = [f for f in cleaning.findings() if f.kind == "leakage_reference"]
    tests = reference.statistics["columns"]
    assert tests["weak"]["values"]["p_value"] < tests["strong"]["values"]["p_value"]
    asked = [q["column"] for q in handoff.timing_questions(cleaning)]
    assert asked[:2] == ["strong", "weak"]
    card = {e["kind"]: e for e in cleaning.coverage(keep=False).entries}
    left = card["leakage"]["not_considered"]
    assert left["n"] == 2
    assert left["columns"] == ["strong (over_max_candidates)", "noise (over_max_candidates)"]


def test_a_corrected_pattern_leaves_no_older_version_unchecked(tmp_path):
    from tests.phasing import progress

    record, cleaning = _checked(tmp_path, _table())
    SealGate(cleaning.frame, cleaning.seal, record).exploration("agent_sandbox", ["y"])
    run = add_run(
        record, command="c", image="img", status="ok", version_id=cleaning.version.id,
        output={"p_value": 0.01}, reads_outcome=True,
    )  # fmt: skip
    explore = Exploration(cleaning)
    pattern = explore.add_pattern(
        description="a pattern", run=run.id, columns=["age"], size=3, by="agent:x"
    )

    def state() -> dict:
        (explored,) = [p for p in progress(cleaning) if p["key"] == "explore"]
        return next(c for c in explored["exit"] if c["key"] == "patterns_checked")

    before = state()
    assert before["state"] == "unknown" and pattern.id in before["why"]
    explore.correct(pattern.id, run.id)
    assert state()["state"] == "pass"

    # nor is it left while a pattern waits in the candidate registry
    def assessed() -> dict:
        (explored,) = [p for p in progress(cleaning) if p["key"] == "explore"]
        return next(c for c in explored["exit"] if c["key"] == "patterns_assessed")

    assert assessed()["state"] == "unknown" and "1 patterns still pending" in assessed()["why"]
    # the id the pattern was first recorded under still names it
    explore.assess_pattern(pattern.id, "not_relevant", "off the aim", evidence=[run.id])
    assert assessed()["state"] == "pass"


def test_a_column_that_only_marks_when_a_row_came_does_not_separate_within_a_block():
    # the outcome's rate rises over the file; "rate" follows the period only, "score" the row
    from logos_dataset.suite import _within_order

    rng = np.random.default_rng(3)
    n = 5000
    period = np.repeat(np.arange(5), n // 5)
    y = pd.Series(np.where(rng.random(n) < 0.05 + 0.1 * period, "yes", "no"))
    score = pd.Series(rng.normal(size=n) + (y == "yes") * 1.0)
    rate = pd.Series(period + rng.normal(scale=0.01, size=n))
    marks = _within_order(rate, True, y, "binary", "yes", 20)
    real = _within_order(score, True, y, "binary", "yes", 20)
    assert marks["blocks"] == 5 and marks["median"] < 0.56
    assert real["median"] > 0.7


def test_a_seal_changed_before_any_look_is_not_handed_on(tmp_path):
    path = tmp_path / "table.csv"
    _table().to_csv(path, index=False)
    record = MemoryRecord()
    for asked in ("by_group:0.2:age", "random:0.2", "random:0.3"):
        seal = check(path, record, seal_text=asked, p=FAST).seal
    handed = handoff.constraints(Cleaning(record, next(record.items(DatasetVersion)), p=FAST))
    (kept,) = [c for c in handed if c["kind"] in ("sealed_part", "split_by_group")]
    assert kept["value"] == seal.id and seal.fraction == 0.3
