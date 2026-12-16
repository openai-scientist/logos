"""Text with a structure inside the cells: the agent proposes the structure with evidence, code
checks it on every distinct cell, and the conversion is an approved step that keeps the original
column, flags what it cannot read and turns no cell into a missing value in silence."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import CleanVersion
from logos_data.scales import read_scale
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.layers import frame_sha256
from logos_dataset.steps import StepRefused, apply_step, spec
from logos_dataset.structured_text import (
    StructureRefused,
    check,
    library_hint,
    propose,
)
from logos_dataset.verify import verify
from tests.bank_like import checked_bank

N = 400


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    age = rng.choice(["new", "mid", "old", "unknown"], N, p=[0.3, 0.3, 0.3, 0.1])
    price = rng.choice(["$1,200", "$85", "$3,400.50", "USD 40", "free"], N)
    return pd.DataFrame(
        {
            "age_group": age,
            "price": price,
            "share": rng.choice(["45%", "12.5%", "80%"], N),
            "weight": rng.choice(
                ["5 kg", "5000 g", "2.5kg", "about 5kg"], N, p=[0.4, 0.3, 0.27, 0.03]
            ),
            "band": rng.choice(["25-34", "35-44", "65+", "under 18"], N),
            "tenure": rng.choice(["3 years 2 months", "1 year", "8 months"], N),
            "tags": rng.choice(["a;b;c", "a", "b;c", "a;z"], N, p=[0.4, 0.3, 0.29, 0.01]),
            "active": rng.choice(["Y", "yes", "TRUE", "N", "no", "False"], N),
            "x": rng.normal(size=N),
            "y": rng.choice(["yes", "no"], N),
        }
    )


@pytest.fixture
def work(tmp_path):
    record, version = checked_bank(tmp_path, _table(), name="shop.csv")
    return Cleaning(record, version)


ORDER = {"order": ["new", "mid", "old"], "outside": ["unknown"]}
EVIDENCE = "the level names describe how old the product is"


# ---- an order proposed by the agent -------------------------------------------------------------


def test_an_order_with_evidence_is_taken_and_one_left_out_is_refused(work):
    assert read_scale(["new", "mid", "old"]) is None  # the library reads no order here
    made = propose(work, "age_group", "ordinal", ORDER, evidence=EVIDENCE, reason="age", by="agent")
    assert made["step"].state == "proposed" and made["step"].kind == "structure_text"
    assert "'mid' will sit between 'new' and 'old'." in made["explanation"]
    assert made["check"]["unreadable"] == 0 and made["check"]["outside_cells"] > 0

    with pytest.raises(StructureRefused) as left_out:
        propose(work, "age_group", "ordinal", {"order": ["new", "old"], "outside": ["unknown"]},
                evidence=EVIDENCE, reason="age", by="agent")  # fmt: skip
    assert left_out.value.reason == "levels_left_out" and "'mid'" in str(left_out.value)
    with pytest.raises(StructureRefused) as no_evidence:
        propose(work, "age_group", "ordinal", ORDER, evidence=" ", reason="age", by="agent")
    assert no_evidence.value.reason == "no_evidence"


def test_the_library_hint_is_a_proposal_checked_like_the_agents():
    labels = ["Disagree", "Agree", "Strongly agree", "Strongly disagree", "Prefer not to say"]
    hint = library_hint(labels, 3)
    assert hint["source"] == "library" and hint["kind"] == "ordinal"
    cells = pd.Series(labels * 10)
    assert check(cells, hint["kind"], hint["spec"], 5)["unreadable"] == 0
    # the hint does not block the agent: another order of its own is checked the same way
    mine = {"order": ["Strongly disagree", "Disagree", "Agree", "Strongly agree"],
            "outside": ["Prefer not to say"]}  # fmt: skip
    assert check(cells, "ordinal", mine, 5)["read"] == 50


# ---- every kind read, nothing lost in silence ---------------------------------------------------


CASES = [
    ("price", "currency", {"symbols": ["$", "USD"]},
     {"$1,200": 1200.0, "USD 40": 40.0, "$3,400.50": 3400.5}, ["free"]),
    ("share", "percent", {}, {"45%": 45.0, "12.5%": 12.5}, []),
    ("weight", "number_with_unit", {"units": {"kg": 1, "g": 0.001}},
     {"5 kg": 5.0, "5000 g": 5.0, "2.5kg": 2.5}, ["about 5kg"]),
    ("tenure", "duration", {"units": {"year": 12, "month": 1}},
     {"3 years 2 months": 38.0, "1 year": 12.0, "8 months": 8.0}, []),
]  # fmt: skip


@pytest.mark.parametrize(("column", "kind", "spec", "expected", "unreadable"), CASES)
def test_numbers_are_read_and_what_cannot_be_read_is_listed_and_flagged(
    work, column, kind, spec, expected, unreadable
):
    made = propose(work, column, kind, spec, evidence="the cells say it", reason="r", by="agent")
    frame = work.frame
    out = apply_step(frame, made["step"].model_dump(), work.outcome)
    new, flag = f"{column}__{kind}", f"{column}__unreadable"
    for text, number in expected.items():
        assert (out.loc[frame[column] == text, new] == number).all()
    bad = frame[column].isin(unreadable)
    assert out.loc[bad, flag].all() and not out.loc[~bad, flag].any()
    # a cell is missing in the new column only where it is flagged
    assert (out[new].isna() == out[flag]).all()
    assert (out[column] == frame[column]).all()  # the original column stays
    counted = made["check"]
    assert counted["unreadable"] == int(bad.sum()) and counted["read"] == len(frame) - bad.sum()
    for level in unreadable:  # a level of at least min_cell rows by name, a rarer one as a count
        rows = int((frame[column] == level).sum())
        if rows >= work.p.min_cell:
            assert counted["unreadable_levels"][level] == rows
        else:
            assert level not in counted["unreadable_levels"]
            assert counted["rare_unreadable"]["cells"] >= rows


def test_bands_lists_and_spellings_of_yes_and_no(work):
    frame = work.frame
    band = propose(work, "band", "range", {}, evidence="bands of age", reason="r", by="agent")
    out = apply_step(frame, band["step"].model_dump(), work.outcome)
    first = out[frame["band"] == "25-34"].iloc[0]
    assert (first["band__low"], first["band__high"]) == (25.0, 34.0)
    over = out[frame["band"] == "65+"].iloc[0]
    assert over["band__low"] == 65 and np.isnan(over["band__high"]) and over["band__open"] == "high"
    under = out[frame["band"] == "under 18"].iloc[0]
    assert under["band__high"] == 17 and under["band__open"] == "low"
    assert not out["band__unreadable"].any()

    tags = propose(work, "tags", "list", {"separator": ";"}, evidence="tags", reason="r", by="a")
    items = tags["step"].params["spec"]["items"]
    assert set(items) == {"a", "b", "c"}  # 'z' is held by fewer than min_cell rows: 'other'
    out = apply_step(frame, tags["step"].model_dump(), work.outcome)
    abc = out[frame["tags"] == "a;b;c"].iloc[0]
    assert abc["tags__a"] and abc["tags__b"] and abc["tags__c"] and not abc["tags__other"]
    assert out.loc[frame["tags"] == "a;z", "tags__other"].all()

    spellings = {"true": ["Y", "yes", "TRUE"], "false": ["N", "no", "false"]}
    yes = propose(work, "active", "boolean_variants", spellings, evidence="e", reason="r", by="a")
    out = apply_step(frame, yes["step"].model_dump(), work.outcome)
    assert out.loc[frame["active"].isin(["Y", "yes", "TRUE"]), "active__boolean_variants"].all()
    assert not out.loc[frame["active"].isin(["N", "no", "False"]), "active__boolean_variants"].any()
    assert not out["active__unreadable"].any()


def test_a_column_nothing_of_which_reads_is_refused():
    with pytest.raises(StructureRefused) as refused:
        check(pd.Series(["red", "blue"] * 5), "percent", {}, 5)
    assert refused.value.reason == "nothing_readable"


def test_a_step_whose_new_column_is_taken_or_kind_unknown_is_refused():
    names = ["share", "share__percent"]
    with pytest.raises(StepRefused) as taken:
        spec("structure_text", ["share"], {"kind": "percent", "spec": {}}, names, None)
    assert taken.value.reason == "column_taken"
    with pytest.raises(StepRefused) as unknown:
        spec("structure_text", ["share"], {"kind": "bogus", "spec": {}}, ["share"], None)
    assert unknown.value.reason == "unknown_structure"


# ---- approved only by a person; rebuilt from the source --------------------------------------


def test_the_conversion_waits_for_a_person_keeps_the_column_and_rebuilds_to_its_hash(work):
    made = propose(work, "age_group", "ordinal", ORDER, evidence=EVIDENCE, reason="age", by="agent")
    assert "age_group__rank" not in work.tier2(work.head()).columns  # nothing before approval
    review = work.approve(made["step"].id, "binh")
    head = work.head()
    assert review.step.state == "approved" and review.step.locality["local"] is True
    clean = work.tier2(head)
    assert "age_group" in clean.columns
    assert (clean["age_group"] == work.frame["age_group"]).all()
    ranks = clean.groupby("age_group")["age_group__rank"].first()
    assert (ranks["new"], ranks["mid"], ranks["old"]) == (1, 2, 3)
    assert clean.loc[clean["age_group"] == "unknown", "age_group__outside"].all()
    assert frame_sha256(clean) == head.tier2_sha256
    rebuild = next(c for c in verify(work, head).conditions if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_sha256"] == head.tier2_sha256
    assert any(isinstance(v, CleanVersion) for v in work.record.items(CleanVersion))


# ---- candidates and the coverage card -----------------------------------------------------------


def test_candidates_are_found_and_the_card_lists_structured_text(work):
    found = {f.columns[0]: f for f in work.findings() if f.kind == "structured_text_candidate"}
    assert {"price", "share", "weight", "band", "tenure", "tags", "age_group"} <= set(found)
    assert "x" not in found and "y" not in found
    weight = found["weight"]
    assert weight.status == "unknown" and weight.statistics.get("skill") == "structured-text"
    # the publication rule: a level held by fewer than min_cell rows is a count, not a name
    assert all(n >= work.p.min_cell for n in weight.counts["levels"].values())
    assert "kind" not in weight.statistics  # no structure is concluded
    assert "structured_text" in CATALOGUE
    entry = next(e for e in work.coverage().entries if e["kind"] == "structured_text")
    assert entry["state"] == "checked"


def test_no_model_ban_remains_in_the_packages():
    root = Path(__file__).resolve().parents[3]
    ban = "a model may not " + "give one"  # split, so this file does not say it either
    found = [p for d in ("packages", "stages") for p in (root / d).rglob("*.py")
             if ".venv" not in p.parts and ban in p.read_text("utf-8")]  # fmt: skip
    assert found == []


def test_map_once_reads_each_value_as_series_map_does():
    from logos_dataset.steps import cell_key
    from logos_dataset.structured_text import map_once

    columns = [
        pd.Series([" a", "b", None, " a", pd.NA], dtype=object),
        pd.Series([1, True, 1.0, "1", None], dtype=object),  # 1, True and 1.0: one hash
        pd.Series([999.0, 1.5, float("nan"), 999.0]),
        pd.Series(["x", None, "x"], dtype="string"),
    ]

    def read(keys):  # a missing key is None or nan: both read as missing
        return [None if pd.isna(k) else k for k in keys]

    for column in columns:
        assert read(map_once(column, cell_key)) == read(column.map(cell_key))
