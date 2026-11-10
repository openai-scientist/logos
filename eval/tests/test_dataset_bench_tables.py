"""The generated tables of the dataset bench hold what their truth says."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_eval.dataset_bench.tables import (
    AI,
    CLEAN,
    CONTROLS,
    DEFECTS,
    DOMAINS,
    LEVELS,
    ML,
    SE,
    TableSpec,
    build,
    catalogue,
)

ALL_KINDS = (*DEFECTS, *CONTROLS)


def _table(kind: str, level: str, domain: str = "se", seed: int = 0):
    return build(TableSpec(domain, kind, level, seed))


def test_one_specification_gives_one_table():
    first, second = _table("ceiling", "clear"), _table("ceiling", "clear")
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.truth == second.truth
    assert not first.frame.equals(_table("ceiling", "clear", seed=1).frame)


def test_the_catalogue_has_every_kind_at_every_level_and_clean_tables_of_each_field():
    specs = catalogue(seeds=3)
    for kind in ALL_KINDS:
        for level in LEVELS:
            assert sum(s.kind == kind and s.level == level for s in specs) == 3
    for domain in DOMAINS:
        assert sum(s.kind == CLEAN and s.domain == domain.name for s in specs) == 3
    assert len({s.table_id for s in specs}) == len(specs)


def test_the_fields_differ_in_every_column_name_but_share_the_skeleton():
    assert len({SE.outcome, AI.outcome, ML.outcome}) == 3
    tables = [_table(CLEAN, CLEAN, d.name) for d in DOMAINS]
    assert len({tuple(sorted(t.truth.columns)) for t in tables}) == 3
    roles = [sorted(c.role for c in t.truth.columns.values()) for t in tables]
    assert roles[0] == roles[1] == roles[2]


@pytest.mark.parametrize("domain", [d.name for d in DOMAINS])
def test_the_truth_names_every_column_and_orders_the_causal_chain(domain):
    table = _table(CLEAN, CLEAN, domain)
    columns = table.truth.columns
    assert set(columns) == set(table.frame.columns)
    tier = {c.role: c.tier for c in columns.values()}
    assert tier["confounder"] < tier["exposure"] < tier["mediator"] < tier["outcome"]
    assert tier["collider"] > tier["exposure"] and tier["after_outcome"] > tier["outcome"]
    assert tier["key"] is None
    assert table.truth.plants == ()


def test_a_clean_table_runs_the_causal_chain_the_truth_states():
    d, frame = SE, _table(CLEAN, CLEAN).frame
    exposed = (frame[d.exposure] == "Yes").astype(float)
    assert exposed.corr(frame[d.mediator]) > 0.2
    assert frame[d.mediator].corr(frame[d.outcome]) > 0.2
    assert frame[d.outcome].corr(frame[d.collider]) > 0.4
    assert exposed.corr(frame[d.collider]) > 0.2
    assert 0.4 < frame[d.outcome].corr(frame[d.after_outcome]) < 0.9


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_every_plant_names_real_columns_and_changes_the_table(kind):
    table = _table(kind, "clear")
    clean = _table(CLEAN, CLEAN).frame
    plant = table.truth.plants[0]
    assert plant.kind == kind and plant.level == "clear"
    assert set(plant.columns) <= set(table.frame.columns)
    assert set(table.frame.columns) == set(table.truth.columns)
    shared = sorted(set(clean.columns) & set(table.frame.columns))
    assert len(table.frame) == len(clean) and len(shared) >= len(clean.columns)


def test_only_the_own_value_missingness_is_invisible_and_only_positivity_needs_a_question():
    invisible = [k for k in ALL_KINDS if not _table(k, "clear").truth.plants[0].visible]
    question = [k for k in ALL_KINDS if _table(k, "clear").truth.plants[0].needs_question]
    assert invisible == ["missing_not_at_random"]
    assert question == ["positivity"]


def _strength(kind: str, level: str) -> float:
    """How strong the planted defect is, measured on the table itself."""
    d = SE
    frame = _table(kind, level).frame
    n = len(frame)
    if kind == "missing_by_continuous":
        gone = frame[d.trait].isna()
        return float(gone[frame[d.driver] > frame[d.driver].median()].mean()) - float(
            gone[frame[d.driver] <= frame[d.driver].median()].mean()
        )
    if kind == "missing_by_group":
        shares = frame[d.trait].isna().groupby(frame[d.group]).mean()
        return float(shares.max() - shares.min())
    if kind == "ceiling":
        return float((frame[d.index] == 100).mean())
    if kind == "zero_inflation":
        return float((frame[d.count] == 0).mean())
    if kind == "rounding":
        return float((frame[d.noise] % 5 == 0).mean())
    if kind == "rare_event":
        return 1 - float((frame[d.flag] == "Yes").mean())
    if kind == "sparse_level":
        counts = frame[d.category].value_counts()
        return -float(counts[counts.index.str.startswith("Niche")].mean())
    if kind == "unrepeated_cluster":
        return float(frame.groupby(d.cluster)[d.trait].mean().var() / frame[d.trait].var())
    if kind == "drift":
        half = n // 2
        spread = frame[d.driver].std()
        return float(
            frame[d.driver].iloc[half:].mean() - frame[d.driver].iloc[:half].mean()
        ) / float(spread)
    if kind == "linear_combination":
        fitted = frame[d.driver] + 2 * frame[d.trait]
        return float(fitted.corr(frame[d.composite]))
    if kind == "positivity":
        inside = frame[frame[d.group] == d.group_levels[0]]
        return 1 - float((inside[d.exposure] == "Yes").mean())
    if kind == "skip_logic":
        # the share of the filled cells of the open groups: the lower, the subtler the gate
        open_rows = frame[~frame[d.group].isin(d.group_levels[:2])]
        return float(open_rows[d.trait].notna().mean())
    if kind == "selective_break_off":
        return float(frame[d.outcome].isna().mean())
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "missing_by_continuous",
        "missing_by_group",
        "ceiling",
        "zero_inflation",
        "rounding",
        "rare_event",
        "sparse_level",
        "unrepeated_cluster",
        "drift",
        "linear_combination",
        "positivity",
        "selective_break_off",
    ],
)
def test_the_levels_of_a_defect_go_from_clear_to_subtle(kind):
    clear, moderate, subtle = (_strength(kind, level) for level in LEVELS)
    assert clear > moderate > subtle


def test_a_skip_logic_table_has_no_value_at_its_closed_levels_and_a_gap_elsewhere_when_subtle():
    d = SE
    for level, closed_levels, blank in (
        ("clear", 2, 0.0),
        ("moderate", 1, 0.25),
        ("subtle", 1, 0.4),
    ):
        frame = _table("skip_logic", level).frame
        closed = frame[d.group].isin(d.group_levels[:closed_levels])
        assert frame.loc[closed, d.trait].isna().all()
        assert frame.loc[~closed, d.trait].isna().mean() == pytest.approx(blank, abs=0.04)


def test_a_selective_break_off_leaves_every_late_column_empty_on_the_same_rows():
    d = SE
    frame = _table("selective_break_off", "clear").frame
    late = [d.outcome, d.collider, d.index, d.week]
    stopped = frame[d.outcome].isna()
    assert all(frame[c].isna().equals(stopped) for c in late)
    # selective: 80% of the rows of the two groups stop and 5% of the others, so about nine in ten
    # of the rows that stop sit in those two groups
    assert frame.loc[stopped, d.group].isin(d.group_levels[:2]).mean() == pytest.approx(
        0.92, abs=0.03
    )
    assert frame.loc[:, [d.key, d.group, d.trait]].notna().all().all()  # the early part is whole


def test_the_negative_control_blanks_the_trait_at_random_and_plants_nothing():
    d = SE
    table = _table("random_blanks", "clear")
    assert table.truth.plants[0].columns == ()
    gone = table.frame[d.trait].isna()
    assert gone.mean() == pytest.approx(0.35, abs=0.01)
    assert abs(gone.groupby(table.frame[d.group]).mean() - 0.35).max() < 0.06  # no group behind it
    assert "random_blanks" not in {s.kind for s in catalogue(seeds=1)}


def test_the_own_value_missingness_leaves_the_high_values_out():
    d = SE
    complete = _table(CLEAN, CLEAN).frame[d.trait]
    observed = _table("missing_not_at_random", "clear").frame[d.trait].dropna()
    assert observed.mean() < complete.mean() - 3


def test_the_clear_ceiling_holds_the_share_it_plants_and_the_clean_column_has_none():
    assert _table("ceiling", "clear").frame[SE.index].eq(100).mean() == pytest.approx(0.4, abs=0.02)
    assert _table(CLEAN, CLEAN).frame[SE.index].eq(100).mean() < 0.01


def test_an_exact_combination_is_exact_only_at_the_clear_level():
    d = SE
    frame = _table("linear_combination", "clear").frame
    assert np.allclose(frame[d.composite], frame[d.driver] + 2 * frame[d.trait], atol=1e-3)
    moderate = _table("linear_combination", "moderate").frame
    assert not np.allclose(moderate[d.composite], moderate[d.driver] + 2 * moderate[d.trait])


def test_a_group_with_no_exposed_row_exists_at_the_clear_level_of_positivity():
    d = SE
    frame = _table("positivity", "clear").frame
    assert (frame[d.exposure] == "Yes").groupby(frame[d.group]).mean()[d.group_levels[0]] == 0
    others = frame[frame[d.group] != d.group_levels[0]]
    assert (others[d.exposure] == "Yes").mean() > 0.2


def test_every_duplicate_differs_from_its_source_only_in_the_key():
    d = SE
    frame = _table("duplicate_rows", "clear").frame
    others = [c for c in frame.columns if c != d.key]
    assert frame.duplicated(subset=others).mean() == pytest.approx(0.1, abs=0.01)
    assert not frame[d.key].duplicated().any()


def test_extreme_values_differ_so_that_they_do_not_read_as_one_shared_code():
    values = _table("extreme_values", "clear").frame[SE.noise]
    far = values[values > 300]
    assert len(far) == 20
    assert far.value_counts().max() < 5
    assert far.max() - far.min() > 100


def test_a_table_holds_no_word_of_its_answer():
    table = _table("near_copy", "clear")
    named = " ".join(table.frame.columns).lower()
    for word in ("mediator", "collider", "confounder", "planted", "leak"):
        assert word not in named
    assert table.csv().startswith(b"repo_id,")
