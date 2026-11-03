import numpy as np
from scipy import stats

from logos_oversight.ledger import (
    ALPHA,
    _label,
    claim_entry,
    e_bh,
    ledger_groups,
    ledger_lines,
)

KAPPA = 0.5


def e_products(records, alpha=ALPHA):
    return {
        _label(group): (entry.product, entry.promoted)
        for group, entry in ledger_groups(records, alpha).items()
        if entry.factors
    }


def claim_ledger(cited, records, alpha=ALPHA, unreadable=0):
    entry = claim_entry(cited, records, alpha, unreadable)
    return (None, False) if entry is None else (entry.product, entry.promoted)


def _e(p):
    return KAPPA * np.power(p, KAPPA - 1)


def _record(record_id, key, e, rows="confirmatory:d1"):
    return {"record_id": record_id, "claim_key": key, "e_value": e, "evidence_rows": rows}


def test_the_product_runs_across_rounds_and_skips_records_without_an_e_value():
    records = [
        _record("r1/a", "x|y|up", 4.0),
        _record("r2/a", "x|y|up", 6.0, rows="confirmatory:d2"),
        _record("r2/b", "x|y|up", None, rows="reserve:d2"),
        {"record_id": "r1/old"},
        _record("r1/d", "x|z|down", 2.0),
    ]
    got = e_products(records, 0.05)
    assert got == {"x|y|up": (24.0, True), "x|z|down": (2.0, False)}
    assert "e-value x|y|up: product 24, promoted, no e-BH discovery" in ledger_lines(records)


def test_a_claim_with_several_keys_reports_the_smallest_product():
    records = [
        _record("r1/a", "k1", 30.0),
        _record("r1/b", "k2", 3.0),
        _record("r2/b", "k2", 2.0, rows="confirmatory:d2"),
    ]
    assert claim_ledger(["r1/a", "r1/b"], records) == (6.0, False)
    assert claim_ledger(["r1/a"], records) == (30.0, True)
    assert claim_ledger(["unknown"], records) == (None, False)


def test_a_validation_record_changes_the_product():
    records = [_record("r1/a", "k", 4.0), _record("r1/v", "k", 5.0, rows="validation:" + "v" * 64)]
    assert e_products(records) == {"k": (20.0, True)}
    assert e_products(records[:1]) == {"k": (4.0, False)}


def test_the_same_rows_count_once_and_the_first_record_is_kept():
    first = _record("run-1/a", "k", 3.0)
    again = _record("run-2/a", "k", 50.0)
    assert e_products([first, again]) == {"k": (3.0, False)}
    assert e_products([again, first]) == {"k": (50.0, True)}


def test_two_snapshots_of_one_split_count_once():
    # A new snapshot of the same file has the same split digest, so the same rows.
    # The two snapshots differ in their hash (an edited dictionary meaning) but not in their rows.
    records = [
        {**_record("r1/a", "k", 4.0, rows="confirmatory:" + "d" * 64), "snapshot_sha256": "s1"},
        {**_record("r2/a", "k", 6.0, rows="confirmatory:" + "d" * 64), "snapshot_sha256": "s2"},
    ]
    assert e_products(records) == {"k": (4.0, False)}


def test_confirmatory_and_reserve_rows_of_one_split_multiply():
    records = [_record("r1/a", "k", 3.0), _record("r1/c", "k", 4.0, rows="reserve:d1")]
    assert e_products(records) == {"k": (12.0, False)}


def test_a_replicated_candidate_multiplies_its_reserve_and_validation_evidence():
    records = [
        _record("r1/C3", "k", 5.0, rows="reserve:d1"),
        _record("r1/C3-validation", "k", 3.5, rows="validation:" + "v" * 64),
    ]
    assert e_products(records) == {"k": (17.5, False)}


def test_a_validation_source_counts_once_across_runs():
    rows = "validation:" + "v" * 64
    records = [_record("r1/v", "k", 5.0, rows=rows), _record("r2/v", "k", 7.0, rows=rows)]
    assert e_products(records) == {"k": (5.0, False)}


def test_a_later_run_on_rows_a_first_run_used_is_skipped_whatever_its_claim_key():
    first = _record("r1/a", "k", 3.0)
    new_key_same_rows = _record("r2/sub", "sub", 40.0)
    new_key_new_rows = _record("r2/sub2", "sub2", 40.0, rows="confirmatory:d2")
    same_key_new_rows = _record("r2/a", "k", 5.0, rows="confirmatory:d2")
    assert e_products([first, new_key_same_rows]) == {"k": (3.0, False)}
    assert e_products([first, new_key_new_rows]) == {"k": (3.0, False), "sub2": (40.0, True)}
    assert e_products([first, same_key_new_rows]) == {"k": (15.0, False)}


def test_a_claim_key_tested_twice_in_the_owning_run_keeps_the_first_record():
    records = [_record("r1/a", "k", 3.0), _record("r1/b", "k", 50.0), _record("r1/c", "j", 2.0)]
    assert e_products(records) == {"k": (3.0, False), "j": (2.0, False)}


def test_unreadable_artifacts_make_the_ledger_incomplete_and_promote_nothing():
    records = [_record("r1/a", "k", 30.0)]
    assert claim_ledger(["r1/a"], records) == (30.0, True)
    assert claim_ledger(["r1/a"], records, unreadable=2) == (None, False)
    (line,) = ledger_lines(records, unreadable=2)
    assert "incomplete" in line and "2 records artifact" in line
    assert "promoted" not in line.replace("no claim is promoted", "")
    assert ledger_lines(records)[0] == "e-value k: product 30, promoted, e-BH discovery"


def test_rows_without_an_e_value_change_nothing_and_a_record_with_both_does():
    base = [_record("r1/a", "k", 3.0)]
    no_value = _record("r1/c", "k", None, rows="reserve:d1")
    with_value = _record("r1/c", "k", 4.0, rows="reserve:d1")
    assert e_products([*base, no_value]) == e_products(base) == {"k": (3.0, False)}
    assert e_products([*base, with_value]) == {"k": (12.0, False)}


def test_a_run_whose_only_record_has_no_e_value_still_owns_its_rows():
    owner = _record("r1/a", "k", None)
    later = _record("r2/a", "k", 40.0)
    assert e_products([owner, later]) == {}
    assert e_products([later]) == {"k": (40.0, True)}  # positive control: it counts alone
    other_rows = _record("r2/b", "k", 40.0, rows="confirmatory:d2")
    assert e_products([owner, other_rows]) == {"k": (40.0, True)}


def test_the_owner_of_rows_with_a_record_of_another_claim_key_still_blocks_a_later_run():
    owner = _record("r1/a", "other", None)
    assert e_products([owner, _record("r2/a", "k", 40.0)]) == {}


def test_two_files_with_the_same_split_digest_do_not_share_rows():
    a = _record("r1/a", "k", 3.0, rows="confirmatory:" + "a" * 64 + ":none")
    b = _record("r2/a", "k", 5.0, rows="confirmatory:" + "b" * 64 + ":none")
    assert e_products([a, b]) == {"k": (15.0, False)}
    same_file = _record("r3/a", "k", 7.0, rows="confirmatory:" + "a" * 64 + ":none")
    assert e_products([a, b, same_file]) == {"k": (15.0, False)}


def test_a_later_run_that_splits_the_same_file_differently_counts_nothing():
    sha = "a" * 64
    first = _record("r1/a", "k", 3.0, rows=f"confirmatory:{sha}:split-1")
    resplit = _record("r2/a", "k", 40.0, rows=f"confirmatory:{sha}:split-2")
    reserve_resplit = _record("r2/c", "k", 40.0, rows=f"reserve:{sha}:split-2")
    assert e_products([first, resplit, reserve_resplit]) == {"k": (3.0, False)}
    assert e_products([resplit]) == {"k": (40.0, True)}  # positive control: it counts alone


def test_the_owning_run_multiplies_the_confirmatory_and_reserve_rows_of_its_split():
    sha = "a" * 64
    records = [
        _record("r1/a", "k", 3.0, rows=f"confirmatory:{sha}:s"),
        _record("r1/c", "k", 4.0, rows=f"reserve:{sha}:s"),
    ]
    assert e_products(records) == {"k": (12.0, False)}


def test_different_files_multiply_across_runs():
    a = _record("r1/a", "k", 3.0, rows="confirmatory:" + "a" * 64 + ":s")
    b = _record("r2/a", "k", 5.0, rows="confirmatory:" + "b" * 64 + ":s")
    assert e_products([a, b]) == {"k": (15.0, False)}


def test_a_product_of_huge_e_values_is_finite_and_promoted():
    records = [
        _record("r1/a", "k", 1e154, rows="confirmatory:" + "a" * 64 + ":s"),
        _record("r1/b", "k", 1e154, rows="reserve:" + "a" * 64 + ":s"),
        _record("r1/c", "k", 1e154, rows="validation:" + "v" * 64),
    ]
    ((product, promoted),) = e_products(records).values()
    assert np.isfinite(product) and promoted
    assert ledger_lines(records)[0] == (
        f"e-value k: product {product:.3g}, promoted, e-BH discovery"
    )
    assert claim_ledger(["r1/a"], records) == (product, True)


def test_a_value_without_a_colon_is_skipped_like_a_record_without_rows():
    legacy = _record("r1/a", "k", 100.0, rows="confirmatory")
    later = _record("r2/a", "k", 3.0, rows="confirmatory:d1")
    assert e_products([legacy]) == {}
    assert e_products([legacy, later]) == {"k": (3.0, False)}  # the legacy record owns nothing


def test_alpha_sets_the_promotion_level():
    records = [_record("r1/a", "k", 10.0)]
    assert e_products(records, 0.1) == {"k": (10.0, True)}
    assert e_products(records, 0.05) == {"k": (10.0, False)}


def test_no_null_claim_is_promoted_more_often_than_alpha_at_any_round():
    rng = np.random.default_rng(20261026)
    alpha, claims, rounds = 0.05, 2000, 10
    p = rng.uniform(0, 1, size=(claims, rounds))
    running = np.cumprod(_e(p), axis=1)
    share = (running >= 1 / alpha).mean(axis=0)
    ever = (running >= 1 / alpha).any(axis=1).mean()
    assert share.max() <= alpha
    assert ever <= alpha


def test_a_small_real_effect_is_promoted_often_enough_to_matter():
    rng = np.random.default_rng(7)
    alpha, claims, rounds, n, effect = 0.05, 2000, 10, 200, 0.2
    z = rng.normal(effect * np.sqrt(n / 2), 1, size=(claims, rounds))
    p = stats.norm.sf(z)
    promoted = (np.cumprod(_e(p), axis=1) >= 1 / alpha)[:, -1].mean()
    print(f"power at round {rounds} with a 0.2 SD effect, n=200 per arm: {promoted:.3f}")
    assert promoted > 0.5


def _scoped(record_id, key, e, scope, rows="confirmatory:d1"):
    return {**_record(record_id, key, e, rows), "claim_scope": scope}


def test_records_of_one_key_with_different_scopes_do_not_multiply():
    records = [
        _scoped("r1/a", "k", 4.0, "adults"),
        _scoped("r1/b", "k", 6.0, "children", rows="reserve:d1"),
    ]
    assert e_products(records) == {"k @adults": (4.0, False), "k @children": (6.0, False)}


def test_records_of_one_key_and_one_scope_multiply():
    records = [
        _scoped("r1/a", "k", 4.0, "adults"),
        _scoped("r1/b", "k", 6.0, "adults", rows="reserve:d1"),
    ]
    assert e_products(records) == {"k @adults": (24.0, True)}


def test_a_record_without_a_scope_stays_apart_from_scoped_records():
    records = [
        _scoped("r1/a", "k", 4.0, "adults"),
        _record("r1/b", "k", 6.0, rows="reserve:d1"),
    ]
    assert e_products(records) == {"k @adults": (4.0, False), "k": (6.0, False)}
    assert claim_ledger(["r1/b"], records) == (6.0, False)
    assert claim_ledger(["r1/a"], records) == (4.0, False)


def test_e_bh_matches_a_hand_computed_example_with_the_boundary_case():
    # K = 4, alpha = 1/4: the thresholds K / (k alpha) are 16, 8, 16/3 and 4.
    products = {"a": 16.0, "b": 8.0, "c": 5.0, "d": 1.0}
    assert e_bh(products, 0.25) == {"a", "b"}  # e_(1) = 16 and e_(2) = 8 sit on the boundary
    assert e_bh({**products, "b": 7.99}, 0.25) == {"a"}
    assert e_bh({**products, "a": 15.99, "b": 7.99}, 0.25) == set()
    assert e_bh({}, 0.25) == set()


def test_e_bh_rejects_up_to_the_largest_k_that_passes_even_when_an_earlier_k_fails():
    # e_(1) = 9 is below 16, but e_(2) = 8 reaches 8, so both of the two largest are rejected.
    assert e_bh({"a": 9.0, "b": 8.0, "c": 1.0, "d": 1.0}, 0.25) == {"a", "b"}


def test_k_counts_groups_below_one_and_groups_whose_records_have_no_e_value():
    strong = _record("r1/a", "strong", 45.0)
    weak = _record("r1/b", "weak", 0.5)
    skipped = _record("r1/c", "skipped", None)
    assert ledger_groups([strong])[("strong", None)].e_bh_discovery  # 45 >= 1 / 0.05
    both = ledger_groups([strong, weak])
    assert both[("strong", None)].e_bh_discovery  # 45 >= 2 / 0.05
    three = ledger_groups([strong, weak, skipped])
    assert three[("skipped", None)].product == 1.0 and three[("skipped", None)].factors == 0
    assert {entry.groups for entry in three.values()} == {3}
    assert not three[("strong", None)].e_bh_discovery  # 45 < 3 / 0.05
    assert "skipped" not in str(e_products([strong, weak, skipped]))
    entry = claim_entry(["r1/a"], [strong, weak, skipped])
    assert entry is not None and (entry.groups, entry.alpha) == (3, 0.05)


def test_a_group_with_only_skipped_records_has_no_claim_entry():
    assert claim_entry(["r1/a"], [_record("r1/a", "k", None)]) is None


def test_the_ledger_lines_say_what_e_bh_controls_and_over_how_many_groups():
    lines = ledger_lines([_record("r1/a", "k", 30.0), _record("r1/b", "j", None)])
    assert lines[0] == "e-value k: product 30, promoted, no e-BH discovery"
    assert "false discovery rate" in lines[-1] and "K = 2 groups" in lines[-1]
    assert "not a verdict" in lines[-1]


def test_e_bh_discovers_about_nothing_among_200_null_groups_and_finds_planted_effects():
    rng = np.random.default_rng(20261101)
    alpha, groups, replications = 0.05, 200, 1000
    discovering = 0
    for _ in range(replications):
        e = _e(rng.uniform(0, 1, size=groups))
        discovering += bool(e_bh(dict(enumerate(e)), alpha))
    # With only true nulls the false discovery rate is the chance of any discovery.
    tolerance = 3 * np.sqrt(alpha * (1 - alpha) / replications)
    assert discovering / replications <= alpha + tolerance
    # Positive control: ten planted large e-values among 190 nulls are all discovered.
    e = _e(rng.uniform(0, 1, size=groups))
    e[:10] = 1e6
    found = e_bh(dict(enumerate(e)), alpha)
    assert set(range(10)) <= found
