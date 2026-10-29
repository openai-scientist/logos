import numpy as np
from scipy import stats

from logos_oversight.ledger import claim_ledger, e_products, ledger_lines

KAPPA = 0.5


def _e(p):
    return KAPPA * np.power(p, KAPPA - 1)


def _record(record_id, key, e, rows="confirmatory", snapshot="s1"):
    return {
        "record_id": record_id,
        "claim_key": key,
        "e_value": e,
        "evidence_rows": rows,
        "snapshot_sha256": snapshot,
    }


def test_the_product_runs_across_rounds_and_skips_records_without_an_e_value():
    records = [
        _record("r1/a", "x|y|up", 4.0),
        _record("r2/a", "x|y|up", 6.0, snapshot="s2"),
        _record("r2/b", "x|y|up", None, rows="reserve"),
        {"record_id": "r1/old"},
        _record("r1/d", "x|z|down", 2.0),
    ]
    got = e_products(records, 0.05)
    assert got == {"x|y|up": (24.0, True), "x|z|down": (2.0, False)}
    assert "e-value x|y|up: product 24, promoted" in ledger_lines(records)


def test_a_claim_with_several_keys_reports_the_smallest_product():
    records = [
        _record("r1/a", "k1", 30.0),
        _record("r1/b", "k2", 3.0),
        _record("r2/b", "k2", 2.0, snapshot="s2"),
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


def test_confirmatory_and_reserve_rows_of_one_snapshot_multiply():
    records = [_record("r1/a", "k", 3.0), _record("r1/c", "k", 4.0, rows="reserve")]
    assert e_products(records) == {"k": (12.0, False)}


def test_a_replicated_candidate_multiplies_its_reserve_and_validation_evidence():
    records = [
        _record("r1/C3", "k", 5.0, rows="reserve"),
        _record("r1/C3-validation", "k", 3.5, rows="validation:" + "v" * 64),
    ]
    assert e_products(records) == {"k": (17.5, False)}


def test_a_validation_source_counts_once_across_snapshots():
    rows = "validation:" + "v" * 64
    records = [
        _record("r1/v", "k", 5.0, rows=rows, snapshot="s1"),
        _record("r2/v", "k", 7.0, rows=rows, snapshot="s2"),
    ]
    assert e_products(records) == {"k": (5.0, False)}


def test_rows_without_an_e_value_change_nothing_and_a_record_with_both_does():
    base = [_record("r1/a", "k", 3.0)]
    no_value = _record("r1/c", "k", None, rows="reserve")
    with_value = _record("r1/c", "k", 4.0, rows="reserve")
    assert e_products([*base, no_value]) == e_products(base) == {"k": (3.0, False)}
    assert e_products([*base, with_value]) == {"k": (12.0, False)}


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
