"""Pack content must compose into usable methodology and registered tools."""

import pytest

from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack


@pytest.mark.parametrize("domain", [None, "ml", "se"])
def test_supported_profiles_keep_common_scientific_rubric(domain):
    pack = load_pack(Profile(domain=domain))
    assert not pack.notes
    assert {item.category for item in pack.rubric} >= {
        "leakage",
        "baseline",
        "control",
        "statistics",
        "reproducibility",
    }
    assert pack.min_benchmarks == 1 and pack.min_baselines == 2
    assert {"independent_pooled_t", "cluster_equal_size_t"} <= pack.calculators
    if domain:
        assert {"design", "methodologist", "skeptic"} <= pack.role_addenda.keys()


def test_pack_validators_are_registered():
    from logos_experiment_design.packs import validators

    for domain in (None, "ml", "se"):
        assert set(load_pack(Profile(domain=domain)).validators) <= validators.VALIDATORS.keys()


def test_pack_calculators_are_registered():
    from logos_experiment_design.science import registry

    for domain in (None, "ml", "se"):
        assert load_pack(Profile(domain=domain)).calculators <= registry.CALCULATORS.keys()
