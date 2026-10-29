import pandas as pd
import pytest
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment

from logos_analysis.registry import REGISTRY, Analysis, NotComputedError, estimate
from logos_analysis.registry.core import P_KINDS
from logos_analysis.registry.core import family as register_family


def _analysis(family: str | None) -> Analysis:
    row = IndexedExperiment(
        experiment_id="A1", type="analysis", hypothesis_ids=["H1"], datasets=["D1"],
        baselines=[], metrics=[], controls=[], plan_section="## A1", family=family,
    )  # fmt: skip
    return Analysis(row=row, frame=pd.DataFrame(), levels={}, seed=1)


def test_a_row_without_a_registered_family_is_not_computed(monkeypatch):
    monkeypatch.delitem(REGISTRY, AnalysisFamily.pearson, raising=False)
    for family in (None, "pearson"):
        with pytest.raises(NotComputedError) as caught:
            estimate(_analysis(family))
        assert caught.value.reason == "unsupported"


def test_every_family_declares_how_its_p_value_is_computed():
    assert set(REGISTRY) == set(AnalysisFamily)
    assert all(entry.p_kind in P_KINDS for entry in REGISTRY.values())


def test_a_family_registered_without_a_p_kind_is_refused():
    with pytest.raises(TypeError):
        register_family(AnalysisFamily.pearson)(lambda analysis: None)
