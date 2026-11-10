"""Each method contract agrees with its registry entry and with its R reference: the p kind, the
metric of the estimate, the names the diagnose returns (on independent rows and on rows paired
into units) and whether a design-based estimator exists."""

import contextlib
import dataclasses
import json
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import SURVEY_FAMILIES, AnalysisFamily, IndexedExperiment
from logos_contract.artifacts.hypothesis import Hypothesis

from logos_analysis.registry import (
    REGISTRY,
    SURVEY_REGISTRY,
    Analysis,
    NotComputedError,
    diagnose,
    estimate,
)
from logos_analysis.registry.contract import CONTRACTS, MethodContract

PACKAGE = Path(__file__).resolve().parents[2]


def _reference(contract: MethodContract) -> tuple[dict, pd.DataFrame]:
    script = PACKAGE / contract.reference
    expected = json.loads(script.with_suffix(".json").read_text())
    data = pd.read_csv(script.with_suffix(".csv"), dtype=str, keep_default_na=False)
    return expected, data


def _analyses(name: AnalysisFamily, contract: MethodContract) -> list[Analysis]:
    """Each scenario of the family in its reference, on independent rows and on rows paired into
    units."""
    expected, data = _reference(contract)
    found = []
    for scenario, spec in expected["specs"].items():
        if spec["family"] != name.value:
            continue
        block = data[data.scenario == scenario]
        columns = [spec["outcome"], spec["exposure"], *spec["covariates"]]
        frame = pd.DataFrame(
            {c: block[c].astype(float) if c in spec["numeric"] else block[c] for c in columns}
        ).reset_index(drop=True)
        row = IndexedExperiment(
            experiment_id="A1", type="analysis", hypothesis_ids=["H1"], datasets=["D1"],
            baselines=[], metrics=[], controls=[], plan_section="## A1", family=name,
            exposure=[spec["exposure"]], outcome=[spec["outcome"]],
            covariates=spec["covariates"], reference_level=spec.get("reference_level"),
            event_level=spec.get("event_level"),
        )  # fmt: skip
        levels = {c: list(order) for c, order in spec.get("levels", {}).items()}
        alone = Analysis(row=row, frame=frame, levels=levels, seed=1)
        paired = dataclasses.replace(alone, units=np.arange(len(frame)) // 2, unit_column="unit")
        found += [alone, paired]
    return found


def mismatches(name: AnalysisFamily, contract: MethodContract) -> list[str]:
    """The facts of ``contract`` that its registry entry or its R reference contradicts."""
    found = []
    if contract.p_kind != REGISTRY[name].p_kind:
        found.append(f"p_kind {contract.p_kind} but the registry has {REGISTRY[name].p_kind}")
    analyses = _analyses(name, contract)
    if not analyses:
        found.append(f"the reference {contract.reference} has no scenario of {name.value}")
    metrics, names = set(), set()
    for analysis in analyses:
        # a scenario the family cannot estimate (separation) still returns its diagnostics
        with contextlib.suppress(NotComputedError):
            metrics.add(estimate(analysis).metric)
        names |= {check.check for check in diagnose(analysis)}
    if metrics != {contract.metric}:
        found.append(f"metric {contract.metric} but the estimates give {sorted(metrics)}")
    if names != set(contract.diagnostics):
        found.append(f"diagnostics {contract.diagnostics} but the diagnose gives {sorted(names)}")
    survey = name in SURVEY_FAMILIES and name in SURVEY_REGISTRY
    if contract.survey != survey:
        found.append(f"survey {contract.survey} but a design-based estimator exists: {survey}")
    return found


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_each_contract_agrees_with_its_registry_entry_and_reference(name):
    assert mismatches(name, CONTRACTS[name]) == []


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_a_contract_with_another_p_kind_is_caught(name):
    contract = CONTRACTS[name]
    other = "exact" if contract.p_kind != "exact" else "symmetric"
    found = mismatches(name, dataclasses.replace(contract, p_kind=other))
    assert len(found) == 1
    assert found[0].startswith(f"p_kind {other}")


def test_a_contract_with_another_diagnostic_is_caught():
    name = AnalysisFamily.linear_regression
    contract = CONTRACTS[name]
    shorter = dataclasses.replace(contract, diagnostics=contract.diagnostics[:-1])
    assert [m.split(" ")[0] for m in mismatches(name, shorter)] == ["diagnostics"]


def test_every_contract_names_claim_types_a_hypothesis_can_have_and_a_version():
    claims = set(get_args(Hypothesis.model_fields["claim_type"].annotation))
    for contract in CONTRACTS.values():
        assert set(contract.claim_types) <= claims
        assert contract.version >= 1
