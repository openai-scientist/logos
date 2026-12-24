"""A builder of program rows for the analysis tests."""

from logos_contract.artifacts import IndexedExperiment


def experiment(experiment_id: str = "E1", **changes) -> IndexedExperiment:
    fields = {
        "experiment_id": experiment_id,
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "## E1",
        "role": "primary",
        "family": "mean_difference",
        "outcome": ["y"],
        "exposure": ["group"],
        "reference_level": "a",
        "rows": "confirmation",
    }
    return IndexedExperiment(**(fields | changes))
