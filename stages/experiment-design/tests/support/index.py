"""A valid experiment index and the plan it describes."""

import hashlib

from logos_experiment_design.publication.experiment_index import ExperimentIndex

PLAN = "## Experiment E1: Comparison\nProtocol.\n"
INDEX = {
    "plan_sha256": "model-supplied-hash-must-be-overridden",
    "experiments": [
        {
            "experiment_id": "E1",
            "type": "base",
            "hypothesis_ids": ["H1"],
            "datasets": [],
            "baselines": [],
            "metrics": ["accuracy"],
            "controls": [],
            "plan_section": "## Experiment E1: Comparison",
        }
    ],
}


def valid_index():
    return ExperimentIndex.model_validate(INDEX).model_copy(
        update={"plan_sha256": hashlib.sha256(PLAN.encode()).hexdigest()}
    )
