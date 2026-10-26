"""The execution engine: run the sealed analysis spec on the runner and judge each result by code.

    prepare -> code -> execute -> judge -> publish

``prepare`` checks the seal and builds the job request; ``code`` has a coding agent write, on a
synthetic copy, the analysis of each row the registry has no family for, calibrates it by code and
asks the Platform to seal it (it does nothing without such a row); ``execute`` queues the job,
with the sealed bundles, on the Platform and waits for the runner, trying again after a technical
failure; ``judge`` applies the verdict
rules and the Holm adjustment to the runner's numbers; ``publish`` writes ``run.json``,
``records.json`` and ``results.md``. The engine reads no data row and calls no model: every number
is the runner's, and the engine adds only the Holm adjustment and the rule comparisons. It opens
no gate.

Read this file to know what the engine does; the work of each step is in ``steps/``.
"""

from importlib import metadata

from logos_contract import EVIDENCE_RECORDS, HYPOTHESIS_HYPOTHESES, Phase
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXECUTION_RESULTS,
    EXECUTION_RUN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
)
from logos_engine import EngineSpec, Step

from logos_execution.settings import ExecutionSettings
from logos_execution.steps import code, execute, judge, prepare, publish

ENGINE_KEY = "execution"


def _version() -> str:
    try:
        return metadata.version("logos-execution")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def build_spec() -> EngineSpec:
    return EngineSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        steps=[
            Step(prepare.STEP, "Prepare", Phase.drafting, prepare.run),
            Step(code.STEP, "Code", Phase.drafting, code.run),
            Step(execute.STEP, "Execute", Phase.drafting, execute.run),
            Step(judge.STEP, "Judge", Phase.drafting, judge.run),
            Step(publish.STEP, "Publish", Phase.drafting, publish.run),
        ],
        primary_artifact=publish.RUN,
        output_schemas={
            publish.RUN: EXECUTION_RUN,
            publish.RESULTS: EXECUTION_RESULTS,
            publish.RECORDS: EVIDENCE_RECORDS,
        },
        input_schemas=[
            EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
            DATASET_DATA_CARD,
            HYPOTHESIS_HYPOTHESES,
        ],
        activity_types=[f"{ENGINE_KEY}.job_attempt"],
        settings_model=ExecutionSettings,
    )
