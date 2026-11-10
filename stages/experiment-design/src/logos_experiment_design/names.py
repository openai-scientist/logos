"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    HYPOTHESIS_HYPOTHESES,
    STAGE_STORY,
)
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    HypothesisSet,
    Lock,
)

ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]

#: The schemas of the two inputs.
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
HYPOTHESIS_SET = HANDOFF_SCHEMAS[HypothesisSet]
#: The previous stage's primary artifact. The Platform sends a stage's primary to the next engine
#: and refuses the hand-over unless that engine accepts it; this stage reads only the two above.
HYPOTHESES = HYPOTHESIS_HYPOTHESES

EXP_PLAN = EXPERIMENT_DESIGN_EXP_PLAN
EXPERIMENT_INDEX = EXPERIMENT_DESIGN_EXPERIMENT_INDEX
ANALYSIS_PLAN = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK = HANDOFF_SCHEMAS[Lock]
SAP = f"{ENGINE_KEY}.sap/v1"
PREREGISTRATION = f"{ENGINE_KEY}.preregistration/v1"
REHEARSAL = f"{ENGINE_KEY}.rehearsal/v1"
RELEASE_LOG = f"{ENGINE_KEY}.release_log/v1"
STORY = STAGE_STORY
DESIGN_DIAGNOSIS = f"{ENGINE_KEY}.design_diagnosis/v1"

#: Files published for the schemas above. ``exp_plan.md`` is the primary artifact: the statistical
#: analysis plan, rendered from the plan object.
EXP_PLAN_FILE = "exp_plan.md"
EXPERIMENT_INDEX_FILE = "experiment_index.json"
ANALYSIS_PLAN_FILE = "analysis_plan.json"
LOCK_FILE = "lock.json"
SAP_FILE = "sap.md"
PREREGISTRATION_FILE = "preregistration.md"
REHEARSAL_FILE = "rehearsal.json"
RELEASE_LOG_FILE = "release_log.json"
DESIGN_DIAGNOSIS_FILE = "design_diagnosis.json"
STORY_FILE = "story.json"
