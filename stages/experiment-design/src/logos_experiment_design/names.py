"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    HYPOTHESIS_HYPOTHESES,
    STAGE_STORY,
)
from logos_contract.artifacts.writing_bank import (  # noqa: F401
    PLATFORM_WRITING_BANK_FRAME as BANK_FRAME,
)
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    HypothesisSet,
    Lock,
)
from logos_contract.tree import RESEARCH_TREE  # noqa: F401

ENGINE_KEY = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]

#: The schemas of the two inputs.
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
HYPOTHESIS_SET = HANDOFF_SCHEMAS[HypothesisSet]
#: The previous stage's primary artifact. The Platform sends a stage's primary to the next engine
#: and refuses the hand-over unless that engine accepts it; this stage reads only the two above.
HYPOTHESES = HYPOTHESIS_HYPOTHESES
#: ``RESEARCH_TREE`` (imported above) is the execution stage's experiment tree, which the Platform
#: may send back with the chosen findings; only the count of directions tried is read from it.

EXP_PLAN = EXPERIMENT_DESIGN_EXP_PLAN
EXPERIMENT_INDEX = EXPERIMENT_DESIGN_EXPERIMENT_INDEX
ANALYSIS_PLAN = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK = HANDOFF_SCHEMAS[Lock]
STORY = STAGE_STORY

#: Files published for the schemas above. ``exp_plan.md`` is the primary artifact: the statistical
#: analysis plan, rendered from the plan object.
EXP_PLAN_FILE = "exp_plan.md"
EXPERIMENT_INDEX_FILE = "experiment_index.json"
ANALYSIS_PLAN_FILE = "analysis_plan.json"
LOCK_FILE = "lock.json"
STORY_FILE = "story.json"
