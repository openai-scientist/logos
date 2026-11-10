"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE, STAGE_STORY

ENGINE_KEY = HYPOTHESIS_HYPOTHESES.split(".")[0]

HYPOTHESES = HYPOTHESIS_HYPOTHESES
EVIDENCE = HYPOTHESIS_EVIDENCE
STORY = STAGE_STORY

#: Files published for the schemas above.
HYPOTHESES_FILE = "hypotheses.json"
EVIDENCE_FILE = "evidence.json"
STORY_FILE = "story.json"
