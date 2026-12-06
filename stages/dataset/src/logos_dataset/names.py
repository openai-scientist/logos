"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DATASET_DATA_SUGGESTIONS,
    STAGE_STORY,
)
from logos_contract.artifacts.discovery import DATASET_CANDIDATES
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot

ENGINE_KEY = DATASET_DATA_CARD.split(".")[0]

DATA_CARD = DATASET_DATA_CARD
BRIEF = DATASET_BRIEF
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
DATA_CARD_MARKDOWN = f"{ENGINE_KEY}.data_card_markdown/v1"
DATA_CARD_FLOW = f"{ENGINE_KEY}.data_card_flow/v1"
BRIEF_MARKDOWN = f"{ENGINE_KEY}.brief_markdown/v1"
STORY = STAGE_STORY
CANDIDATES = DATASET_CANDIDATES
CANDIDATES_MARKDOWN = f"{ENGINE_KEY}.candidates_markdown/v1"
DATA_SUGGESTIONS = DATASET_DATA_SUGGESTIONS
DATA_SUGGESTIONS_MARKDOWN = f"{ENGINE_KEY}.data_suggestions_markdown/v1"

#: Files published for the schemas above. The data card is the hand-off: the runner and the later
#: stages read it.
DATA_CARD_FILE = "data_card.json"
DATA_CARD_MARKDOWN_FILE = "data_card.md"
DATA_CARD_FLOW_FILE = "data_card_flow.svg"
SNAPSHOT_FILE = "dataset_snapshot.json"
STORY_FILE = "story.json"
BRIEF_FILE = "brief.json"
BRIEF_MARKDOWN_FILE = "brief.md"
CANDIDATES_FILE = "candidates.json"
CANDIDATES_MARKDOWN_FILE = "candidates.md"
DATA_SUGGESTIONS_FILE = "data_suggestions.json"
DATA_SUGGESTIONS_MARKDOWN_FILE = "data_suggestions.md"
