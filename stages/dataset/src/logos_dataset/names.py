"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot

ENGINE_KEY = DATASET_DATA_CARD.split(".")[0]

DATA_CARD = DATASET_DATA_CARD
BRIEF = DATASET_BRIEF
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
DATA_CARD_MARKDOWN = f"{ENGINE_KEY}.data_card_markdown/v1"
BRIEF_MARKDOWN = f"{ENGINE_KEY}.brief_markdown/v1"

#: Files published for the schemas above. The data card is the hand-off: the runner and the later
#: stages read it.
DATA_CARD_FILE = "data_card.json"
DATA_CARD_MARKDOWN_FILE = "data_card.md"
SNAPSHOT_FILE = "dataset_snapshot.json"
BRIEF_FILE = "brief.json"
BRIEF_MARKDOWN_FILE = "brief.md"
