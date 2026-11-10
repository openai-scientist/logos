"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import EVIDENCE_RECORDS, EXECUTION_RESULTS, PLATFORM_DATASET
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Lock,
)

ENGINE_KEY = "execution"

#: The inputs of a run: the three hand-off objects and the dataset files the Platform holds.
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
PLAN = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK = HANDOFF_SCHEMAS[Lock]
DATASET_FILE = PLATFORM_DATASET

BUNDLE = HANDOFF_SCHEMAS[EvidenceBundle]
RECORDS = EVIDENCE_RECORDS
RESULTS = EXECUTION_RESULTS

#: The bundle is the primary artifact; the Platform and the PI read ``records.json`` by its schema.
BUNDLE_FILE = "evidence_bundle.json"
RECORDS_FILE = "records.json"
RESULTS_FILE = "results.md"

#: The parts of the split a program or a procedure runs on.
CONFIRMATION = "confirmation"
EXPLORATION = "exploration"
RESERVE = "reserve"
