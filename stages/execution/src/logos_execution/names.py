"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import (
    EVIDENCE_RECORDS,
    EXECUTION_RESEARCH_TREE,
    EXECUTION_RESULTS,
    EXPERIMENT_DESIGN_EXP_PLAN,
    PLATFORM_DATASET,
    STAGE_STORY,
)
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
    LiteratureBase,
    Lock,
)

ENGINE_KEY = "execution"

#: The inputs of a run: the three hand-off objects and the dataset files the Platform holds.
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
PLAN = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK = HANDOFF_SCHEMAS[Lock]
DATASET_FILE = PLATFORM_DATASET
#: The previous stage's primary artifact. The Platform sends a stage's primary to the next engine
#: and refuses the hand-over unless that engine accepts it; this stage does not read it.
EXP_PLAN = EXPERIMENT_DESIGN_EXP_PLAN
#: The literature base of the hypothesis stage, when the Platform sends it: the interpretation
#: sets each main result against the evidence cards on its pair. The stage runs without it.
LITERATURE = HANDOFF_SCHEMAS[LiteratureBase]
#: The hypothesis set of the hypothesis stage, when the Platform sends it: the result package
#: states each hypothesis with its basis and rivals. The stage runs without it.
HYPOTHESIS_SET = HANDOFF_SCHEMAS[HypothesisSet]

#: The research tree of an explore round. The round it ends sends the findings back to the design
#: stage; the Platform hands this file to the confirm round, which states it in its bundle.
TREE = EXECUTION_RESEARCH_TREE

BUNDLE = HANDOFF_SCHEMAS[EvidenceBundle]
RECORDS = EVIDENCE_RECORDS
RESULTS = EXECUTION_RESULTS
STORY = STAGE_STORY

#: The bundle is the primary artifact; the Platform and the PI read ``records.json`` by its schema.
BUNDLE_FILE = "evidence_bundle.json"
RECORDS_FILE = "records.json"
RESULTS_FILE = "results.md"
#: The finding of each hypothesis on one page a researcher reads in two minutes.
FINDING = f"{ENGINE_KEY}.finding_markdown/v1"
FINDING_FILE = "finding.md"
STORY_FILE = "story.json"
#: The trace of the agent's session (``logos_engine.agent_trace``): the result package lists it
#: and its provenance points at it, so it is written before the package.
TRACE_FILE = "execution_trace.json"
TRACE = f"{ENGINE_KEY}.session_trace/v1"

#: The parts of the split a program or a procedure runs on.
CONFIRMATION = "confirmation"
RESERVE = "reserve"
