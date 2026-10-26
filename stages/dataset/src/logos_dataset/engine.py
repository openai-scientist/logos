"""The dataset engine: read the researcher's table, publish an SPSS-style data card and a brief.

    discover -> fetch -> ingest -> profile -> describe -> explore -> propose -> brief -> suggest
       |                                         |                                  |
   (discover)                                (describe)                          (propose)
                                  back edges, at most 2 passes each

``discover`` and ``fetch`` work only when the run has no dataset: ``discover`` searches public
repositories for candidates and ``fetch`` imports the chosen one through the Platform. With a
dataset both write nothing. ``ingest`` reads the file and its labels; ``profile`` computes every
number with code; ``describe`` lets a model fill what code could not settle (it sees the card,
never a data row);
``explore`` lets a Data Formulator analyst explore the exploration rows only (optional);
``propose`` writes research questions in exact variable names; ``brief`` records the chosen
question. Both do their work only when the intent is ``explore_dataset``; any other run publishes
the data card alone. ``suggest`` runs last, so an optional search can never stop ``propose`` or
``brief``: it searches public repositories for datasets that open another hypothesis direction
(a model turns the case problem and the card's title, unit and variable names and labels into
queries, so they leave the machine; never a value; the run's own dataset is left out; a failed
search leaves a gap). Gates (``light`` mode only; ``auto`` opens none):

    dataset_choice     after discover   question          pick a public dataset, search again with a
                                                          note, or none (only when discover found
                                                          candidates)
    data_card_review   after describe   artifact_review   approve, or comment and describe reruns
    question_choice    after propose    question          pick a question, or send back a note
                                                          (only when exploring)

Read this file to know what the engine does; the work of each step is in ``steps/``.
"""

from importlib import metadata

from logos_contract import PLATFORM_DATASET, GateKind, InteractionMode, Phase
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD, DATASET_DATA_SUGGESTIONS
from logos_contract.artifacts.discovery import DATASET_CANDIDATES
from logos_engine import EngineSpec, GateSpec, Step

from logos_dataset import gates
from logos_dataset.case import is_exploring
from logos_dataset.settings import DatasetSettings
from logos_dataset.steps import (
    brief,
    describe,
    discover,
    explore,
    fetch,
    ingest,
    profile,
    propose,
    suggest,
)

ENGINE_KEY = "dataset"
DATA_CARD_MARKDOWN = "dataset.data_card_markdown/v1"
BRIEF_MARKDOWN = "dataset.brief_markdown/v1"
EXPLORE_REPORT = "dataset.explore_report/v1"
CANDIDATES_MARKDOWN = "dataset.candidates_markdown/v1"
DATA_SUGGESTIONS_MARKDOWN = "dataset.data_suggestions_markdown/v1"
MAX_REVISIONS = 2  # passes through each back edge
SEARCH_REPEATS = DatasetSettings().discover_passes - 1  # the first search is not a repeat
LIGHT = frozenset({InteractionMode.light})


def _version() -> str:
    try:
        return metadata.version("logos-dataset")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def build_spec() -> EngineSpec:
    return EngineSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        steps=[
            Step(discover.STEP, "Find datasets", Phase.drafting, discover.run),
            Step(fetch.STEP, "Import dataset", Phase.drafting, fetch.run),
            Step("ingest", "Ingest", Phase.drafting, ingest.run),
            Step("profile", "Profile", Phase.drafting, profile.run),
            Step(describe.STEP, "Describe", Phase.drafting, describe.run),
            Step(explore.STEP, "Explore", Phase.drafting, explore.run),
            Step(propose.STEP, "Propose questions", Phase.drafting, propose.run),
            Step("brief", "Brief", Phase.drafting, brief.run),
            Step(suggest.STEP, "Suggest datasets", Phase.drafting, suggest.run),
        ],
        edges={
            discover.STEP: [discover.STEP],
            describe.STEP: [describe.STEP],
            propose.STEP: [propose.STEP],
        },
        max_loops={
            (discover.STEP, discover.STEP): SEARCH_REPEATS,
            (describe.STEP, describe.STEP): MAX_REVISIONS,
            (propose.STEP, propose.STEP): MAX_REVISIONS,
        },
        gates=[
            GateSpec(
                gates.GATE_DATASET,
                GateKind.question,
                discover.STEP,
                LIGHT,
                gates.dataset_payload,
                gates.dataset_apply,
                when=gates.dataset_needed,
            ),
            GateSpec(
                gates.GATE_CARD,
                GateKind.artifact_review,
                describe.STEP,
                LIGHT,
                gates.card_payload,
                gates.card_apply,
            ),
            GateSpec(
                gates.GATE_QUESTION,
                GateKind.question,
                propose.STEP,
                LIGHT,
                gates.question_payload,
                gates.question_apply,
                when=is_exploring,
            ),
        ],
        primary_artifact=profile.CARD,
        # Only the files below are published; table.parquet, the fetched file and dataset.json,
        # ingest.json, profile.json, describe.json, explore.json and questions.json are step
        # outputs the runner keeps but never uploads (explore.md holds the same report as text).
        # The last step publishes data_card.json again: the brief names its exact bytes. The brief
        # exists only when the intent is explore_dataset, so the card is the primary artifact.
        output_schemas={
            profile.CARD: DATASET_DATA_CARD,
            profile.CARD_MD: DATA_CARD_MARKDOWN,
            brief.BRIEF: DATASET_BRIEF,
            brief.BRIEF_MD: BRIEF_MARKDOWN,
            explore.EXPLORE_MD: EXPLORE_REPORT,
            discover.CANDIDATES: DATASET_CANDIDATES,
            discover.CANDIDATES_MD: CANDIDATES_MARKDOWN,
            suggest.DATA_SUGGESTIONS: DATASET_DATA_SUGGESTIONS,
            suggest.DATA_SUGGESTIONS_MD: DATA_SUGGESTIONS_MARKDOWN,
        },
        input_schemas=[PLATFORM_DATASET],
        activity_types=[
            f"{ENGINE_KEY}.assumption",
            f"{ENGINE_KEY}.step_retry",
            f"{ENGINE_KEY}.usage.assumed",
            f"{ENGINE_KEY}.ask_user",
            f"{ENGINE_KEY}.ask_user_answered",
        ],
        reuses_prior_run=True,
        settings_model=DatasetSettings,
    )
