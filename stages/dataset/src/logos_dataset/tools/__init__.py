"""The agent tools of the dataset engine and the action types it declares."""

from collections.abc import Mapping

from logos_engine.harness import HarnessTool

from logos_dataset.modes import AGENT_PROOF, TASK_MODE, TaskMode, explains_findings
from logos_dataset.tools.cleaning import (
    CONFIRM_RULE,
    PROPOSE_CHECK,
    RECORD_NO_RULE,
    RECORD_REQUIREMENT,
    REPLACE_CHECK,
    WRITE_RECIPE_STEP,
    cleaning_tools,
)
from logos_dataset.tools.design import SET_SURVEY_DESIGN, design_tools
from logos_dataset.tools.dictionary import (
    CONFIRM_KEY_MEANING,
    CONFIRM_SOURCE_ATTRIBUTES,
    DESCRIBE_COLUMNS,
    SET_DICTIONARY_ROW,
    SET_SOURCE_ATTRIBUTES,
    dictionary_tools,
)
from logos_dataset.tools.fitness import fitness_tools
from logos_dataset.tools.investigate import INVESTIGATE, RECORD_DISPOSITION, investigate_tools
from logos_dataset.tools.public import IMPORT_PUBLIC_DATA, SEARCH_PUBLIC_DATA, public_tools
from logos_dataset.tools.question import MAP_QUESTION, PROPOSE_QUESTIONS, question_tools
from logos_dataset.tools.reading import READ_DOCUMENT, reading_tools
from logos_dataset.tools.sensitive import CONFIRM_SENSITIVE, sensitive_tools
from logos_dataset.tools.sources import HARMONISE_PAIR, source_tools

ACTIONS = {
    a.name: a
    for a in (
        DESCRIBE_COLUMNS,
        SET_DICTIONARY_ROW,
        CONFIRM_KEY_MEANING,
        SET_SOURCE_ATTRIBUTES,
        CONFIRM_SOURCE_ATTRIBUTES,
        SET_SURVEY_DESIGN,
        CONFIRM_SENSITIVE,
        PROPOSE_CHECK,
        REPLACE_CHECK,
        RECORD_NO_RULE,
        RECORD_REQUIREMENT,
        CONFIRM_RULE,
        WRITE_RECIPE_STEP,
        PROPOSE_QUESTIONS,
        MAP_QUESTION,
        HARMONISE_PAIR,
        SEARCH_PUBLIC_DATA,
        IMPORT_PUBLIC_DATA,
        READ_DOCUMENT,
        INVESTIGATE,
        RECORD_DISPOSITION,
    )
}


def dataset_tools(
    modes: Mapping[str, TaskMode] = TASK_MODE, proof: Mapping[str, str] = AGENT_PROOF
) -> list[HarnessTool]:
    """The tools of the stage. The two that look into a finding join only when both tasks that
    use them run as an agent (``modes.mode_of``); at mode ``code`` the agent has neither."""
    return [
        *(investigate_tools() if explains_findings(modes, proof) else []),
        *dictionary_tools(),
        *design_tools(),
        *sensitive_tools(),
        *cleaning_tools(),
        *question_tools(),
        *source_tools(),
        *fitness_tools(),
        *public_tools(),
        *reading_tools(),
    ]
