"""The agent tools of the dataset engine and the action types it declares."""

from logos_engine.harness import HarnessTool

from logos_dataset.tools.blank_meaning import STATE_BLANK_MEANING, blank_meaning_tools
from logos_dataset.tools.card_lines import ADD_CARD_LINE, card_line_tools
from logos_dataset.tools.cleaning import (
    ANSWER_WORD,
    CONFIRM_RULE,
    PROPOSE_CHECK,
    RECORD_NO_RULE,
    RECORD_REQUIREMENT,
    REPLACE_CHECK,
    WRITE_RECIPE_STEP,
    cleaning_tools,
)
from logos_dataset.tools.confirm import (
    CONFIRM_CODES,
    CONFIRM_FLOOR,
    CONFIRM_PROVENANCE,
    CONFIRM_TIMING,
    confirm_tools,
)
from logos_dataset.tools.data_source import PROPOSE_DATA_SOURCE, data_source_tools
from logos_dataset.tools.design import SET_SURVEY_DESIGN, design_tools
from logos_dataset.tools.dictionary import (
    CONFIRM_KEY_MEANING,
    DESCRIBE_COLUMNS,
    SET_DICTIONARY_ROW,
    SET_SOURCE_ATTRIBUTES,
    dictionary_tools,
)
from logos_dataset.tools.fitness import fitness_tools
from logos_dataset.tools.gaps import EXPLAIN_FINDING, gap_tools
from logos_dataset.tools.kinds import UNDO_KIND_FIX, kind_tools
from logos_dataset.tools.label_groups import GROUP_LABELS, label_group_tools
from logos_dataset.tools.leads import RECORD_LEADS, SCAN_RELATIONS, lead_tools
from logos_dataset.tools.method_notes import QUOTE_METHOD, method_tools
from logos_dataset.tools.orders import ENCODE_ORDER, order_tools
from logos_dataset.tools.population import ASK_POPULATION, population_tools
from logos_dataset.tools.provenance import SET_PROVENANCE, provenance_tools
from logos_dataset.tools.public import IMPORT_PUBLIC_DATA, SEARCH_PUBLIC_DATA, public_tools
from logos_dataset.tools.question import MAP_QUESTION, PROPOSE_QUESTIONS, question_tools
from logos_dataset.tools.reading import READ_DOCUMENT, reading_tools
from logos_dataset.tools.roles import CONFIRM_ROLES, roles_tools
from logos_dataset.tools.sample import READ_SAMPLE, sample_tools
from logos_dataset.tools.sensitive import CONFIRM_SENSITIVE, sensitive_tools
from logos_dataset.tools.sources import HARMONISE_PAIR, source_tools
from logos_dataset.tools.variants import PROPOSE_VARIANT, variant_tools

ACTIONS = {
    a.name: a
    for a in (
        DESCRIBE_COLUMNS,
        SET_DICTIONARY_ROW,
        CONFIRM_KEY_MEANING,
        SET_SOURCE_ATTRIBUTES,
        SET_SURVEY_DESIGN,
        SET_PROVENANCE,
        PROPOSE_DATA_SOURCE,
        CONFIRM_SENSITIVE,
        PROPOSE_CHECK,
        REPLACE_CHECK,
        RECORD_NO_RULE,
        RECORD_REQUIREMENT,
        CONFIRM_RULE,
        ANSWER_WORD,
        WRITE_RECIPE_STEP,
        PROPOSE_QUESTIONS,
        MAP_QUESTION,
        CONFIRM_ROLES,
        EXPLAIN_FINDING,
        QUOTE_METHOD,
        ADD_CARD_LINE,
        GROUP_LABELS,
        PROPOSE_VARIANT,
        ASK_POPULATION,
        CONFIRM_TIMING,
        CONFIRM_CODES,
        CONFIRM_FLOOR,
        CONFIRM_PROVENANCE,
        HARMONISE_PAIR,
        SEARCH_PUBLIC_DATA,
        IMPORT_PUBLIC_DATA,
        READ_DOCUMENT,
        READ_SAMPLE,
        RECORD_LEADS,
        SCAN_RELATIONS,
        STATE_BLANK_MEANING,
        UNDO_KIND_FIX,
        ENCODE_ORDER,
    )
}


def dataset_tools() -> list[HarnessTool]:
    return [
        *dictionary_tools(),
        *kind_tools(),
        *order_tools(),
        *design_tools(),
        *provenance_tools(),
        *data_source_tools(),
        *sensitive_tools(),
        *cleaning_tools(),
        *question_tools(),
        *roles_tools(),
        *population_tools(),
        *confirm_tools(),
        *source_tools(),
        *fitness_tools(),
        *public_tools(),
        *gap_tools(),
        *method_tools(),
        *card_line_tools(),
        *label_group_tools(),
        *variant_tools(),
        *reading_tools(),
        *sample_tools(),
        *lead_tools(),
        *blank_meaning_tools(),
    ]
