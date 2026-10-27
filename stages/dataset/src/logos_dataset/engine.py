"""The dataset engine: turn the researcher's sources into a dataset snapshot whose fitness for the
question is computed, on the common stage harness. Read this file to know the whole flow.

    sources -> table model -> profile and quality -> dictionary -> data checks -> cleaning recipe
                                                          |
                  question map -> outcome -> split -> fitness -> snapshot and data card

Code runs the prelude (``prelude.py``): it reads each source once, profiles every column and
finds the anomalies it can find without a model. An agent then repairs one contract item at a time
with the tools of ``tools/``; every item is a check on the workspace (``items.py``), and the run
ends when none is red or the budget is spent. What is still open is published as a gap.
``handoff.py`` builds the published files: the data card (primary: the runner and the later
stages read it), its Markdown, the dataset snapshot, and, when the run explores the dataset and a
question is chosen, the brief with its Markdown.
"""

from __future__ import annotations

from importlib import metadata

from logos_contract import PLATFORM_DATASET
from logos_engine import EngineSpec
from logos_engine.harness import ContractItem, HarnessSpec, to_engine_spec

from logos_dataset import handoff, items, names
from logos_dataset.guards import GUARDS
from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools import ACTIONS, dataset_tools

ENGINE_KEY = names.ENGINE_KEY

SYSTEM_PROMPT = """\
You turn the researcher's data sources into a dataset snapshot that says what the data can and
cannot answer. You repair one contract item at a time with your tools; code checks every item
and tells you what is missing. You never see a data row: you see names, labels, types, value
counts and the aggregates your tools return. Numbers, checks, counts, the split, the leakage
flags and the fitness verdict come from code, never from your text.

Read the objects "intent" (the research question or the aim), "limits" (thresholds), "dictionary",
"anomalies" and "table_model" with read_object before you change anything. A count between 1 and
min_cell minus 1 is never shown.

- Sources: code records the hash, the licence and the role of each source. A source that is not
  the primary has a licence; you cannot repair a missing one.
- Dictionary: every column of the primary table has a meaning, a type and a role (key, exposure,
  outcome, covariate, filter or other) and a source mark for each attribute. Start with
  describe_columns, then set what it got wrong with set_dictionary_row. An exposure or covariate
  has a time axis (before, concurrent, after or unknown) relative to the outcome; say unknown when
  you cannot tell. A model-written meaning of a key column is confirmed by the researcher with
  confirm_key_meaning. A column that only numbers the rows (1..N) is not a key across sources.
  Every numeric column except a key has a unit with a source mark, or a no_unit entry with a
  reason (record_no_rule); describe_columns asks the model for the units.
- Rules: a valid range, valid levels or uniqueness comes with a source mark (file, codebook or
  model). Use the mark codebook only when a codebook was read for the dataset.
- Data checks: dictionary rules and the checks you add with propose_check are run by code and
  return counts of failing rows. Every question column is covered by at least one check. A failing
  check is an anomaly. Consistency rules (one column must not exceed another) and validity rules
  (a range or levels) come with a source mark.
  Every numeric exposure, outcome or covariate has a range check with min and max, or a no_bound
  entry with a reason. Record these entries with record_no_rule, only when no bound makes sense
  for the data. Code also reports order candidates, pairs of numeric columns with the same unit
  that are almost always in one order (anomaly kind order_candidate; the first column is usually
  the smaller); you may add a not_greater check for one. A question variable (exposure or
  outcome) needs a plausible range: it has no no_bound entry, and values outside the range become a
  plan requirement, not a cleaning step.
- Cleaning recipe: it fixes wrong values only. Each step cites an existing anomaly. It never cuts
  or selects rows and never sets a value of a question variable (exposure or outcome) to missing:
  such a step is refused and kept as a requirement for the analysis plan. Every validity anomaly
  has a recipe step or a plan requirement. Cleaning never looks at the outcome.
- Question map: map the question to requirements (population, exposure, outcome, covariate), each
  with the dictionary columns that cover it and a coverage of exact, proxy, derived or gap. A gap
  has no column. The map has at least one exposure and one outcome requirement.
- Outcome: define_outcome names the outcome column; the researcher approves it. When questions
  are proposed with propose_questions, it also names the chosen question. Code then flags columns
  that predict the outcome almost perfectly as leakage suspects, without an effect size.
- Split: code decides it again whenever the question map, the outcome or the recipe changes.
  You have no tool for it.
- Sources and joins: a validation source is never joined; pair its columns with the primary's with
  harmonise_pair (a value_map from the primary's levels to the validation spelling when they
  differ). The object "harmonisation" lists the validation source's column names; a column may
  carry another name there, so look for it before you record an absence. Every question column
  has a pair or a recorded absence, and the overlap of levels of a pair is at least
  harmonise_min_overlap. A join on row numbering or on a key a table lacks is refused. A join of
  an enrichment source needs the researcher's approval.
- Fitness: state the source attributes with set_source_attributes (measurement, design and
  sampling, with a source mark). Code computes the verdict (fit, fit_with_limits or not_fit), its
  reasons and the rules that fired; accept_fitness accepts it. A verdict of not_fit goes to the
  researcher.

When a tool refuses with a reason, fix that reason. When no tool of yours can repair an item, say
so with cannot_repair. Finish when the item you were given is met."""

CONTRACT = [
    ContractItem("sources", "sources", items.check_sources),
    ContractItem("table_model", "table_model", items.check_table_model),
    ContractItem("profile_quality", "profile", items.check_profile_quality),
    ContractItem("dictionary", "dictionary", items.check_dictionary),
    ContractItem("cleaning_recipe", "cleaning_recipe", items.check_cleaning_recipe),
    ContractItem("question_map", "question_map", items.check_question_map),
    ContractItem("split", "split", items.check_split),
    ContractItem("data_checks", "data_checks", items.check_data_checks),
    ContractItem("fitness", "fitness", items.check_fitness),
    ContractItem("disclosure", "data_card", items.check_disclosure),
    ContractItem("harmonisation", "harmonisation", items.check_harmonisation),
]


def _version() -> str:
    try:
        return metadata.version("logos-dataset")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def build_spec() -> EngineSpec:
    harness = HarnessSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        contract=CONTRACT,
        prelude=PRELUDE,
        tools=dataset_tools(),
        actions=ACTIONS,
        guards=GUARDS,
        reviewers=[],
        system_prompt=SYSTEM_PROMPT,
        # The card is the hand-off: the runner rebuilds the split from it and the later stages
        # read it. The brief, when there is one, names its exact bytes.
        handoff=(names.DATA_CARD_FILE, names.DATA_CARD),
        build_handoff=handoff.build_data_card,
        input_schemas=[PLATFORM_DATASET],
        settings_model=DatasetSettings,
        outputs=[
            (
                names.DATA_CARD_MARKDOWN_FILE,
                names.DATA_CARD_MARKDOWN,
                handoff.build_data_card_markdown,
            ),
            (names.SNAPSHOT_FILE, names.SNAPSHOT, handoff.build_snapshot),
            (names.BRIEF_FILE, names.BRIEF, handoff.build_brief),
            (names.BRIEF_MARKDOWN_FILE, names.BRIEF_MARKDOWN, handoff.build_brief_markdown),
        ],
    )
    return to_engine_spec(harness)
