"""The dataset engine: turn the researcher's sources into a dataset snapshot that says what the data
can and cannot answer, on the common stage harness. Read this file to know the whole flow.

    sources -> table model -> profile, quality and screening -> documentation -> dictionary
         -> data checks -> cleaning recipe -> question map -> outcome -> split
         -> fitness and the fitness of each exposure and outcome pair -> snapshot and data card

Code runs the prelude (``prelude.py``): it reads each source once, profiles every column, screens
the primary table, finds the anomalies it can find without a model and reads the documentation
that came with the data. Each anomaly and screening result is a finding of the snapshot. A table
stays where it is: every computation over it runs in the engine for a file on the Platform, or as
a job on the researcher's runner for a file on their machine (``tables.ask``). A run with no
dataset starts with only the case: the agent searches public repositories and imports an open
dataset, which is then read like any source.

An agent repairs one contract item at a time with the tools of ``tools/``; every item is a check
on the workspace (``items.py``), and the run ends when none is red or the budget is spent. What
is still open is published as a gap. ``handoff.py`` builds the published files: the data card
(primary: the runner and the later stages read it), its Markdown and the dataset snapshot with
its findings, timeline, pair fitness and sensitivity requests; ``story.py`` builds the story of
the run; and, when the run explores the dataset and a question is chosen, ``handoff.py`` builds
the brief with its Markdown; and, when the run searched public data, ``tools/public.py`` builds
the candidates or the data suggestions.
"""

from __future__ import annotations

import dataclasses
from importlib import metadata
from typing import Any

from logos_contract import PLATFORM_DATASET
from logos_engine import EngineSpec
from logos_engine.context import RunContext
from logos_engine.framing import RULE
from logos_engine.harness import (
    Budgets,
    ContractItem,
    ContractOutcome,
    HarnessSpec,
    HarnessTool,
    Workspace,
    agent_fix,
    bound_workspace,
    to_engine_spec,
)
from logos_engine.harness.derive import Derive

from logos_dataset import (
    confirmations,
    consequences,
    dating,
    describe,
    documents,
    gaps,
    handoff,
    items,
    label_groups,
    ledger,
    mapping,
    method_notes,
    names,
    orders,
    plain,
    progress,
    propose,
    story,
    time_reading,
    variants,
)
from logos_dataset.checkpoints import CHECKPOINTS, STAGE_REVIEW_HEADER
from logos_dataset.guards import GUARDS
from logos_dataset.items import dictionary_call
from logos_dataset.prelude import PRELUDE_UNITS
from logos_dataset.review import AUDITOR, OBJECT, reviewed
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools import ACTIONS, dataset_tools, provenance_words, roles
from logos_dataset.tools.dictionary import DescribeArgs, _describe_columns
from logos_dataset.tools.fitness import ACCEPT_FITNESS, accepted_at_the_end, end_of_stage_lines
from logos_dataset.tools.provenance import _decide as decide_provenance
from logos_dataset.tools.provenance import ask_provenance
from logos_dataset.tools.public import SHOWN
from logos_dataset.words import leave_open_words
from logos_dataset.workspace import AGENT_VIEWS

#: The workspace object the review before a not_fit verdict's acceptance is keyed on: the card
#: the snapshot the reviewer reads is built from.
FITNESS_OBJECT = "data_card"
ENGINE_KEY = names.ENGINE_KEY
#: The most turns of the repair task that answers a blocking review finding.
REPAIR_TURNS = 12

SYSTEM_PROMPT = (
    """\
You turn the researcher's data sources into a dataset snapshot that says what the data can and
cannot answer. You repair one contract item at a time with your tools; code checks every item
and tells you what is missing. You never see a data row: you see names, labels, types, value
counts and the aggregates your tools return. Numbers, checks, counts, the split, the leakage
flags and the fitness verdict come from code, never from your text.

Write in batches. set_dictionary_row (rows), propose_check (checks) and record_no_rule (entries)
take a list: send every column or check of the item in one call, and read the columns left from
contract_status. Each entry is checked on its own: the accepted ones are stored and each refused
one comes back with its reason, so correct only those and send them again. A repair task has few
turns: read what you need, write once, then finish. When the task carries a draft, code built it
from the data card: send it as it is, and change only what your judgment of the column differs on,
never the spelling of a level.

The task already shows the object of the item and the contract status: read another object only
when the repair needs it, and ask for several in one read_object call (names). A count between 1 and
min_cell minus 1 is never shown. A count or a share that would give one back by subtraction is
withheld too.

- Sources: code records the hash, the licence and the role of each source. A source that is not
  the primary or a validation source has a licence; you cannot repair a missing one. A validation
  source with no licence is a gap in the data card, not an open item: go on with the primary.
- Dictionary: every column of the primary table has a meaning, a type and a role (key, exposure,
  outcome, covariate, filter or other) and a source mark for each attribute. Code calls
  describe_columns first: one model call per batch of columns, in the order of the file. Set what
  it got wrong with set_dictionary_row. A column the model answered without a time axis gets
  unknown from code, and a numeric column it gave no unit gets a no_unit entry; a unit it gave
  that was refused stays open. A measure the model proposed stays a proposal: the measure stays
  as the profile read it. Every column
  except a key
  has a time axis, which places it beside both ends of the question: could the exposure have
  changed this column, and could the outcome have?
  before: fixed (an inborn or fixed trait) or earlier than any exposure can act; concurrent: an
  exposure may have changed it, and it is recorded before the outcome; after: recorded at the
  outcome's occasion or later, or derived from it; unknown: you cannot tell, and it stays a gap.
  A time axis with no passage stays a proposal until the
  researcher confirms it; one that cites a passage stating when the column is recorded stands
  when a second, independent reading of that passage allows the same answer. Once the question
  map names the exposure and the outcome, code dates every column the documentation names from
  its passages before the hand-off; attach a passage yourself only to correct one.
  time_quote attaches the exact passage of the documentation, or the whole
  label the file gives the column, naming the column or its label, as evidence for the question
  a later stage puts to the researcher. You do not ask the researcher about the time order of the
  table. A model-written meaning of a key column is
  confirmed by the researcher on the card of readings that code puts first; call
  confirm_key_meaning only for a key they put aside there. A column that only numbers the rows
  (1..N) is not a key across sources.
  The roles exposure, outcome and filter come from the question map and define_outcome:
  set_dictionary_row refuses them. It refuses the role key for a column that code did not find to
  be an identifier, unless the researcher answers; give such a column another role.
  Every numeric column except a key has a unit with a source mark, or a no_unit entry with a
  reason (record_no_rule); describe_columns asks the model for the units.
  The type date is refused for a column the profile did not read as dates.
  A column the file holds
  as numbers stays numeric for the unit, range and cut rules when you type it ordinal.
- Rules: a valid range, valid levels or uniqueness comes with a source mark (file, codebook or
  model). Use the mark codebook only when documentation was read for the dataset (read_document
  shows it). A rule or a statement marked codebook carries quote: a passage of at least
  quote_min_chars characters copied from one page of the documentation. Code refuses a quote that
  is not there. A quote of a range states its bounds and a quote of levels states every level,
  including those the row already holds. A quote of a rule names its column or the label the file
  or a codebook gave that column, every column of a check on several: a real passage that does
  not is about something else, so the rule is kept marked model. The bounds and levels of a rule
  stand in the part of the quote about its column, after the name or label of that column and
  before the name of another; stated only for another column, the rule is kept marked model too.
  A sentence that names two columns ("Bonus, unlike Pay, ranges from 5 to 50") does not say which
  one its numbers belong to, so it backs the rule of neither: quote a sentence about one column.
  Where you find no passage, mark
  the rule model; it then stays a finding. A value outside the
  levels stays in the table until the researcher confirms the rule: levels marked file list
  every value the file holds, and a range or levels that leave out most rows of a column need
  a codebook. A level is a value as the file spells it, not its label.
  A level the column does not hold is refused unless it is marked codebook. The object data_card
  lists the values of each column with their row counts (variables, values); rare values are
  merged into one entry.
- Data checks: dictionary rules and the checks you add with propose_check are run by code and
  return counts of failing rows. Every question column is covered by at least one check. A failing
  check is an anomaly. Consistency rules (one column must not exceed another) and validity rules
  (a range or levels) come with a source mark. A range or levels check follows the rules of a
  dictionary rule: a check not marked codebook that leaves out most rows of its column is refused,
  and the refusal names the values the file holds. A check that reads no row (a range on a text
  or date column) covers nothing, so propose_check does not keep it. On a column of several
  answers per row (kind multi_response), a levels check reads each answer of a cell: list the
  answers the data card lists, not their combinations.
  A check or dictionary rule marked model or file that fails on more than check_fail_share_max of
  the rows it reads is not kept, and the refusal gives the counts: a column that many rows leave
  empty takes no not_missing check, and a rule the documentation states is marked codebook with
  its quote. Any other check that fails on more than check_fail_share_max of the rows it reads
  leaves this item open
  and, on a question column, is a limit of the table, until its rule is corrected (replace_check
  for a check you proposed, set_dictionary_row for a dictionary rule) or the researcher confirms
  it with confirm_rule. The item names the check that fails.
  Every numeric exposure, outcome or covariate has a range check with min and max, or a no_bound
  entry with a reason. Record these entries with record_no_rule, only when no bound makes sense
  for the data. Code also reports order candidates, pairs of numeric columns with the same unit
  that are almost always in one order (anomaly kind order_candidate; the first column is usually
  the smaller); you may add a not_greater check for one. Code also proposes rules between columns
  that the table itself suggests (check ids start with cross:, source mark data): a total that
  two parts make, a date that comes first, a column empty at a gate column, years that an age
  band bounds. Each is a finding until the researcher confirms it with confirm_rule; do not write
  one yourself, and a rule of this kind covers no question column. A question variable (exposure or
  outcome) needs a plausible range: it has no no_bound entry, and values outside the range stay
  in the table.
- Who may change a value: only a rule the researcher confirmed with confirm_rule can cut a value,
  and its failing check is a validity anomaly. A failing range or levels rule marked codebook is a
  proposal: it is an unconfirmed_rule anomaly, its values stay, it is a limit in the fitness
  reasons and a question column has a sensitivity request; ask with confirm_rule. A failing rule
  marked model or file cuts nothing: it is a plausibility finding, with no recipe step and no plan
  requirement. A rule marked file describes the values the file holds, so it never rules one out.
  The scale that the floor and ceiling screening reads is a range the researcher confirmed; a range
  you mark file or model does not move it.
  One exception: describe_columns also names the kind of each column (semantic_type: an age in
  years, a percent, a count). Code keeps the limits of each kind in its own library, checks that
  the kind fits the values and, when at most auto_fix_share_max of them lie outside, sets those
  to missing with a recipe step and a check marked registry; you write neither. A kind that does
  not fit is refused and, when many values lie outside, is a finding that the column may be in
  another unit. An exposure or an outcome keeps its values and gets a sensitivity request. When
  the researcher asks for it, undo such a change with undo_kind_fix.
  A rule the researcher confirmed, and a failing rule marked codebook, change only when the
  researcher answers: set_dictionary_row and replace_check refuse to change them. Leave such a
  rule, or propose a check under another id and ask with confirm_rule.
  Code decides the rest: a suspect_code or extreme_values anomaly of a question column keeps its
  values and becomes a sensitivity request, unless it names no row to leave out (a column that is
  only lopsided), and every question column with missing cells has a sensitivity request, because
  a table cannot show why a cell is empty. You write neither.
- Cleaning recipe: it fixes wrong values only. Each step cites an existing anomaly of its own
  column; any other step is refused. A set_invalid_missing step cites the validity anomaly of
  the check it cuts by. A normalise_text or cast step cannot answer a validity, token_as_missing,
  suspect_code, extreme_values, plausibility or unconfirmed_rule anomaly. A
  set_missing_codes step cites a token_as_missing anomaly and names exactly its word, or a
  suspect_code anomaly and names exactly its value; citing a validity anomaly it is refused, so
  use set_invalid_missing. A suspect code is cut only when a standing range or levels rule the
  researcher confirmed rules it out. A set_missing_codes step on a key column,
  or one that would cut more of a column than a rule may, is refused the same way as a
  set_invalid_missing step. A cast that would turn a filled value into missing is
  refused. It never cuts or selects rows and never sets a value of a question variable (exposure
  or outcome) to missing: such a step is refused. A missing-code step (set_missing_codes), a
  failed-check step (set_invalid_missing) and a cast on a question variable are all such steps.
  Answer the anomaly of such a value with record_requirement, which records it for the analysis
  plan; code records the first ones itself for a validity anomaly of a question variable, and you
  record any it leaves. Every validity
  anomaly has a recipe step or a plan requirement, and every open column of a token_as_missing
  anomaly has an answer. Cleaning never looks at the outcome.
  A cast, or a set_missing_codes step for a token_as_missing word, leaves the recipe when you send
  it to write_recipe_step with withdraw true. A step sent again without withdraw is refused and
  stays in the recipe. A column with a step that can turn a value into
  missing cannot become an exposure or an outcome until that step has left the recipe.
  A set_invalid_missing step citing a check that does not stand now (it was replaced) is refused.
  A set_invalid_missing step on a key column, or on a check that most rows fail, is refused: such a
  check shows a wrong rule, so correct the rule instead. A set_invalid_missing step that would cut
  more than cut_share_max of the filled values of a categorical column is refused the same way: the
  values stay and the concern stays a finding. A step that would cut more than
  numeric_cut_share_max of the filled values of a numeric column is refused too: correct the range.
  Correct a rule with replace_check. Only a check you proposed can be replaced; a check from the
  dictionary changes through its dictionary row. A step that cut by a check that is replaced, or
  whose rule changes or loses the researcher, leaves the recipe; answer its anomaly again.
  replace_check never cuts a value of a question variable. A check id that code uses for its own
  checks (positivity, floor_ceiling, near_copy and the like) is refused.
- Numeric oddities: code reports four more anomalies. A suspect_code is one value that many rows
  share at an end of the column, far from every other value; it needs no step by you, and a
  range the researcher confirmed that rules it out cuts it. A near_copy is a pair of columns that
  move almost together,
  a scale_shift is a column that looks recorded in another unit in some rows, and a unit_break is a
  column that jumps with its spread at one point of an ordered column; all three need no recipe
  step, and each that touches a question column appears in the fitness reasons. A mixed_unit is
  an amount whose typical value differs by orders of magnitude between the currencies of a
  currency column: the table only suggests it. Which column to read, or which currency to keep,
  is the researcher's choice; you convert nothing and cut no row.
- Empty cells: when the documentation says what an empty cell of a column means (an empty WorkExp
  means 0), state it with state_blank_meaning: the column, the meaning and a quote of at least
  quote_min_chars characters that names the column, speaks of an empty or blank cell and states the
  meaning. Code refuses a quote that is not there or lacks any of the three. It records a finding
  and a line of the data card for the researcher; you fill no cell and write no recipe step for it.
- Column anomalies: code reports an outside_scope anomaly for a free-text column (the stage reads
  categorical and numeric columns only) and a measure_assumed anomaly for a numeric column of
  whole numbers that code read as an ordered scale from the values alone: it may be a count, or
  codes of a nominal scale. describe_columns judges what the numbers are from their meaning and
  restates the anomaly with that reading and its reason. Each carries a plain reason. For a
  question column it is a limit in the fitness reasons and needs no recipe step. Code also
  reports a possible_pii anomaly for a column that may identify a person; it needs no recipe step.
- Distributions and duplicates: code reports a duplicate_rows anomaly when the share of rows that
  repeat an earlier row is above duplicate_share_max, and an extreme_values anomaly for a numeric
  column with values far from its median (outlier_distance) or a lopsided middle (skew_max); each
  carries a plain reason, never a value of a row. Read them; they need no recipe step by you.
  A duplicate_rows anomaly counts the rows that repeat an earlier row in every column but the
  row identifiers, above what chance explains: it is a finding for the researcher, who may have
  entered a record twice. Cleaning never drops those rows and you never write a step for it.
- Words read as missing: code reports one token_as_missing anomaly per word such as None or NA
  that fills at least min_cell rows of a text column and was read as missing, whatever the number
  of columns that hold it. Code settles the columns where nothing makes the word an answer, and
  they need nothing from you. Its open_columns are the columns where the word may be an answer: it
  is the word None, or the column also holds empty cells, or it is NA among two-letter codes. Code
  asks the researcher about an open word itself, on the card of readings; call answer_word only
  for a word they put aside there, which asks once for every open column. If the researcher
  refuses one answer, call it with the other.
  Only the researcher can keep a word as an answer: a keep_word_as_level step of yours is refused,
  because it fills empty cells. You may still answer one column with set_missing_codes (codes: the
  word), citing the anomaly of the word; it changes no cell. record_requirement for a word is
  refused until the researcher answered for its column with answer_word: nobody else has said
  what the word means. A word
  nobody answers stays empty and the anomaly says so. The kept word stays a level in every later
  stage.
- Survey design: the profile flags a column that may be a weight (possible_weight), a cluster
  (possible_cluster) or a stratum (possible_strata). For every such column ask the researcher with
  set_survey_design; only their reply fills the survey design of the data card. Without a reply
  the card names the column in its gaps.
- Provenance: one question holds everything the researcher confirms of the origin. Before it, read
  the documents and note what they say with quote_method, and state the source attributes with
  set_source_attributes (give measurement_groups when columns were made in different ways, for
  example grades from school records and the other columns from a questionnaire; sampling is
  convenience when the people were those within reach). When the documents name a DOI of the
  data, or the researcher typed one, propose_data_source (the passage, or none for a DOI they
  typed): code looks it up and puts the proposal, with its source, in the question; what DataCite
  states beats what you type, and a paper that describes the data is not its citation. Do not
  record an unconfirmed source as settled; if you have not asked by the end, code asks once. Ask
  once with set_provenance: state data_kind (published,
  own_unpublished, third_party_unpublished, or unknown when the researcher cannot say where the
  data came from); for unpublished data the researcher gives the availability and the ethics or
  consent basis. Never type "not stated" or "unknown" into a part: leave it out. Ask once with
  set_provenance: code
  prefills from your quoted notes, the attributes and the confirmed key who collected the data,
  when, where and how, how the people were sampled, what one row is and how each group of columns
  was measured, and the researcher approves or corrects it. That one question is the only one
  about the source: their approval also confirms the source attributes you stated, and no other
  tool asks about them. You add a part only in the
  researcher's words: you never fill the others from the data card or a guess; a part they did not
  say is recorded as not stated by the researcher and the snapshot states it as a limit. Every
  part is optional and nothing waits on the answer.
- Sensitive attributes: code marks columns that may hold sex or gender, ethnicity or race, income,
  health or religion; the object sensitive lists them. For every marked column ask the researcher
  with confirm_sensitive; a column they deny loses its mark, and without a reply the mark stays and
  the card shows it as not confirmed.
- Question map: map the question to requirements (population, exposure, outcome, covariate), each
  with the dictionary columns that cover it and a coverage of exact, proxy, derived or gap. A gap
  has no column. The map has at least one exposure and one outcome requirement. When the run has
  the researcher's own question, the map takes it word for word, as intent.objective holds it; a
  question in other words is refused, even when no column covers the researcher's. A population says
  who the question is about: an exact or derived population gives, in levels, the labels of one
  column as the data card lists them. Only a population or an exposure names levels, a label the
  column does not hold is refused, a column defines the population once, and an outcome never
  defines it. When a column of the table lists a label that shares a word with the question,
  code asks the researcher who the question is about, and the answer replaces your population
  row. A proxy population with no levels narrows nothing, and the verdict says the result speaks
  for every row. The table keeps every row: code counts the rows of the table and of the
  population, and a population column does not decide which rows are complete. An exposure may
  name levels too: a column that holds a level the question does not name is never exact, so mark
  it derived; code then records the levels nobody has placed as a plan requirement. Right after
  the first map, call define_outcome: it shows the outcome and the exposure together, and their
  approval confirms both, while your own word never does. Do not call confirm_roles for that.
  When a note of a send-back already confirms the pair, call confirm_roles with `said`, the
  sentence exactly as they wrote it in that note (never their first question: it is not a note):
  nothing is asked again, and code refuses one that is not in their words. Code also
  reads each send-back note before you revise: a note that confirms the pair is recorded, and the
  parts of the source it states are shown to the researcher to confirm. Look at the question map
  before you ask again.
- Outcome: define_outcome names the outcome column; the researcher approves it. When questions
  are proposed with propose_questions, it also names the chosen question. Code then flags columns
  that predict the outcome almost perfectly as leakage suspects, without an effect size. When
  another column could reasonably be the outcome (a sibling measure, a form of the same column the
  question reads as a pass or fail), pass up to two as `alternatives` with what each would
  mean: the student sees them beside your pick and chooses once. Code keeps only valid columns.
- Requests of a send-back note: a request that asks the card to state a limit or a note no tool
  computes (a causal question, data taken once, how the zeros are read) is done with
  add_card_line, quoting the researcher's words. A request about a fact a record already holds
  (look in the ledger first with read_object) is closed with answer_request outcome recorded,
  citing the id of that record and its value in the researcher's language, never with "no tool";
  code refuses an id the ledger lacks. Close all open requests in one answer_request call with
  `answers`.
- Split: code decides it again whenever the question map, the outcome or the recipe changes.
  You have no tool for it.
- Sources and joins: a validation source is never joined. Code already paired each column of the
  same name whose levels overlap enough; pair the others with harmonise_pair (a value_map from the
  primary's levels to the validation spelling when they differ). The object "harmonisation" lists
  the pairs and the validation source's column names; a column may carry another name there, so
  look for it before you record an absence. Every question column
  has a pair or a recorded absence, and the overlap of levels of a pair is at least
  harmonise_min_overlap. A value_map never swaps or shifts levels the
  validation source holds (a level sent onto a level that is sent elsewhere): harmonise_pair
  refuses it, with a note or without, because a swap still overlaps in full. Map the spellings the
  validation source lacks, or merge onto a level that stays as it is, with a note. A join on row
  numbering or on a key a table lacks is refused.
  A join with a dataset on the researcher's machine is refused. A join of
  an enrichment source needs the researcher's approval.
- Fitness: state the source attributes with set_source_attributes (measurement, design,
  sampling, the larger set the sample is drawn from and whether it represents that set, with a
  source mark). The larger set is named unless the sampling is census. A self-selected sample is
  never said to represent the larger set. Code computes the verdict, its reasons and the rules
  that fired; every design of one table carries a limit, so the verdict is fit_with_limits or
  not_fit. You do not accept it: the fitness item is met once code has computed it and the
  attributes are complete, and the researcher accepts it in the question at the end of the stage.
  A sampling of census or probability, or a measurement of instrument, that you state lifts no
  limit until the researcher confirms it: code keeps the limit (sampling_unconfirmed,
  measurement_unconfirmed). A gap you name in the question map rejects the table only after the
  researcher approved the map; before that it is a limit (gap_unconfirmed). Ask for the
  confirmation instead of stating more.
  A verdict of not_fit goes to the researcher. Bring it there with accept_fitness: that call is
  refused for any other verdict. Your statements are a guess until the researcher confirms them,
  in the question of set_provenance, which code asks once if you have not; go on when they are
  away: the data card then marks them as not confirmed.

- Public data: search_public_data searches repositories for a reason the contract names. With no
  dataset (reason no_dataset), search, then import the open candidate that best serves the
  question with import_public_dataset; only an open-access candidate with a file under the size
  cap can be imported, and one without an open licence needs the researcher. With a dataset,
  every gap requirement of the question map gets one search with reason coverage_gap (several
  gaps may share a search); a self-selected or unknown sample may get one with reason
  representativeness. Found datasets are suggestions: they change nothing in the run.

When a tool refuses with a reason, fix that reason. When no tool of yours can repair an item,
say so with cannot_repair; in a task for an outcome, name that item. Finish when the item or
the outcome you were given is met: an outcome is met when each of its items is green or not
applicable. In a task for an outcome, finish also when code has a call ready for a red item
of it: code makes that call next, not you.

"""
    + RULE
)

#: Every item but ``sources`` reads the tables: it waits for a source.
_ON_SOURCES = [
    ("table_model", "table_model", items.check_table_model),
    ("profile_quality", "profile", items.check_profile_quality),
    ("dictionary", "dictionary", items.check_dictionary),
    ("cleaning_recipe", "cleaning_recipe", items.check_cleaning_recipe),
    ("question_map", "question_map", items.check_question_map),
    ("split", "split", items.check_split),
    ("data_checks", "data_checks", items.check_data_checks),
    ("gap_readings", "gap_readings", gaps.check_gap_readings),
    ("method_notes", "method_notes", method_notes.check_method_notes),
    ("label_groups", "label_groups", label_groups.check_label_groups),
    ("order_encodings", "order_encodings", orders.check_order_encodings),
    ("question_variants", "question_variants", variants.check_variants),
    ("fitness", "fitness", items.check_fitness),
    ("disclosure", "data_card", items.check_disclosure),
    ("harmonisation", "harmonisation", items.check_harmonisation),
    ("gap_search", "public_data", items.check_gap_search),
]
#: Items that wait for more than the sources: the findings a reading is about exist only once the
#: question and the split are settled.
_REQUIRES = {
    "gap_readings": ("sources", "question_map", "split"),
    "method_notes": ("sources", "question_map"),
    "label_groups": ("sources", "question_map"),
    "order_encodings": ("sources", "question_map"),
    "question_variants": ("sources", "question_map", "split"),
}
#: Items whose repair is one call that needs no judgment: code makes it, and no agent task starts.
_BY_CODE = {
    "dictionary": items.dictionary_call,
    "cleaning_recipe": items.requirement_call,
    "question_map": items.question_call,
    "fitness": items.fitness_call,
}
#: The draft of a red item that code builds from the data card, for the agent to edit.
_DRAFTS = {"data_checks": items.data_check_draft}
#: What code does when the repair of a red item has ended: a word nobody answered stays empty.
_LAST_RESORT = {"cleaning_recipe": leave_open_words}
#: What code tells the researcher is missing from an item the run could not finish.
_PLAIN_GAP = {"cleaning_recipe": items.recipe_gap}
#: The hard boundary an item protects; an unmet item with none is left as a stated limit. The split
#: keeps confirmation rows apart before any lock (S2); disclosure keeps private cells in (S3).
_BOUNDARY = {"split": "S2", "disclosure": "S3"}
#: What the researcher calls an item whose key is not plain words.
_LABELS = {
    "table_model": "the model of the tables",
    "profile_quality": "the check of the data quality",
    "dictionary": "the data dictionary",
    "cleaning_recipe": "the cleaning recipe",
    "question_map": "the link between your question and the columns",
    "split": "the split of the rows",
    "data_checks": "the check of each rule on the data",
    "fitness": "the verdict on whether the data fits your question",
    "disclosure": "the data card",
    "harmonisation": "the pairing of columns with the validation source",
    "gap_search": "the search for public data for the gaps",
    "gap_readings": "the plain reading of each gap of the questionnaire",
    "method_notes": "what the documentation says of how the data were collected",
    "label_groups": "the groups proposed for the many labels of a column",
    "order_encodings": "the numbers for the ordered text labels of a column",
    "question_variants": "the variants of your question that more rows can answer",
}
#: Items one repair task owns together, each group with its goal: the agent may change any
#: object of the group, so a red item whose repair needs another item's object is reachable.
OUTCOMES = (
    ContractOutcome(
        "meaning",
        "every column has a meaning, a type and a time axis, and the question names its columns",
    ),
    ContractOutcome(
        "validity",
        "every anomaly has a correct check, every validity anomaly has a recipe step or a plan "
        "requirement, and every open column of a word read as missing has an answer",
    ),
)
_OUTCOME_OF = {
    "table_model": "meaning",
    "profile_quality": "meaning",
    "dictionary": "meaning",
    "question_map": "meaning",
    "data_checks": "validity",
    "cleaning_recipe": "validity",
}


def _describe(ctx: Any, ws: Any) -> None:
    """The first description of the columns, which the contract item of the dictionary used to ask
    for by code: one model call per batch, then the draft of the question map. It runs in the
    background while the researcher is asked what code already knows."""
    if ws.get(documents.DOCUMENTS) is None or dictionary_call(ws) is None:
        return  # the documents are the last object the prelude writes: the card is whole then
    with bound_workspace(ws):
        _describe_columns(ctx, DescribeArgs())


#: The description of the columns: a derived object, so no question waits for the model and no
#: item or tool that reads the dictionary or the card goes on before it is written.
DESCRIPTION = Derive(
    "description", ("table_model", "profile", documents.DOCUMENTS), _describe, slot="model"
)

#: The items whose check reads nothing the screening writes (its findings, anomalies, skipped
#: checks and gaps of the data card): the others wait for it.
_NOT_SCREENED = frozenset(
    {
        "sources",
        "table_model",
        "profile_quality",
        "dictionary",
        "question_map",
        "split",
        "method_notes",
        "label_groups",
        "order_encodings",
        "harmonisation",
        "gap_search",
    }
)
#: The tools that read and write nothing the screening writes (its findings, anomalies, skipped
#: checks and gaps of the data card, and the checks, profile, recipe and plan requirements that the
#: search for rules between columns changes), and the description of the columns, which runs
#: beside the screening of the prelude. A tool that defers work leaves the next screening to
#: whoever reads it. Every other tool waits for the screening.
_NOT_WAITING = frozenset(
    {
        "describe_columns",
        "confirm_key_meaning",
        "set_source_attributes",
        "set_survey_design",
        "group_labels",
        "encode_order",
        "set_provenance",
        "propose_data_source",
        "read_sample",
        "propose_join",
        "harmonise_pair",
        "propose_variant",
        "ask_population",
        "quote_method",
        "confirm_sensitive",
        "read_document",
    }
)
_SCREENING = (mapping.SCREENING.name,)
_DESCRIPTION = (DESCRIPTION.name,)
#: What waits for the description of the columns: everything that reads the dictionary or the data
#: card it writes. Only the contract items about the sources and their profile do not.
_NOT_DESCRIBED = frozenset({"sources", "table_model", "profile_quality"})
CONTRACT = [
    ContractItem("sources", "sources", items.check_sources, label="the data sources"),
    *(
        ContractItem(
            key,
            covers,
            items.waits_for_a_source(check),
            _REQUIRES.get(key, ("sources",)),
            _BY_CODE.get(key),
            _LABELS.get(key, ""),
            last_resort=_LAST_RESORT.get(key),
            outcome=_OUTCOME_OF.get(key, ""),
            plain_gap=_PLAIN_GAP.get(key),
            boundary=_BOUNDARY.get(key, ""),
            draft=_DRAFTS.get(key),
            needs=(
                *(() if key in _NOT_DESCRIBED else _DESCRIPTION),
                *(() if key in _NOT_SCREENED else _SCREENING),
            ),
        )
        for key, covers, check in _ON_SOURCES
    ),
]


def _tools() -> list[HarnessTool]:
    """The tools of the stage; each waits for the description of the columns and, unless it never
    reads it, for the screening. The description of the columns waits for neither."""
    return [
        ht
        if ht.tool.name == "describe_columns"
        else dataclasses.replace(
            ht,
            needs=(
                *_DESCRIPTION,
                *(() if ht.defers or ht.tool.name in _NOT_WAITING else _SCREENING),
            ),
        )
        for ht in dataset_tools()
    ]


def _version() -> str:
    try:
        return metadata.version("logos-dataset")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _column_names(ws: Workspace) -> list[str]:
    """The columns of the dictionary the stage is building: no input of the run holds them."""
    rows = ws.get("dictionary") or []
    return [r["column"] for r in rows if isinstance(r, dict) and isinstance(r.get("column"), str)]


def _before_handoff(ctx: RunContext, ws: Workspace) -> None:
    """Date the columns from the documentation against the exposure and the outcome, then read
    the passages the tiers cite independently, so a tier stands only on a passage whose reading
    allows it; then put the tiers to the researcher on one grouped card, ask where the data came
    from when the agent did not, and phrase the consequences."""
    dating.date(ctx, ws)
    time_reading.read(ctx, ws)
    confirmations.ask_timing(ctx, ws)
    confirmations.ask_floor(ctx, ws)
    provenance_words.read_documents(ctx, ws)
    ask_provenance(ctx, ws)
    consequences.phrase(ctx, ws)


def _review_lines(ws: Workspace) -> list[str]:
    """The lines of the stage review: the verdict, then what the agent read of the documentation."""
    lines = end_of_stage_lines(ws)
    return [*lines, *provenance_words.review_lines(ws)] if lines else lines


def _on_note(ctx: RunContext, ws: Workspace, note: str) -> None:
    """A note the researcher wrote at a send-back, read by code before the agent revises: whether
    it confirms the exposure and the outcome, and which parts of the source it states."""
    roles.read_note(ctx, ws, note)
    if provenance_words.read(ctx, ws, note):
        # the parts the note states are the researcher's own words, with their quotes: they stand
        # as theirs and replace what was read from the documentation
        decide_provenance(ws)


#: The calls of the stage that are one model call: each declares the rules of its answer and the
#: words of code that stand when no answer passes.
CALLS = (
    describe.CALL,
    describe.DATASET_CALL,
    propose.CALL,
    plain.CALL,
    consequences.CALL,
    mapping.CALL,
    provenance_words.CALL,
    roles.NOTE_CALL,
)
#: The time limits of the stage, in seconds. The limit of a call is enforced by the call itself
#: (``CallSpec.timeout_s``); the others are read from the events of a run.
BUDGETS = Budgets(stage_s=600, first_question_s=90, after_answer_s=30, call_s=90, task_s=180)


def harness_spec() -> HarnessSpec:
    return HarnessSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        contract=CONTRACT,
        outcomes=OUTCOMES,
        prelude=PRELUDE_UNITS,
        tools=_tools(),
        derives=[DESCRIPTION, mapping.SCREENING],
        look_needs=(*_DESCRIPTION, *_SCREENING),
        settle=mapping.settle,
        before_item=mapping.before_item,
        before_handoff=_before_handoff,
        column_names=_column_names,
        on_note=_on_note,
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        stage_review=True,
        stage_review_summary=_review_lines,
        stage_review_header=STAGE_REVIEW_HEADER,
        # the limits the researcher accepts at that question are in the card: it opens first
        review_reads=(names.DATA_CARD_MARKDOWN_FILE,),
        reword_question=plain.reword,
        calls=CALLS,
        budgets=BUDGETS,
        on_stage_accepted=accepted_at_the_end,
        guards=GUARDS,
        hidden=frozenset({documents.DOCUMENTS}),  # read through read_document, which cuts it
        agent_views=AGENT_VIEWS,
        views_only=True,
        reviewers=[AUDITOR],
        system_prompt=SYSTEM_PROMPT,
        # The card is the hand-off: the later stages read it and the seal records the digest of
        # its split. The brief, when there is one, names its exact bytes.
        handoff=(names.DATA_CARD_FILE, names.DATA_CARD),
        build_handoff=handoff.build_final_card,
        input_schemas=[PLATFORM_DATASET],
        activity_types=[progress.PROGRESS],
        settings_model=DatasetSettings,
        repair_turns=REPAIR_TURNS,
        review_object=OBJECT,
        # each confirmed finding is a challenge on the record it names; the agent answers it
        # before the question that accepts the verdict
        review_records=ledger.held,
        reviewed_actions={ACCEPT_FITNESS: FITNESS_OBJECT},
        fix=agent_fix(SYSTEM_PROMPT, reviewed, turns=REPAIR_TURNS, close_requests=True),
        split_note=True,
        outputs=[
            (
                names.DATA_CARD_MARKDOWN_FILE,
                names.DATA_CARD_MARKDOWN,
                handoff.build_data_card_markdown,
            ),
            (names.DATA_CARD_FLOW_FILE, names.DATA_CARD_FLOW, handoff.build_flow_figure),
            (names.SNAPSHOT_FILE, names.SNAPSHOT, handoff.build_snapshot),
            (names.STORY_FILE, names.STORY, story.build_story),
            (names.BRIEF_FILE, names.BRIEF, handoff.build_brief),
            (names.BRIEF_MARKDOWN_FILE, names.BRIEF_MARKDOWN, handoff.build_brief_markdown),
            *SHOWN,
        ],
    )


def build_spec() -> EngineSpec:
    return to_engine_spec(harness_spec())
