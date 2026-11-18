"""Hard rules stated in a prompt, each with the code that enforces it (and the reverse).

``tests/unit/test_prompt_rules.py`` asserts every phrase is in its prompt. ``check`` names the
function that enforces the rule; a rule marked ``content`` becomes a concern, never a rejection.
"""

from logos_engine.harness.rules import Boundary, MethodCard, Requirement, Rule

DESCRIBE = (
    Rule("Use only the variable names given in the card.", "describe.field_errors: unknown name"),
    Rule("description: at most 300 characters.", "describe.field_errors: description length"),
    Rule("concept: at most 60 characters.", "describe.field_errors: concept length"),
    Rule("label: only for a variable that has no label.", "describe.apply_model: keeps a label"),
    Rule("unit: at most 40 characters.", "describe.field_errors: unit length"),
    Rule(
        "Propose measure ordinal only for a text variable that is nominal, single, "
        "and has no many_levels or levels_withheld flag.",
        "describe.field_errors: measure case",
    ),
    Rule(
        "order must list every listed non-missing value exactly once",
        "describe.check_order: permutation",
    ),
    Rule("role: input, target or none.", "describe.field_errors: role value"),
    Rule("Do not change a field listed in locked", "describe.apply_model: skips locked fields"),
)

DESCRIBE_DATASET = (
    Rule("unit_of_observation: what one row is, at most 120 characters", "describe.check_dataset"),
    Rule("description: what the dataset holds, at most 500 characters", "describe.check_dataset"),
)

PROPOSE = (
    Rule("Write at most {{max_questions}} questions.", "propose.ask_questions: truncates"),
    Rule("ids are Q1, Q2, ... each used once.", "propose.check_question: unique ids"),
    Rule("Each text has at least 12 characters.", "propose.check_question: text length"),
    Rule(
        "Use exact variable names from the list in variables: every variable the question is "
        "about.",
        "propose.check_question: known names",
    ),
    Rule(
        "Write text in plain words with the variables' concepts, never their names",
        "propose.plain_text: a name in text becomes its concept",
    ),
    Rule(
        "Never use identifier, free-text or possible-PII variables.",
        "propose.check_question: barred variables",
    ),
    Rule(
        "In rationale, say how the question serves the researcher's intent.",
        "propose.concerns: missing rationale, content",
    ),
    Rule(
        "Prefer variables with few missing values.",
        "propose.rank_questions: order by matches, concerns, n_complete",
    ),
)


# The engine prompt: ``check`` is ``module:function`` under ``logos_dataset``.
ENGINE = (
    Rule(
        "A count between 1 and min_cell minus 1 is never shown.", "tools.common:small_counts_hidden"
    ),
    Rule(
        "A count or a share that would give one back by subtraction is withheld too.",
        "workspace:shown_to_a_model",
    ),
    Rule(
        "A source that is not the primary or a validation source has a licence",
        "items:check_sources",
    ),
    Rule(
        "A validation source with no licence is a gap in the data card",
        "handoff:validation_licence_gaps",
    ),
    Rule("Every column except a key has a time axis", "items:check_dictionary"),
    Rule(
        "Every numeric column except a key has a unit with a source mark", "items:check_dictionary"
    ),
    Rule(
        "The larger set is named unless the sampling is census.",
        "items:check_fitness",
    ),
    Rule(
        "A self-selected sample is never said to represent the larger set.",
        "tools.dictionary:ATTRIBUTES_RULES",
    ),
    Rule(
        "ask the researcher with set_survey_design; only their reply fills the survey design",
        "tools.design:_set_survey_design",
    ),
    Rule(
        "ask the researcher with set_provenance when the data was collected, who made it",
        "tools.provenance:_set_provenance",
    ),
    Rule(
        "ask the researcher with confirm_sensitive; a column they deny loses its mark",
        "tools.sensitive:_confirm_sensitive",
    ),
    Rule(
        "A column that only numbers the rows (1..N) is not a key across sources.",
        "tools.dictionary:ROW_RULES",
    ),
    Rule(
        "Use the mark codebook only when documentation was read for the dataset",
        "tools.common:has_codebook",
    ),
    Rule(
        "Code refuses a quote that is not there.",
        "documents:quote_refusal",
    ),
    Rule(
        "A quote of a range states its bounds and a quote of levels states every level",
        "documents:quote_refusal",
    ),
    Rule(
        "A quote of a rule names its column or the label the file or a codebook gave that column",
        "documents:names_columns",
    ),
    Rule(
        "The bounds and levels of a rule stand in the part of the quote about its column",
        "documents:rule_note",
    ),
    Rule(
        "does not say which one its numbers belong to, so it backs the rule of neither",
        "documents:_part_about",
    ),
    Rule(
        "A time axis stays a proposal until the researcher confirms it",
        "derived:_time_claim",
    ),
    Rule(
        "A level the column does not hold is refused unless it is marked codebook.",
        "tools.common:rule_refusal",
    ),
    Rule("Every question column is covered by at least one check.", "items:check_data_checks"),
    Rule(
        "Every numeric exposure, outcome or covariate has a range check with min and max",
        "items:check_data_checks",
    ),
    Rule(
        "A question variable (exposure or outcome) needs a plausible range",
        "tools.cleaning:_record_no_rule",
    ),
    Rule(
        "never sets a value of a question variable (exposure or outcome) to missing",
        "data.recipe:recipe_refusal",
    ),
    Rule(
        "A missing-code step (set_missing_codes), a failed-check step (set_invalid_missing) and a "
        "cast on a question variable are all such steps.",
        "data.recipe:recipe_refusal",
    ),
    Rule(
        "every open column of a token_as_missing anomaly has an answer.",
        "items:check_cleaning_recipe",
    ),
    Rule(
        "Code settles the columns where nothing makes the word an answer",
        "anomalies:token_anomalies",
    ),
    Rule(
        "call answer_word, which asks once for every open column.",
        "tools.cleaning:_answer_word",
    ),
    Rule("A word nobody answers stays empty", "words:leave_open_words"),
    Rule(
        "For a question column it is a limit in the fitness reasons and needs no recipe step.",
        "data.fitness:fitness",
    ),
    Rule("A gap has no column.", "tools.question:_map_refusal"),
    Rule("an exact or derived population gives, in levels,", "tools.question:_levels_refusal"),
    Rule("Only a population or an exposure names levels", "tools.question:_levels_refusal"),
    Rule("a label the\n  column does not hold is refused", "tools.question:_levels_refusal"),
    Rule("a column defines the population once", "tools.question:_map_refusal"),
    Rule("the map takes it word for word", "tools.question:_question_refusal"),
    Rule(
        "code asks the researcher who the question is about",
        "tools.population:_ask_population",
    ),
    Rule("an outcome never\n  defines it", "tools.question:_levels_refusal"),
    Rule(
        "a population column does not decide which rows are complete",
        "workspace:complete_columns",
    ),
    Rule(
        "a column that holds a level the question does not name is never exact",
        "tools.question:_levels_refusal",
    ),
    Rule(
        "code then records the levels nobody has placed as a plan requirement",
        "tools.question:_store_unplaced",
    ),
    Rule(
        "The map has at least one exposure and one outcome requirement.", "items:check_question_map"
    ),
    Rule("a validation source is never joined", "tools.sources:join_refusal"),
    Rule(
        "A join on row numbering or on a key a table lacks is refused.",
        "tools.sources:join_refusal",
    ),
    Rule("Every question column has a pair or a recorded absence", "items:check_harmonisation"),
    Rule("is at least harmonise_min_overlap", "items:check_harmonisation"),
    Rule("A verdict of not_fit goes to the researcher.", "tools.fitness:_hint"),
    Rule("that call is refused for any other verdict", "tools.fitness:_accept_fitness"),
    Rule(
        "a valid range, valid levels or uniqueness comes with a source mark",
        "items:check_dictionary",
    ),
    Rule(
        "levels marked file list every value the file holds, and a range or levels that leave "
        "out most rows of a column need a codebook.",
        "tools.dictionary:_rule_refusal",
    ),
    Rule("A level is a value as the file spells it, not its label.", "tools.common:rule_refusal"),
    Rule(
        "a check not marked codebook that leaves out most rows of its column is refused, and the "
        "refusal names the values the file holds.",
        "tools.cleaning:CHECK_RULES",
    ),
    Rule("A set_invalid_missing step on a key column", "data.recipe:recipe_refusal"),
    Rule("or on a check that most rows fail, is refused", "tools.cleaning:_cut_refusal"),
    Rule("you never write a step for it", "tools.cleaning:_write_recipe_step"),
    Rule(
        "A check id that code uses for its own checks (positivity, floor_ceiling, near_copy and "
        "the like) is refused.",
        "tools.common:check_name_refusal",
    ),
    Rule(
        "Consistency rules (one column must not exceed another) and validity rules (a range or "
        "levels) come with a source mark.",
        "items:check_data_checks",
    ),
    Rule("Record these entries with record_no_rule, only when no bound makes sense", "content"),
    Rule("Each step cites an existing anomaly of its own", "data.recipe:recipe_refusal"),
    Rule(
        "only a rule the researcher confirmed with confirm_rule can cut a value",
        "tools.cleaning:_cut_refusal",
    ),
    Rule(
        "A failing range or levels rule marked codebook is a proposal: it is an unconfirmed_rule "
        "anomaly, its values stay",
        "derived:_anomaly_kind",
    ),
    Rule(
        "a limit in the fitness reasons and a question column has a sensitivity request",
        "derived:sensitivity_requests",
    ),
    Rule(
        "A failing rule marked model or file cuts nothing: it is a plausibility finding, with no "
        "recipe step and no plan requirement.",
        "tools.cleaning:_record_requirement",
    ),
    Rule(
        "a suspect_code or extreme_values anomaly of a question column keeps its values and "
        "becomes a sensitivity request, unless it names no row to leave out (a column that is "
        "only lopsided)",
        "derived:sensitivity_requests",
    ),
    Rule(
        "every question column with missing cells has a sensitivity request",
        "derived:sensitivity_requests",
    ),
    Rule(
        "A set_invalid_missing step cites the validity anomaly of the check it cuts by.",
        "data.recipe:_answer_mismatch",
    ),
    Rule(
        "A normalise_text or cast step cannot answer a validity, token_as_missing, suspect_code, "
        "extreme_values, plausibility or unconfirmed_rule anomaly.",
        "data.recipe:_answer_mismatch",
    ),
    Rule(
        "A set_missing_codes step cites a token_as_missing anomaly and names exactly its word, or "
        "a suspect_code anomaly and names exactly its value; citing a validity anomaly it is "
        "refused",
        "data.recipe:recipe_refusal",
    ),
    Rule(
        "Only the researcher can keep a word as an answer: a keep_word_as_level step of yours is "
        "refused",
        "tools.cleaning:_write_recipe_step",
    ),
    Rule(
        "A suspect code is cut only when a standing range or levels rule the researcher confirmed "
        "rules it out.",
        "tools.cleaning:_suspect_code_refusal",
    ),
    Rule("A set_missing_codes step on a key column", "data.recipe:recipe_refusal"),
    Rule(
        "or one that would cut more of a column than a rule may, is refused",
        "tools.cleaning:_missing_code_cut_refusal",
    ),
    Rule(
        "A cast that would turn a filled value into missing is refused.",
        "tools.cleaning:_cast_loss",
    ),
    Rule(
        "Answer the anomaly of such a value with record_requirement",
        "items:check_cleaning_recipe",
    ),
    Rule(
        "A set_invalid_missing step citing a check that does not stand now (it was replaced) is "
        "refused.",
        "tools.cleaning:_cut_refusal",
    ),
    Rule("A check that reads no row (a range on a text or date column)", "items:check_data_checks"),
    Rule("covers nothing, so propose_check does not keep it.", "tools.cleaning:_propose_check"),
    Rule("a levels check reads each answer of a cell", "derived:_per_answer"),
    Rule(
        "A check or dictionary rule marked model or file that fails on more than "
        "check_fail_share_max of the rows it reads is not kept",
        "tools.cleaning:_unkept",
    ),
    Rule("and the refusal gives the counts", "tools.dictionary:_wide_refusal"),
    Rule(
        "Any other check that fails on more than check_fail_share_max of the rows it reads leaves "
        "this item open",
        "items:check_data_checks",
    ),
    Rule("Only a check you proposed can be replaced", "tools.cleaning:_replace_check"),
    Rule(
        "A step that cut by a check that is replaced, or whose rule changes or loses the "
        "researcher, leaves the recipe",
        "derived:withdraw_stale_steps",
    ),
    Rule(
        "A cast, or a set_missing_codes step for a token_as_missing word, leaves the recipe when "
        "you send it to write_recipe_step with withdraw true.",
        "tools.cleaning:_withdraw_step",
    ),
    Rule(
        "A step sent again without withdraw is refused and stays in the recipe.",
        "tools.cleaning:_write_recipe_step",
    ),
    Rule(
        "A column with a step that can turn a value into missing cannot become an exposure or an "
        "outcome until that step has left the recipe.",
        "tools.common:cut_columns",
    ),
    Rule(
        "replace_check never cuts a value of a question variable.",
        "data.recipe:recipe_refusal",
    ),
    Rule("It never cuts or selects rows", "tools.cleaning:_write_recipe_step"),
    Rule("Cleaning never looks at the outcome.", "content"),
    Rule(
        "A join with a dataset on the researcher's machine is refused.",
        "tools.sources:join_refusal",
    ),
    # The floor of this action is pinned in the contract's catalogue under this name.
    Rule(
        "A join of an enrichment source needs the researcher's approval.",
        "tools.sources:JOIN_PUBLIC_DATA",
    ),
    Rule(
        "every gap requirement of the question map gets one search with reason coverage_gap",
        "items:check_gap_search",
    ),
    Rule(
        "only an open-access candidate with a file under the size cap can be imported",
        "tools.public:_not_importable",
    ),
    Rule(
        "one without an open licence needs the researcher",
        "tools.public:import_hint",
    ),
)


LEVELS = ("must", "should")
STATUSES = ("check", "guidance", "different", "missing")
#: derive: code sets the value and no model text enters it. bound: the value is restricted to a
#: closed set, a length or a range; whether it is right is not tested. check: code tests the value
#: against evidence in the workspace. judge: only a reviewer reads it, and a finding is not a
#: rejection.
CONTROLS = ("derive", "bound", "check", "judge")

#: The steps of the Causal Roadmap, in its order. Petersen and van der Laan 2014, "Causal models and
#: learning from data" (Epidemiology 25(3):418-426, doi:10.1097/EDE.0000000000000078): specify the
#: knowledge of the system as a causal model, the observed data and their link to it, and the target
#: causal quantity; assess identifiability; commit to a statistical model and estimand; estimate;
#: interpret. Dang et al. 2023, "A causal roadmap for generating high-quality real-world evidence"
#: (J Clin Transl Sci 7, doi:10.1017/cts.2023.635): causal question, causal model and causal
#: estimand; observed data; identifiability; statistical estimand; statistical model and estimator;
#: sensitivity analysis. Their seventh step, comparing whole analytic designs, has no card here: a
#: run plans one design. Each method card names the one step its contract item serves.
ROADMAP = (
    "question_and_causal_model",
    "causal_estimand",
    "observed_data",
    "identifiability",
    "statistical_estimand",
    "estimation",
    "sensitivity_analysis",
    "interpretation",
)

# Levels. STRATOS IDA and TARMOS word what they ask with "should": that is their own level and
# it is "should" here. Schmidt 2021 (an indicator list) and Datasheets for Datasets (a question
# list) give no level. For those two a requirement is "must" when breaking it can change a
# conclusion, and "should" otherwise; both levels are assigned by us, not the standard's. Each
# assigned "must" is marked "(level assigned)" in the comment above it.
#
# Fit. Every standard was written for another field: STRATOS IDA and TARMOS for observational
# health studies, Schmidt 2021 for health cohort data collections, Datasheets for machine-learning
# datasets. Each card is an adaptation to a survey-style table in a student's research; a
# requirement that does not carry over says so in its status.

_STRATOS = "STRATOS IDA (Baillie 2022), adapted"
_STRATOS_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8870512/"
_SCHMIDT = "Data quality framework (Schmidt 2021), adapted"
_SCHMIDT_SOURCE = "https://doi.org/10.1186/s12874-021-01252-7"
_TARMOS = "TARMOS (Lee 2021), adapted"
_TARMOS_SOURCE = "https://arxiv.org/abs/2004.14066"
_DATASHEETS = "Datasheets for Datasets (Gebru 2021), adapted"
_DATASHEETS_SOURCE = "https://arxiv.org/abs/1803.09010"

METHOD_CARDS = (
    # Datasheets: "Dataset creators should read through these questions prior to any data
    # collection" speaks of reading them; the questions themselves carry no level.
    # Composition question of the datasheet: restrictions on external resources.
    MethodCard(
        "sources",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "State the licence of every external resource the dataset relies on: each "
                "source other than the researcher's own primary table.",
                "should",
                "check",
                "items:check_sources",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.sources",
            "logos_execution.data.tables:primary_source",
            "logos_experiment_design.releases:_primary_source",
        ),
    ),
    # Schmidt: "Deficits at the integrity level may invalidate any findings at subsequent
    # stages". Integrity covers structure, the relation between data sets and value format.
    MethodCard(
        "table_model",
        _SCHMIDT,
        _SCHMIDT_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Check that multiple data sets correspond: each join has a known cardinality, "
                "match rate and orphan count.",
                "must",
                "check",
                "items:check_table_model",
            ),
            # (level assigned)
            Requirement(
                "Check that every data set has the expected structure: one recorded table for "
                "every source.",
                "must",
                "check",
                "items:check_table_model",
            ),
            Requirement(
                "Check that each data value has the expected format: the observed type matches "
                "the declared type.",
                "should",
                "missing",
                "the dictionary check needs a type and its source mark but never compares the "
                "declared type with the observed values",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "logos_dataset.tools.dictionary:ROW_RULES",
            "logos_dataset.handoff:build_snapshot",
        ),
    ),
    MethodCard(
        "profile_quality",
        _SCHMIDT,
        _SCHMIDT_SOURCE,
        (
            Requirement(
                "Check duplicates: the same record appears more than once, above a share set "
                "in the settings.",
                "should",
                "check",
                "anomalies:duplicate_anomalies",
            ),
            Requirement(
                "Describe each column on the dimensions integrity, completeness, consistency "
                "and accuracy.",
                "should",
                "different",
                "the profile covers completeness, validity, consistency, uniqueness and "
                "timeliness per column (items:check_profile_quality); its dimensions and names "
                "differ from the four of the framework",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.profile",
            "logos_experiment_design.review:readable",
            "logos_execution.data.screen:near_copy_pairs",
        ),
    ),
    # TARMOS Step 2a: the exploration of the data should include three things. Patterns of missing
    # data are part of the first and are worded more weakly: "It can also be useful".
    MethodCard(
        "profile_quality",
        _TARMOS,
        _TARMOS_SOURCE,
        (
            Requirement(
                "Tabulate the proportion of missing data of every variable.",
                "should",
                "check",
                "items:check_profile_quality",
            ),
            Requirement(
                "Explore the patterns of missing data, such as which variables are missing "
                "together.",
                "should",
                "different",
                "code finds a column whose missing cells concentrate in one level of another "
                "column and records an anomaly; no contract item has to answer it, and joint "
                "missingness of several variables is not tabulated",
            ),
            Requirement(
                "Compare the observed characteristics of complete and incomplete records.",
                "should",
                "missing",
                "the stage counts complete rows of the question variables only",
            ),
            Requirement(
                "Assess the predictors of missingness.",
                "should",
                "missing",
                "no step models whether a record is complete",
            ),
        ),
        roadmap="observed_data",
        consumers=("wire:dataset.snapshot/v1.profile", "logos_dataset.story:build_story"),
    ),
    # STRATOS, metadata setup: labels, plausibility limits, missing-value codes and units.
    MethodCard(
        "dictionary",
        _STRATOS,
        _STRATOS_SOURCE,
        (
            Requirement(
                "Record the metadata of every variable: label, plausibility limits, "
                "missing-value codes and unit.",
                "should",
                "check",
                "items:check_dictionary",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.dictionary",
            "logos_hypothesis.coverage:universe",
            "logos_experiment_design.covariates:apply_defaults",
        ),
    ),
    # STRATOS, data cleaning: keep source and derived data apart and document every rule. Its
    # one quote: "All changes to the SAP should be well motivated, and well documented".
    MethodCard(
        "cleaning_recipe",
        _STRATOS,
        _STRATOS_SOURCE,
        (
            Requirement(
                "Implement every cleaning rule as code, never as a manual edit.",
                "should",
                "check",
                "items:check_cleaning_recipe",
            ),
            Requirement(
                "Document every derivation from the source data with its reason: each step "
                "cites the anomaly it answers.",
                "should",
                "check",
                "data.recipe:recipe_refusal",
            ),
            Requirement(
                "Keep the source data unaltered and separate from the derived data.",
                "should",
                "missing",
                "the cleaned table is rebuilt from the recipe and its replay hash is compared, "
                "but no check compares the source file with its recorded hash after cleaning",
            ),
            Requirement(
                "Document every change that a screening finding forces on the analysis plan: "
                "a stated rule that rules out values of a question variable becomes a plan "
                "requirement instead of a step.",
                "should",
                "check",
                "items:check_cleaning_recipe",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.cleaning_recipe",
            "logos_execution.data.tables:cleaning_recipe",
            "logos_experiment_design.releases:cleaning_recipe",
        ),
    ),
    # TARMOS Step 1a: the research question "should (generally) be done without consideration
    # of the missing data".
    MethodCard(
        "question_map",
        _TARMOS,
        _TARMOS_SOURCE,
        (
            Requirement(
                "Identify the exposure and the outcome of the research question.",
                "should",
                "check",
                "items:check_question_map",
            ),
            Requirement(
                "Identify them without consideration of the missing data.",
                "should",
                "missing",
                "the check requires both in the map but no check orders the map before the "
                "profile or the cleaning, and the agent can read the missing shares first",
            ),
            Requirement(
                "Identify the confounders of the research question.",
                "should",
                "different",
                "the map may list covariates but no check requires one; confounder selection "
                "belongs to the experiment design stage",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.question_map",
            "logos_hypothesis.hypotheses:question_columns",
            "logos_hypothesis.evidence.evidence_map:_testable",
        ),
    ),
    # Datasheets, Composition: recommended data splits and the rationale behind them.
    MethodCard(
        "split",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "State the recommended data splits and the rationale behind them.",
                "should",
                "check",
                "items:check_split",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.split",
            "logos_execution.data.tables:split_unit",
            "logos_experiment_design.plan:lock_for",
        ),
    ),
    MethodCard(
        "data_checks",
        _SCHMIDT,
        _SCHMIDT_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Check inadmissible values: every question column has a check, every numeric "
                "exposure and outcome has a two-sided range with a source mark (a covariate may "
                "record a reason instead), and a failing check becomes an anomaly.",
                "must",
                "check",
                "items:check_data_checks",
            ),
            Requirement(
                "Check contradictions: impossible combinations of several variables.",
                "should",
                "check",
                "derived:refresh_cross_rules",
            ),
            Requirement(
                "Check unexpected distributions of one numeric column: values far from its "
                "median and a lopsided middle, by robust measures.",
                "should",
                "check",
                "anomalies:numeric_anomalies",
            ),
            Requirement(
                "Check unexpected associations, including associations with process variables "
                "such as examiner or time, and distributions against an expectation.",
                "should",
                "missing",
                "no step compares a distribution with an expectation or looks for an effect of "
                "a process variable; statistical graphics are outside the scope of this stage, "
                "which publishes no figure",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.data_checks",
            "logos_hypothesis.coverage:leaking",
            "logos_execution.data.tables:cleaning_recipe",
        ),
    ),
    # Datasheets, Composition: whether the dataset is a sample and represents a larger set.
    MethodCard(
        "fitness",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            # (level assigned)
            Requirement(
                "State whether the dataset is all possible instances or a sample, and how it "
                "was drawn; unknown is an allowed answer.",
                "must",
                "check",
                "items:check_fitness",
            ),
            # (level assigned)
            Requirement(
                "Name the larger set and say whether the sample represents it.",
                "must",
                "check",
                "items:check_fitness",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.pair_fitness",
            "logos_hypothesis.engine:_prelude_snapshot",
            "logos_execution.report.claims:data_limits",
        ),
    ),
    MethodCard(
        "disclosure",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Say whether individuals can be identified, directly or in combination with "
                "other data.",
                "should",
                "different",
                "the data card hides counts below min_cell (items:check_disclosure) and the "
                "questions step avoids possible-PII variables; the stage writes no statement "
                "on identifiability",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.sensitive_columns",
            "logos_execution.sensitive:framing_fields",
            "logos_hypothesis.dataset_inputs:read_dataset",
        ),
    ),
    # Schmidt, integrity: the correspondence between multiple data sets.
    MethodCard(
        "harmonisation",
        _SCHMIDT,
        _SCHMIDT_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Check that a second data set corresponds to the first for every question "
                "column: a paired column or a recorded absence, and enough overlap of levels.",
                "must",
                "check",
                "items:check_harmonisation",
            ),
        ),
        roadmap="observed_data",
        consumers=(
            "wire:dataset.snapshot/v1.sources",
            "logos_experiment_design.tools.validation:validation_problems",
        ),
    ),
    MethodCard(
        "gap_readings",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Say a reading of a gap as a reading: it names both columns and every level, "
                "holds no number and is never a confirmed fact.",
                "must",
                "check",
                "gaps:_known_gate",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_data_card",),
    ),
    MethodCard(
        "method_notes",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "State how the data were collected from the documentation, each note on a "
                "passage found in a document the run read.",
                "should",
                "check",
                "method_notes:_stands",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_data_card",),
    ),
    MethodCard(
        "label_groups",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Group many labels by meaning only as a proposal: every label in one group, "
                "every group large enough.",
                "should",
                "check",
                "label_groups:_each_once",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_data_card",),
    ),
    MethodCard(
        "order_encodings",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Code ordered text labels as numbers only as a proposal: every label once, numbers "
                "that rise and agree with the numbers of each label.",
                "should",
                "check",
                "orders:_agree",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_snapshot",),
    ),
    MethodCard(
        "investigation",
        "Resampling-Based Multiple Testing, single-step minP (Westfall and Young 1993)",
        "https://doi.org/10.1002/9780470316535",
        (
            Requirement(
                "Keep a relation as a lead only when its p value is below the noise bar that "
                "shuffles of the target give the best of all candidates, on the exploration rows.",
                "must",
                "check",
                "leads:_target",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_snapshot",),
    ),
    MethodCard(
        "question_variants",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Offer a variant of the question only as an option, with the rows code counted, "
                "and only when it fills more rows than the question.",
                "should",
                "check",
                "variants:_more_rows",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_data_card",),
    ),
    MethodCard(
        "gap_search",
        _DATASHEETS,
        _DATASHEETS_SOURCE,
        (
            Requirement(
                "Name the restrictions (licence, fees) of an external resource before relying "
                "on it: only an open-access candidate is imported.",
                "should",
                "check",
                "tools.public:_not_importable",
            ),
        ),
        roadmap="observed_data",
        consumers=("logos_dataset.handoff:build_data_card",),
    ),
)


# The boundary map: where a model's output enters the snapshot, and what controls it. A field may
# have several rows. A row says what the code does today, including what it leaves open.
BOUNDARIES = (
    Boundary("id", "derive", "handoff:build_snapshot"),
    Boundary("version", "derive", "handoff:build_snapshot"),
    # Empty: the stage has no upstream hand-off object.
    Boundary("pinned", "derive", "handoff:build_snapshot"),
    Boundary("sources", "derive", "prelude:read_sources"),
    Boundary("sources", "check", "items:check_sources"),
    # The agent states measurement, design, sampling and the larger set. Only a self-selected
    # sample that "represents" the larger set is refused; the statements stay marked model, even
    # with a quote, until the researcher confirms them, and a sample that is not known stays
    # unconfirmed after the researcher approves.
    Boundary("sources.attributes", "bound", "tools.dictionary:ATTRIBUTES_RULES"),
    # The agent writes the value map of a pair. Code computes the overlap of levels and the
    # item fails below the minimum; it does not test that the two columns mean the same thing.
    Boundary("sources.harmonisation", "check", "items:check_harmonisation"),
    Boundary("dictionary", "derive", "prelude:_row"),
    # The role is a model's choice from a closed set. Code refuses a question role on a column
    # the recipe cuts; no code tests the role against the data. The Data Auditor reads it.
    Boundary("dictionary.role", "bound", "tools.dictionary:ROW_RULES"),
    Boundary("dictionary.role", "judge", "the Data Auditor: provenance"),
    # A model may only propose an order for a nominal text variable that passes the order check;
    # the proposal is a gap of the card and the measure stays as the profile read it.
    Boundary("dictionary.measure", "derive", "describe:apply_model"),
    Boundary("dictionary.meaning", "bound", "tools.dictionary:ROW_RULES"),
    Boundary("dictionary.meaning", "judge", "the Data Auditor: provenance"),
    # A unit needs a source mark (or a recorded no_unit); the unit itself is not tested.
    Boundary("dictionary.unit", "bound", "items:check_dictionary"),
    Boundary("dictionary.unit", "judge", "the Data Auditor: provenance"),
    Boundary("cleaning_recipe", "check", "items:check_cleaning_recipe"),
    # A step must cite an anomaly and may not cut a question variable; the hash comes from code.
    Boundary("cleaning_recipe.steps", "check", "data.recipe:recipe_refusal"),
    Boundary("cleaning_recipe.hash", "derive", "tools.cleaning:_store_recipe"),
    Boundary("question_map", "check", "items:check_question_map"),
    # The kind and coverage are a model's choice from closed sets. Whether a column is an
    # exact cover or a proxy is not tested, except that a population names real levels; the fitness
    # verdict reads the stated coverage.
    Boundary("question_map.coverage", "bound", "tools.question:_map_refusal"),
    Boundary("question_map.levels", "check", "tools.question:_levels_refusal"),
    # The columns must exist in the dictionary and may not be cut; suitability is not tested.
    Boundary("question_map.column", "check", "tools.question:_map_refusal"),
    Boundary("split", "derive", "derived:refresh_split"),
    Boundary("split", "check", "items:check_split"),
    Boundary("source_roles", "derive", "handoff:build_snapshot"),
    Boundary("sensitive_columns", "derive", "sensitive:standing_marks"),
    Boundary("table_limits", "derive", "derived:verdict"),
    Boundary("data_checks", "derive", "derived:run_checks"),
    # The agent proposes a check; code validates its shape and its columns and runs it.
    Boundary("data_checks.checks", "check", "tools.cleaning:CHECK_RULES"),
    # Every tier stays proposed in this stage: a passage code found that names the column is kept
    # as evidence for the researcher, who is asked about the order only in a later stage.
    Boundary("timeline", "derive", "derived:timeline_of"),
    Boundary("timeline", "bound", "items:check_dictionary"),
    # A finding is measured by code; a rule only a model states adds one, never a value.
    Boundary("findings", "derive", "workspace:put_findings"),
    Boundary("pair_fitness", "derive", "derived:pair_fitness_of"),
    Boundary("sensitivity_requests", "derive", "derived:sensitivity_requests"),
    # Only the researcher's own yes on the card, or the same yes an earlier run recorded on the
    # same file, enters the list; an answer the agent picks in an auto run confirms nothing.
    Boundary("confirmations", "derive", "confirmations:snapshot"),
    # The agent picks the column a search starts from, among those findings are about; code
    # computes every p value and the noise bar, and keeps a lead only below the bar.
    Boundary("leads", "derive", "leads:search"),
    Boundary("leads", "check", "leads:_target"),
)
