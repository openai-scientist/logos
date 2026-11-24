"""Run settings of the dataset engine. The Platform sends them with each run (admin API)."""

from typing import Self

from pydantic import BaseModel, Field, model_validator


class DatasetSettings(BaseModel):
    # the outcome task states the scientific objective in place of a list of items to turn green,
    # the agent may record research leads (``record_leads``) for the stages after it, put a
    # question of its own to the researcher (ask_researcher) and write its own stage review account
    outcome_tasks: bool = False
    min_cell: int = Field(5, ge=1)  # a category with fewer rows shows no count
    high_missing: float = Field(0.5, gt=0, le=1)  # missing share above which a column is flagged
    # a model rewrites each question of a gate in plain words for a beginner; code keeps the rewrite
    # only when it says the same thing (numbers, column names, option ids), else the words of code
    plain_questions: bool = True
    # a model drafts the link between the question and the columns before the agent starts, so
    # the researcher is asked the first questions early; code refuses a draft that breaks the rules
    draft_map: bool = True
    # a model phrases, for the question, the consequence the table gives each finding the card puts
    # first; code keeps a sentence only when it names a given finding and holds no number
    phrase_consequences: bool = True
    # an agent reads the documentation of a source for how people were recruited, when the data
    # were collected and how each column of the question is measured; each note needs its quote
    read_methods: bool = True
    # an agent proposes groups for the many labels of a column of the question; code checks that
    # every label is in one group and every group is large enough; the data do not change
    group_labels: bool = True
    group_levels_min: int = Field(8, ge=3)  # listed levels from which a column is offered
    # when most rows cannot answer the question, an agent proposes variants that replace one of
    # its columns; code counts the rows and keeps only variants that fill more of them
    propose_variants: bool = True
    variant_share_below: float = Field(0.5, gt=0, le=1)  # share of complete rows below which
    # rows a model may read of the exploration part, only for a source on the platform with an
    # open licence (an upload too); a local file stays aggregate only; 0 turns it off
    public_sample_rows: int = Field(20, ge=0)
    # the most of a column's values code sets to missing by the limit of the kind a model named for
    # it (an age above what any person lived); above it the kind is refused as not fitting the data
    auto_fix_share_max: float = Field(0.01, ge=0, le=1)
    # an agent codes the ordered text labels of a column of the question as numbers; code checks
    # the coding and the researcher confirms it; the values do not change
    encode_orders: bool = True
    top_findings: int = Field(5, ge=1)  # findings the data card puts first, ranked by their impact
    max_levels: int = Field(30, ge=2)  # values listed per variable
    text_codes_max: int = Field(5, ge=0)  # text codes allowed in an otherwise numeric column
    numeric_share: float = Field(0.98, gt=0, le=1)  # share of cells that must parse
    ordinal_max_levels: int = Field(11, ge=2)  # integer columns up to this many levels are ordinal
    # rows kept for exploration; the experiment tree grows only on them, so half of the rows
    exploration_fraction: float = Field(0.5, gt=0, lt=1)
    # a run with its own question also keeps exploration rows, when the confirmation part stays
    # large enough; off, only a run that looks for its question in the data has them
    split_keeps_exploration: bool = True
    # rows kept as a reserve when the confirmation part stays large enough (split decision);
    # calibrated on 200 planted and 200 null simulated tables of the recovery bench of execution
    # (task bench:recovery): main effect power 200/200, planted candidate confirmed 191/200, a
    # false supported claim on 10 of the 200 null tables
    reserve_fraction: float = Field(0.15, ge=0, lt=1)
    # complete rows below this are a small table: no reserve, an exploration part of
    # ``split_small_exploration`` and a weak confirmation the plan states; it rejects no table
    split_min_rows: int = Field(200, ge=1)
    split_small_exploration: float = Field(0.7, gt=0, lt=1)  # rows explored in a small table
    # a split by unit gives every part at least this many units (a few units give standard errors
    # that cannot be trusted); with fewer units the table is not split
    split_min_units: int = Field(30, ge=2)
    split_effect_size: float = Field(0.2, gt=0)  # standardised effect the confirmation part detects
    # the exploration share is lowered when the confirmation part would detect less than this
    # standardised effect (a medium one: no smallest effect of interest exists at this stage), but
    # never under ``split_min_exploration``; at the default it equals ``exploration_fraction``, so
    # the share is not lowered; set it lower to let a weak confirmation part take rows back
    split_target_effect: float = Field(0.5, gt=0)
    split_min_exploration: float = Field(0.5, gt=0, lt=1)
    split_alpha: float = Field(0.05, gt=0, lt=1)  # two-sided level of that power calculation
    split_power: float = Field(0.8, gt=0, lt=1)  # power of that calculation
    # screening of the primary table; every value below is a starting value, not yet calibrated
    missing_pattern_share: float = Field(0.05, gt=0, le=1)  # rows in one missing pattern reported
    co_missing_jaccard: float = Field(0.5, gt=0, le=1)  # overlap of two missing masks reported
    # a gate is a set of levels of one column at which another column never has a value; measured
    # on two Stack Overflow surveys and on a catalogue of AI models. The open levels must hold at
    # least this filled share of the column, and the closed levels this share of the rows
    gated_open_min: float = Field(0.5, gt=0, le=1)
    gated_share_min: float = Field(0.05, gt=0, le=1)
    # chance that a level is empty only because the column is often empty, under which it closes
    gated_chance_max: float = Field(1e-6, gt=0, lt=1)
    # a row has stopped when this share of the core columns are empty at the end of the file; a
    # column is core when this share of the rows answered it or a gate closes it for them
    # the gap, on the scale of a correlation, from which a column tells the rows that have an
    # outcome from the rows that lack it
    completers_min_effect: float = Field(0.1, gt=0, lt=1)
    completers_max_columns: int = Field(10, ge=1)  # most such columns kept per outcome
    break_off_tail_share: float = Field(0.3, gt=0, le=1)
    break_off_core_fill: float = Field(0.5, gt=0, le=1)
    break_off_min_columns: int = Field(10, ge=2)  # fewest core columns read for stopping
    break_off_share_min: float = Field(0.01, gt=0, le=1)  # share of the rows that stop, reported
    mcar_alpha: float = Field(0.01, gt=0, lt=1)  # p-value of Little's test below which it reports
    little_max_columns: int = Field(20, ge=2)  # most numeric columns of Little's test
    missing_model_alpha: float = Field(0.01, gt=0, lt=1)  # false discovery rate of predictors
    missing_model_auc: float = Field(0.6, gt=0.5, le=1)  # AUC of a missing-cell model reported
    missing_model_max_predictors: int = Field(10, ge=1)  # most predictors in that model
    zero_excess_min: float = Field(0.1, gt=0, le=1)  # zeros of a count above its fit reported
    zero_share_min: float = Field(0.2, gt=0, le=1)  # zeros of a column with decimals reported
    # share at an end of a scale reported; a rule of thumb for the possible scores of a survey
    # (Terwee et al. 2007, after McHorney and Tarlov 1995), not a finding about tabular data
    floor_ceiling_share: float = Field(0.15, gt=0, le=1)
    floor_ceiling_min_levels: int = Field(8, ge=3)  # fewest distinct values for that reading
    rounding_whipple: float = Field(1.5, gt=1, le=5)  # Whipple index reported
    rounding_min_levels: int = Field(20, ge=2)  # fewest distinct values for that reading
    rare_event_share: float = Field(0.05, gt=0, le=0.5)  # smaller of two classes reported below it
    sparse_level_rows: int = Field(10, ge=2)  # rows below which a level is sparse
    # rows below which a level cannot show half a standard deviation (80% power, two-sided 5%)
    sparse_level_thin_rows: int = Field(32, ge=2)
    sparse_level_thin_even_ratio: float = Field(0.5, gt=0, le=1)  # of an even split, also needed
    sparse_level_thin_share: float = Field(0.5, gt=0, lt=1)  # share of parameters on thin levels
    mixed_type_min_share: float = Field(0.01, gt=0, le=0.5)  # rarer kind of cell reported from it
    long_text_ratio: float = Field(10.0, gt=1)  # times the median length of a column: a long cell
    long_text_min_chars: int = Field(100, ge=1)  # a cell shorter than this is never long
    cluster_min_units: int = Field(10, ge=2)  # fewest units of a column read as a cluster
    cluster_icc_min: float = Field(0.1, gt=0, le=1)  # intraclass correlation reported
    drift_fraction: float = Field(1 / 3, gt=0, le=0.5)  # rows compared at each end of the order
    drift_min_d: float = Field(0.2, gt=0, le=1)  # Kolmogorov-Smirnov distance reported
    drift_alpha: float = Field(0.01, gt=0, lt=1)  # p-value limit after Bonferroni
    linear_vif: float = Field(10.0, gt=1)  # variance inflation factor reported
    linear_max_missing: float = Field(0.5, ge=0, le=1)  # most missing share of a column it reads
    positivity_bound: float = Field(
        0.05, gt=0, lt=0.5
    )  # preference for a contrast counted as extreme
    positivity_share_max: float = Field(0.05, gt=0, le=1)  # share of extreme rows reported
    positivity_min_rows_per_parameter: float = Field(10.0, gt=0)  # below it, no conclusion
    # a pair of numeric columns with one unit is a consistency candidate when the rarer order holds
    # for more than none and at most this share of the rows where both are present
    order_violation_max: float = Field(0.15, gt=0, lt=0.5)
    # rules between columns that code proposes from the table (cross_rules); every value below is a
    # starting value, tried on a table with planted contradictions and on real tables
    cross_rule_min_rows: int = Field(30, ge=1)  # fewest rows a rule is read on
    # share of the rows a rule may break and still be a candidate; the pair order uses
    # order_violation_max
    cross_rule_violation_max: float = Field(0.15, gt=0, lt=0.5)
    # a column empty at a level of a gate column: most share of that level that is filled
    cross_gate_violation_max: float = Field(0.02, gt=0, lt=0.5)
    # a column holding one value at a level: most share of that level that holds another value, and
    # most share of the rows outside the level that may hold the value too
    cross_conditional_violation_max: float = Field(0.02, gt=0, lt=0.5)
    cross_conditional_outside_max: float = Field(0.5, gt=0, le=1)
    cross_sum_tolerance: float = Field(0.01, ge=0, lt=1)  # relative gap of a total and its parts
    # age at which a count of years of work or study is assumed to start: the band of an age column
    # bounds the years its holders can have. An assumption the researcher confirms with the rule
    cross_start_age: int = Field(14, ge=0)
    cross_order_min_rank_r: float = Field(0.3, ge=0, le=1)  # rank correlation of an ordered pair
    cross_rules_per_family: int = Field(10, ge=1)  # rules kept of each family
    # numeric columns compared for near-copies and for a unit that changes between groups of rows;
    # with more, the first ones in file order are compared and the data card records the limit
    numeric_compare_max: int = Field(200, ge=2)
    screening_threads: int = Field(4, ge=1)  # screening checks that run side by side
    # share of the filled values of a categorical column that a written value cut may set to
    # missing; a rule that cuts more is a wrong rule, and the cut is refused
    cut_share_max: float = Field(0.05, gt=0, le=1)
    # the same limit for a numeric column that is not a key; larger because a numeric column
    # holds real impossible values more often. A starting value until calibrated
    numeric_cut_share_max: float = Field(0.25, gt=0, le=1)
    # share of identical rows above which the table gets a duplicate_rows anomaly
    duplicate_share_max: float = Field(0.01, ge=0, lt=1)
    # filled share of a row's columns from which it can count as a copy of an earlier row; people
    # who stopped after a few answers match each other without any record being entered twice
    duplicate_min_filled_share: float = Field(0.5, gt=0, le=1)
    # a numeric column has extreme values when one lies this many robust spreads from its median
    # (outlier_distance) or when its quartile skewness reaches skew_max (0 to 1)
    outlier_distance: float = Field(10.0, gt=0)
    skew_max: float = Field(0.5, gt=0, le=1)
    # an amount is reported as perhaps in many units when the 90th percentile of the medians by
    # currency is this many times their 10th; 386 on a salary in many currencies, 18 once converted
    mixed_unit_ratio: float = Field(100.0, gt=1)
    # association with the outcome from which a column is flagged as a leakage suspect
    leakage_threshold: float = Field(0.95, gt=0, le=1)
    # association with the outcome from which a column below that level is named as of unknown
    # order: nothing says it was fixed before the outcome. 0.5 is Cohen's large effect for a
    # correlation and for Cramér's V (Cohen 1988, Statistical Power Analysis, 2nd ed., 3.2 and 7.2)
    order_unconfirmed_threshold: float = Field(0.5, gt=0, le=1)
    # least share of a primary column's levels a validation column must also have
    harmonise_min_overlap: float = Field(0.5, ge=0, le=1)
    # what a pair needs per parameter in the rows that confirm: events for a categorical outcome,
    # complete rows for a number. Ten is the rule usually traced to Peduzzi et al. 1996 (J Clin
    # Epidemiol 49:1373); Vittinghoff and McCulloch 2007 (Am J Epidemiol 165:710) relax it. Below
    # the floor a pair stays descriptive. Starting values until calibrated
    pair_strength_per_parameter: float = Field(10.0, gt=0)
    pair_floor_per_parameter: float = Field(5.0, gt=0)
    # share of the rows lost to incomplete cases from which a pair's missing data limit it
    pair_missing_share_max: float = Field(0.2, gt=0, le=1)
    # share of the rows lost on the weakest pair above which the whole table is a limit of the
    # question: most rows then say nothing about it
    most_rows_incomplete_share: float = Field(0.5, gt=0, le=1)
    # share of the rows a check reads that may fail before its rule needs correcting or confirming
    check_fail_share_max: float = Field(0.2, gt=0, le=1)
    retry_base_delay: float = Field(2.0, ge=0)  # model client backoff base, seconds
    describe_batch: int = Field(30, ge=1)  # variables described per model call
    describe_parallel: int = Field(6, ge=1)  # describe calls that wait for the model side by side
    # research questions proposed per call; the question gate holds 2–4 options (these + rewrite)
    max_questions: int = Field(3, ge=1, le=3)
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)  # largest data file read from a zip
    document_max_bytes: int = Field(50_000_000, ge=1)  # largest documentation file read from a zip
    document_max_chars: int = Field(2_000_000, ge=1)  # text kept per documentation file
    document_max_pages: int = Field(200, ge=1)  # pages of a PDF read per documentation file
    document_read_chars: int = Field(6000, ge=100)  # text one read_document call returns
    # a quote shorter than this cannot stand for a passage of the documentation
    quote_min_chars: int = Field(10, ge=1)
    # the passages of the documentation that name a column, shown with it when the columns are
    # dated against the exposure and the outcome: how many, and how long each may be
    dating_passages: int = Field(3, ge=1)
    dating_passage_chars: int = Field(600, ge=50)
    # the prose of the documentation that names no single column, shown to the call that writes
    # the dataset's unit of observation and description: at most this many characters
    describe_prose_chars: int = Field(2000, ge=100)
    # a local runner may take this long to answer a job; the job then counts as failed
    local_job_timeout_seconds: int = Field(1800, ge=1)
    # how often a computation over a table that is still going says so to the researcher
    progress_every_seconds: float = Field(10.0, gt=0)
    # the run may search public repositories: for a dataset when it has none, for the gaps of its
    # question map, and for a probability sample beside a self-selected one
    discover: bool = True
    discover_per_source: int = Field(10, ge=1)  # hits asked of each repository per search
    discover_max_shown: int = Field(8, ge=1)  # candidates kept per search
    discover_passes: int = Field(2, ge=1)  # searches per reason in one run
    # largest public file offered as open and imported without an upload
    discover_max_bytes: int = Field(200_000_000, ge=1)

    # the harness settings the stage runs with: the screening, the questions and the reads of one
    # turn run beside each other; the stage ends its repairs at its time limit; code puts right an
    # argument that differs from an allowed value only in case; a tool answer names the items it
    # changed; a task after one that ran out starts from what that one left
    concurrency: int = Field(2, ge=1, le=8)
    enforce_budgets: bool = True
    normalize_arguments: bool = True
    push_progress: bool = True
    continue_tasks: bool = True

    @model_validator(mode="after")
    def _parts_fit(self) -> Self:
        if self.exploration_fraction + self.reserve_fraction >= 1:
            raise ValueError("exploration_fraction and reserve_fraction must leave rows to confirm")
        if self.pair_floor_per_parameter > self.pair_strength_per_parameter:
            raise ValueError("pair_floor_per_parameter cannot exceed pair_strength_per_parameter")
        return self
