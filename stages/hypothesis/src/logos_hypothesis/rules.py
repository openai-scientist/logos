"""Hard rules stated in a prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in its prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_hypothesis``. A rule marked ``content``
is a judgment the model makes; code cannot verify it, so the prompt gives it as guidance.

``METHOD_CARDS`` (at the end) records, for each contract item, what the published method asks and
which code enforces it.
"""

from logos_engine.harness.rules import Boundary, MethodCard, Requirement, Rule

LEVELS = ("must", "should")
STATUSES = ("check", "guidance", "different", "missing")
#: derive: code sets the value and no model text enters it. bound: the value is restricted to a
#: closed set, a length or a shape; whether it is right is not tested. check: code tests the value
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


ENGINE = (
    Rule(
        "Search and screening use only a locked protocol.",
        "evidence.screening:_screen",
    ),
    Rule(
        "only columns of its dictionary.",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "run_search takes only search strings of the protocol.",
        "evidence.search:_run_search",
    ),
    Rule("A source that failed has no finding", "evidence.search:check_search_log"),
    Rule("A source that answers HTTP 429 is an external gap", "evidence.search:failed_sources"),
    Rule("Code asks only the sources the protocol names", "evidence.search:_to_ask"),
    Rule("A round whose queries all ran before is refused.", "evidence.search:_run_search"),
    Rule(
        "once such a call is ready (the protocol is locked, a round has run, the cards are "
        "written), finish: code makes it next, not you.",
        "evidence.search:first_search_call",
    ),
    Rule(
        "You do not write search strings: code composes them from the concepts.",
        "evidence.protocol:compose_queries",
    ),
    Rule(
        "A query that ran before is not sent again.",
        "evidence.search:_run_search",
    ),
    Rule(
        (
            "A cell with no study is a true_gap only when at least two sources returned hits "
            "for it, no page of them was full (hits at the limit), every record they returned "
            "was screened and no card without an effect exists"
        ),
        "evidence.evidence_map:contribution_type",
    ),
    Rule("has every record screened by two screeners", "evidence.screening:check_screening"),
    Rule("read on its title alone and never included", "evidence.screening:_screen"),
    Rule("After max_search_rounds rounds no round runs", "evidence.search:_run_search"),
    Rule("once the stage has spent search_budget_share of its", "evidence.search:_run_search"),
    Rule("The PRISMA counts come from code.", "evidence.search:build_prisma"),
    Rule(
        "Only a screened, included record is eligible; found records not screened are counted "
        "apart.",
        "evidence.capture:search_coverage",
    ),
    Rule(
        "Over the two sources with most eligible records code estimates the eligible records "
        "neither found (Chapman's capture-recapture estimate); the estimate is not defined when "
        "the two share no eligible record",
        "evidence.capture:estimate",
    ),
    Rule(
        "That is an amendment: it needs amendment_reason",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "Code picks the records a round screens: at most max_screened_per_round",
        "evidence.screening:round_room",
    ),
    Rule("in turn from the queries in their source rank order", "evidence.screening:round_robin"),
    Rule(
        "Screening stops once the stage has spent search_budget_share of its tokens, the first "
        "round too; what is screened stays.",
        "evidence.screening:_screen",
    ),
    Rule(
        "A record left out is counted in PRISMA as not screened with its reason",
        "evidence.search:build_prisma",
    ),
    Rule("the stopping rule reads only the screened records", "evidence.search:check_stopping"),
    Rule(
        "Past either limit code records a rule still unmet as a gap of the review and gives no "
        "task to repair it",
        "engine:_stopping",
    ),
    Rule(
        "Once the researcher approved a selection of hypotheses, code refuses write_protocol and "
        "lock_protocol",
        "evidence.protocol:frozen_after_selection",
    ),
    Rule("Do not ask to screen a record left out", "evidence.screening:_screen"),
    Rule(
        "A claim's exposure and outcome columns are columns of its two concepts",
        "hypotheses:_outside_concept",
    ),
    Rule(
        "Each quote is copied from the abstract and each number is in its quote.",
        "evidence.cards:card_problems",
    ),
    Rule("column belongs to at most one concept.", "evidence.protocol:_refusal"),
    Rule("appraise every card.", "evidence.appraisal:check_appraisal"),
    Rule("Counts, gaps and testability come from code", "evidence.evidence_map:build_map"),
    Rule("give outcome_sides", "evidence.evidence_map:_side_problem"),
    Rule(
        "A cell whose appraised cards are all high risk is never read as a replication",
        "evidence.evidence_map:contribution_type",
    ),
    Rule(
        "code sets a certainty ceiling for each cell",
        "evidence.evidence_map:certainty_ceiling",
    ),
    Rule(
        'Nor does an effect that the concept check judged "different"',
        "evidence.evidence_map:placed_effects",
    ),
    Rule(
        "on a cell of the evidence map, cites only cards in that cell; off the map, only stored "
        "cards",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "gap: it sits on a chosen gap cell and cites at least one card of that cell",
        "hypotheses:basis_problems",
    ),
    Rule(
        "question: an exposure column the question_map names as an exposure, an outcome column "
        "it names as an outcome, or a column the researcher typed about the selection",
        "hypotheses:basis_problems",
    ),
    Rule("theory: a mechanism sentence", "hypotheses:basis_problems"),
    Rule(
        "A question or theory hypothesis may name a pair that is not a cell of the map",
        "hypotheses:_draft",
    ),
    Rule(
        "gets a map label from code (supported_prior, contested, no_prior, unmapped)",
        "hypotheses:map_label",
    ),
    Rule(
        "the outcome column is not a key, no exposure or outcome column is a date,",
        "column_logic:table_refusals",
    ),
    Rule(
        "the exposure is not a near copy of the outcome (a near_copy finding of the snapshot); "
        "code refuses it",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "makes a claim (exposure, outcome, prediction) that no other hypothesis makes",
        "hypotheses:check_hypotheses",
    ),
    Rule(
        "names at least one confounder. Each one cites cards of its cell (off the map, stored "
        "cards) or names in column a column of the dictionary outside the claim whose role is "
        "covariate or other; code refuses any other",
        "hypotheses:_confounder_problems",
    ),
    Rule(
        "A rival of kind confounder that names a column of the dictionary outside the claim whose "
        "role is covariate or other, or cards of its cell, as a confounder must, counts as a "
        "confounder its hypothesis names.",
        "hypotheses:rival_confounders",
    ),
    Rule(
        'A claim_type "causal" is an effect under stated assumptions',
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "has a draft estimand with population, exposure contrast, outcome and summary measure,"
        " none empty",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "gets its falsification from code, from the prediction and the columns",
        "falsification:falsification",
    ),
    Rule(
        "lists exposure and outcome columns of the dictionary, and its cell is testable with the "
        "dataset",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "code refuses a column known to come after the outcome",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "an exposure column is not a key, not the outcome itself, not a covariate and not a column "
        "that a confirmed tier of the timeline puts after the outcome; code refuses it",
        "column_logic:refusals",
    ),
    Rule(
        "proposed again, such a claim is kept and a selection may hold it",
        "hypotheses:_column_risks",
    ),
    Rule(
        "are sent back once; proposed again they are kept and the researcher sees the risk",
        "hypotheses:_column_risks",
    ),
    Rule(
        "written on the hypothesis as a risk for the researcher and is not sent back",
        "hypotheses:_column_risks",
    ),
    Rule(
        "An amendment keeps every concept of the earlier version with its key and its columns; "
        "code refuses one that drops a concept, renames its key or removes a column",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "needs amendment_reason, the reason the protocol changes; code refuses it without one",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "propose hypotheses on about hypotheses_min distinct exposure-outcome pairs",
        "hypotheses:pool_gaps",
    ),
    Rule(
        "Every column pair of a chosen cell counts toward it",
        "hypotheses:_offered_pairs",
    ),
    Rule(
        "the item stays red and names the chosen gaps that hold none",
        "hypotheses:unanswered_gaps",
    ),
    Rule("code refuses a second claim on the same column pair", "hypotheses:_draft"),
    Rule(
        "selection holds at least hypotheses_min distinct pairs",
        "hypotheses:_set_problems",
    ),
    Rule(
        "always for an outcome the researcher approved even when no concept lists it",
        "hypotheses:unread_outcomes",
    ),
    Rule(
        "hold no more pairs than hypotheses_min, every one stays and code makes the selection",
        "hypotheses:selection_call",
    ),
    Rule(
        "select_set with at least two known hypotheses that make distinct claims",
        "hypotheses:_set_problems",
    ),
    Rule(
        "the student gave a topic, a question and why it matters (each part non-empty",
        "student_claim:claim_refusal",
    ),
    Rule(
        "Code stores that claim as the first hypothesis with origin student, writing every field",
        "student_claim:student_hypothesis",
    ),
    Rule(
        "lists each pair that clears the false discovery rate as a candidate",
        "exploration:candidates",
    ),
    Rule("with scan_rank set to its rank", "exploration:candidate_trace"),
    Rule("you cannot give basis data any other way", "hypotheses:trace_problems"),
    Rule(
        "A hypothesis with basis gap sits on a cell of the chosen gaps; code refuses it on any "
        "other cell",
        "gaps:outside_refusal",
    ),
    Rule(
        "code refuses a hypothesis with basis gap off the chosen gaps",
        "gaps:outside_refusal",
    ),
    Rule(
        "code checks that neither is empty and neither holds a number",
        "gaps:anatomy_problems",
    ),
    Rule(
        "Code selects the claim of the student whatever ids you give, never lets it into dropped",
        "hypotheses:with_student",
    ),
    Rule(
        "such a check never removes it, and the failed check stays a known gap on its record",
        "hypotheses:known_gaps",
    ),
    Rule(
        "Code lists each target without a hypothesis as not studied",
        "hypotheses:_with_not_proposed",
    ),
    Rule(
        "Code refuses an entry that is no target, that a selected hypothesis studies",
        "coverage:problems",
    ),
    Rule(
        "you may not remove a column from the list",
        "hypotheses:listing_of",
    ),
)

CARDS = (
    Rule(
        "population, setting, design and sample_size each have a value and a quote.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "A quote is copied from the abstract word for word.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "value, ci_low and ci_high are numbers that appear in that effect's quote.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "use no other key.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "value is the effect itself, never a sample size, a year or a p-value.",
        "evidence.cards:_reported_numbers",
    ),
    Rule(
        "ci_low is not above ci_high, and value lies between them.",
        "evidence.cards:_interval_and_sign_problems",
    ),
    Rule(
        "the sign of value matches the direction and the words of the quote.",
        "evidence.cards:_interval_and_sign_problems",
    ),
    Rule(
        "a value above 1 is positive and a value below 1 is negative.",
        "evidence.cards:_interval_and_sign_problems",
    ),
    Rule(
        "copied from the abstract word for word. Each effect has both.",
        "evidence.cards:_meaning_problems",
    ),
    Rule("Each effect has a kind", "evidence.cards:_meaning_problems"),
    Rule("Each effect has an outcome_good", "evidence.cards:_meaning_problems"),
    Rule("never give a column that is not listed.", "evidence.cards:_meaning_problems"),
)

APPRAISAL = (
    Rule(
        "The appraisals have exactly the card_ids of the task",
        "evidence.appraisal:_id_problems",
    ),
    Rule("design is one of", "evidence.models:Appraisal"),
    Rule("risk_of_bias is low, some_concerns or high.", "evidence.models:Appraisal"),
    Rule(
        "population_match is true only when the study's population is the review population",
        "content",
    ),
)

SCREENING = (
    Rule(
        "Answer with one decision for every record shown, and no other record",
        "evidence.screening:_problems",
    ),
    Rule(
        "When include is false, reason is required and is exactly one of",
        "evidence.screening:_problems",
    ),
    Rule("When include is true, reason must be null.", "evidence.screening:_problems"),
)

SUPPORT = (
    Rule(
        "The judgments have exactly the ids of the task",
        "evidence.support:_problems",
    ),
    Rule("verdict is supports, partial or no.", "evidence.support:_Judgment"),
    Rule("of at most", "evidence.support:_Judgment"),
)

CONCEPT = (
    Rule(
        "The judgments have exactly the ids of the task",
        "evidence.concept:_problems",
    ),
    Rule("verdict is same, narrower or different.", "evidence.concept:_Judgment"),
    Rule("of at most", "evidence.concept:_Judgment"),
)

PRIOR_ART = (
    Rule("quote is a passage of at least four words", "hypotheses:_prior_art"),
    Rule("copied word for word from that paper's abstract", "hypotheses:_prior_art"),
    Rule("paper_id is the id of one paper of the task", "hypotheses:_prior_art"),
)

GAP_ANATOMY = (
    Rule("Neither is empty.", "gaps:anatomy_problems"),
    Rule("Write no number in either sentence.", "gaps:anatomy_problems"),
    Rule("Every tag cites a card.", "gaps:tag_problems"),
)

# Levels. The Cochrane rapid review guidance (Garritty 2024) words every item as a
# recommendation, most with "should"; that is its own level and it is "should" here. PRISMA 2020,
# PRISMA-S and PECO state their items as plain instructions ("Specify", "Present") with no
# "must" or "should". For those a requirement is "must" when breaking it can change a conclusion
# and "should" otherwise; both levels are assigned by us, not the standard's. Each assigned
# "must" is marked "(level assigned)" in the comment above it.
#
# Fit. Every standard was written for another field: the Cochrane guidance for rapid reviews of
# the effectiveness of health interventions, PRISMA and PRISMA-S for systematic reviews in
# health, PECO for exposure questions in environmental and occupational health. This stage reviews
# abstracts for exposure-outcome hypotheses in a student's research, so each card is an
# adaptation, and a requirement that does not carry over says so in its status.
#
# Sources. Garritty 2024 (a repository copy of the full text), PRISMA 2020 and PRISMA-S (full text
# from Europe PMC) were read for the items cited. PECO (Morgan 2018) was read only through a
# summary of its web page, not its full text; its cards hold only the four elements the summary
# names.

_COCHRANE = "Cochrane rapid review methods (Garritty 2024), adapted"
_COCHRANE_SOURCE = "https://doi.org/10.1136/bmj-2023-076335"
_PRISMA = "PRISMA 2020 (Page 2021), adapted"
_PRISMA_SOURCE = "https://doi.org/10.1371/journal.pmed.1003583"
# The SAFE procedure (full text from PubMed Central) was read for its stopping rules; the
# heuristics of ASReview users (a fixed number of records, a time budget, a run of irrelevant
# records) were read from its community discussion of how to stop screening.
_SAFE = "SAFE stopping heuristic for prioritised screening (Boetje and van de Schoot 2024), adapted"
_SAFE_SOURCE = "https://doi.org/10.1186/s13643-024-02502-7"
_PRISMA_S = "PRISMA-S (Rethlefsen 2021), adapted"
_PRISMA_S_SOURCE = "https://doi.org/10.1186/s13643-020-01542-z"
_ROBINSON = "Framework to identify research gaps from systematic reviews (Robinson 2011), adapted"
_ROBINSON_SOURCE = "https://doi.org/10.1016/j.jclinepi.2011.06.009"
_PECO = "PECO framework (Morgan 2018), adapted"
_PECO_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6908441/"
_PLATT = "Strong inference (Platt 1964), adapted"
_PLATT_SOURCE = "https://doi.org/10.1126/science.146.3642.347"
_GELMAN_CARLIN = "Design calculations: type S and type M errors (Gelman and Carlin 2014), adapted"
_GELMAN_CARLIN_SOURCE = "https://doi.org/10.1177/1745691614551642"

METHOD_CARDS = (
    # Garritty 2024 recommendations 1, 2 and 3.3, and "allow for changes to the protocol".
    MethodCard(
        "protocol",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Do not search before the protocol is written and locked.",
                "should",
                "check",
                "evidence.search:_run_search",
            ),
            Requirement(
                "Define the eligibility criteria in the protocol: at least one inclusion and one "
                "exclusion criterion.",
                "should",
                "check",
                "evidence.protocol:WriteProtocolArgs",
            ),
            Requirement(
                "Describe in the protocol the methods of study selection, data extraction, risk "
                "of bias and synthesis.",
                "should",
                "missing",
                "the protocol holds the question, PECO, concepts, eligibility criteria, sources, "
                "search strings and the first year; the other methods are fixed in code and are "
                "not written into the protocol",
            ),
            Requirement(
                "Give the methodological reason when the search date is restricted.",
                "should",
                "missing",
                "year_min is recorded in the protocol and has no field for its reason",
            ),
            Requirement(
                "Involve the knowledge user in setting and refining the question and the "
                "eligibility criteria.",
                "should",
                "different",
                "the lock is an acceptance action, so the run preset decides whether the "
                "researcher is asked; no check requires the researcher to set or refine the "
                "criteria before the search",
            ),
            Requirement(
                "Track every amendment of the protocol as a version.",
                "should",
                "check",
                "evidence.protocol:_write_protocol",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.cards:_extract",
            "logos_hypothesis.handoff:_protocol",
        ),
    ),
    # PRISMA 2020 items 24a to 24c, on registration, access and amendments.
    MethodCard(
        "protocol",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            Requirement(
                "Provide the registration information or state that the review was not registered.",
                "should",
                "missing",
                "no statement about registration is written into the literature base",
            ),
            Requirement(
                "Indicate where the protocol can be accessed: every version is published in the "
                "literature base.",
                "should",
                "check",
                "handoff:_protocol_versions",
            ),
            # (level assigned)
            Requirement(
                "Describe and explain any amendment of the protocol.",
                "must",
                "check",
                "evidence.protocol:_refusal",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.handoff:build_literature_base",),
    ),
    # PECO is a framework for forming a question. The summary read names the four elements.
    MethodCard(
        "protocol",
        _PECO,
        _PECO_SOURCE,
        (
            Requirement(
                "State the question as its four elements: population, exposure, comparator and "
                "outcome.",
                "should",
                "check",
                "evidence.models:Peco",
            ),
            # (level assigned)
            Requirement(
                "Each of the four elements has content.",
                "must",
                "check",
                "evidence.protocol:_refusal",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.gaps:candidates", "logos_hypothesis.coverage:universe"),
    ),
    # PRISMA-S items 1, 8, 9, 13, 15 and 16 on the search.
    MethodCard(
        "search_log",
        _PRISMA_S,
        _PRISMA_S_SOURCE,
        (
            Requirement(
                "Name each individual source searched.",
                "should",
                "check",
                "evidence.search:_entries",
            ),
            Requirement(
                "Record the search string of every query for every source.",
                "should",
                "check",
                "evidence.search:_entries",
            ),
            Requirement(
                "Record the search strategy as run at each source.",
                "should",
                "different",
                "the log keeps the string that was sent; a source that rewrites it (arXiv ANDs "
                "the terms it keeps) shows the rewrite nowhere",
            ),
            Requirement(
                "Record the most records asked of a source for each query.",
                "should",
                "check",
                "evidence.search:_entries",
            ),
            Requirement(
                "Give the reason for each limit applied to a search.",
                "should",
                "missing",
                "the cap per query is logged and the first year is in the protocol, with no "
                "field for why either was chosen",
            ),
            Requirement(
                "Give the date of each search.", "should", "check", "evidence.search:_entries"
            ),
            # (level assigned)
            Requirement(
                "Report the records identified from each source, and report a source that did "
                "not answer as a failure, never as zero records.",
                "must",
                "check",
                "evidence.search:check_search_log",
            ),
            Requirement(
                "Describe the process used to remove duplicate records.",
                "should",
                "missing",
                "papers with the same DOI, else the same title, are merged in code, and the "
                "literature base does not say so",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.screening:_flow",
            "logos_hypothesis.handoff:build_literature_base",
        ),
    ),
    # PRISMA 2020 item 16a on the flow of records.
    MethodCard(
        "search_log",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            Requirement(
                "Show the flow from the records identified through screening to the studies "
                "included, with counts that add up.",
                "should",
                "check",
                "evidence.search:check_search_log",
            ),
            Requirement(
                "Count the duplicates removed apart from the records dropped for another reason.",
                "should",
                "different",
                "the duplicates are the difference between the hits and the stored records, so a "
                "paper with no title or DOI counts as a duplicate; the 2020 boxes for reports "
                "sought and not retrieved are absent",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.search:_prisma_from",
            "logos_hypothesis.story:build_story",
        ),
    ),
    # Garritty 2024 recommendations 4 to 7, on the search.
    MethodCard(
        "search_log",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Search a small number, and at least two, of bibliographic databases.",
                "should",
                "missing",
                "the protocol and the settings accept a single source, the search runs every "
                "enabled source whatever the protocol lists, and nothing requires two to answer",
            ),
            Requirement(
                "Involve an information specialist to develop the search strategy.",
                "should",
                "missing",
                "the agent names the concepts and their terms, code composes the search strings "
                "from them, and no role stands in for a specialist",
            ),
            Requirement(
                "Peer review the primary search strategy (PRESS), or at least double check it "
                "for typographical errors, missed keywords and structure.",
                "should",
                "missing",
                "no reviewer or check reads the search strings before the search",
            ),
            Requirement(
                "Assess the need for grey literature and supplemental searching, and justify "
                "the sources.",
                "should",
                "missing",
                "no assessment is recorded; the search covers the enabled literature indexes only",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.handoff:review_restrictions",),
    ),
    # The stopping rule (saturation, minimum screened, round limit) is the stage's own design and
    # none of these standards asks for it, so it has no requirement. Garritty 2024
    # recommendation 24 asks for the restricted methods and their limits to be reported.
    MethodCard(
        "stopping",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "A search that ended on a restriction (the round limit, the token share, or "
                "fewer records screened than the minimum) is flagged as not complete.",
                "should",
                "check",
                "evidence.search:check_stopping",
            ),
            Requirement(
                "Describe the restricted methods used.",
                "should",
                "check",
                "handoff:review_restrictions",
            ),
            Requirement(
                "Discuss how the restricted methods may influence the findings.",
                "should",
                "missing",
                "the restrictions are listed in fixed words; nothing says how they could bias "
                "the findings",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.handoff:review_restrictions",
            "logos_hypothesis.evidence.search:check_stopping",
        ),
    ),
    # Garritty 2024 recommendations 8 and 9 on screening; the two numbers (20 percent, kappa 0.8)
    # are examples in the guidance, which calls the 20 percent not evidence based.
    MethodCard(
        "screening",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Pilot the screening on a sample of records so that the screeners apply the "
                "criteria alike.",
                "should",
                "missing",
                "the stage has no pilot; the sample for the second screener runs in the same "
                "call as the main pass",
            ),
            Requirement(
                "Screen at least a fifth of the records twice, independently.",
                "should",
                "check",
                "evidence.screening:check_screening",
            ),
            Requirement(
                "Compute the agreement (Cohen's kappa) of the two screeners on the records "
                "screened twice.",
                "should",
                "check",
                "evidence.screening:check_screening",
            ),
            Requirement(
                "When agreement is low, screen dually until agreement is good.",
                "should",
                "different",
                "a review of at most screening_dual_limit records has every record screened by "
                "two screeners; a larger one has every fifth record screened by two and, below "
                "the target kappa, every other record of that call; the agreement with its 2x2 "
                "counts is published as a restriction",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.screening:agreement_restrictions",
            "logos_hypothesis.handoff:build_literature_base",
        ),
    ),
    # PRISMA 2020 items 5, 8 and 16b, applied to a screening of abstracts.
    MethodCard(
        "screening",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            # (level assigned)
            Requirement(
                "Judge every record against the inclusion and exclusion criteria of the final "
                "protocol, so that no record rests on criteria the review no longer uses.",
                "must",
                "check",
                "evidence.screening:check_screening",
            ),
            Requirement(
                "Record how many screeners judged each record, and that the second screener "
                "worked without seeing the first decision.",
                "should",
                "check",
                "evidence.screening:_screen",
            ),
            Requirement(
                "Name the automation tool used to screen.",
                "should",
                "missing",
                "a decision records its role (first, second, third) and not the model behind it",
            ),
            Requirement(
                "Give the reason for each exclusion.",
                "should",
                "check",
                "evidence.screening:check_screening",
            ),
            Requirement(
                "Cite the records that were excluded.",
                "should",
                "missing",
                "the published screening holds record ids, and the literature base has no list "
                "of records with their titles",
            ),
            Requirement(
                "Report the records removed before screening, with the reason, in the flow.",
                "must",
                "check",
                "evidence.search:build_prisma",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.cards:_included_ids",
            "logos_hypothesis.evidence.search:_prisma_from",
        ),
    ),
    # SAFE (Boetje and van de Schoot 2024) on when prioritised screening may stop. Its numbers
    # (a tenth of the records, fifty irrelevant records in a row) are examples in the paper.
    MethodCard(
        "screening",
        _SAFE,
        _SAFE_SOURCE,
        (
            Requirement(
                "Fix the stopping rule before screening starts, and screen the records most "
                "likely to be relevant first.",
                "should",
                "check",
                "evidence.screening:round_room",
            ),
            Requirement(
                "Report how many records were screened, how many were not, and why screening "
                "stopped.",
                "should",
                "check",
                "evidence.screening:not_screened_gaps",
            ),
            Requirement(
                "Stop only when several heuristics agree: a minimum share screened, a run of "
                "irrelevant records, and a search for missed records with a second model.",
                "should",
                "different",
                "a round stops on a fixed number of records (max_screened_per_round), taken in "
                "turn from the queries in their source rank order, or on the token share "
                "(search_budget_share); no recall is estimated, so the records left out are "
                "counted in the PRISMA flow and published as a gap of the review",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.search:check_stopping",
            "logos_hypothesis.story:build_story",
        ),
    ),
    # Garritty 2024 recommendations 10 to 12 on data extraction.
    MethodCard(
        "cards",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Limit the data extracted to the most important fields.",
                "should",
                "check",
                "evidence.models:Card",
            ),
            Requirement(
                "Pilot the extraction on a few records before the full pass.",
                "should",
                "missing",
                "the stage has no pilot",
            ),
            Requirement(
                "Verify each extracted quote against the source text and each number against "
                "its quote.",
                "should",
                "check",
                "evidence.cards:check_cards",
            ),
            Requirement(
                "Have a second person verify the critical data for accuracy and completeness.",
                "should",
                "different",
                "code checks the words of each quote and number; a review-model call judges "
                "whether each quote supports its effect and only records the verdict beside the "
                "card; nothing checks that an effect was missed",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.evidence.appraisal:_appraise",
            "logos_hypothesis.hypotheses:_draft",
        ),
    ),
    # PRISMA 2020 item 17.
    MethodCard(
        "cards",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            Requirement(
                "Cite each included study and present its characteristics: every included "
                "record has a card with population, setting, design and sample size.",
                "should",
                "check",
                "evidence.cards:check_cards",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "logos_hypothesis.handoff:cards_with_support",
            "logos_hypothesis.gap_choice:_task",
        ),
    ),
    # Garritty 2024 recommendations 14 to 16 and the text before recommendation 14.
    MethodCard(
        "appraisal",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Do not omit the risk of bias assessment: every card has one appraisal.",
                "should",
                "check",
                "evidence.appraisal:check_appraisal",
            ),
            Requirement(
                "Use a validated risk of bias tool specific to the study design.",
                "should",
                "different",
                "one model call gives a quick rating of low, some concerns or high from the "
                "card, labelled a rapid appraisal and not a validated tool",
            ),
            Requirement(
                "Focus the assessment on the most important outcomes.",
                "should",
                "missing",
                "a card has one appraisal for all its outcomes",
            ),
            Requirement(
                "Have a second person verify the risk of bias judgements.",
                "should",
                "missing",
                "one model call rates each card; no second call or reviewer checks the rating",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.evidence.evidence_map:_from_workspace",),
    ),
    # PRISMA 2020 items 11 and 18.
    MethodCard(
        "appraisal",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            Requirement(
                "Present the risk of bias assessment of each included study.",
                "should",
                "check",
                "evidence.appraisal:check_appraisal",
            ),
            Requirement(
                "Specify the tool, the number of reviewers and whether they worked independently.",
                "should",
                "different",
                "the appraisal is labelled a rapid appraisal from the abstract; the reviewer "
                "count and the model are not recorded",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.handoff:build_literature_base",),
    ),
    # Garritty 2024 recommendations 17, 18, 21 and 22.
    MethodCard(
        "evidence_map",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Provide a descriptive summary of the included studies.",
                "should",
                "different",
                "the map counts cards, directions, the strongest design and risk of bias for "
                "each exposure and outcome pair; it holds no table of study characteristics",
            ),
            Requirement(
                "Provide a synthesis of the findings.",
                "should",
                "different",
                "the synthesis is counts and gaps built by code; no narrative interpretation of "
                "the evidence is written",
            ),
            Requirement(
                "Assess the certainty of the evidence for the main comparison.",
                "should",
                "different",
                "code sets a floor for each cell from the strongest design and four downgrades "
                "(risk of bias, inconsistency, indirectness, imprecision); it judges no full "
                "text, so it is not a GRADE rating",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.hypotheses:map_label", "logos_hypothesis.story:build_story"),
    ),
    # PRISMA 2020 items 5 and 23b.
    MethodCard(
        "evidence_map",
        _PRISMA,
        _PRISMA_SOURCE,
        (
            Requirement(
                "State how the studies were grouped: one cell for every exposure and outcome "
                "pair of the protocol, built from the current cards and appraisals.",
                "should",
                "check",
                "evidence.evidence_map:check_map",
            ),
            Requirement(
                "Report a pair with no included study as a gap of the evidence.",
                "should",
                "different",
                "a pair is no_studies only when no card without an effect exists, since such a "
                "card may belong to it; with one, an empty pair shows no gap",
            ),
            Requirement(
                "Discuss the limits of the evidence included.",
                "should",
                "different",
                "the map lists limits by type (conflicting, abstract only, only cross-sectional, "
                "other population); it does not discuss them",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.gaps:candidates", "logos_hypothesis.student_claim:claim_call"),
    ),
    # PECO applied to a hypothesis: the draft estimand names the population, the exposure
    # contrast (exposure against comparator), the outcome and the summary measure.
    MethodCard(
        "hypotheses",
        _PECO,
        _PECO_SOURCE,
        (
            # (level assigned)
            Requirement(
                "State for each hypothesis the population, the exposure contrast and the "
                "outcome, each with content, with the summary measure.",
                "must",
                "check",
                "hypotheses:hypothesis_problems",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "wire:hypothesis.set/v1.hypotheses",
            "logos_experiment_design.prelude:prelude_inputs",
            "logos_experiment_design.plan:_hypothesis",
        ),
    ),
    # Robinson 2011: a gap is described with the evidence behind it and the reason it exists.
    MethodCard(
        "selected_gaps",
        _ROBINSON,
        _ROBINSON_SOURCE,
        (
            Requirement(
                "Identify each gap with the studies behind it and say why the evidence falls "
                "short: code writes the sentences on what is known and why the gap exists from "
                "the stored cards of the gap.",
                "should",
                "check",
                "gaps:built_sentences",
            ),
            Requirement(
                "Prioritise the gaps with the knowledge user.",
                "should",
                "different",
                "code ranks the gaps and the researcher picks one to three; an away researcher "
                "or an auto run gets the top gap, recorded as unconfirmed",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=("logos_hypothesis.gaps:chosen_cells", "logos_hypothesis.coverage:resolve"),
    ),
    # Garritty 2024 recommendation 1, applied to the choice of hypotheses.
    MethodCard(
        "selected_set",
        _COCHRANE,
        _COCHRANE_SOURCE,
        (
            Requirement(
                "Involve the knowledge user in setting and refining the question.",
                "should",
                "different",
                "select_set is a pinned action, asked at every preset by the permission policy "
                "of the contract; the stage itself checks only the shape of the set, not that "
                "the researcher chose it",
            ),
        ),
        roadmap="question_and_causal_model",
        consumers=(
            "wire:hypothesis.set/v1.hypotheses",
            "logos_hypothesis.handoff:build_hypothesis_set",
        ),
    ),
    # Platt 1964, strong inference: devise alternative hypotheses, devise the experiment that
    # excludes some of them, carry it out.
    MethodCard(
        "selected_set",
        _PLATT,
        _PLATT_SOURCE,
        (
            Requirement(
                "Devise alternative hypotheses for each hypothesis.",
                "must",
                "check",
                "evidence.rivals:entry_problems",
            ),
            Requirement(
                "Devise the observation that would exclude one or more of them.",
                "must",
                "check",
                "evidence.rivals:distinguish",
            ),
            Requirement(
                "Carry out that observation to get a clean result.",
                "should",
                "different",
                "the check runs on the exploration rows only and is logged as a scan; the "
                "confirmation rows decide in the execution stage, and this stage names no rival "
                "as right",
            ),
        ),
        roadmap="identifiability",
        consumers=(
            "wire:hypothesis.set/v1.hypotheses",
            "logos_hypothesis.review:reviewed",
        ),
    ),
    # Gelman and Carlin 2014: design calculations from an effect size taken from outside the data.
    MethodCard(
        "selected_set",
        _GELMAN_CARLIN,
        _GELMAN_CARLIN_SOURCE,
        (
            Requirement(
                "Compute the power, the chance of the wrong sign and the exaggeration of a "
                "significant estimate at a plausible effect.",
                "should",
                "check",
                "evidence.stakes:sign_and_size_errors",
            ),
            Requirement(
                "Take the plausible effect from outside the data, never from the noisy estimate "
                "the test will read.",
                "must",
                "check",
                "evidence.stakes:stakes",
            ),
        ),
        roadmap="statistical_estimand",
        consumers=("wire:hypothesis.set/v1.hypotheses",),
    ),
)


# The boundary map: where a model's output enters the hypothesis set, and what controls it. A
# field may have several rows. A row says what the code does today, including what it leaves open.
# The researcher approves the select_set checkpoint; that is not a control of the field.
BOUNDARIES = (
    Boundary("id", "derive", "handoff:build_hypothesis_set"),
    Boundary("version", "derive", "handoff:build_hypothesis_set"),
    Boundary("pinned", "derive", "handoff:_pinned"),
    # The agent picks the ids and the primary one, unless the pool holds no more pairs of columns
    # than the floor: then code selects them all. Code requires at least two known hypotheses
    # with distinct claims, as many distinct pairs of columns as the floor asks (capped by
    # the pool), and a primary among them; it does not rank them. The Skeptic reads
    # the candidates before the set is selected.
    Boundary("hypotheses", "check", "hypotheses:check_selected_set"),
    Boundary("hypotheses", "judge", "the Skeptic: overclaim"),
    # Code lists the targets and gives a fixed sentence to one the agent left out; a reason the
    # agent wrote is free text, and no code tests the words.
    Boundary("not_studied", "check", "coverage:problems"),
    # Free text. Only the Skeptic reads it; no code tests the words.
    Boundary("hypotheses.statement", "judge", "the Skeptic: overclaim"),
    # The id is given by code when the hypothesis is stored and travels to the next stage.
    Boundary("hypotheses.id", "derive", "hypotheses:record_hypothesis"),
    Boundary("hypotheses.claim_key", "derive", "hypotheses:record_hypothesis"),
    Boundary("hypotheses.pair_key", "derive", "hypotheses:record_hypothesis"),
    # A closed set. A causal claim must name a confounder, but nothing tests that the cards
    # support a causal reading; the Skeptic looks for causal words on an association.
    Boundary("hypotheses.claim_type", "bound", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.claim_type", "judge", "the Skeptic: overclaim"),
    # The primary is chosen by the agent from the selected ids.
    Boundary("hypotheses.primary", "bound", "hypotheses:_set_problems"),
    # Code requires every field to be non-empty; whether the estimand fits the claim is not
    # tested and no reviewer duty names it.
    Boundary("hypotheses.draft_estimand", "bound", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.variables", "derive", "handoff:_entry"),
    # The columns must exist in the dataset dictionary, the exposure and outcome must be
    # listed, and the cell of the evidence map must be testable. That a column measures the
    # construct of the cell is not tested; the card of the cell does not name columns.
    Boundary("hypotheses.exposure", "check", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.outcome", "check", "hypotheses:hypothesis_problems"),
    # No column known to come after the outcome is a covariate. The design stage chooses
    # the covariates by code and ignores any named here.
    Boundary("hypotheses.covariates", "check", "hypotheses:hypothesis_problems"),
    # A closed set. Nothing tests the direction against the cards.
    Boundary("hypotheses.prediction", "bound", "hypotheses:record_hypothesis"),
    # The shape of a construct (fit is a closed set, unmeasured exactly without a variable) is
    # enforced by the model of the proposal. The variable is not checked against the dictionary.
    Boundary("hypotheses.constructs", "bound", "hypotheses:ProposeArgs"),
    # Code copies the construct of each concept (its column and its fit) and the population rows
    # of the question map into the hand-off; no model writes either.
    Boundary("hypotheses.construct_fit", "derive", "handoff:_entry"),
    Boundary("hypotheses.population", "derive", "handoff:population_of"),
    # Each confounder cites cards of its cell or names a covariate column, and code writes which;
    # that those cards report it is not tested. The Skeptic looks for a confounder the cards name
    # and the hypothesis leaves out.
    Boundary("hypotheses.confounders", "check", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.confounders", "judge", "the Skeptic: confounding"),
    # Only effects of the cited cards whose quote the claim check answered supports and that do
    # not name another exposure column; None when none did or the check did not run.
    Boundary("hypotheses.prior_effect_range", "derive", "hypotheses:record_hypothesis"),
    Boundary("hypotheses.prior_art_summary", "derive", "handoff:prior_art_summary"),
    # Counted by code over every card of the cell when the set is built; the agent writes none of
    # it, and a card's direction is the one its effects carry on the good side of the outcome.
    Boundary("hypotheses.literature_summary", "derive", "handoff:_entry"),
    # From the published range of the cited cards that support the claim, or a recorded limitation.
    Boundary("hypotheses.sesoi_suggestion", "derive", "falsification:sesoi_suggestion"),
    # Written by code from the prediction, the columns and the smallest effect of interest.
    Boundary("hypotheses.falsification", "derive", "falsification:falsification"),
    # Code derives it from the gaps of the map cell, and it is search_limited when the claim check
    # answered no for every cited effect. A prior-art paper found by a model makes
    # it a replication only when its quote is in that paper's abstract; it is a label only.
    Boundary("hypotheses.contribution_type", "derive", "evidence.evidence_map:contribution_type"),
    Boundary("hypotheses.contribution_type", "check", "hypotheses:_prior_art"),
    Boundary("hypotheses.origin", "derive", "hypotheses:record_hypothesis"),
    # A claim the student stated is stored by code with origin student; a selection always holds it
    # and no step drops it.
    Boundary("hypotheses.origin", "check", "hypotheses:_set_problems"),
    # Code builds the trail from the cell and the cards of the proposal; the cards must be in
    # that cell.
    Boundary("hypotheses.evidence_trail", "check", "hypotheses:hypothesis_problems"),
    # Written by code from the scan a proposal names by its rank; a tool call cannot set it.
    Boundary("hypotheses.exploration", "derive", "handoff:_entry"),
    # The rivals come from one model call: code bounds the kind to the closed list, checks every
    # column against the dictionary and every card against the stored ones, and decides whether
    # the table tells each apart. The Skeptic looks for a rival the cards name that is left out.
    Boundary("hypotheses.inquiry", "check", "evidence.rivals:entry_problems"),
    Boundary("hypotheses.inquiry", "derive", "evidence.rivals:distinguish"),
    Boundary("hypotheses.inquiry", "judge", "the Skeptic: confounding"),
    # The stakes are computed by code from the confirmation rows, the set's size and the cell.
    Boundary("hypotheses.inquiry", "derive", "evidence.stakes:stakes"),
    # A closed set chosen by the agent. Code checks it: gap sits on a chosen gap and cites a card of
    # that cell, question reads a column the question names, theory states a mechanism.
    Boundary("hypotheses.basis", "check", "hypotheses:basis_problems"),
    # Computed by code from the cell of the map; a label only.
    Boundary("hypotheses.map_label", "derive", "hypotheses:map_label"),
    # Free text; code requires it for a theory hypothesis, and only the Skeptic reads the words.
    Boundary("hypotheses.mechanism", "bound", "hypotheses:basis_problems"),
    Boundary("hypotheses.mechanism", "judge", "the Skeptic: testability"),
)
