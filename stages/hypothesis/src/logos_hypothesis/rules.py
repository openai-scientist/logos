"""Hard rules stated in a prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in its prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_hypothesis``. A rule marked ``content``
is a judgment the model makes; code cannot verify it, so the prompt gives it as guidance.

``METHOD_CARDS`` (at the end) records, for each contract item, what the published method asks and
which code enforces it.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


class Requirement(NamedTuple):
    text: str  # what the standard asks, in our words
    level: str  # "must" | "should"
    status: str  # "check" | "guidance" | "different" | "missing"
    detail: str  # "module:function" for check; the reason for different or missing; "" for guidance
    proof: str = ""  # "path::test" from the repo root: a test with reference value and violation


class MethodCard(NamedTuple):
    step: str  # the contract item
    standard: str
    source: str  # DOI or URL
    requirements: tuple[Requirement, ...]


class Boundary(NamedTuple):
    """The control on one field of the hand-off object that a model can set or that code sets."""

    field: str  # a field of HypothesisSet; "hypotheses.<field>" for an entry; "a.key" in a dict
    control: str  # "derive" | "bound" | "check" | "judge"
    detail: str  # "module:function"; for judge, "<reviewer name>: <category it reports>"


LEVELS = ("must", "should")
STATUSES = ("check", "guidance", "different", "missing")
#: derive: code sets the value and no model text enters it. bound: the value is restricted to a
#: closed set, a length or a shape; whether it is right is not tested. check: code tests the value
#: against evidence in the workspace. judge: only a reviewer reads it, and a finding is not a
#: rejection.
CONTROLS = ("derive", "bound", "check", "judge")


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
    Rule("A round whose queries all ran before is refused.", "evidence.search:_run_search"),
    Rule(
        "Every exposure x outcome cell needs a search string that holds the label",
        "evidence.protocol:_refusal",
    ),
    Rule(
        (
            "A cell with no study is a true_gap only when at least two sources returned hits "
            "for it, no page of them was full (hits at the limit) and no card without an effect "
            "exists"
        ),
        "evidence.evidence_map:contribution_type",
    ),
    Rule("has every record screened by two screeners", "evidence.screening:check_screening"),
    Rule("read on its title alone and never included", "evidence.screening:_screen"),
    Rule("After max_search_rounds rounds no round runs", "evidence.search:_run_search"),
    Rule("The PRISMA counts come from code.", "evidence.search:build_prisma"),
    Rule(
        "Each quote is copied from the abstract and each number is in its quote.",
        "evidence.cards:card_problems",
    ),
    Rule("appraise every card.", "evidence.appraisal:check_appraisal"),
    Rule("Counts, gaps and testability come from code", "evidence.evidence_map:build_map"),
    Rule(
        "A cell whose appraised cards are all high risk is never read as a replication",
        "evidence.evidence_map:contribution_type",
    ),
    Rule(
        "code sets a certainty floor for each cell",
        "evidence.evidence_map:certainty_floor",
    ),
    Rule(
        "sits on one cell of the evidence map, and every card it cites is in that cell",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "makes a claim (exposure, outcome, prediction) that no other hypothesis makes",
        "hypotheses:check_hypotheses",
    ),
    Rule(
        "names at least one confounder, and every confounder cites cards that exist",
        "hypotheses:hypothesis_problems",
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
        "has a falsification with a text and a zone of two values (an open end is null) and a unit",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "lists exposure and outcome columns of the dictionary, and its cell is testable with the "
        "dataset",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "code refuses a column the dictionary places after the outcome",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "an exposure column is not a key, not measured after the outcome, not the outcome itself "
        "and not a covariate; code refuses it",
        "column_logic:refusals",
    ),
    Rule(
        "are sent back once; proposed again they are kept and the researcher sees the risk",
        "hypotheses:_column_risks",
    ),
    Rule(
        "needs amendment_reason, the reason the protocol changes; code refuses it without one",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "propose hypotheses on at least hypotheses_min distinct exposure-outcome pairs",
        "hypotheses:check_hypotheses",
    ),
    Rule(
        "the selection holds at least hypotheses_min distinct pairs",
        "hypotheses:_set_problems",
    ),
    Rule(
        "select_set with at least two known hypotheses that make distinct claims",
        "hypotheses:_set_problems",
    ),
    Rule(
        "Code stores that claim as the first hypothesis with origin student, writing every field",
        "student_claim:student_hypothesis",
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
        "Each target without a hypothesis goes in not_studied with a short reason",
        "coverage:problems",
    ),
    Rule(
        "you may not remove a column from the list",
        "hypotheses:listing_of",
    ),
    Rule(
        "names up to 12 missing ones",
        "coverage:problems",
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

PRIOR_ART = (
    Rule("quote is a passage of at least four words", "hypotheses:_prior_art"),
    Rule("copied word for word from that paper's abstract", "hypotheses:_prior_art"),
    Rule("paper_id is the id of one paper of the task", "hypotheses:_prior_art"),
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
_PRISMA_S = "PRISMA-S (Rethlefsen 2021), adapted"
_PRISMA_S_SOURCE = "https://doi.org/10.1186/s13643-020-01542-z"
_PECO = "PECO framework (Morgan 2018), adapted"
_PECO_SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6908441/"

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
                "the agent writes the search strings and no role stands in for a specialist",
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
                "A search that ended on a restriction (the round limit, or fewer records "
                "screened than the minimum) is flagged as not complete.",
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
    ),
)


# The boundary map: where a model's output enters the hypothesis set, and what controls it. A
# field may have several rows. A row says what the code does today, including what it leaves open.
# The researcher approves the select_set checkpoint; that is not a control of the field.
BOUNDARIES = (
    Boundary("id", "derive", "handoff:build_hypothesis_set"),
    Boundary("version", "derive", "handoff:build_hypothesis_set"),
    Boundary("pinned", "derive", "handoff:_pinned"),
    # The agent picks the ids and the primary one. Code requires at least two known hypotheses
    # with distinct claims, as many distinct exposure-outcome pairs as the floor asks (capped by
    # the pool), and a primary among them; it does not rank them. The Skeptic reads
    # the candidates before the set is selected.
    Boundary("hypotheses", "check", "hypotheses:check_selected_set"),
    Boundary("hypotheses", "judge", "the Skeptic: overclaim"),
    # Code lists the targets and refuses a selection that leaves one unaccounted; the reason is the
    # agent's free text and no code tests the words.
    Boundary("not_studied", "check", "coverage:problems"),
    # Free text. Only the Skeptic reads it; no code tests the words.
    Boundary("hypotheses.statement", "judge", "the Skeptic: overclaim"),
    # The id is given by code when the hypothesis is stored and travels to the next stage.
    Boundary("hypotheses.id", "derive", "hypotheses:record_hypothesis"),
    Boundary("hypotheses.claim_key", "derive", "hypotheses:record_hypothesis"),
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
    # No column the dictionary places after the outcome is a covariate. The design stage chooses
    # the covariates by code and ignores any named here.
    Boundary("hypotheses.covariates", "check", "hypotheses:hypothesis_problems"),
    # A closed set. Nothing tests the direction against the cards.
    Boundary("hypotheses.prediction", "bound", "hypotheses:record_hypothesis"),
    # The shape of a construct (fit is a closed set, unmeasured exactly without a variable) is
    # enforced by the model of the proposal. The variable is not checked against the dictionary.
    Boundary("hypotheses.constructs", "bound", "hypotheses:ProposeArgs"),
    # Each confounder must cite existing cards; that those cards report it is not tested. The
    # Skeptic looks for a confounder the cards name and the hypothesis leaves out.
    Boundary("hypotheses.confounders", "check", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.confounders", "judge", "the Skeptic: confounding"),
    # Only effects of the cited cards whose quote the claim check answered supports; None when
    # none did or the check did not run.
    Boundary("hypotheses.prior_effect_range", "derive", "hypotheses:record_hypothesis"),
    # Never set: the entry keeps the default.
    Boundary("hypotheses.sesoi_suggestion", "derive", "handoff:_entry"),
    # Text, the unit and a two-value zone must be present. The Skeptic looks for a zone that no
    # result could fall outside of.
    Boundary("hypotheses.falsification", "bound", "hypotheses:hypothesis_problems"),
    Boundary("hypotheses.falsification", "judge", "the Skeptic: testability"),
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
    # Never set: the entry keeps the default.
    Boundary("hypotheses.draft_power", "derive", "handoff:_entry"),
)
