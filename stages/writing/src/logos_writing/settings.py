"""The settings an admin edits on the Platform; each run keeps the values it started with."""

from typing import Literal

from logos_engine import LLMConfig
from pydantic import BaseModel, Field


class WritingSettings(BaseModel):
    #: No stage cap (0): the run's budget is the only ceiling. The desk, two readers for every
    #: part of the paper, their adjudication, each revision and the verifier with its canaries
    #: use about 4 million by the first revision alone; a cap that ended a round early would
    #: leave the last checks undone.
    stage_max_tokens: int = Field(default=0, ge=0)
    #: The journal profile the paper follows; "generic" until the journal stages supply one.
    journal_profile: Literal["generic"] = "generic"
    #: The one spelling the printed paper uses; names, marks and ids keep their own.
    spelling: Literal["en-US", "en-GB"] = "en-US"
    #: How the printed paper writes counts: "cse" (the Council of Science Editors' scientific
    #: style) as numerals except where a sentence opens; "default" as the writer gave them. A
    #: journal profile that fixes its style wins.
    numbers: Literal["cse", "default"] = "cse"
    #: How the printed paper names an interval: "interval" ("95% interval") or "CI" ("95% CI").
    #: A journal profile that fixes it wins.
    interval_label: Literal["interval", "CI"] = "interval"
    #: How section headings are capitalised: "sentence" ("Related work") or "title" ("Related
    #: Work"). A journal profile that fixes it wins.
    heading_case: Literal["sentence", "title"] = "sentence"
    #: Review rounds over the draft, a revision after each; the run's own review policy may
    #: allow fewer.
    review_rounds: int = Field(default=3, ge=1, le=3)
    #: Times a model answer that breaks a rule goes back to the model with its problems.
    repairs: int = Field(default=3, ge=0, le=5)
    #: Minutes the stage may work on one run, its waits at the researcher's gates left out;
    #: 0 sets no limit. Past it every check still runs, and what a check finds is recorded, but
    #: no answer goes back to a model to be repaired and no round is done again: the run ends
    #: on the best it has, saying what is left.
    writing_budget_minutes: int = Field(default=0, ge=0)
    #: Tokens one structured call may use, its repairs included.
    call_max_tokens: int = Field(default=200_000, gt=0)
    #: How many independent model calls of one step run at once (the plans of the sections, the
    #: ways of writing one, the critics, the verifier's passes). The engine caps the calls of the
    #: whole process (``max_concurrent_model_calls``); 1 runs them one after another.
    parallel_calls: int = Field(default=16, ge=1, le=32)
    #: How many sentences one call of the verifier reads. Its two passes answer sentence by
    #: sentence, so small batches asked at once end sooner than large ones, on the same checks.
    verify_batch: int = Field(default=4, ge=1, le=24)
    #: Sent to Crossref and OpenAlex so they can reach the operator (their polite pool).
    contact_email: str = ""
    #: Seconds one reference lookup may take.
    lookup_timeout: float = Field(default=20.0, gt=0)
    #: Tokens kept for one more review and revision round plus the final checks and the verifier
    #: (each about 300,000 on a full paper): another round starts only when more than this is
    #: left, so a run never ends without its final checks.
    final_reserve_tokens: int = Field(default=750_000, ge=0)
    #: The model the verifier runs on: "review" keeps it apart from the writer when the
    #: Platform gives a second model.
    verify_model_role: Literal["review", "stage"] = "review"
    #: Rewrites a sentence the verifier rejected gets before it is dropped.
    verify_attempts: int = Field(default=2, ge=0, le=3)
    #: False sentences planted to test the verifier on every run; it must reject them all.
    verify_canaries: int = Field(default=12, ge=12, le=40)
    #: A sentence the verifier refuses is looked at once more before it counts as refused (one
    #: look refuses about a fifth of true sentences; false ones are refused at both). False: the
    #: first look decides, as before.
    verify_second_look: bool = True
    #: How much the researcher reviews: "full" stops at every checkpoint, each
    #: section included; "light" stops at the argument, the story and the plan, and takes the
    #: recommended writing of each section without asking (it is still scored and kept).
    review_depth: Literal["full", "light"] = "full"
    #: Guided runs: a review at the end of each group of stages (what they did, what to look at,
    #: what it becomes in the paper), and the researcher's own objections in the debate. Off: the
    #: run stops only at decisions. Auto mode never stops.
    stage_reviews: bool = False

    #: In a light run, approve a checkpoint without asking when the way built is the way code
    #: recommends and no hard rule of it fails. The approval is recorded as the policy's, never
    #: the researcher's, with how to reverse it. False asks at every checkpoint.
    light_policy_approval: bool = True
    #: Independent readings of each part of the paper: two (criteria first, then text first)
    #: unless the run is cut to one.
    review_passes: int = Field(default=2, ge=1, le=2)
    #: Levels two readings of one criterion may differ by before an adjudicator decides.
    adjudicate_gap: int = Field(default=2, ge=1, le=4)
    #: The model each reviewer reads on: "review" keeps it apart from the writer; the evidence
    #: reviewer should never read on the writer's own model.
    reviewer_model_roles: dict[str, Literal["review", "stage"]] = Field(
        default_factory=lambda: {
            "method": "review",
            "evidence": "review",
            "writing": "review",
            "cross": "review",
        }
    )
    #: Whether, with literature cards, one structured call plans the Discussion's comparisons
    #: with prior studies before they are written (the attributes compared, the direction of
    #: each card's result, the paper's stance to it), and the comparisons are held to the plan.
    #: Off: the comparison paragraph is written from the cards alone.
    synthesis_plan: bool = True
    #: Whether the package holds a summary for readers outside the field (the tutoring team,
    #: an adviser): plain words, no numbers or abbreviations, each sentence checked by the
    #: verifier against the statement it carries.
    lay_summary: bool = True
    #: Whether an editor screens the finished draft before any reviewer reads it.
    desk_screen: bool = True
    # Each change whose gain is a hypothesis has a switch, so its effect can be measured by
    # turning it off alone on the same record (an ablation); on is the stage as built.
    #: The Discussion weighs the threats that apply and no check tests as other explanations.
    discussion_alternatives: bool = True
    #: The Discussion is given the theories the sources state, each said to be drawn on before
    #: or after the results.
    discussion_theories: bool = True
    #: Each section's paragraphs are planned from the bank's moves and steps of the venue.
    plan_by_moves: bool = True
    #: Data and Methods said as prose from the sentences code writes, each paragraph kept only
    #: when it carries every name and value of them; off, the paper prints code's sentences.
    record_prose: bool = True
    #: Each paragraph a section writer wrote is edited once for its reader, by the bank's rules
    #: of the sentence, the word and the paragraph, and the edit kept only when the paragraph
    #: carries what it carried and breaks no rule it did not break; off, the paper keeps the
    #: paragraphs as their writers wrote them.
    reader_edit: bool = True
    #: The paragraphs of a section are planned by code from its skeleton where that plan breaks
    #: no rule of the plan, and the model says only what each paragraph is for; a section code
    #: has no plan for is planned by the model as before.
    plan_from_record: bool = False
    #: How a section the model writes is written. "planned": one sentence a planned slot, with
    #: two other ways of writing it beside. "free": the writer divides the section into its own
    #: paragraphs and words from the statements its plan gives it, held to the paper's checks
    #: while it writes and judged at two looks (``free``); the planned writing is still written
    #: and scored beside it, and the way that scores lower is not taken.
    section_writing: Literal["planned", "free"] = "planned"
    #: In free writing, whether a section the free writing leaves a fault in is also written as
    #: planned, as a fallback scored beside it. Off: the free writing is the section, its
    #: faults mended where they are and what is left shown to the researcher (a Writing
    #: Workspace writes so: the planned writing doubles the time and reads to rule).
    free_fallback: bool = True
    #: Where the prior work is reviewed when the literature is read. "joint": a paper that joins
    #: several studies reviews it in its Introduction alone, and a paper of one study in the
    #: section its venue has for it; "never": always in the section its venue has (the owner's
    #: decision of 2026-12-26 on logos spec 15, W19: the joint paper of three data sets said the
    #: same prior studies in both sections, page after page).
    review_in_introduction: Literal["joint", "never"] = "joint"
    #: Whether a section written as planned is also written in the other ways of
    #: ``SECTION_STRATEGIES`` beside it, the best scored taken. Off: one way, as planned.
    planned_alternatives: bool = True
    #: Draft rules of the Writing Bank, each checked against its source there, given as rules
    #: in a trial (rule id -> the sections the trial gives it to beside the bank's own): one that
    #: helps on the measures is approved in the bank, one at a time.
    bank_trial_rules: dict[str, list[str]] = Field(default_factory=dict)
    # The numbers below hold the prose where the books give none: the stage's own defaults, each
    # a soft rule, kept for the revision and never failing a checkpoint.
    #: The fewest and most sentences of a body paragraph: fewer leaves its idea undeveloped,
    #: more may wander.
    paragraph_sentences_min: int = Field(default=3, ge=1)
    paragraph_sentences_max: int = Field(default=7, ge=2)
    #: The fewest words of a body paragraph, the most, and the most of a Conclusion written as one
    #: paragraph.
    paragraph_words_min: int = Field(default=80, gt=0)
    paragraph_words_max: int = Field(default=220, gt=0)
    one_paragraph_words_max: int = Field(default=250, gt=0)
    #: The most road-map sentences an Introduction holds ("if you keep it, make it short").
    road_map_sentences_max: int = Field(default=2, ge=0)
    #: Planned sentences past which a paragraph builds to its point.
    long_paragraph_sentences: int = Field(default=6, ge=2)
    #: The most sentences of context an Introduction gives readers of the field.
    peer_context_sentences: int = Field(default=2, ge=0)
    #: The share of a paragraph's sentences that open on what the one before ended on.
    stress_link_share: float = Field(default=0.5, ge=0, le=1)
    #: The share of a section's paragraphs that use a key term ("most paragraphs").
    key_term_share: float = Field(default=0.8, ge=0, le=1)
    #: Where the run ends: "contracts" publishes the plan of every paragraph and sentence (the
    #: manuscript tree) and writes nothing; "draft" publishes the first draft, unchecked, before
    #: it is read back and reviewed; None writes the whole paper.
    stop_after: Literal["contracts", "draft"] | None = None
    #: Times the editor may send the draft back before review; past that a person decides.
    desk_returns: int = Field(default=1, ge=0, le=2)
    #: Auto mode sends to the reviewers what an editor would hold, for a diagnostic report. The
    #: run is marked so and never counts as passed.
    desk_diagnostic_review: bool = False
    #: Whether the package holds a version for blind review, with nothing that names the
    #: authors.
    anonymize: bool = False
    #: Whether the package holds a Word file of the paper.
    export_docx: bool = True
    #: Whether the package holds a version for reviewers: double-spaced, lines numbered.
    line_numbers: bool = True
    #: How many different people must sign before the paper can be ready.
    required_approvers: int = Field(default=1, ge=1, le=10)
    #: Seconds the PDF compile may take.
    compile_timeout: int = Field(default=300, gt=0)
    retry_base_delay: float = Field(
        default=LLMConfig.model_fields["retry_base_delay"].default, ge=0
    )
