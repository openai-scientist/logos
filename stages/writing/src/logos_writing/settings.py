"""The settings an admin edits on the Platform; each run keeps the values it started with."""

from typing import Literal

from logos_engine import LLMConfig
from pydantic import BaseModel, Field


class WritingSettings(BaseModel):
    #: The most tokens one writing run may use. The desk, two readers for every part of the
    #: paper, their adjudication, each revision and the verifier with its canaries use about 4
    #: million by the first revision alone, so the cap leaves room for every round and the last
    #: checks never run short; the run's own budget may still be smaller.
    stage_max_tokens: int = Field(default=20_000_000, gt=0)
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
    #: Tokens one structured call may use, its repairs included.
    call_max_tokens: int = Field(default=200_000, gt=0)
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
