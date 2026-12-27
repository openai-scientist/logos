"""How each move of a section is written: its purpose, the frames its sentences take, its tense, how
strongly it may claim, how it cites and how long it runs (Gastel and Day, *How to Write and Publish
a Scientific Paper*; Booth et al., *The Craft of Research*, 10.5, ch. 11, 16.3-16.4). A writer is
given the recipes of the moves its paragraphs make, and only those.

A frame is a shape, not a sentence to copy: ``{…}`` is a slot the record or a statement fills,
``[@…]`` a citation and ``⟨strength⟩`` the claim verb a statement's strength allows. A slot
nothing fills means the sentence is not written.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MoveRecipe:
    section: str
    move: str
    purpose: str
    frames: tuple[str, ...]
    tense: str
    max_strength: str  # the strongest claim the move may make
    citation: str
    length: str
    #: What the move must never do.
    never: tuple[str, ...] = field(default_factory=tuple)

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


BOOTH = "The Craft of Research"

RECIPES: tuple[MoveRecipe, ...] = (
    # ---------- Introduction ----------
    MoveRecipe(
        "introduction",
        "territory",
        "The problem's stable ground and why it matters to the people it concerns.",
        (
            "{Phenomenon} {affects} {population}, and {consequence} [@a].",
            "{Institutions} {need} {capability} to {goal} [@b].",
        ),
        "Present",
        "the sources' own",
        "In brackets, never as the subject",
        "One paragraph",
    ),
    MoveRecipe(
        "introduction",
        "niche",
        "What is not known, within a stated scope, and what that costs the reader "
        f"({BOOTH}, 16.3).",
        (
            "Whether {X} {adds to} {Y} has not been tested {scope}.",
            "{Records or studies} do not report {X} for {scope}.",
            "The question is whether {X} …",
            "Without {X}, {actor} cannot {decide} {Y}.",
        ),
        "Present for what is known; past for an attribution verb",
        "the sources' own; a gap always within its scope",
        "Both forms: in brackets for knowledge, the author as subject for one work",
        "One or two paragraphs",
        (
            "“no study has …” without a scope",
            "a cost for anyone the consequence span does not name",
        ),
    ),
    MoveRecipe(
        "introduction",
        "occupy",
        "The question and the objective in one sentence a reader can find; the hypotheses.",
        ("We asked {question}.", "We tested whether {H1}, whether {H2}, and whether {H4}."),
        "Past",
        "none",
        "None",
        "One paragraph",
    ),
    MoveRecipe(
        "introduction",
        "approach",
        "The method in outline; the detail is in Data and Methods.",
        ("To answer this, we compared {treatments} on {data} using {design}.",),
        "Past",
        "none",
        "None",
        "One to three sentences",
    ),
    MoveRecipe(
        "introduction",
        "contributions",
        "What the study adds, matched to its results and never inflated; the main point last "
        f"({BOOTH}, 16.4).",
        ("This study provides {contribution} for {audience}.",),
        "Present",
        "one step below the finding's",
        "None",
        "One to three sentences",
    ),
    # ---------- Related work ----------
    MoveRecipe(
        "related_work",
        "theme",
        "What work on one theme has examined, across sources.",
        ("Work on {theme} has {examined} {aspect} [@a; @b].",),
        "Present for what a source shows; past for the attribution verb",
        "the sources' own",
        "At least two sources a paragraph",
        "One paragraph a theme",
        ("a summary of one paper after another",),
    ),
    MoveRecipe(
        "related_work",
        "comparison",
        "How two lines of work differ, on one axis, and where this study stands.",
        (
            "{A} [@a] and {B} [@b] differ in {axis}: {difference}.",
            "Unlike {group}, this study {difference} within {scope}.",
        ),
        "Present",
        "the sources' own",
        "Required",
        "One paragraph",
        ("“failed to” or “ignored” of other authors rather than of their work",),
    ),
    # ---------- Results ----------
    MoveRecipe(
        "results",
        "overview",
        "What a table or figure reports, before any single result.",
        ("{Table or Figure} reports {what} for {treatments}.",),
        "Present for the sentence that points to the exhibit; past for results",
        "none",
        "None",
        "One paragraph",
    ),
    MoveRecipe(
        "results",
        "hypotheses",
        "One hypothesis: its finding first, then the code's sentence with the numbers, then "
        f"what it means ({BOOTH}, 14.3: show readers how the evidence is relevant).",
        ("This {result named} ⟨strength⟩ that {finding statement}.",),
        "Past",
        "the finding's",
        "None",
        "One paragraph a hypothesis",
        ("a mechanism or an implication", "reading a table back value by value"),
    ),
    MoveRecipe(
        "results",
        "robustness",
        "What a check changed, in words, and what it qualifies.",
        ("The {check} gave {qualitative relation}, so {qualifier}.",),
        "Past",
        "the finding's",
        "None",
        "One paragraph",
    ),
    MoveRecipe(
        "results",
        "exploratory",
        "An analysis added after the lock, labelled as such.",
        ("In an exploratory analysis, {what} {was observed}.",),
        "Past",
        "suggest",
        "None",
        "One paragraph",
        ("a value of an exploratory analysis in a sentence without the word “exploratory”",),
    ),
    # ---------- Discussion ----------
    MoveRecipe(
        "discussion",
        "answer",
        "The answer to the question the Introduction asked, then each reason, each warrant the "
        f"reader needs stated before its claim ({BOOTH}, 11.5, 12.1.4).",
        (
            "The question was whether {question}; the data ⟨strength⟩ that {answer}.",
            "We judge {X} by {Y} because {Z}.",
            "This comparison rests on the assumption that {warrant}.",
        ),
        "Past for the data; present for what is drawn from them",
        "the conclusion's",
        "None",
        "One paragraph for the answer, one for each reason",
        ("an estimate with its interval", "a mechanism no statement states"),
    ),
    MoveRecipe(
        "discussion",
        "comparison",
        "Where the findings agree or differ with prior work, and why they might.",
        (
            "This agrees with {Author} et al. ({year}), who {reported} {finding} [@a], and "
            "differs from {B} [@b], {possible reason}.",
        ),
        "Past for the attribution verb",
        "the sources' own",
        "Required",
        "One paragraph",
    ),
    MoveRecipe(
        "discussion",
        "implications",
        "What the answer means for whom, and under which condition.",
        ("For {audience}, this ⟨strength⟩ that {implication}, provided that {condition}.",),
        "Present",
        "the implication's",
        "Optional",
        "One paragraph",
    ),
    MoveRecipe(
        "discussion",
        "strengths",
        "An objection a reader would raise, stated fairly, then the answer and its grounds, "
        f"then what the claim still holds ({BOOTH}, 10.4, 10.5).",
        (
            "The {design feature} {lets} {inference}.",
            "Although {objection}, …",
            "Some evidence may suggest that ….",
            "But {answer from its grounds}.",
            "Admittedly, …",
            "But the evidence for {X} is thin: {grounds}.",
        ),
        "Present",
        "none",
        "None",
        "One paragraph an objection",
        ("a conceded objection waved away with “despite” or “although”",),
    ),
    MoveRecipe(
        "discussion",
        "open_questions",
        "What the study leaves open and what would settle it. An exploratory result of the "
        "record that bears on the question is weighed here with its estimate and interval, said "
        "to be exploratory and to need confirmation on data nobody has read.",
        (
            "Whether {question} remains open; {test} would answer it.",
            "We cannot rule out that …",
            "But there remains the problem of …",
        ),
        "Present",
        "none",
        "None",
        "One paragraph",
    ),
    MoveRecipe(
        "discussion",
        "so_what",
        "Why the work matters: the main point, as the story states it.",
        ("{The main point, in the story's words}",),
        "Present",
        "the main point's",
        "None",
        "One paragraph, the last",
    ),
    # ---------- Limitations ----------
    *(
        MoveRecipe(
            "limitations",
            move,
            "A threat to a claim: what it limits, how, what was done about it, and what claim "
            f"still stands ({BOOTH}, 10.3.2).",
            (
                "{Threat} limits {claim scope}: {mechanism}.",
                "{Mitigation if done}.",
                "{Residual effect on the claim}.",
            ),
            "Present for what limits the conclusions; past for what was done",
            "none",
            "None",
            "One paragraph a threat, the most serious first",
            ("a paragraph that does not end on the claim it bears on",),
        )
        for move in ("scope", "data", "design", "deferred", "conditions")
    ),
    # ---------- Conclusion ----------
    MoveRecipe(
        "conclusion",
        "summary",
        "What was done and found, the main point stated more specifically than in the "
        f"Introduction ({BOOTH}, 16.8).",
        (
            "Although {what the claim grants}, {main point} because {reason}.",
            "With {X}, {actor} could {decide} {Y}.",
        ),
        "Past for what was done and found; present for what it means",
        "no stronger than the Discussion",
        "None",
        "One paragraph",
        ("a new result or source",),
    ),
    MoveRecipe(
        "conclusion",
        "next_step",
        "After the point's new significance, the specific research the study leaves open, last. "
        "When an exploratory result of the record bears on the question, its confirmation is "
        "that research: name the result, marked exploratory, and the test that would confirm it.",
        ("Whether {question} remains open; {test} would answer it.",),
        "Present",
        "none",
        "None",
        "Within the one paragraph",
        ("“more research is needed”",),
    ),
)


def recipes_for(section_id: str, moves: list[str]) -> list[dict[str, Any]]:
    """The recipes of the moves these paragraphs make, in the order they are made."""
    wanted = list(dict.fromkeys(moves))
    found = {r.move: r for r in RECIPES if r.section == section_id}
    return [found[m].as_json() for m in wanted if m in found]
