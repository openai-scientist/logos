"""The writing frame and the join: how the paper will be written, and whether that meets what the
argument holds.

The **writing frame** is built from the journal profile alone, before the argument: the rules of
the journal, the moves and steps of each section and the sentence rules, each with why it holds
and where it comes from. Gastel and Day have the authors read the journal's instructions before
they write; the frame is that reading, shown to the researcher. It never reads the record or the
statements, so it and the argument are built apart and meet only at the join.

The researcher may change only what later steps act on: how the story is told (straight or
telegraphed OCAR, which decides whether the Introduction ends on the main point) and three
choices of style. A field no step reads is never offered as a choice.

The **join** sets the frame beside the locked argument and checks, by code alone, that they fit:
every statement has a section to go in; every move of a required section that takes statements
of the argument has one to carry; and a Discussion that compares with prior work has literature
cards to compare with. Each finding names where it is fixed: the frame, the argument or the
hypothesis stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel

from logos_writing.checkpoints import Row
from logos_writing.journal import (
    ARGUMENT_MAP,
    BOOTH,
    GASTEL,
    PLACEMENT,
    SENTENCE_RULES,
    JournalProfile,
    writing_contract,
)

#: The statement types the story adds after the argument is locked: no section of the argument
#: carries them yet when the frame meets it.
STORY_MADE = frozenset({"main_point", "acknowledgment", "warrant", "intended_use"})
SCHIMEL = "Schimel, Writing Science (2012)"

Fix = Literal["frame", "argument", "hypothesis"]


class Choice(BaseModel):
    """One thing the researcher may change in the frame: its values, the one taken, and why it
    matters."""

    key: str
    label: str
    value: str
    values: list[str]
    labels: dict[str, str]
    why: str
    source: str


class Choices(BaseModel):
    """What the researcher chose for the frame. None leaves the profile's value, then the
    setting's."""

    structure: Literal["OCAR", "telegraphed OCAR"] | None = None
    heading_case: Literal["sentence", "title"] | None = None
    interval_label: Literal["interval", "CI"] | None = None
    numbers: Literal["cse", "default"] | None = None

    def merged(self, edits: Mapping[str, Any]) -> tuple[Choices, list[str]]:
        """These choices with the researcher's edits, and the edits refused: a choice the frame
        does not offer, or a value it does not allow, is never taken."""
        taken = self.model_dump()
        refused = []
        for key, value in edits.items():
            if key not in Choices.model_fields:
                refused.append(f"{key}: not a choice of the frame")
                continue
            try:
                Choices.model_validate({key: value})
            except ValueError:
                refused.append(f"{key}: {value!r} is not allowed")
                continue
            taken[key] = value
        return Choices.model_validate(taken), refused


def _fixed(profile: JournalProfile, key: str) -> str | None:
    """A choice the journal fixes: its rule wins over the researcher's choice. The generic
    profile fixes no structure: its structure is a default."""
    if key == "structure":
        fixed = profile.structure_fixed
        if fixed is None:
            fixed = profile.profile_id != "generic"
        return profile.structure if fixed else None
    return getattr(profile, key)


def resolved(profile: JournalProfile, choices: Choices, settings: Any) -> dict[str, str]:
    """Each choice as later steps take it: the journal's rule, else the researcher's choice, else
    the profile's default (the structure) or the setting (the style)."""
    out = {}
    for key in Choices.model_fields:
        fixed = _fixed(profile, key)
        chosen = getattr(choices, key)
        default = profile.structure if key == "structure" else getattr(settings, key)
        out[key] = fixed or chosen or default
    return out


def apply(profile: JournalProfile, values: Mapping[str, str]) -> JournalProfile:
    """The profile with the resolved structure; the style choices travel on their own, since
    the profile holds them only when the journal fixes them."""
    return profile.model_copy(update={"structure": values["structure"]})


def choices_of(profile: JournalProfile, values: Mapping[str, str]) -> list[Choice]:
    fixed = {k for k in Choices.model_fields if _fixed(profile, k)}
    every = [
        Choice(
            key="structure",
            label="How the story is told",
            value=values["structure"],
            values=["telegraphed OCAR", "OCAR"],
            labels={
                "telegraphed OCAR": "The Introduction states the main point, then the paper "
                "develops it",
                "OCAR": "The Introduction ends on the challenge; the main point comes in the "
                "Conclusion",
            },
            why="Readers who screen papers want the answer early; a paper that builds to its "
            "point keeps it for the end. The choice decides how the Introduction ends.",
            source=f"{SCHIMEL}, on OCAR and its telegraphed form; {BOOTH}, on where the "
            "Introduction resolves its problem",
        ),
        Choice(
            key="heading_case",
            label="Section headings",
            value=values["heading_case"],
            values=["sentence", "title"],
            labels={"sentence": "Sentence case: Related work", "title": "Title case: Related Work"},
            why="Journals fix the case of headings in their instructions to authors.",
            source=f"{GASTEL}, on following the journal's instructions",
        ),
        Choice(
            key="interval_label",
            label="Interval name",
            value=values["interval_label"],
            values=["interval", "CI"],
            labels={"interval": "95% interval", "CI": "95% CI"},
            why="One name for the interval throughout; journals differ on the abbreviation.",
            source=f"{GASTEL}, on following the journal's instructions",
        ),
        Choice(
            key="numbers",
            label="How counts are written",
            value=values["numbers"],
            values=["cse", "default"],
            labels={
                "cse": "As numerals, except where a sentence opens (scientific style)",
                "default": "As the writer gave them",
            },
            why="Scientific style writes counts as numerals so values stand out and compare.",
            source="Council of Science Editors, Scientific Style and Format",
        ),
    ]
    return [c for c in every if c.key not in fixed]


def _rules(profile: JournalProfile) -> list[dict[str, str]]:
    generic = profile.profile_id == "generic"
    whose = "the generic profile" if generic else profile.name
    low, high = profile.abstract_words
    total_low, total_high = profile.total_words
    rows = [
        {
            "item": "Article type",
            "value": profile.article_type,
            "why": "The type decides the sections and their order.",
            "source": whose,
        },
        {
            "item": "Abstract",
            "value": f"{low}–{high} words, {profile.abstract_form}",
            "why": "Most readers read only the abstract; journals cap its length and fix its form.",
            "source": profile.sources.get("abstract_words", f"{whose}; {GASTEL}, on the abstract"),
        },
        {
            "item": "Citations",
            "value": "author–year" if profile.citation_style == "author_year" else "numbered",
            "why": "One citation style throughout, the one the journal asks for.",
            "source": profile.sources.get("citation_style", whose),
        },
        {
            "item": "Length",
            "value": f"{total_low}–{total_high} words in the body",
            "why": "A paper over the journal's limit is returned before review.",
            "source": whose,
        },
    ]
    for s in profile.sections:
        rows.append(
            {
                "item": s.heading,
                "value": f"{'required' if s.required else 'optional'}, "
                f"{s.words[0]}–{s.words[1]} words",
                "why": s.guidance,
                "source": "; ".join(
                    dict.fromkeys(
                        [
                            *([s.moves_source] if s.moves_source else []),
                            *(t.source for t in s.slots),
                        ]
                    )
                )
                or whose,
            }
        )
    return rows


def writing_frame(profile: JournalProfile, values: Mapping[str, str]) -> dict[str, Any]:
    """The frame the researcher reads: the journal's rules (what it asks), the sections (how each
    is built) and the style (how each sentence is written), with the choices it offers."""
    generic = profile.profile_id == "generic"
    return {
        "profile": {
            "profile_id": profile.profile_id,
            "name": profile.name,
            "generic": generic,
            "note": "The generic profile: no journal's instructions yet. Check the journal's own "
            "instructions to authors before submitting."
            if generic
            else profile.note or f"Following {profile.name}'s instructions to authors.",
        },
        "rules": _rules(profile),
        "sections": [
            {
                "section_id": s.section_id,
                "heading": s.heading,
                "required": s.required,
                "words": list(s.words),
                "guidance": s.guidance,
                "moves": s.moves,
                "moves_source": s.moves_source,
                "tense": s.tense,
                "slots": [
                    {"name": t.name, "moves": t.moves, "takes": t.takes, "source": t.source}
                    for t in s.slots
                ],
            }
            for s in profile.sections
        ],
        "style": {
            "sentence_rules": SENTENCE_RULES,
            "argument_map": ARGUMENT_MAP,
        },
        "choices": [c.model_dump(mode="json") for c in choices_of(profile, values)],
        "values": dict(values),
        # The contract the profile makes, as the join will merge it with the claims.
        "contract": writing_contract(profile),
    }


def frame_rows(profile: JournalProfile, values: Mapping[str, str]) -> list[Row]:
    """The frame's scorecard: rules code checks on the profile and the choices, never on how
    good the frame is."""
    present = {s.section_id for s in profile.sections}
    rows = [
        Row(
            rule="moves-of-required-sections",
            book_ref=GASTEL,
            kind="H",
            passed=all(s.moves for s in profile.sections if s.required),
            note=", ".join(s.heading for s in profile.sections if s.required and not s.moves),
        ),
        Row(
            rule="every-convention-has-a-source",
            book_ref="",
            kind="H",
            passed=all(t.source.strip() for s in profile.sections for t in s.slots),
            note=", ".join(
                f"{s.heading}: {t.name}"
                for s in profile.sections
                for t in s.slots
                if not t.source.strip()
            ),
        ),
        Row(
            rule="word-ranges",
            kind="H",
            passed=profile.abstract_words[0] < profile.abstract_words[1]
            and all(s.words[0] < s.words[1] for s in profile.sections),
            note=", ".join(s.heading for s in profile.sections if not s.words[0] < s.words[1]),
        ),
        Row(
            rule="every-statement-type-has-a-home",
            book_ref=GASTEL,
            kind="H",
            passed=all(set(homes) & present for homes in PLACEMENT.values()),
            note=", ".join(t for t, homes in PLACEMENT.items() if not set(homes) & present),
        ),
    ]
    allowed = {c.key: c.values for c in choices_of(profile, values)}
    wrong = [f"{k}={values[k]}" for k, vs in allowed.items() if values.get(k) not in vs]
    rows.append(Row(rule="choices-allowed", kind="H", passed=not wrong, note=", ".join(wrong)))
    return rows


def _row(rule: str, kind: Literal["H", "M"], passed: bool, note: str, fix: Fix, where: str):
    return {
        "rule": rule,
        "kind": kind,
        "passed": passed,
        "note": note,
        "fix_at": fix,
        "locator": where,
    }


def join_findings(
    profile: JournalProfile,
    statements: Mapping[str, Any],
    placement: Mapping[str, str | None],
    cards: int,
) -> list[dict[str, Any]]:
    """The join's checks, three ways: each statement has a section; each move of a required
    section that takes statements of the argument has one; a comparison with prior work has
    cards to compare with. Each finding says where it is fixed."""
    out = []
    unplaced = sorted(sid for sid, home in placement.items() if home is None)
    out.append(
        _row(
            "every-statement-has-a-section",
            "H",
            not unplaced,
            f"no section of the frame takes {', '.join(unplaced)}"
            if unplaced
            else f"all {len(placement)} statements have a section",
            "frame",
            ", ".join(unplaced),
        )
    )
    held = {s.type for s in statements.values() if _counted(s)}
    for section in profile.sections:
        if not section.required:
            continue
        for slot in section.slots:
            wanted = [t for t in slot.takes if t not in STORY_MADE]
            if slot.unless_known or not wanted:
                continue
            found = bool(set(wanted) & held)
            out.append(
                _row(
                    "every-move-has-content",
                    "M",
                    found,
                    f"{section.heading}, {slot.name} ({', '.join(slot.moves)}): "
                    + (
                        "carried"
                        if found
                        else f"the argument holds no {' or '.join(wanted)} for it to carry"
                    ),
                    "argument",
                    f"{section.section_id}.{slot.name}",
                )
            )
    compares = [s for s in profile.sections if "comparison" in s.moves and s.required]
    for section in compares:
        out.append(
            _row(
                "comparison-has-sources",
                "M",
                cards > 0,
                f"{section.heading} compares with prior work: "
                + (
                    f"{cards} literature cards to compare with"
                    if cards
                    else "no literature cards, so the comparison is left to the authors"
                ),
                "hypothesis",
                f"{section.section_id}.comparison",
            )
        )
    return out


def _counted(statement: Any) -> bool:
    """A statement the paper carries: a deferred hypothesis is said apart, as further work."""
    return not (statement.type == "hypothesis" and statement.status == "deferred")


def join_rows(findings: Iterable[Mapping[str, Any]]) -> list[Row]:
    return [
        Row(
            rule=f["rule"],
            book_ref=GASTEL,
            kind=f["kind"],
            passed=f["passed"],
            locator=f["locator"],
            note=f["note"],
        )
        for f in findings
    ]


def coverage(findings: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    every = list(findings)
    return {
        "passed": sum(f["passed"] for f in every),
        "failed_hard": sum(not f["passed"] and f["kind"] == "H" for f in every),
        "to_look_at": sum(not f["passed"] and f["kind"] == "M" for f in every),
    }
