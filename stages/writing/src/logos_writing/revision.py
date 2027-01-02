"""A plan the source contradicts gives way to the source.

The synthesis plan records, for each comparison with a prior study, whether the two share each
attribute (data, population, outcome, metric). A sentence that sets the two apart on an attribute
the plan records as shared is a fault of the text, so a rewrite that does it is refused. That
holds only while the plan is right. In v129 the reader of the whole paper rewrote a sentence to
say that a source used another target definition, which its card says, and the rewrite was
refused because the plan recorded the outcome as the same: a judgement of the model made a step
before had become a rule that stopped the model mending its own error.

The record stands above the plan (logos spec 15, 2.2). So when a rewrite is refused only for
setting a source apart on an attribute the plan records as shared, the attribute is read again
against the source's own sentence:

- the metric and the data set are code's (``synthesis.annotate``): the plan already says what the
  bank's entries and the source's sentences show, and the refusal stands;
- the population and the outcome are read by a second reader, who did not make the plan, from
  the source's sentence and this study's record. When it finds them different, with a sentence of
  the source that shows it, the plan is revised, the revision is kept with its basis, and the
  rewrite is read again against the revised plan.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from logos_writing.cards import NOT_REPORTED
from logos_writing.synthesis import Attribute, SynthesisPlan

#: The fault a rewrite is refused for when it sets a source apart on what the plan records as
#: shared (``synthesis.same_attribute_problems``).
DISPUTE = re.compile(r"it sets (?P<key>\S+) apart from this study on its (?P<attribute>\w+) ")
#: The attributes code decides; a dispute on them is never settled by reading again.
CODE_DECIDED = ("metric", "dataset")
#: The attributes a second reader reads again.
READ_AGAIN = ("population", "outcome")
#: The draft step's record of the revisions it made to the plan.
PLAN_REVISIONS = "PlanRevisions.json"


@dataclass(frozen=True)
class PlanRevision:
    """One attribute of one comparison the plan recorded wrongly, as it was revised."""

    card_id: str
    hypothesis_id: str
    attribute: str
    was_same: bool
    now_same: bool
    basis: str  # the source's own sentence that shows it
    reader: str  # what the second reader said
    paragraph_id: str
    round_no: int

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


class AttributeRead(BaseModel):
    """What a second reader finds of one attribute of two studies."""

    answer: Literal["same", "different", "unclear"]
    #: The sentence of the source, word for word, the answer rests on; "" for "unclear".
    basis: str = ""
    why: str = Field(default="", max_length=400)


READ_ATTRIBUTE = """\
You read one attribute of two studies: this study, from its record, and a prior study, from the
prior study's own sentence. Say whether the two have the same {attribute}, a different one, or
whether the sentence does not settle it. "Same" means the same group of units ({attribute} =
population) or the same measured outcome with the same definition and the same categories
({attribute} = outcome); a narrower, wider or recoded definition is different. Quote, word for
word, the part of the prior study's sentence your answer rests on (basis). When the sentence does
not say, answer unclear with no basis. Do not use what you know of the study from elsewhere."""


def dispute_of(why: str | None) -> tuple[str, str] | None:
    """The source key and the attribute a refusal names, when it was refused only for setting the
    source apart on what the plan records as shared."""
    if not why:
        return None
    m = DISPUTE.search(why)
    return (m["key"], m["attribute"]) if m else None


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[‘’“”\"']", "", text or "")).strip()


def this_side(pkg, attribute: str) -> str:
    """This study's side of an attribute, from its record."""
    spec = pkg.protocol.specification
    if attribute == "population":
        return spec.population or NOT_REPORTED
    if attribute == "outcome":
        outcome = getattr(spec, "outcome", None)
        if outcome is None:
            return NOT_REPORTED
        return outcome if isinstance(outcome, str) else str(getattr(outcome, "definition", outcome))
    return NOT_REPORTED


def read_problems(out: AttributeRead, quote: str) -> list[str]:
    """What code checks of a second reader's answer: a same or different answer rests on words of
    the source's own sentence."""
    if out.answer == "unclear":
        return []
    basis = _plain(out.basis)
    if len(basis.split()) < 3 or basis.lower() not in _plain(quote).lower():
        return [
            "the basis must be words of the prior study's sentence, quoted exactly (at least three "
            "words); if the sentence does not settle it, answer unclear"
        ]
    return []


def revise(plan: SynthesisPlan, card_id: str, hypothesis_id: str, attribute: str, same: bool):
    """The plan with one attribute of one comparison recorded as ``same``."""
    out = []
    for c in plan.comparisons:
        if c.card_id == card_id and c.hypothesis_id == hypothesis_id:
            attributes = [
                Attribute(attribute=a.attribute, atom_id=a.atom_id, same=same)
                if a.attribute == attribute
                else a
                for a in c.attributes
            ]
            c = c.model_copy(update={"attributes": attributes})
        out.append(c)
    return SynthesisPlan(comparisons=out)


def apply_revisions(plan: SynthesisPlan | None, revisions: list[dict]) -> SynthesisPlan | None:
    """The plan with the revisions a draft step kept, so every later reader of the plan reads it
    as revised."""
    if plan is None:
        return None
    for r in revisions:
        plan = revise(plan, r["card_id"], r["hypothesis_id"], r["attribute"], r["now_same"])
    return plan


def reconcile(ask, ctx, frame, why: str | None, paragraph_id: str, round_no: int):
    """The revision a refusal calls for, or None. ``ask``: the stage's structured call
    (``steps.common.ask``). On a revision ``frame.synthesis`` is the revised plan."""
    found = dispute_of(why)
    if found is None or frame.synthesis is None:
        return None
    key, attribute = found
    if attribute in CODE_DECIDED or attribute not in READ_AGAIN:
        return None
    card_of = {k: c for c, k in frame.card_keys.items()}
    card_id = card_of.get(key)
    planned = [
        c
        for c in frame.synthesis.comparisons
        if c.card_id == card_id and any(a.attribute == attribute and a.same for a in c.attributes)
    ]
    if card_id is None or not planned:
        return None
    comparison = planned[0]
    atom_id = next(a.atom_id for a in comparison.attributes if a.attribute == attribute)
    atom = next((a for a in frame.atoms if a.atom_id == atom_id and a.quoted), None)
    if atom is None:
        return None
    read, left = ask(
        ctx,
        f"plan-read-{round_no}-{paragraph_id}",
        role=ctx.settings.verify_model_role,
        system=READ_ATTRIBUTE.format(attribute=attribute),
        task={
            "kind": "attribute_read",
            "attribute": attribute,
            "this_study": this_side(frame.evidence.pkg, attribute),
            "prior_study_sentence": atom.quote,
        },
        schema=AttributeRead,
        check=lambda out, final: read_problems(out, atom.quote),
    )
    if left or read.answer != "different":
        return None
    frame.synthesis = revise(
        frame.synthesis, comparison.card_id, comparison.hypothesis_id, attribute, False
    )
    return PlanRevision(
        card_id=comparison.card_id,
        hypothesis_id=comparison.hypothesis_id,
        attribute=attribute,
        was_same=True,
        now_same=False,
        basis=read.basis,
        reader=read.why,
        paragraph_id=paragraph_id,
        round_no=round_no,
    )


def rebound(paper, before: SynthesisPlan, after: SynthesisPlan, card_keys: dict[str, str]):
    """``paper`` with each sentence code wrote from a comparison of the plan ``before`` worded
    again from ``after``: the sentence on how far a source is like this study follows the plan."""
    from logos_writing.verbalize import comparison_bounds_sentence

    swaps: dict[str, str] = {}
    for old, new in zip(before.comparisons, after.comparisons, strict=True):
        key = card_keys.get(old.card_id)
        if key is None or old == new:
            continue
        was, now = comparison_bounds_sentence(old, key), comparison_bounds_sentence(new, key)
        if was and now and was != now:
            swaps[was.strip()] = now
    if not swaps:
        return paper
    for section in paper.sections:
        for para in section.paragraphs:
            if not any(x.text.strip() in swaps for x in para.sentences):
                continue
            sentences = [
                x.model_copy(update={"text": swaps[x.text.strip()]})
                if x.text.strip() in swaps
                else x
                for x in para.sentences
            ]
            paper = paper.replace_paragraph(para.model_copy(update={"sentences": sentences}))
    return paper


def settle_disputes(ask, ctx, frame, problems: list[str], where: str, round_no: int = 0):
    """Each refusal among ``problems`` that only parts with the plan on an attribute, read
    against the source's own sentence: where the source shows the plan wrong the plan gives way
    (``frame.synthesis`` is the revised plan) and the revision is kept in
    ``frame.plan_revisions``. The revisions made, for the caller to check its text again."""
    made = []
    for why in problems:
        if dispute_of(why) is None:
            continue
        revision = reconcile(ask, ctx, frame, why, where, round_no)
        if revision is not None:
            frame.plan_revisions.append(revision.as_json())
            made.append(revision)
    return made
