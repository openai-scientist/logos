"""The plan for comparing the findings with the prior studies of the literature cards.

Before the Discussion is written, one structured call plans each comparison: which card is set
beside which hypothesis, on which attributes the two studies agree or differ (each attribute one
of the card's own atoms, or "n/r" when the card does not report it), whether the card's result
runs the same way as this study's or against it, and how the paper stands to the source. The
stance follows The Craft of Research (6.3): agreement adds support to the source's claim, confirms
what it only assumed, or applies it in a new setting; disagreement says the two differ in kind,
in part and whole, in development, in cause and effect, or in perspective. When the two differ,
the plan names the warrant that differs (11.7): one of method, experience or authority.

Code checks every entry: the card and its atoms exist and are quoted, the hypothesis is the
paper's, and the stance fits the direction. The plan adds no statement. The written comparison is
then held to it: a comparison sentence names an attribute the plan recorded for its card, a
disagreement says where the two differ, and a card whose result runs against the paper's is
discussed.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from logos_writing import style
from logos_writing.cards import NOT_REPORTED, CardAtom
from logos_writing.tokens import cite_keys

SYNTHESIS_PLAN = "SynthesisPlan.json"
ATTRIBUTES = ("dataset", "population", "outcome", "metric", "split")
#: How the paper agrees with a source (The Craft of Research, 6.3.1).
AGREE = ("additional_support", "confirms_assumption", "wider_application")
#: How it disagrees, creatively (6.3.2).
DISAGREE = ("kind", "part_whole", "development", "cause_effect", "perspective")
#: The warrant two studies that disagree rest on differently (11.7).
WARRANTS = ("method", "experience", "authority")
#: The shape of the comparison sentence for each stance (The Craft of Research, 6.3).
TEMPLATES = {
    "additional_support": (
        "{Author} et al. reported {finding} [@key]; this study adds {what is new or stronger}"
    ),
    "confirms_assumption": (
        "{Author} et al. assumed {what the source assumed} [@key]; this study tested it and "
        "{our result}"
    ),
    "wider_application": (
        "{Author} et al. reported {finding} in {their setting} [@key]; in {our setting}, "
        "{our result}"
    ),
    "kind": "{Author} et al. treated {X} as {one kind} [@key], whereas this study shows {another}",
    "part_whole": (
        "{Author} et al. reported {finding} for {the whole} [@key], whereas {a part} differs"
    ),
    "development": (
        "{Author} et al. reported {finding} [@key]; this study shows how it changes over {time}"
    ),
    "cause_effect": (
        "{Author} et al. read {X} as a cause of {Y} [@key], whereas this study points the other way"
    ),
    "perspective": (
        "{Author} et al. looked at {X} from {one view} [@key], whereas this study looks from "
        "{another}"
    ),
}
WARRANT_TEMPLATES = {
    "method": (
        "their result generalizes from {their setting}; ours does not support that "
        "generalization because {reason}"
    ),
    "experience": "{our case} is a counterexample, not a special case, because {reason}",
    "authority": "the source gives no evidence on {this point}",
}
#: Words that say where two studies part.
CONTRAST = re.compile(
    r"\b(whereas|but|however|in contrast|unlike|differ\w*|rather than|while|yet|contrary|"
    r"opposite|instead)\b",
    re.I,
)


class Attribute(BaseModel):
    attribute: Literal["dataset", "population", "outcome", "metric", "split"]
    #: The card's atom that states the attribute, or "n/r" when the card does not report it.
    atom_id: str
    #: Whether this study shares the attribute (same data, same metric …) or differs in it.
    same: bool


class Comparison(BaseModel):
    card_id: str
    hypothesis_id: str
    attributes: list[Attribute] = Field(min_length=1)
    #: Whether the card's result runs as this study's for the hypothesis, against it, or the card
    #: does not say.
    direction: Literal["same", "opposite", "n/r"]
    relation: Literal[
        "additional_support",
        "confirms_assumption",
        "wider_application",
        "kind",
        "part_whole",
        "development",
        "cause_effect",
        "perspective",
    ]
    #: The warrant the two rest on differently when the paper disagrees; "none" when it agrees.
    warrant: Literal["method", "experience", "authority", "none"] = "none"


class SynthesisPlan(BaseModel):
    comparisons: list[Comparison] = Field(default_factory=list)

    def of_card(self, card_id: str) -> list[Comparison]:
        return [c for c in self.comparisons if c.card_id == card_id]


def attributes_of_study(pkg) -> dict[str, str]:
    """This study's side of each attribute, from the record."""
    spec = pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), None)
    return {
        "dataset": pkg.provenance.data[0].name if pkg.provenance.data else NOT_REPORTED,
        "population": spec.population or NOT_REPORTED,
        "outcome": NOT_REPORTED,
        "metric": primary.name if primary else NOT_REPORTED,
        "split": (pkg.design.randomization.method if pkg.design.randomization else "")
        or NOT_REPORTED,
    }


def plan_problems(
    plan: SynthesisPlan,
    atoms: list[CardAtom],
    card_keys: dict[str, str],
    hypotheses: set[str],
) -> list[str]:
    """What code checks of the plan: each card is one the paper cites, each atom one of that
    card's quoted atoms, each hypothesis the paper's, and the stance fits the direction."""
    problems = []
    quoted = {a.atom_id: a for a in atoms if a.quoted}
    seen = set()
    for n, c in enumerate(plan.comparisons, start=1):
        where = f"comparison {n} ({c.card_id})"
        if c.card_id not in card_keys:
            problems.append(f"{where}: not a card whose paper the paper cites: {sorted(card_keys)}")
            continue
        if c.hypothesis_id not in hypotheses:
            problems.append(f"{where}: {c.hypothesis_id} is not one of {sorted(hypotheses)}")
        if (c.card_id, c.hypothesis_id) in seen:
            problems.append(f"{where}: the card is planned for {c.hypothesis_id} twice")
        seen.add((c.card_id, c.hypothesis_id))
        named = [a for a in c.attributes if a.atom_id != NOT_REPORTED]
        for a in named:
            atom = quoted.get(a.atom_id)
            if atom is None or atom.card_id != c.card_id:
                problems.append(
                    f"{where}: {a.attribute} rests on {a.atom_id}, which is not a quoted atom of "
                    f"this card; give one of its atoms or {NOT_REPORTED}"
                )
        if not named:
            problems.append(
                f"{where}: the card states none of the attributes, so it is not compared: leave "
                "it out (the paper may still list it among the studies of its topic)"
            )
        if c.direction == "opposite" and c.relation not in DISAGREE:
            problems.append(
                f"{where}: a result that runs against this study's is a disagreement: one of "
                f"{list(DISAGREE)}"
            )
        if c.direction == "same" and c.relation not in AGREE:
            problems.append(
                f"{where}: a result that runs the same way is an agreement: one of {list(AGREE)}"
            )
        if c.relation in DISAGREE and c.warrant == "none":
            problems.append(f"{where}: a disagreement names the warrant that differs: {WARRANTS}")
        if c.relation in AGREE and c.warrant != "none":
            problems.append(f"{where}: an agreement names no differing warrant; give none")
    return problems


def brief(plan: SynthesisPlan, atoms: list[CardAtom], card_keys: dict[str, str]) -> list[dict]:
    """The plan as the writer of the comparison paragraph reads it: for each comparison the
    source key, the attributes in the source's own words, the stance and its sentence shape."""
    by_id = {a.atom_id: a for a in atoms}
    out = []
    for c in plan.comparisons:
        if c.card_id not in card_keys:
            continue
        out.append(
            {
                "cites": card_keys[c.card_id],
                "hypothesis": c.hypothesis_id,
                "attributes": [
                    {
                        "attribute": a.attribute,
                        "same_as_this_study": a.same,
                        "source_states": by_id[a.atom_id].quote
                        if a.atom_id in by_id
                        else NOT_REPORTED,
                    }
                    for a in c.attributes
                ],
                "direction": c.direction,
                "relation": c.relation,
                "shape": TEMPLATES[c.relation],
                **(
                    {"warrant": c.warrant, "warrant_shape": WARRANT_TEMPLATES[c.warrant]}
                    if c.warrant != "none"
                    else {}
                ),
            }
        )
    return out


def _stems(text: str) -> set[str]:
    return style.stems(text) - style.stems(" ".join(style.FUNCTION_WORDS))


def comparison_problems(
    sentences: list[tuple[str, str, str]],
    plan: SynthesisPlan | None,
    atoms: list[CardAtom],
    card_keys: dict[str, str],
) -> list[str]:
    """The Discussion's comparisons against the plan. ``sentences``: (where, role, text) of the
    Discussion. A comparison sentence that cites a planned card names one of the attributes the
    plan recorded for it, in the source's words; a paragraph that disagrees with a source says
    where the two part; a card whose result runs against the paper's is cited."""
    if plan is None or not plan.comparisons:
        return []
    by_id = {a.atom_id: a for a in atoms}
    key_card = {v: k for k, v in card_keys.items()}
    problems = []
    cited = {k for _, _, t in sentences for k in cite_keys(t)}
    for where, role, text in sentences:
        if role != "comparison":
            continue
        for key in cite_keys(text):
            planned = plan.of_card(key_card.get(key, ""))
            if not planned:
                continue
            named = [
                by_id[a.atom_id]
                for c in planned
                for a in c.attributes
                if a.atom_id in by_id and a.atom_id != NOT_REPORTED
            ]
            own = _stems(text)
            if named and not any(len(own & _stems(a.quote)) >= 2 for a in named):
                problems.append(
                    f"{where}: the comparison with {key} names none of the attributes the "
                    "synthesis plan recorded for it (its data, population, outcome, metric or "
                    "split, in the source's words): say on what the two studies are compared"
                )
            paragraph = where.rsplit(".s", 1)[0]
            together = " ".join(t for w, _, t in sentences if w.rsplit(".s", 1)[0] == paragraph)
            if any(c.relation in DISAGREE for c in planned) and not CONTRAST.search(
                style.plain(together)
            ):
                problems.append(
                    f"{where}: the plan disagrees with {key}: say where the two studies part "
                    "(“whereas …”, “unlike …”)"
                )
    for c in plan.comparisons:
        key = card_keys.get(c.card_id)
        if c.direction == "opposite" and key and key not in cited:
            problems.append(
                f"discussion: {key} reports a result that runs against this study's for "
                f"{c.hypothesis_id}: the Discussion discusses it"
            )
    return problems
