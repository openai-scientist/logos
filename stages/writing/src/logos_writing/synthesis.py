"""The plan for comparing the findings with the prior studies of the literature cards.

Before the Discussion is written, one structured call plans each comparison: which card is set
beside which hypothesis, on which attributes the two studies agree or differ (each attribute one
of the card's own atoms, or "n/r" when the card does not report it), the card's result on the
hypothesis's question (its finding atom), whether that result runs the same way as this study's
or against it, and how the paper stands to the source. Agreement and disagreement are about what
the source found, never about its setting alone. The
stance follows The Craft of Research (6.3): agreement adds support to the source's claim, confirms
what it only assumed, or applies it in a new setting; disagreement says the two differ in kind,
in part and whole, in development, in cause and effect, or in perspective. When the two differ,
the plan names the warrant that differs (11.7): one of method, experience or authority.

Code checks every entry: the card and its atoms exist and are quoted, the hypothesis is the
paper's, and the stance fits the direction. The plan adds no statement: a result of a prior study
is set beside one of this study only through a comparison statement (CMP<n>) that the argument
made, debated and locked with the claims, and only when the card reports a result on the same
measure as one of this study's findings. The written comparison is then held to it: a comparison
sentence names an attribute the plan recorded for its card, a disagreement says where the two
differ, and a card whose result runs against the paper's is discussed.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from logos_writing import style
from logos_writing.cards import NOT_REPORTED, CardAtom
from logos_writing.comparability import (
    COMPARED,
    Classed,
    Comparability,
    SameData,
    classify,
    metric_ref,
    same_data,
)
from logos_writing.studies import data_named
from logos_writing.tokens import TOKEN, cite_keys

SYNTHESIS_PLAN = "SynthesisPlan.json"


def aspect_words(aspect: str) -> re.Pattern[str]:
    """The words a text uses for an aspect of predictive performance the bank names
    ("calibration": calibrated, calibrating; "error": errors)."""
    if aspect.endswith("ion"):
        return re.compile(rf"\b{re.escape(aspect[:-3])}\w*", re.I)
    return re.compile(rf"\b{re.escape(aspect)}s?\b", re.I)


def aspects_of(entries: list[dict]) -> dict[str, set[str]]:
    """Each aspect of predictive performance the bank's metric entries name (``aspects``), with
    the ids of the entries that report it."""
    out: dict[str, set[str]] = {}
    for e in entries:
        for a in e.get("aspects") or []:
            out.setdefault(a, set()).add(e["id"])
    return out


def _says(term: str, text: str) -> bool:
    """Whether ``text`` holds ``term`` as words of its own, not inside a longer word."""
    return bool(re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.I))


def _entry(metric, entries: list[dict]) -> dict | None:
    """The bank metric entry a protocol metric is, by its name."""
    ref = metric_ref(metric.name, entries)
    return next((e for e in entries if e["id"] == ref.entry_id), None)


def metric_names(metric, entries: list[dict] = ()) -> list[str]:
    """The names a protocol metric goes by: its name, its name without the operating point it is
    taken at ("recall" of "recall at 20% flagged"), its id in words, and the name and other names
    of the bank entry it is."""
    head = re.split(r"\s+(?:at|@)\s+|\s*\(", metric.name, maxsplit=1)[0].strip()
    names = [metric.name, head, metric.metric_id.replace("_", " ")]
    entry = _entry(metric, list(entries))
    if entry is not None:
        names += [entry.get("name") or "", *(entry.get("aliases") or [])]
    return list(dict.fromkeys(n for n in names if n))


def tested_metrics(pkg) -> list:
    """The metrics of the confirmatory analyses of the hypotheses the study tested."""
    spec = pkg.protocol.specification
    tested = {h.hypothesis_id for h in spec.hypotheses if h.status != "deferred"}
    used = {
        a.metric_id
        for a in spec.analyses
        if a.analysis_class == "confirmatory" and set(a.hypothesis_ids) & tested
    }
    return [m for m in spec.metrics if m.metric_id in used]


def untested_measures(text: str, pkg, metrics: list[dict] = ()) -> list[str]:
    """The measures a text names that no confirmatory analysis of a tested hypothesis reports:
    a metric of the protocol, by its name or by the names of the bank entry it is
    (``metrics``: the bank's metric entries of the run's frame), or an aspect of predictive
    performance the bank's entries name none of whose measures the study tested."""
    spec = pkg.protocol.specification
    entries = [m for m in metrics if isinstance(m.get("id"), str)]
    tested = tested_metrics(pkg)
    allowed = {n.lower() for m in tested for n in metric_names(m, entries)}
    tested_ids = {e["id"] for m in tested if (e := _entry(m, entries)) is not None}
    out: list[str] = []
    for m in spec.metrics:
        if m in tested:
            continue
        named = [n for n in metric_names(m, entries) if n.lower() not in allowed and _says(n, text)]
        if named:
            out.append(named[0])
    for aspect, ids in aspects_of(entries).items():
        if aspect_words(aspect).search(text) and not ids & tested_ids:
            out.append(aspect)
    return list(dict.fromkeys(out))


def locked_comparisons(statements: dict, card_keys: dict[str, str]) -> dict[tuple[str, str], str]:
    """The comparison statements the argument locked, by the card and the hypothesis each sets
    beside: its source's card, and the hypothesis of the finding it is drawn from."""
    card_of = {key: card for card, key in card_keys.items()}
    out: dict[tuple[str, str], str] = {}
    for s in statements.values():
        if s.type != "comparison" or s.status == "blocked":
            continue
        cards = [card_of[k] for k in s.sources if k in card_of]
        found = [
            statements[x].hypothesis_id
            for x in s.links_from
            if x in statements and statements[x].type == "finding" and statements[x].hypothesis_id
        ]
        for card in cards:
            for h in found:
                out.setdefault((card, h), s.statement_id)
    return out


def comparable_results(
    atoms: list[CardAtom], statements: dict, pkg, metrics: list[dict] | None = None
) -> list[dict]:
    """The prior results a comparison may set beside this study's findings: each quoted finding
    of a card whose source's own sentence reports a result on a measure the bank's metric entries
    class as comparable with the metric of a finding's analysis, in size or in direction
    (``comparability``, with its ``reason``). Sharing the population or the outcome alone never
    makes two results comparable: they agree or differ only on the same measure.

    ``metrics``: the bank's metric entries of the run's frame. Without them no pair is given: the
    words two sentences share never show that two results are on the same measure (a frame made
    before the bank's metrics were taken lacks them; the intake says so, and the researcher
    confirms the frame again to compare with prior studies)."""
    if not metrics:
        return []
    return _classed_results(atoms, statements, pkg, metrics)


def _source_refs(atom: CardAtom, atoms: list[CardAtom], metrics: list[dict]):
    """The source's side of a finding: the measure its own sentence names, or failing that the
    measure the card's quoted metrics atoms name."""
    ref = metric_ref(atom.quote, metrics)
    if ref.entry_id is not None:
        return ref
    for other in atoms:
        if other.card_id == atom.card_id and other.kind == "metrics" and other.quoted:
            found = metric_ref(other.quote, metrics)
            if found.entry_id is not None:
                return found
    return ref


def _classed_results(atoms: list[CardAtom], statements: dict, pkg, metrics: list[dict]):
    spec = pkg.protocol.specification
    metric_of = {
        a.analysis_id: next((m for m in spec.metrics if m.metric_id == a.metric_id), None)
        for a in pkg.analyses()
    }
    out = []
    for s in statements.values():
        if s.type != "finding" or s.status == "blocked":
            continue
        mine = [m for a in s.analysis_ids if (m := metric_of.get(a)) is not None]
        for atom in atoms:
            if atom.kind != "finding" or not atom.quoted:
                continue
            theirs = _source_refs(atom, atoms, metrics)
            for m in mine:
                classed = classify(metric_ref(m.name, metrics), theirs, metrics)
                if classed.comparability in COMPARED:
                    out.append(
                        {
                            "finding": s.statement_id,
                            "metric": m.name,
                            "source": atom.key,
                            "card_id": atom.card_id,
                            "atom_id": atom.atom_id,
                            "source_found": atom.quote,
                            "comparability": classed.comparability,
                            "reason": classed.reason,
                        }
                    )
                    break
    return out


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
#: Words that say two studies agree, or what this one adds to the other (6.3.1).
AGREES = re.compile(
    r"\b(consistent with|in line with|agree\w*|as (?:in|did|reported|found|well)|likewise|"
    r"similarly|similar to|echo\w*|confirm\w*|replicat\w*|support\w*|extend\w*|adds|"
    r"add(?:s|ed)? (?:to|support|evidence)|matches|matched)\b",
    re.I,
)
#: The attributes a result is measured on, which the comparison of two results records; the two
#: stand side by side only on the same metric (``Comparison.comparable``). A split is how a
#: result was reached, not what it is about.
RESULT_ATTRIBUTES = ("dataset", "population", "outcome", "metric")
#: The shape of the sentence on a source whose result is not compared with this study's: what
#: the source studied and found, in its own setting, read for what it may mean for this study's
#: result on the same hypothesis, marked as a possibility (The Craft of Research, 6.3: a source
#: offers a perspective on the result, never a match the two did not measure). A finding that
#: explains nothing of the result may still say where it may not hold: read as a reason, it would
#: not follow.
CONTEXT = (
    "{Author} et al. reported {finding} for {their data or outcome} [@key]; either one possible "
    "reason for {this study's result on the hypothesis} is {what that finding suggests of it}, "
    "or it is possible that {this study's result} {would not hold, or would be smaller, in the "
    "setting the source studied}, which this study did not test"
)
#: Words that set another study beside this one: they agree with it, extend it or part from it.
SETS_BESIDE = re.compile(
    r"\b(?:consistent with|in line with|agree[sd]? with|similar to|similarly|likewise|whereas|"
    r"unlike|in contrast|by contrast|instead|contrary to|differs? from|differed from|as did|"
    r"this study adds|"
    r"(?:the )?(?:same|opposite) direction)\b",
    re.I,
)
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
    #: The card's atom that states its result on the hypothesis's question (kind finding), which
    #: the direction is read from; "n/r" when the card reports no such result.
    finding: str = NOT_REPORTED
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
    #: The locked comparison statement (CMP<n>) the entry carries, set by code; "" when the
    #: argument locked none for this card and hypothesis.
    statement_id: str = ""
    #: How the card's result stands to this study's on the metric, set by code from the bank's
    #: metric entries (``comparability.classify``); None in a plan made before code classed it.
    comparability: Comparability | None = None
    #: Why, in words, from the names and limits the bank gives each metric.
    comparability_reason: str = ""
    #: Whether the card's source analysed this study's data set, set by code from the source's own
    #: sentences about its data: two analyses of one data set are not independent evidence.
    same_data: SameData = "unclear"
    #: The two measures in the paper's words when they differ ("that study reports recall for the
    #: dropout class, this study recall at 20% flagged"), set by code; "" when they are one.
    metric_words: str = ""

    @property
    def comparable(self) -> bool:
        """The card reports a result on the same metric as this study's, which the card states,
        and the argument locked the comparison of the two, and that result answers the
        hypothesis's own question, so it runs with this study's or against it. Only then are the
        two results set side by side: two results agree or differ only on the same measure and the
        same question (The Craft of Research, 6.3: agreement is about findings), and a source
        whose result is on another metric, or answers another question (one model's score beside
        what an added input brought), is context for this study, never a finding it agrees or
        parts with, however alike the data, the population or the outcome."""
        return (
            self.finding != NOT_REPORTED
            and self.direction != NOT_REPORTED
            and bool(self.statement_id)
            and self.on_one_measure
        )

    @property
    def on_one_measure(self) -> bool:
        """The two results are on a measure code classed as comparable (in size or in direction);
        a plan made before code classed it falls back to the metric the plan records as the
        same."""
        if self.comparability is not None:
            return self.comparability in COMPARED
        return any(
            a.attribute == "metric" and a.same and a.atom_id != NOT_REPORTED
            for a in self.attributes
        )


class SynthesisPlan(BaseModel):
    comparisons: list[Comparison] = Field(default_factory=list)

    def of_card(self, card_id: str) -> list[Comparison]:
        return [c for c in self.comparisons if c.card_id == card_id]


def attributes_of_study(pkg) -> dict[str, str]:
    """This study's side of each attribute, from the record."""
    spec = pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), None)
    return {
        "dataset": data_named(pkg) or NOT_REPORTED,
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
    locked: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """What code checks of the plan: each card is one the paper cites, each atom one of that
    card's quoted atoms, each hypothesis the paper's, and the stance fits the direction.
    ``locked``: the comparison statement the argument locked for each card and hypothesis; when
    given, a result is set beside this study's (a direction other than n/r) only through one,
    on the same metric."""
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
        if c.finding != NOT_REPORTED:
            found = quoted.get(c.finding)
            if found is None or found.card_id != c.card_id or found.kind != "finding":
                problems.append(
                    f"{where}: finding {c.finding} is not a quoted finding atom of this card; "
                    f"give one of its finding atoms or {NOT_REPORTED}"
                )
        elif c.direction != NOT_REPORTED:
            problems.append(
                f"{where}: a direction is read from the card's result: give the finding atom it "
                "rests on"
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
        # A card with no direction is context, never compared, whatever its relation: no sentence
        # says a disagreement whose warrant it could name.
        if c.direction != NOT_REPORTED and c.relation in DISAGREE and c.warrant == "none":
            problems.append(f"{where}: a disagreement names the warrant that differs: {WARRANTS}")
        if c.relation in AGREE and c.warrant != "none":
            problems.append(f"{where}: an agreement names no differing warrant; give none")
        if locked is not None and c.direction != NOT_REPORTED:
            if (c.card_id, c.hypothesis_id) not in locked:
                problems.append(
                    f"{where}: no locked comparison sets this card beside {c.hypothesis_id}, so "
                    f"its result is not compared: give the direction {NOT_REPORTED} and say what "
                    "the source studied and found"
                )
            elif not c.on_one_measure:
                why = f" ({c.comparability_reason})" if c.comparability_reason else ""
                problems.append(
                    f"{where}: the card's result is on another measure than this study's{why}, "
                    f"so it is not compared: give the direction {NOT_REPORTED} and say what the "
                    "source studied and found"
                )
    return problems


def annotate(plan: SynthesisPlan, atoms: list[CardAtom], pkg, metrics: list[dict]) -> SynthesisPlan:
    """The plan with what code decides of each comparison: how the card's result stands to this
    study's on the metric, and whether the card's source analysed this study's data set. The
    plan's metric and dataset attributes follow them, so no sentence code words from the plan
    says two studies share a measure or a data set that the bank's entries or the source's own
    sentences do not show."""
    spec = pkg.protocol.specification
    by_hypothesis: dict[str, list] = {}
    for a in pkg.analyses():
        if a.analysis_class != "confirmatory":
            continue
        m = next((x for x in spec.metrics if x.metric_id == a.metric_id), None)
        for h in a.hypothesis_ids:
            if m is not None:
                by_hypothesis.setdefault(h, []).append(m)
    quoted = {a.atom_id: a for a in atoms if a.quoted}
    out = []
    for c in plan.comparisons:
        card = [a for a in atoms if a.card_id == c.card_id and a.quoted]
        update: dict = {}
        mine = by_hypothesis.get(c.hypothesis_id) or []
        found = quoted.get(c.finding)
        if mine and card:
            source = (
                _source_refs(found, atoms, metrics)
                if found is not None
                else next(
                    (
                        r
                        for a in card
                        if a.kind == "metrics" and (r := metric_ref(a.quote, metrics)).entry_id
                    ),
                    metric_ref("", metrics),
                )
            )
            classed = (
                classify(metric_ref(mine[0].name, metrics), source, metrics)
                if metrics
                else Classed(
                    "unclear",
                    "the run's frame holds no metric entries of the bank, so code cannot tell "
                    "whether the two results are on one measure",
                )
            )
            update["comparability"] = classed.comparability
            update["comparability_reason"] = classed.reason
            if classed.comparability != "size" and source.entry_id is not None:
                update["metric_words"] = _metric_words(source, mine[0].name, metrics)
        else:
            # Without this study's tested metric or a sentence of the source, code cannot tell
            # whether the two are on one measure, so they are not compared: the model's own
            # record of the metric never decides it.
            update["comparability"] = "unclear"
            update["comparability_reason"] = (
                "the source gives no sentence of its own on its result"
                if mine
                else f"{c.hypothesis_id} has no tested metric"
            )
        data_atoms = [a for a in card if a.kind == "data"]
        seen = same_data([a.quote for a in data_atoms], pkg.provenance.data)
        update["same_data"] = seen
        attributes = list(c.attributes)
        if "comparability" in update:
            metric_atom = next((a for a in card if a.kind == "metrics"), found)
            attributes = _set_attribute(
                attributes, "metric", update["comparability"] == "size", metric_atom
            )
        if seen != "unclear":
            attributes = _set_attribute(
                attributes, "dataset", seen == "same", data_atoms[0] if data_atoms else None
            )
        update["attributes"] = attributes
        out.append(c.model_copy(update=update))
    return SynthesisPlan(comparisons=out)


#: How the two measures of a comparison are worded ("that study reports recall, this study
#: recall at 20% flagged"): the sentence that bounds the comparison takes the two names from it.
THAT_STUDY_REPORTS, THIS_STUDY = "that study reports ", ", this study "


def _metric_words(source, study_metric: str, metrics: list[dict]) -> str:
    """The two measures as a sentence of the paper names them: the source's by the bank's name of
    its entry, with the point and the scope its own words give; this study's by its protocol
    name."""
    entry = next((m for m in metrics if m.get("id") == source.entry_id), {})
    name = (entry.get("name") or "").strip()
    if not name:
        return ""
    theirs = name[:1].lower() + name[1:] if not name[:2].isupper() else name
    if source.point:
        theirs += f" at {source.point}"
    if source.scope:
        theirs += (
            f" for the {source.scope} class"
            if source.scope not in ("macro", "micro", "weighted")
            else f" ({source.scope})"
        )
    mine = study_metric.strip()
    mine = mine[:1].lower() + mine[1:] if not mine[:2].isupper() else mine
    return f"{THAT_STUDY_REPORTS}{theirs}{THIS_STUDY}{mine}"


def _set_attribute(attributes: list, name: str, same: bool, atom) -> list:
    """``attributes`` with ``name`` recorded as code found it, resting on ``atom``."""
    atom_id = atom.atom_id if atom is not None else NOT_REPORTED
    kept = [a for a in attributes if a.attribute != name]
    old = next((a for a in attributes if a.attribute == name), None)
    if old is not None and old.atom_id != NOT_REPORTED and atom is None:
        atom_id = old.atom_id
    return [*kept, Attribute(attribute=name, atom_id=atom_id, same=same)]


def claims_by_hypothesis(statements: dict) -> dict[str, list[str]]:
    """This study's claim on each hypothesis, as its statements lock it: the conclusions drawn
    from the hypothesis's findings, or the findings themselves when no conclusion is drawn
    from them. A comparison sets a prior study beside this claim, never beside another
    hypothesis's."""
    findings: dict[str, list[str]] = {}
    for s in statements.values():
        if s.type == "finding" and s.hypothesis_id:
            findings.setdefault(s.hypothesis_id, []).append(s.statement_id)
    out: dict[str, list[str]] = {}
    for h, own in findings.items():
        drawn = [
            s.statement_id
            for s in statements.values()
            if s.type == "conclusion" and (s.hypothesis_id == h or set(s.links_from) & set(own))
        ]
        out[h] = drawn or own
    return out


def discussed(plan: SynthesisPlan) -> list[Comparison]:
    """The comparisons the Discussion discusses: each whose result answers a hypothesis's own
    question and that the argument set beside this study's on the same metric (The Craft of
    Research, 6.3: agreement is about findings). Every other source is among the studies the
    Introduction reviews."""
    # A source whose finding answers no hypothesis's question explains nothing of this study's
    # results: forced into the Discussion as one possible reason, it read as a reason it is not
    # (the stored run set a study of civil-war prediction beside the model comparison).
    return [c for c in plan.comparisons if c.comparable]


def brief(
    plan: SynthesisPlan,
    atoms: list[CardAtom],
    card_keys: dict[str, str],
    statements: dict | None = None,
) -> list[dict]:
    """The plan as the writer of the comparison paragraph reads it: for each comparison the
    source key, this study's claim on the same hypothesis, the attributes in the source's own
    words, the stance and its sentence shape."""
    by_id = {a.atom_id: a for a in atoms}
    claims = claims_by_hypothesis(statements or {})
    out = []
    for c in discussed(plan):
        if c.card_id not in card_keys:
            continue
        own = claims.get(c.hypothesis_id, [])
        locked = (statements or {}).get(c.statement_id) if c.comparable else None
        out.append(
            {
                "cites": card_keys[c.card_id],
                "hypothesis": c.hypothesis_id,
                **(
                    {
                        "comparison": {
                            "statement": c.statement_id,
                            "text": locked.approved_text or locked.text,
                        }
                    }
                    if locked is not None
                    else {}
                ),
                **(
                    {"this_study": [{"statement": x, "text": statements[x].text} for x in own]}
                    if own
                    else {}
                ),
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
                "source_found": by_id[c.finding].quote if c.finding in by_id else NOT_REPORTED,
                **(
                    {
                        "direction": c.direction,
                        "relation": c.relation,
                        "shape": TEMPLATES[c.relation],
                        **(
                            {"warrant": c.warrant, "warrant_shape": WARRANT_TEMPLATES[c.warrant]}
                            if c.warrant != "none"
                            else {}
                        ),
                    }
                    if c.comparable
                    else {"compare": False, "shape": CONTEXT}
                ),
            }
        )
    return out


#: Words that set two studies' results side by side.
COMPARES = re.compile(
    r"\b(?:than|unlike|whereas|consistent with|in line with|agrees? with|agreed with|"
    r"differs? from|differed from|compared with|compared to|similar to|as did|matches|matched|"
    r"contrasts? with|contrasted with|echoes|echoed|confirms?|confirmed|replicates?|replicated|"
    r"(?:the )?(?:same|opposite) direction)\b",
    re.I,
)


def _stems(text: str) -> set[str]:
    return style.stems(text) - style.stems(" ".join(style.FUNCTION_WORDS))


#: The words a sentence names each attribute of a result by.
ATTRIBUTE_WORDS = {
    "dataset": r"data\s*sets?|data|records?",
    "population": r"populations?|samples?|cohorts?|participants?",
    "outcome": r"outcomes?|targets?",
}
#: Words that set one side apart from the other.
APART = re.compile(
    r"\b(?:whereas|unlike|but|while|instead|rather than|differ\w*|different|other)\b", re.I
)


def same_attribute_problems(text: str, key: str, planned: list[Comparison]) -> list[str]:
    """A comparison never sets the two studies apart on what the plan records they share: the
    stored run wrote "whereas their report used a public dataset" of a source on this study's
    own public dataset. What follows a word that sets the sides apart is the difference; an
    attribute recorded as the same is never in it."""
    same = {a.attribute for c in planned for a in c.attributes if a.same}
    bare = style.plain(text)
    out = []
    for m in APART.finditer(bare):
        after = bare[m.end() : m.end() + 80]
        for attribute in sorted(same & set(ATTRIBUTE_WORDS)):
            word = re.search(rf"\b(?:{ATTRIBUTE_WORDS[attribute]})\b", after, re.I)
            if word:
                out.append(
                    f"it sets {key} apart from this study on its {attribute} (“{m[0]} … "
                    f"{word[0]}”), which the plan records as the same for both: say the two share "
                    f"it, or say nothing of it"
                )
                return out
    return out


#: Words that say two results agree, as a disagreeing comparison may never say them: not
#: "support", "adds" or "extends", which a sentence that parts with a source may use ("their
#: result does not support …").
AGREEING = re.compile(
    r"(?<!not )(?<!n't )\b(?:consistent with|in line with|agree[sd]? with|agrees|similar(?:ly| to)|"
    r"likewise|echo(?:es|ed)?|confirm(?:s|ed)?|replicat\w*|match(?:es|ed))\b",
    re.I,
)


def stance_of(c) -> str | None:
    """How this study stands to a compared source: "agree" for results that run the same way,
    "part" for any other locked comparison, None for a source that is context, not compared."""
    if not (c.statement_id and c.comparable):
        return None
    return "agree" if c.direction == "same" and c.relation in AGREE else "part"


def mixed_stance_plan_problems(paragraph_id: str, sentences: list[list[str]], plan) -> list[str]:
    """Two comparisons that stand differently to their sources are two sentences: one sentence
    cannot say that this study agrees with one result and parts with the other (v128 planned
    CMP1, which agrees, with CMP2, which does not, and its sentence called both "consistent").
    ``sentences``: each planned sentence's statements."""
    if plan is None:
        return []
    by_statement = {c.statement_id: c for c in plan.comparisons if c.statement_id}
    out = []
    for n, statements in enumerate(sentences, start=1):
        stances = {x: stance_of(by_statement[x]) for x in statements if x in by_statement}
        if len({v for v in stances.values() if v}) > 1:
            out.append(
                f"paragraph {paragraph_id}.s{n}: it carries {', '.join(stances)}, which stand "
                "differently to their sources (one agrees, one parts): plan each comparison in a "
                "sentence of its own"
            )
    return out


def stance_problems(sentences: list[tuple[str, list[str], str]], plan) -> list[str]:
    """Each sentence that carries a locked comparison says how this study stands to the source
    as that comparison does, never as another comparison of the same source does: one whose
    results run the same way says how the two agree or what this study adds; any other says
    where the two part and never that they agree (the user chose 2026-11-22: only results that
    run the same way are "consistent"). v128 called a source's best model "consistent with" this
    study's no clear difference: its rule read the stance once for every sentence that cited the
    source, and a "whereas" in the objection beside it met the other comparison's.
    ``sentences``: (where, statements, text) of the Discussion."""
    if plan is None:
        return []
    by_statement = {c.statement_id: c for c in plan.comparisons if c.statement_id}
    out = []
    for where, statements, text in sentences:
        plain = style.plain(TOKEN.sub(" ", text))
        stances = {stance_of(by_statement[x]) for x in statements if x in by_statement}
        if len(stances - {None}) > 1:
            continue  # the plan's rule splits it; no wording could say both
        for x in statements:
            c = by_statement.get(x)
            if c is None or stance_of(c) is None:
                continue
            if stance_of(c) == "agree":
                if not AGREES.search(plain):
                    out.append(
                        f"{where}: {x} runs the same way as its source: say how this study's "
                        "result agrees with it or what it adds (“consistent with …”, “this "
                        "study adds …”)"
                    )
                continue
            agrees = AGREEING.search(plain)
            if agrees:
                out.append(
                    f"{where}: {x} does not run the same way as its source, so “{agrees[0]}” "
                    "says an agreement the two results do not have: say where they part "
                    "(“whereas …”, “unlike …”)"
                )
            elif not CONTRAST.search(plain):
                out.append(
                    f"{where}: {x} does not run the same way as its source: say where the two "
                    "studies part (“whereas …”, “unlike …”)"
                )
    return out


def comparison_problems(
    sentences: list[tuple[str, str, str]],
    plan: SynthesisPlan | None,
    atoms: list[CardAtom],
    card_keys: dict[str, str],
) -> list[str]:
    """The Discussion's comparisons against the plan. ``sentences``: (where, role, text) of the
    Discussion. A comparison sentence that cites a planned card names one of the attributes the
    plan recorded for it, in the source's words; the sentences that cite a source say how this
    study stands to it, where the two part or what this study adds; a card whose result runs
    against the paper's is cited. A card whose result the argument did not compare with this
    study's on the same metric (``Comparison.comparable``) is context: its sentence says what the
    source studied and found,
    and no word sets it beside this study ("consistent with their finding, this study examined
    …" agrees with a result this study does not have)."""
    if plan is None or not plan.comparisons:
        return []
    by_id = {a.atom_id: a for a in atoms}
    key_card = {v: k for k, v in card_keys.items()}
    problems = []
    cited = {k for _, _, t in sentences for k in cite_keys(t)}
    for where, role, text in sentences:
        # A sentence compares whatever its role says when it sets a source's result beside
        # this study's ("higher than", "consistent with", "unlike").
        if role != "comparison" and not COMPARES.search(style.plain(text)):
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
            # How the paper stands to a source is said of that source, where it is cited, not in
            # the paragraph's topic and not once for all of them (The Craft of Research, 6.3).
            compared = " ".join(
                t
                for w, r, t in sentences
                if w.rsplit(".s", 1)[0] == paragraph and r != "topic" and key in cite_keys(t)
            )
            read = [c for c in planned if not c.comparable]
            planned = [c for c in planned if c.comparable]
            beside = SETS_BESIDE.search(style.plain(text))
            if not planned and beside:
                problems.append(
                    f"{where}: {key} is not compared with this study: no locked comparison sets "
                    "its result beside this study's on the same metric and question. Say what the "
                    f"source studied and found, in its setting, without “{beside[0]}” or any "
                    "word that sets it beside this study (“consistent with”, “whereas”, "
                    "“unlike”)"
                )
            if not planned and read and not style.SPECULATION.search(style.plain(compared)):
                problems.append(
                    f"{where}: {key} is not compared with this study, so say what it found and "
                    f"read it for what it may mean for this study's result on "
                    f"{read[0].hypothesis_id}, marked as a possibility: a possible reason for it "
                    "(“…; one possible reason for … is …”) or a setting where it may not hold "
                    "(“…; it is possible that … would not hold in …, which this study did not "
                    "test”): a source cited only for what it studied explains nothing of the "
                    "results"
                )
            problems += [f"{where}: {x}" for x in same_attribute_problems(compared, key, planned)]
            if any(c.relation in DISAGREE for c in planned) and not CONTRAST.search(
                style.plain(compared)
            ):
                problems.append(
                    f"{where}: the plan disagrees with {key}: say where the two studies part "
                    "(“whereas …”, “unlike …”)"
                )
            if any(c.relation in AGREE for c in planned) and not AGREES.search(
                style.plain(compared)
            ):
                problems.append(
                    f"{where}: the plan agrees with {key}: say how this study's claim agrees "
                    "with it or what it adds (“consistent with …”, “this study adds …”)"
                )
    for c in plan.comparisons:
        key = card_keys.get(c.card_id)
        if c.direction == "opposite" and c.comparable and key and key not in cited:
            problems.append(
                f"discussion: {key} reports a result that runs against this study's for "
                f"{c.hypothesis_id}: the Discussion discusses it"
            )
    return problems
