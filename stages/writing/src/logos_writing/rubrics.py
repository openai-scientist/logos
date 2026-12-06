"""The review's rubric as data: each part of the paper is scored on five fixed criteria, 0 to 4,
weighted to 100, with the gates that fail it outright (the rubrics of ``scientific-writing-skills``
v1.0.0, ``skill_catalog.json``, and its scoring policy). A part's score is
Σ(weight × level / 4) over the criteria that apply; its state comes from conditions, never from
the score, since a model's score drifts from one reading to the next.

Code scores what code can check: the numbers of the Results, the references, the exhibits and
the declarations. A criterion code scores says how much of its scope it checked; it reaches 4
only when it checked all of it. The checklist names what a reviewer must never leave out; code
answers the items it can, and a reviewer may not answer over it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.gates import GateResult
from logos_writing.paper import (
    VAGUE_GAP,
    Frame,
    Paper,
    abstract_verdict_problems,
    met,
    obligation_text,
)
from logos_writing.sources import Source

Reviewer = Literal["method", "evidence", "writing", "code", "cross"]


@dataclass(frozen=True)
class Criterion:
    criterion_id: str
    weight: int
    check: str


@dataclass(frozen=True)
class Block:
    block_id: str
    title: str
    criteria: tuple[Criterion, ...]
    #: What fails the part outright, in the catalog's words.
    gates: tuple[str, ...]

    def criterion(self, criterion_id: str) -> Criterion | None:
        return next((c for c in self.criteria if c.criterion_id == criterion_id), None)


RUBRICS: dict[str, Block] = {
    "title": Block(
        "title",
        "Title",
        (
            Criterion(
                "focus",
                25,
                "Title states the actual study focus and contribution, not merely a broad field",
            ),
            Criterion(
                "scope",
                25,
                "Context, dataset, population or condition is described at the precision needed"
                " to avoid overclaiming",
            ),
            Criterion(
                "accuracy",
                25,
                "No novel/best/first/superior claim without supported comparative evidence",
            ),
            Criterion(
                "searchability", 15, "Recognizable domain terms and concepts, reasonable density"
            ),
            Criterion(
                "venue",
                10,
                "Meets verified title length and formatting expectations of target venue",
            ),
        ),
        (
            "Title makes novelty/first-ever claim without documented comprehensive prior-art"
            " assessment",
            "Title states universal effectiveness based only on narrow experiments",
        ),
    ),
    "keywords": Block(
        "keywords",
        "Keywords",
        (
            Criterion(
                "coverage", 30, "Represents object, methodology, setting and central phenomenon"
            ),
            Criterion("precision", 25, "Terms map to domain taxonomy and correct meanings"),
            Criterion("distinctness", 20, "Keywords contribute different discoverability facets"),
            Criterion("discoverability", 15, "Search-relevant and recognizable terms"),
            Criterion("venue", 10, "Count and formatting fit journal guidelines"),
        ),
        ("A keyword describes a technique not employed in the paper",),
    ),
    "abstract": Block(
        "abstract",
        "Abstract",
        (
            Criterion(
                "objective",
                15,
                "Explicit question, population and objective aligned with Introduction",
            ),
            Criterion(
                "method", 20, "Design, data and methods sufficient to distinguish study type"
            ),
            Criterion(
                "findings",
                30,
                "Main conclusions grounded in identified results or synthesis evidence",
            ),
            Criterion(
                "qualification",
                25,
                "Claim strength and scope match the demonstrated support and limitations",
            ),
            Criterion(
                "clarity_format", 10, "Self-contained and respects target venue instructions"
            ),
        ),
        (
            "Abstract reports effect sizes, counts or superiority absent from evidence registry",
            "Abstract conclusion contradicts Results or synthesis",
        ),
    ),
    "introduction": Block(
        "introduction",
        "Introduction (CARS)",
        (
            Criterion(
                "territory", 15, "Domain relevance and context are accurate and literature-grounded"
            ),
            Criterion(
                "niche",
                30,
                "Research gap is specific, evidence-supported and not a blanket absence claim",
            ),
            Criterion(
                "research_alignment", 20, "RQs/objectives follow logically from gap and scope"
            ),
            Criterion(
                "contribution", 25, "Claimed novelty and contribution are concrete and verified"
            ),
            Criterion("coherence", 10, "Clear CARS progression without unnecessary repetition"),
        ),
        (
            "Research gap asserts “no prior research exists” without an adequately bounded"
            " systematic search",
            "Claimed contribution does not exist in Methods/Results",
        ),
    ),
    "research-questions": Block(
        "research-questions",
        "Research Questions and Hypotheses",
        (
            Criterion("gap_trace", 25, "RQs arise from evidence-backed gaps"),
            Criterion(
                "testability",
                30,
                "Each RQ has measurable or codable variables and feasible evidence",
            ),
            Criterion("neutrality", 15, "Question wording does not presuppose outcomes"),
            Criterion("coherence", 20, "RQs, objectives and planned analyses align"),
            Criterion("scope", 10, "Population, setting and boundary made explicit"),
        ),
        (
            "RQ is unanswerable using any designed data source or synthesis evidence",
            "A hypothesis is described as verified before results exist",
        ),
    ),
    "related-work": Block(
        "related-work",
        "Related Work",
        (
            Criterion(
                "coverage", 20, "Includes important relevant methods and credible contrasting work"
            ),
            Criterion(
                "synthesis",
                25,
                "Groups work by technical dimension rather than article-by-article summaries",
            ),
            Criterion("comparison", 25, "Compares equivalent constructs and conditions fairly"),
            Criterion("gaps", 20, "Positioning claims are supported and bounded"),
            Criterion("citations", 10, "Sources are retrievable and accurately represented"),
        ),
        (
            "Fabricated or unverifiable citation",
            "Explicit omission of known contrary evidence used to justify novelty",
        ),
    ),
    "data-and-preprocessing": Block(
        "data-and-preprocessing",
        "Datasets, Sampling and Preprocessing",
        (
            Criterion(
                "provenance",
                25,
                "Sources and provenance are verifiable with appropriate permissions",
            ),
            Criterion("sampling", 20, "Population, selection and unit of analysis defined"),
            Criterion(
                "leakage",
                30,
                "Split and transformation procedure precludes invalid information leakage",
            ),
            Criterion("completeness", 15, "Missing data, imbalance and transformations disclosed"),
            Criterion(
                "representativeness", 10, "Known distribution bias and access limits described"
            ),
        ),
        (
            "Training/test leakage undermines reported evaluation",
            "Claimed permission/license contradicts source rights",
        ),
    ),
    "methodology": Block(
        "methodology",
        "Methodology",
        (
            Criterion(
                "correctness",
                30,
                "Procedures accurately match executed study and allow evaluation of its validity",
            ),
            Criterion(
                "completeness",
                25,
                "Inputs, parameters and steps sufficient to reproduce in principle",
            ),
            Criterion("alignment", 20, "Each methodological component serves a listed RQ"),
            Criterion("justification", 15, "Important choices explained with rationale"),
            Criterion(
                "traceability",
                10,
                "Code/protocol/data identifiers or access restrictions documented",
            ),
        ),
        (
            "Method describes experiments not actually run as performed",
            "Data leakage or invalid comparison protocol is concealed",
        ),
    ),
    "experimental-design": Block(
        "experimental-design",
        "Experimental Design and Evaluation Protocol",
        (
            Criterion(
                "rq_coverage",
                25,
                "All research questions have a controlled and testable evaluation",
            ),
            Criterion(
                "baselines", 25, "Appropriate baselines and comparable tuning/evaluation budgets"
            ),
            Criterion("measurement", 20, "Metrics and units match claims, including uncertainty"),
            Criterion(
                "controls", 20, "Randomization, repetitions, confounders and splits are credible"
            ),
            Criterion("resources", 10, "Computational resources and reproducibility specified"),
        ),
        (
            "Selection of comparison protocol invalidates central superiority claim",
            "Unreported adaptive tuning on held-out test set",
        ),
    ),
    "results": Block(
        "results",
        "Results",
        (
            Criterion(
                "numeric_fidelity",
                35,
                "Every quantitative claim matches exact source result and correct units",
            ),
            Criterion(
                "completeness",
                20,
                "Relevant positive, negative and null findings adequately represented",
            ),
            Criterion("comparison", 20, "Baselines, conditions and uncertainties described fairly"),
            Criterion("rq_response", 15, "Results explicitly answer tested RQs"),
            Criterion(
                "presentation",
                10,
                "Efficient figure/table cross-references without prose duplication",
            ),
        ),
        (
            "Any fabricated or miscomputed quantitative result",
            "Result claims statistical significance without relevant test support",
            "Figure/text contradiction affecting central claim",
        ),
    ),
    "discussion": Block(
        "discussion",
        "Discussion",
        (
            Criterion("grounding", 30, "Each interpretation links to validated findings"),
            Criterion("reasoning", 25, "Warrant and plausible alternatives explicit"),
            Criterion("literature", 15, "Prior work compared on commensurate conditions"),
            Criterion("implications", 15, "Implications are specific and proportionate"),
            Criterion("boundaries", 15, "Conflicts, limits, and uncertainties acknowledged"),
        ),
        (
            "Mechanism asserted as proven without supporting measurement",
            "Discussion contradicts results without explanation",
        ),
    ),
    "threats-to-validity": Block(
        "threats-to-validity",
        "Threats to Validity and Limitations",
        (
            Criterion("coverage", 25, "Major relevant threats surfaced instead of trivialities"),
            Criterion("mechanism", 25, "Each threat explains how inference might fail"),
            Criterion("mitigation", 20, "Mitigations truthful, specific and testable"),
            Criterion("residual", 20, "Remaining uncertainty and claim effect disclosed"),
            Criterion("prioritization", 10, "High-severity risks clearly prioritized"),
        ),
        ("Known critical evaluation threat omitted or falsely described as mitigated",),
    ),
    "conclusion": Block(
        "conclusion",
        "Conclusion",
        (
            Criterion("rq_answers", 30, "Explicitly answers the paper RQs"),
            Criterion("grounding", 30, "All key statements follow from results/synthesis evidence"),
            Criterion("contribution", 20, "Specific contribution without novelty inflation"),
            Criterion("scope", 15, "Bounds and limitations preserved"),
            Criterion("closure", 5, "Concise coherent finish and appropriate future direction"),
        ),
        (
            "A new major result introduced only in Conclusion",
            "Stronger claim than supported by Results/Discussion",
        ),
    ),
    "figures-and-tables": Block(
        "figures-and-tables",
        "Figures, Tables and Captions",
        (
            Criterion(
                "fidelity", 35, "Visual values and labels exactly match validated source data"
            ),
            Criterion("interpretability", 20, "Clear encodings, units, legends and uncertainty"),
            Criterion("self_contained", 20, "Captions explain conditions and meaning"),
            Criterion("integration", 15, "Correct numbering, references and placement"),
            Criterion(
                "accessibility",
                10,
                "Readable labels and non-color-only distinction where appropriate",
            ),
        ),
        (
            "Visual depicts invented, manipulated or mismatched quantitative values",
            "Text-visual contradiction changes major claim",
        ),
    ),
    "references": Block(
        "references",
        "References and Citation Integrity",
        (
            Criterion("existence", 35, "References really exist and have verifiable identities"),
            Criterion(
                "fidelity", 25, "Cited sources support attributed claims, no false attribution"
            ),
            Criterion(
                "completeness", 20, "In-text citations and bibliography match bidirectionally"
            ),
            Criterion("relevance", 10, "Selection is balanced and appropriate"),
            Criterion("formatting", 10, "Verified target bibliography conventions followed"),
        ),
        (
            "Any fabricated citation, DOI or source content",
            "Citation knowingly misattributes key result or research gap",
        ),
    ),
    "declarations": Block(
        "declarations",
        "Data, Code, Ethics and Declarations",
        (
            Criterion("truthfulness", 35, "All declarations backed by author-confirmed facts"),
            Criterion(
                "availability",
                20,
                "Data and code access paths and restrictions accurately described",
            ),
            Criterion(
                "ethics", 20, "Ethics/permissions reported where applicable without invention"
            ),
            Criterion("transparency", 15, "Competing interests and contributions addressed"),
            Criterion("venue", 10, "Required declaration forms and AI policy checked"),
        ),
        (
            "Fabricated IRB approval, informed consent or data access link",
            "A known material conflict of interest deliberately omitted",
        ),
    ),
}

#: The check across the parts (``sp-audit-cross-section``): the thread from the gap to the
#: conclusion holds, and no two parts disagree.
CROSS = Block(
    "cross-section",
    "Cross-section consistency",
    (
        Criterion(
            "rq_alignment",
            30,
            "Every research question is answered or stated unsolved, "
            "along gap, question, design, evidence, answer, interpretation and conclusion",
        ),
        Criterion(
            "claim_consistency",
            25,
            "No part states a claim stronger or other than "
            "another; the abstract is no stronger than the Results",
        ),
        Criterion(
            "numeric_consistency",
            20,
            "Values, denominators, baselines and counts agree across parts",
        ),
        Criterion(
            "scope_integrity",
            15,
            "Population, setting and time window stay the same "
            "everywhere; the Conclusion raises no new result",
        ),
        Criterion(
            "citation_alignment", 10, "A source is cited for the same thing wherever it is cited"
        ),
    ),
    ("A numeric value, baseline or count contradicts itself across sections",),
)


# ---------- which reviewer reads which part ----------
@dataclass(frozen=True)
class Part:
    """One block of the rubric as this paper holds it: the reviewer who scores it and the
    places it covers."""

    block: str
    reviewer: Reviewer
    #: The section ids it reads; "front" for the title, abstract and keywords, "exhibits" for
    #: the tables and figures, "references", "declarations".
    sections: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.block}@{'+'.join(self.sections)}"


#: The paper's sections and the blocks that score them, with who scores each.
SECTION_BLOCKS: dict[str, tuple[tuple[str, Reviewer], ...]] = {
    "introduction": (
        ("introduction", "writing"),
        ("research-questions", "method"),
    ),
    "related_work": (("related-work", "evidence"),),
    "data": (("data-and-preprocessing", "method"),),
    "methods": (("methodology", "method"), ("experimental-design", "method")),
    "results": (("results", "evidence"),),
    "discussion": (("discussion", "evidence"),),
    "limitations": (("threats-to-validity", "evidence"),),
    "conclusion": (("conclusion", "evidence"),),
}


def parts_of(paper: Paper) -> list[Part]:
    """Every block the paper is scored on, in reading order. Without a section of its own, the
    related work is read in the Introduction."""
    out = [
        Part("title", "writing", ("title",)),
        Part("abstract", "evidence", ("abstract",)),
        Part("keywords", "writing", ("keywords",)),
    ]
    present = {s.section_id for s in paper.sections}
    for s in paper.sections:
        for block, reviewer in SECTION_BLOCKS.get(s.section_id, ()):
            out.append(Part(block, reviewer, (s.section_id,)))
        if s.section_id == "introduction" and "related_work" not in present:
            out.append(Part("related-work", "evidence", ("introduction",)))
    out += [
        Part("figures-and-tables", "method", ("exhibits",)),
        Part("references", "evidence", ("references",)),
        Part("declarations", "code", ("declarations",)),
    ]
    return out


# ---------- what code scores ----------
@dataclass
class CodeScore:
    """A criterion code scores: whether every check that ran passed, how much of the
    criterion's scope the checks covered, and the level that follows. Level 4 needs a clean
    pass over the whole scope; a partial check reaches 3 at most and leaves the rest to the
    reviewer of the block."""

    level: int | None
    gate_passed: bool
    coverage: float
    unchecked: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    #: Why the criterion is not scored at all ("cards-missing", "author placeholder").
    not_assessable: str | None = None

    @property
    def partially_verified(self) -> bool:
        return self.coverage < 1.0 and self.not_assessable is None

    def as_json(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "gate_passed": self.gate_passed,
            "coverage": round(self.coverage, 3),
            "partially_verified": self.partially_verified,
            "unchecked": self.unchecked,
            "problems": self.problems,
            "not_assessable": self.not_assessable,
        }


def scored(checks: dict[str, list[str] | None], *, cap: int = 4) -> CodeScore:
    """``checks``: each unit of the scope with the problems its check found, None when no check
    covers it yet."""
    ran = {k: v for k, v in checks.items() if v is not None}
    problems = [p for v in ran.values() for p in v]
    coverage = len(ran) / len(checks) if checks else 1.0
    unchecked = [k for k, v in checks.items() if v is None]
    if problems:
        level = 0
    elif not ran:
        level = None  # nothing checked: the reviewer scores it
    else:
        level = min(cap, 4 if coverage == 1.0 else 3)
    return CodeScore(level, not problems, coverage, unchecked, problems)


def _gate(gates: list[GateResult], name: str) -> list[str] | None:
    g = next((g for g in gates if g.gate == name), None)
    if g is None or g.status == "not_built":
        return None
    return list(g.problems)


#: What a source needs before it can be listed: who, when, what, and where to find it.
METADATA = ("authors", "year", "title", "link")


def _metadata_missing(sources: list[Source]) -> list[str]:
    out = []
    for s in sources:
        missing = [
            name
            for name, ok in (
                ("authors", bool(s.authors)),
                ("year", bool(s.year)),
                ("title", bool(s.title)),
                ("link", bool(s.doi or s.url)),
            )
            if not ok
        ]
        out += [f"{s.key}: no {', '.join(missing)}"] if missing else []
    return out


def code_scores(
    gates: list[GateResult],
    frame: Frame,
    cited: list[Source],
    unknown_keys: list[str],
    declarations: dict[str, bool],
) -> dict[tuple[str, str], CodeScore]:
    """Every criterion code scores, by (block, criterion). ``cited``: the verified sources the
    paper cites; ``unknown_keys``: cited keys no verified source holds; ``declarations``: which
    statements after the body are written ("ai_use", "availability") and which wait on the
    authors ("ethics", "transparency")."""
    out = {
        ("results", "numeric_fidelity"): scored(
            {
                "every value is a mark of the record (values)": _gate(gates, "values"),
                "each result is printed in full once (said_once)": _gate(gates, "said_once"),
                "each table and figure is named by a claim (exhibits)": _gate(gates, "exhibits"),
                # The verifier checks these at sign-off, after the review.
                "comparison words between two values match their order and verdict": None,
            }
        ),
        ("references", "existence"): scored(
            {
                "every cited key is a verified source": [
                    f"{k} is not a verified source" for k in unknown_keys
                ]
            }
        ),
        ("references", "completeness"): scored(
            # The reference list is built from the citations, so the two always agree.
            {"the citations and the reference list agree both ways": []}
        ),
        ("references", "fidelity"): scored(
            {
                "no citing sentence breaks a citing rule": _gate(gates, "citations"),
                "each citing sentence follows from its source": None,
            }
        ),
        ("references", "formatting"): scored(
            {"each source has authors, year, title and a link": _metadata_missing(cited)}
        ),
        ("figures-and-tables", "fidelity"): scored(
            # Tables are printed from the ledger and figures drawn from the record's data.
            {"tables print the ledger; figures are drawn from the record": []}
        ),
        ("figures-and-tables", "integration"): scored(
            {"each exhibit is named in the text, first by a claim": _gate(gates, "exhibits")}
        ),
        ("figures-and-tables", "accessibility"): scored(
            {"figures are drawn by code from the data, with labelled axes": []}
        ),
        ("declarations", "truthfulness"): scored(
            {
                "the AI-use statement is written from the approval ledger": []
                if declarations.get("ai_use")
                else ["no AI-use statement"]
            }
        ),
        ("declarations", "availability"): scored(
            {
                "data and code availability is stated or left to the authors": []
                if declarations.get("availability")
                else ["no availability statement"]
            }
        ),
    }
    for c in ("ethics", "transparency", "venue"):
        out[("declarations", c)] = CodeScore(
            None,
            True,
            0.0,
            not_assessable="the authors complete it" if c != "venue" else "no journal profile",
        )
    if not frame.cards:
        for block, crit in (
            ("discussion", "literature"),
            ("related-work", "coverage"),
            ("related-work", "comparison"),
            ("related-work", "synthesis"),
            ("related-work", "citations"),
        ):
            out[(block, crit)] = CodeScore(None, True, 0.0, not_assessable="cards-missing")
    return out


# ---------- the checklist ----------
@dataclass(frozen=True)
class Item:
    item_id: str
    text: str
    reviewer: Reviewer
    #: The block whose reviewer answers it.
    block: str
    #: Whether the item bears on the study's scientific soundness (its issues are never
    #: dismissed by hand).
    scientific: bool = False


CHECKLIST: tuple[Item, ...] = (
    Item(
        "C01",
        "The main result stands beside the highest value the data allow (the ceiling), "
        "when the record has one",
        "evidence",
        "results",
        True,
    ),
    Item(
        "C02",
        "Every planned hypothesis has its own paragraph in the Results, with its "
        "estimate, interval and verdict",
        "evidence",
        "results",
        True,
    ),
    Item(
        "C03",
        "Every analysis added after the lock and every sensitivity check is marked exploratory",
        "evidence",
        "results",
        True,
    ),
    Item(
        "C04",
        "Every deviation is reported: when it was found, what was done, whether a verdict changed",
        "method",
        "methodology",
        True,
    ),
    Item("C05", "Multiplicity is stated (corrected or not)", "method", "methodology", True),
    Item(
        "C06",
        "Dependence between units (the same cluster, site or period) is stated and checked for "
        "robustness",
        "method",
        "experimental-design",
        True,
    ),
    Item(
        "C07",
        "Leakage: every fitted step uses the training data only, or the paper says it is not known",
        "method",
        "data-and-preprocessing",
        True,
    ),
    Item(
        "C08",
        "The Discussion compares with at least one relevant prior study for each main hypothesis",
        "evidence",
        "discussion",
    ),
    Item("C09", "A relevant verified source is left uncited", "evidence", "discussion"),
    Item("C10", "The gap is bounded in scope", "evidence", "introduction"),
    Item(
        "C11",
        "The abstract is no stronger than the body and prints no number the body lacks",
        "writing",
        "abstract",
    ),
    Item("C12", "One concept, one name", "writing", "introduction"),
    Item("C13", "The Discussion answers the Introduction's question", "writing", "discussion"),
    Item(
        "C14",
        "An observational study is said to be one; no causation or deployment benefit is implied",
        "evidence",
        "discussion",
        True,
    ),
    Item(
        "C15",
        "The model's intended use, who decides, the harm of a false flag and fairness "
        "across groups are stated",
        "evidence",
        "discussion",
    ),
    Item(
        "C16",
        "Practical meaning, the base rate, the spread across splits and calibration are stated",
        "evidence",
        "results",
        True,
    ),
    Item("C17", "The reporting checklist has no missing item", "method", "methodology"),
    Item(
        "C18",
        "The supplementary material agrees with the text and is named in it",
        "method",
        "figures-and-tables",
    ),
    Item(
        "C19",
        "Table and figure captions stand alone; figures show the right data",
        "method",
        "figures-and-tables",
    ),
    Item(
        "C20",
        "Reporting verbs match the strength of the source; citations sit at the claim "
        "they support; no citation pile-ups",
        "evidence",
        "references",
    ),
    Item(
        "C21",
        "One spelling, one capitalisation for each term, abbreviations by rule, one "
        "label for intervals",
        "writing",
        "introduction",
    ),
    Item(
        "C22", "Sentence and paragraph measures within their thresholds", "writing", "introduction"
    ),
    Item("C23", "Terms the readers need defined at first use", "writing", "introduction"),
    Item("C24", "No sentence copies the words of a source", "evidence", "references"),
    Item(
        "C25",
        "References: complete metadata, the right kind of venue, the published version, "
        "nothing retracted",
        "evidence",
        "references",
    ),
    Item(
        "C26",
        "No spin: the abstract and Conclusion state the verdict of every required "
        "hypothesis; the title names no exploratory analysis; no favourable words for a result "
        "that was not shown; the Discussion discusses the hypotheses not shown",
        "evidence",
        "abstract",
        True,
    ),
    Item(
        "C27",
        "Each design concern the editor flagged is described in the Methods as the record has it",
        "method",
        "methodology",
        True,
    ),
    Item(
        "C28",
        "A comparison with a prior study says how alike the studies are: data, "
        "population, outcome, metric, split",
        "evidence",
        "discussion",
        True,
    ),
    Item(
        "C29",
        "Contrary evidence in the relevant cards is named and discussed",
        "evidence",
        "discussion",
        True,
    ),
    Item(
        "C30",
        "An explanation of a difference is given as evidence or as a possibility, as it is",
        "evidence",
        "discussion",
        True,
    ),
    Item(
        "C31",
        'The paper says what a reader learns beyond "model A scored higher than B"',
        "writing",
        "discussion",
    ),
    Item(
        "C32",
        "Class imbalance: the base rate, how it was handled (or that it was not), and "
        "no reliance on a metric the base rate flatters",
        "method",
        "methodology",
        True,
    ),
    Item(
        "C33",
        "The primary metric fits the objective the record states, and the paper says why",
        "method",
        "methodology",
        True,
    ),
    Item(
        "C34",
        "The split avoids leakage by group or time when units repeat or time runs, or "
        "the paper says it does not and what follows",
        "method",
        "experimental-design",
        True,
    ),
    Item(
        "C35",
        "Generalisation claims match the evaluation: internal validation only means no "
        "claim of use at other places, populations or times",
        "evidence",
        "conclusion",
        True,
    ),
)
ITEMS = {i.item_id: i for i in CHECKLIST}
#: The items that need the literature cards.
NEEDS_CARDS = {"C08", "C09", "C28", "C29"}


@dataclass
class Answer:
    answer: Literal["yes", "no", "n/a"]
    locator: str
    note: str = ""
    by: Literal["code", "reviewer"] = "code"
    #: For an item that cannot be answered from the record: the field the record lacks.
    needs_field: str = ""

    def as_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v != ""}


def _obligations(frame: Frame, paper: Paper, prefix: str) -> list[tuple[str, bool]]:
    body = "\n".join(t for _, t in paper.texts())
    return [
        (o.obligation_id, met(o, obligation_text(paper, o, body), frame.ledger, frame.code_printed))
        for o in frame.evidence.obligations
        if o.obligation_id.startswith(prefix) and o.requires
    ]


def _by_obligations(frame: Frame, paper: Paper, prefix: str, where: str) -> Answer:
    found = _obligations(frame, paper, prefix)
    if not found:
        return Answer("n/a", where, f"the record holds nothing of this kind ({prefix}*)")
    missed = [o for o, ok in found if not ok]
    if missed:
        return Answer("no", where, "not met: " + ", ".join(missed))
    return Answer("yes", where, "met: " + ", ".join(o for o, _ in found))


#: A gap claimed for all work, with nothing to bound it.
UNBOUNDED = re.compile(
    r"\bno (?:prior |previous )?(?:study|studies|work|research) (?:has|have)\b", re.I
)
SCOPED = re.compile(r"\b(?:for|in|on|among|within|at|with)\b", re.I)


def applicability(item_id: str, pkg: ExperimentResultPackage) -> tuple[str, str]:
    """Whether an item applies to this study, as the record shows it: ("applicable" |
    "not_applicable" | "unknown", why)."""
    from logos_writing.desk import task_of

    if item_id == "C32":
        if task_of(pkg) != "classification":
            return "not_applicable", "not a classification"
        # The classes analysed: a class the exclusion rule names is not in the sample.
        rule = pkg.protocol.specification.exclusion_rule.lower()
        counts = [
            n
            for d in pkg.provenance.data
            for name, n in d.classes.items()
            if name.lower() not in rule
        ]
        if not counts or sum(counts) == 0:
            return "unknown", "the record gives no class counts"
        share = min(counts) / sum(counts)
        return (
            ("applicable", f"the smallest class is {share:.0%} of the rows")
            if share < 0.2
            else ("not_applicable", f"the classes are balanced (smallest {share:.0%})")
        )
    if item_id == "C34":
        spec = pkg.protocol.specification
        nested = [u for u in spec.units if getattr(u, "nested_in", None)]
        if nested:
            return "applicable", f"{nested[0].name} is nested in {nested[0].nested_in}"
        if getattr(spec, "independent_rows", None) is True:
            return "not_applicable", "each row is an independent unit with no time axis"
        return "unknown", "the record does not say whether units repeat or time runs"
    return "applicable", ""


def code_answers(
    paper: Paper,
    frame: Frame,
    gates: list[GateResult],
    fit: dict,
    defined: list[str],
) -> dict[str, Answer]:
    """The items code answers, from the record and the checks that ran. ``fit``: the journal
    fit's measures of the paper; ``defined``: the definition problems of the paper's terms."""
    pkg = frame.evidence.pkg
    out: dict[str, Answer] = {}
    ceiling = next((d for d in pkg.results.descriptives if d.descriptive_id == "ceiling"), None)
    if ceiling is None:
        out["C01"] = Answer("n/a", "results", "the record states no ceiling")
    elif not _obligations(frame, paper, "ceiling"):
        out["C01"] = Answer(
            "n/a", "results", "the record contradicts its own ceiling, so no ceiling is stated"
        )
    else:
        out["C01"] = _by_obligations(frame, paper, "ceiling", "results")
    out["C02"] = _by_obligations(frame, paper, "report-", "results")
    out["C03"] = _by_obligations(frame, paper, "added-", "results")
    out["C04"] = _by_obligations(frame, paper, "deviation-", "methods")
    stated = any(a.multiplicity for a in pkg.analyses())
    out["C05"] = (
        Answer("yes", "methods", "Methods states the record's multiplicity policy")
        if stated
        else Answer(
            "no",
            "methods",
            "the record states no multiplicity policy",
            needs_field="protocol.specification.analyses[].multiplicity",
        )
    )
    checks = _obligations(frame, paper, "check-")
    if checks:
        out["C06"] = _by_obligations(frame, paper, "check-", "results")
    from logos_writing.desk import erp_check

    leak = erp_check("fit_on_test", pkg)
    if leak.check == "design_ok":
        out["C07"] = Answer("yes", "methods", leak.fact)
    elif leak.check == "design_flawed":
        out["C07"] = Answer("no", "methods", leak.fact)
    else:
        out["C07"] = Answer(
            "yes",
            "methods",
            "the paper leaves it to the authors: the record "
            "does not say where each step was fitted",
            needs_field="protocol.specification.preprocessing",
        )
    intro = paper.section("introduction")
    text = " ".join(p.text for p in intro.paragraphs) if intro else ""
    vague = VAGUE_GAP.search(text)
    loose = [m for m in UNBOUNDED.finditer(text) if not SCOPED.search(text[m.end() : m.end() + 60])]
    out["C10"] = (
        Answer("no", "introduction", f"“{(vague or loose[0])[0]}” says no bound")
        if vague or loose
        else Answer("yes", "introduction", "the gap is said within its scope")
    )
    spin = abstract_verdict_problems(paper.abstract, frame)
    out["C11"] = (
        Answer("no", "abstract", "; ".join(spin))
        if spin
        else Answer("yes", "abstract", "the abstract states the verdicts as the body does")
    )
    verdicts = _obligations(frame, paper, "verdicts")
    missed = [o for o, ok in verdicts if not ok]
    out["C26"] = (
        Answer("no", "abstract", "; ".join(spin + missed))
        if spin or missed
        else Answer(
            "yes", "abstract", "the abstract and the Conclusion state every required verdict"
        )
    )
    out["C21"] = Answer("yes", "paper", f"one spelling ({frame.spelling}) is printed throughout")
    sections = fit.get("sections", [])
    over = [s["section_id"] for s in sections if not s.get("fits", True)]
    if fit:
        out["C22"] = (
            Answer("no", over[0], "outside its length: " + ", ".join(over))
            if over
            else Answer("yes", "paper", "every section within its length")
        )
    out["C23"] = (
        Answer("no", "paper", "; ".join(defined[:3]))
        if defined
        else Answer("yes", "paper", "every term the readers need is defined at first use")
    )
    for item_id in ("C32", "C34"):
        state, why = applicability(item_id, pkg)
        if state == "not_applicable":
            out[item_id] = Answer("n/a", "methods", why)
        elif state == "unknown":
            out[item_id] = Answer(
                "n/a",
                "methods",
                f"{why}: for the record's owner",
                needs_field="protocol.specification.units"
                if item_id == "C34"
                else "provenance.data[].classes",
            )
    if not frame.cards:
        for item_id in NEEDS_CARDS:
            out[item_id] = Answer(
                "n/a",
                "discussion",
                "the literature cards did not reach the run: the authors "
                "write what prior studies report",
            )
    return out
