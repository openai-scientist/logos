"""The reporting checklists a study answers, filled from the record and the paper.

Which checklists apply follows the study's design and claim, as the record states them: a study
that makes its claim by evaluating machine-learning models answers REFORMS (Kapoor et al.,
"REFORMS: Consensus-based recommendations for machine-learning-based science", Science Advances
2024; the items of arXiv:2308.07832v2, Table 2); a predictive claim TRIPOD+AI too (Collins et
al., BMJ 2024;385:e078378, Table 2), written for health prediction models and used here for what
it asks of any prediction model; an observational study whose claim is not a prediction answers
STROBE (von Elm et al., PLoS Medicine 2007). Each item is said in this module's own words, never
the checklist's. A checklist that applies but whose items this module does not hold is listed as
the authors' to complete, never as met.

Each item ends in one of four states: ``reported`` (with where), ``placeholder`` (the authors
complete it), ``not_applicable`` (with the reason the record gives) or ``missing``. A missing item
the record could answer is a fault of the paper; one the record cannot answer is the authors'.
Where an item asks for an argument rather than a fact (why this population, why this model),
code finds the place that carries it and the method reviewer judges it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from logos_writing.paper import MODEL_TITLE, Frame, Paper, WrittenSection, met, obligation_text
from logos_writing.tokens import TOKEN

State = Literal["reported", "placeholder", "not_applicable", "missing"]
#: The checklists, with the version each item list follows. A change is a new version.
STANDARDS = {
    "REFORMS": "Kapoor et al., Science Advances 2024 (arXiv:2308.07832v2, Table 2)",
    "TRIPOD+AI": "Collins et al., BMJ 2024;385:e078378, Table 2 (published 16 April 2024)",
    "STROBE": "von Elm et al., PLoS Medicine 2007 (doi:10.1371/journal.pmed.0040296)",
}
#: The methods of a record that make a claim by evaluating machine-learning models.
ML_METHODS = frozenset({"offline_evaluation", "benchmark"})
#: The checklists this module states item by item; any other that applies is the authors' whole.
ITEMISED = ("REFORMS", "TRIPOD+AI")
SELECTION_VERSION = "2 (2026-11-24)"
PLACEHOLDER = re.compile(r"\[\[To be completed by the authors: ([^\]]+)\]\]")


@dataclass(frozen=True)
class Item:
    standard: str
    item_id: str
    topic: str
    text: str
    #: How the item is found: a resolver name of ``RESOLVERS``.
    how: str


@dataclass
class Row:
    item: Item
    state: State
    where: str = ""
    note: str = ""
    #: Whether the record holds what the item asks: a missing item it holds is a fault.
    record: bool = False

    def as_json(self) -> dict[str, Any]:
        return {
            "standard": self.item.standard,
            "item": self.item.item_id,
            "topic": self.item.topic,
            "text": self.item.text,
            "state": self.state,
            "where": self.where,
            "note": self.note,
            "record_holds_it": self.record,
        }


def _items(standard: str, rows: list[tuple[str, str, str, str]]) -> tuple[Item, ...]:
    return tuple(Item(standard, i, t, x, h) for i, t, x, h in rows)


REFORMS = _items(
    "REFORMS",
    [
        ("1a", "Study goals", "Who or what the claim is about", "population"),
        ("1b", "Study goals", "Why that population was chosen", "intro"),
        ("1c", "Study goals", "Why machine learning suits the question", "intro"),
        ("2a", "Reproducibility", "The data, with a link or identifier", "data_source"),
        ("2b", "Reproducibility", "The code that produced the results, with its version", "code"),
        ("2c", "Reproducibility", "The computing environment", "environment"),
        ("2d", "Reproducibility", "How to regenerate the results from the data and code", "code"),
        ("2e", "Reproducibility", "One script that reproduces every reported result", "code"),
        (
            "3a",
            "Data quality",
            "Where the data come from, when and how the labels were made",
            "data_source",
        ),
        ("3b", "Data quality", "The frame the sample was drawn from", "population"),
        ("3c", "Data quality", "Why these data fit the task", "data_section"),
        ("3d", "Data quality", "The outcome, defined, with its distribution by class", "outcome"),
        ("3e", "Data quality", "Sample size and how often the outcome occurs", "sample"),
        ("3f", "Data quality", "How much data is missing, by class", "missing"),
        (
            "3g",
            "Data quality",
            "Why the sample stands for the population of the claim",
            "limitations",
        ),
        ("4a", "Preprocessing", "Which records were excluded and why", "exclusions"),
        ("4b", "Preprocessing", "How impossible or corrupt records were handled", "impossible"),
        (
            "4c",
            "Preprocessing",
            "Every transformation from raw data to model input",
            "preprocessing",
        ),
        ("5a", "Modeling", "Every model trained, described", "models"),
        ("5b", "Modeling", "Why these kinds of model", "methods_section"),
        ("5c", "Modeling", "How models were evaluated, with the splits", "splits"),
        ("5d", "Modeling", "How the reported model was chosen", "selection"),
        ("5e", "Modeling", "How the hyperparameters were tuned", "tuning"),
        ("5f", "Modeling", "Why the baselines are the right comparison", "baselines"),
        ("6a", "Leakage", "That preprocessing and modeling used the training data only", "leakage"),
        (
            "6b",
            "Leakage",
            "How dependence or duplicates between training and test were handled",
            "dependence",
        ),
        ("6c", "Leakage", "That every input is known in time and legitimate", "inputs"),
        ("7a", "Metrics", "Every metric, and why the selection metric fits", "metrics"),
        ("7b", "Metrics", "Uncertainty, and how it was computed", "uncertainty"),
        (
            "7c",
            "Metrics",
            "Why the statistical tests fit, with their assumptions checked",
            "assumptions",
        ),
        ("8a", "Generalizability", "Evidence of external validity, and its limits", "external"),
        ("8b", "Generalizability", "Where the findings are not expected to hold", "conditions"),
    ],
)

TRIPOD_AI = _items(
    "TRIPOD+AI",
    [
        (
            "1",
            "Title",
            "The title says a prediction model is developed or evaluated, for whom and of what",
            "title",
        ),
        ("2", "Abstract", "The abstract covers the abstract items", "abstract"),
        (
            "3a",
            "Background",
            "The setting and why the model is needed, with existing models",
            "intro",
        ),
        (
            "3b",
            "Background",
            "The target population, the model's purpose and its users",
            "intended_use",
        ),
        ("3c", "Background", "Known inequalities between groups of people", "fairness"),
        ("4", "Objectives", "The objectives: development, validation or both", "objective"),
        (
            "5a",
            "Data",
            "The data sources, why they were used and how representative they are",
            "data_source",
        ),
        ("5b", "Data", "The dates the data cover", "dates"),
        ("6a", "Participants", "The setting and the centres", "population"),
        ("6b", "Participants", "Who was eligible", "exclusions"),
        ("6c", "Participants", "Treatments received and how they were handled", "author"),
        (
            "7",
            "Data preparation",
            "Preprocessing and quality checks, and whether they were alike across groups",
            "preprocessing",
        ),
        ("8a", "Outcome", "The outcome, its horizon, how and when it was assessed", "outcome"),
        ("8b", "Outcome", "Who judged a subjective outcome", "author"),
        ("8c", "Outcome", "Whether the outcome assessment was blinded", "author"),
        ("9a", "Predictors", "How the candidate predictors were chosen", "inputs"),
        ("9b", "Predictors", "Every predictor defined, with when it was measured", "inputs"),
        ("9c", "Predictors", "Who judged a subjective predictor", "author"),
        ("10", "Sample size", "How the sample size was reached and why it is enough", "sample"),
        ("11", "Missing data", "How missing data were handled", "missing"),
        ("12a", "Analysis", "How the data were used and split", "splits"),
        (
            "12b",
            "Analysis",
            "How predictors were handled (form, scaling, transformation)",
            "preprocessing",
        ),
        (
            "12c",
            "Analysis",
            "The model type, why, every building step with tuning, and internal validation",
            "tuning",
        ),
        ("12d", "Analysis", "Heterogeneity across clusters, handled and measured", "dependence"),
        ("12e", "Analysis", "Every performance measure and plot, and why", "metrics"),
        ("12f", "Analysis", "Updating of an evaluated model", "evaluation_only"),
        (
            "12g",
            "Analysis",
            "How an evaluated model's predictions were computed",
            "evaluation_only",
        ),
        ("13", "Class imbalance", "Any class-imbalance method, why and how", "imbalance"),
        ("14", "Fairness", "How fairness was addressed", "fairness"),
        (
            "15",
            "Model output",
            "What the model outputs, and how any threshold was chosen",
            "output",
        ),
        (
            "16",
            "Training versus evaluation",
            "Differences between development and evaluation data",
            "evaluation_only",
        ),
        ("17", "Ethics", "The ethics approval and consent, or the waiver", "ethics"),
        ("18a", "Open science", "Funding and the funder's role", "declaration"),
        ("18b", "Open science", "Conflicts of interest", "declaration"),
        ("18c", "Open science", "Where the protocol is, or that none was written", "protocol"),
        (
            "18d",
            "Open science",
            "Registration, or that the study was not registered",
            "registration",
        ),
        ("18e", "Open science", "Availability of the data", "data_availability"),
        ("18f", "Open science", "Availability of the analysis code", "code"),
        (
            "19",
            "Public involvement",
            "Involvement of the people the data describe, or none",
            "author",
        ),
        ("20a", "Participants", "The flow of participants, with and without the outcome", "sample"),
        ("20b", "Participants", "Characteristics overall and by group", "data_section"),
        ("20c", "Participants", "Evaluation data against development data", "evaluation_only"),
        ("21", "Model development", "Participants and outcome events in each analysis", "splits"),
        ("22", "Model specification", "The full model, to make new predictions", "code"),
        (
            "23a",
            "Model performance",
            "Performance with intervals, overall and for key groups",
            "performance",
        ),
        ("23b", "Model performance", "Heterogeneity of performance across clusters", "dependence"),
        ("24", "Model updating", "The results of any updating", "evaluation_only"),
        (
            "25",
            "Interpretation",
            "The main results interpreted, with fairness and prior work",
            "discussion",
        ),
        (
            "26",
            "Limitations",
            "The limitations and what they do to bias, uncertainty and generalisability",
            "limitations",
        ),
        ("27a", "Usability", "How poor or missing inputs should be handled in use", "author"),
        ("27b", "Usability", "Who uses the model and with what expertise", "intended_use"),
        ("27c", "Usability", "Next steps for research", "conclusion"),
    ],
)


def standards_for(spec: Any, design: list[str] = ()) -> tuple[str, ...]:
    """Which checklists a study answers, from its record's specification: REFORMS when it
    evaluates machine-learning models, TRIPOD+AI when its claim is a prediction, STROBE when it
    is observational and its claim is not a prediction; and each standard the Writing Bank ties
    to the study's design (``design``, by name). None when nothing names one."""
    methods = set(spec.classification.methods)
    out = []
    if methods & ML_METHODS:
        out.append("REFORMS")
    if spec.claim_kind == "predictive":
        out.append("TRIPOD+AI")
    if "observational_evaluation" in methods and spec.claim_kind != "predictive":
        out.append("STROBE")
    known = {"STROBE", "TRIPOD+AI", "REFORMS"}
    for name in design:
        # the bank's name of a standard this module states item by item is the same checklist
        same = next((k for k in known if k.lower() in name.lower()), None)
        if (same or name) not in out:
            out.append(same or name)
    return tuple(out)


def whole_checklist(standard: str) -> Item:
    """The one row of a checklist that applies but that this module does not state item by
    item: the authors check the paper against it."""
    return Item(
        standard,
        "all",
        standard,
        f"Every item of {standard}",
        "whole",
    )


# ---------- where an item stands ----------
class Context:
    """The paper and its back matter, searched by section and by words."""

    def __init__(self, paper: Paper, frame: Frame, matter: list[WrittenSection]):
        self.paper, self.frame, self.pkg = paper, frame, frame.evidence.pkg
        self.sections = [*paper.sections, *matter]
        self.body = "\n".join(t for _, t in paper.texts())

    def words(self, text: str) -> str:
        """A sentence with each mark read as what it prints ("0 impossible rows")."""
        ledger = self.frame.ledger
        return TOKEN.sub(
            lambda m: ledger[m[1]].label.replace("_", " ") if m[1] in ledger else m[0], text
        )

    def find(self, pattern: str, sections: tuple[str, ...] = ()) -> str | None:
        """The first sentence whose text matches, in these sections (any when empty). A
        paragraph of the record printed in prose holds every fact of the sentences code wrote
        for it (the stage keeps the prose only then), so it reports what those sentences say,
        in whatever words the prose says it (v142: "we fitted one-hot encoding … on its training
        part" reported the preprocessing a search for "fitted on" missed)."""
        rx = re.compile(pattern, re.I)
        facts = getattr(self.frame, "record_facts", {}) or {}
        for s in self.sections:
            if sections and s.section_id not in sections:
                continue
            for p in s.paragraphs:
                for n, x in enumerate(p.sentences, start=1):
                    shown = self.words(x.text)
                    if rx.search(shown) and not PLACEHOLDER.fullmatch(x.text.strip()):
                        return f"{p.paragraph_id}.s{n}"
                if p.paragraph_id in facts and rx.search(self.words(facts[p.paragraph_id])):
                    return p.paragraph_id
        return None

    def placeholder(self, pattern: str) -> str | None:
        rx = re.compile(pattern, re.I)
        for s in self.sections:
            for p in s.paragraphs:
                for n, x in enumerate(p.sentences, start=1):
                    if any(rx.search(m) for m in PLACEHOLDER.findall(x.text)):
                        return f"{p.paragraph_id}.s{n}"
        return None

    def has(self, section_id: str) -> bool:
        s = next((x for x in self.sections if x.section_id == section_id), None)
        return bool(s and s.paragraphs)

    def met(self, prefix: str) -> list[tuple[str, bool]]:
        return [
            (
                o.obligation_id,
                met(
                    o,
                    obligation_text(self.paper, o, self.body),
                    self.frame.ledger,
                    self.frame.code_printed,
                ),
            )
            for o in self.frame.evidence.obligations
            if o.obligation_id.startswith(prefix) and o.requires
        ]


def _found(
    c: Context, pattern: str, sections: tuple[str, ...], note: str = "", gap: str | None = None
) -> tuple[State, str, str, bool]:
    where = c.find(pattern, sections)
    if where:
        return "reported", where, note, True
    held = c.placeholder(gap) if gap else None
    if held:
        return "placeholder", held, "the authors complete it", False
    return "missing", "", note, True


def _objective(c: Context) -> tuple[State, str, str, bool]:
    """The study's objective is reported where a sentence of the Introduction or the Methods
    carries the objective statement, whatever word it says it with ("we set out to", "the
    aim"); else where the word itself stands."""
    for s in c.sections:
        if s.section_id not in ("introduction", "methods"):
            continue
        for p in s.paragraphs:
            for n, x in enumerate(p.sentences, start=1):
                kinds = {getattr(c.frame.statements.get(i), "type", "") for i in x.statements}
                if "objective" in kinds:
                    return "reported", f"{p.paragraph_id}.s{n}", "", True
    return _found(c, r"\bobjective\b", ("methods", "introduction"))


def _section(c: Context, section_id: str, what: str) -> tuple[State, str, str, bool]:
    if c.has(section_id):
        return "reported", section_id, f"{what}: the method reviewer judges it", True
    return "missing", "", f"no {section_id} section", True


def _essential(c: Context, path: str, sentence: str, gap: str) -> tuple[State, str, str, bool]:
    from logos_writing.desk import essentials

    e = next(x for x in essentials(c.pkg) if x.path == path)
    if e.applicability == "not_applicable":
        where = c.find(sentence, ("methods", "data"))
        return (
            ("reported" if where else "not_applicable"),
            where or "",
            "the record says none",
            True,
        )
    if e.missing:
        where = c.placeholder(gap)
        return (
            ("placeholder", where, "the record does not say", False)
            if where
            else ("missing", "", "the record does not say", False)
        )
    return _found(c, sentence, ("methods", "data"), e.value or "", gap)


def _held(found: tuple[State, str, str, bool], record: bool) -> tuple[State, str, str, bool]:
    """A finding with whether the record holds what the item asks."""
    state, where, note, _ = found
    return state, where, note, record


def _external(c: Context) -> tuple[State, str, str, bool]:
    """The limits of external validity the record names ("one institution; no external
    dataset"), found in the Limitations or the Discussion by their own words."""
    for o in c.frame.evidence.obligations:
        if o.obligation_id.startswith("condition-"):
            words = [w for w in re.findall(r"[A-Za-z]{5,}", o.what)]
            if words:
                where = c.find(
                    r"\b(" + "|".join(map(re.escape, words)) + r")\w*\b",
                    ("limitations", "discussion"),
                )
                if where:
                    return "reported", where, o.what, True
            return "missing", "", f"the record's condition is not said: {o.what}", True
    return RESOLVERS["external_text"](c, REFORMS[0])


def _author(c: Context, item: Item) -> tuple[State, str, str, bool]:
    return "placeholder", "", f"the authors state {item.text.lower()}", False


def _whole(c: Context, item: Item) -> tuple[State, str, str, bool]:
    return (
        "placeholder",
        "",
        f"the authors check the paper against every item of {item.standard}; this stage does "
        "not state its items",
        False,
    )


#: Words too common to tell that a sentence speaks of the record's population, outcome or inputs.
_COMMON = frozenset(
    [
        "with",
        "from",
        "that",
        "this",
        "made",
        "than",
        "into",
        "each",
        "have",
        "their",
        "there",
        "what",
        "when",
        "which",
        "other",
        "made",
        "while",
        "about",
        "after",
        "before",
        "above",
        "below",
        "between",
        "under",
        "over",
        "only",
        "also",
        "more",
        "most",
        "less",
        "such",
        "same",
    ]
)


def _named(*texts: str | None) -> str:
    """The record's own words for a thing (its population, outcome, inputs), as alternatives of a
    pattern: the checklist finds the item by how this record names it, whatever the topic."""
    words = {
        w.lower()
        for t in texts
        if t
        for w in re.findall(r"[A-Za-z][A-Za-z-]{3,}", t)
        if w.lower() not in _COMMON
    }
    return "|".join(sorted(map(re.escape, words)))


def _either(generic: str, named: str) -> str:
    return rf"\b({generic}{'|' + named if named else ''})\w*\b"


def _population_words(c: Context) -> str:
    spec = c.pkg.protocol.specification
    return _named(spec.population, *(u.name for u in spec.units))


def _outcome_words(c: Context) -> str:
    spec = c.pkg.protocol.specification
    outcome = getattr(spec, "outcome", None)
    return _named(
        getattr(outcome, "definition", None),
        *(getattr(outcome, "source_columns", None) or []),
        *(k for d in c.pkg.provenance.data for k in (d.classes or {})),
    )


def _input_words(c: Context) -> str:
    return _named(*(g.name for g in c.pkg.protocol.specification.inputs))


RESOLVERS: dict[str, Callable[[Context, Item], tuple[State, str, str, bool]]] = {
    "whole": _whole,
    "population": lambda c, i: _found(
        c,
        _either(r"population|entered|eligib|includ", _population_words(c)),
        ("data", "methods", "introduction"),
    ),
    "intro": lambda c, i: _section(c, "introduction", "the argument for it"),
    "data_section": lambda c, i: _section(c, "data", "the argument for it"),
    "methods_section": lambda c, i: _section(c, "methods", "the argument for it"),
    "limitations": lambda c, i: _section(c, "limitations", "the argument for it"),
    "discussion": lambda c, i: _section(c, "discussion", "the interpretation"),
    "conclusion": lambda c, i: _section(c, "conclusion", "the research left open"),
    "data_source": lambda c, i: _found(
        c,
        r"\b(data|dataset|record)\b.*\b(from|available|"
        r"licen[cs]e|version|doi)\b",
        ("data", "data_availability"),
    ),
    "code": lambda c, i: _found(
        c, r"\b(reproduced by|script|code|run_all|command)\b", ("code_availability", "methods")
    ),
    "environment": lambda c, i: _found(
        c, r"\b(environment|lockfile|runtime|python|pinned)\b", ("code_availability", "methods")
    ),
    "outcome": lambda c, i: _found(c, _either(r"outcome|class", _outcome_words(c)), ("data",)),
    "sample": lambda c, i: _found(c, r"\b(rows|records|left)\b", ("data",)),
    "missing": lambda c, i: _held(
        _found(c, r"\bmissing\b", ("data", "methods"), gap=r"missing"),
        any("missing" in k for d in c.pkg.provenance.data for k in d.facts),
    ),
    "exclusions": lambda c, i: _found(c, r"\bexclu\w+\b", ("data", "methods")),
    "impossible": lambda c, i: _found(c, r"\b(impossible|corrupt|invalid)\b", ("data",)),
    "preprocessing": lambda c, i: _essential(
        c,
        "protocol.specification.preprocessing",
        r"\bfitted on\b|no preprocessing step",
        r"preprocessing",
    ),
    "tuning": lambda c, i: _essential(
        c,
        "protocol.specification.tuning",
        r"hyperparameters were|no hyperparameters",
        r"hyperparameter",
    ),
    "models": lambda c, i: _found(c, r"\b(model|treatment|regression|boosting)\b", ("methods",)),
    "splits": lambda c, i: _found(c, r"\bsplit\w*\b", ("methods",)),
    "selection": lambda c, i: _found(
        c, r"\b(selected|chosen|selection|primary metric)\b", ("methods",), gap=r"select"
    ),
    "baselines": lambda c, i: _found(c, r"\bbaseline\b", ("methods", "results")),
    "leakage": lambda c, i: _essential(
        c, "protocol.specification.preprocessing", r"\bfitted on\b|training part", r"preprocessing"
    ),
    "dependence": lambda c, i: (
        ("reported", ok[0][0], "a robustness check", True)
        if (ok := [x for x in c.met("check-") if x[1]])
        else ("not_applicable", "", "the record states no dependence between units", True)
        if not c.met("check-")
        else ("missing", "", "the robustness check is not reported", True)
    ),
    "inputs": lambda c, i: _found(
        c,
        _either(r"known at|group|input|predictor|covariate|adjust", _input_words(c)),
        ("methods", "data"),
    ),
    "metrics": lambda c, i: _found(c, r"\bmetric\b", ("methods",)),
    "uncertainty": lambda c, i: _found(c, r"\b(interval|bootstrap|resampl)\w*\b", ("methods",)),
    "assumptions": lambda c, i: (
        ("reported", ok[0][0], "the record's checks of assumptions", True)
        if (ok := [x for x in c.met("check-") if x[1]])
        # Without checks of its own, the record cannot say why its tests fit: the authors do.
        else _held(
            _found(c, r"\bassum\w+\b", ("methods", "results", "limitations")),
            bool(c.met("check-")),
        )
    ),
    "external": lambda c, i: (
        ("reported", "limitations", "the record's own condition, said in the Limitations", True)
        if [x for x in c.met("condition-") if x[1]]
        else _external(c)
    ),
    "external_text": lambda c, i: _found(
        c,
        r"\b(one (?:institution|site|setting|source|centre|center)|single|external|"
        r"other (?:institutions|sites|settings|sources|populations))\b",
        ("limitations", "discussion"),
    ),
    "conditions": lambda c, i: (
        ("reported", "limitations", "the conditions the record names", True)
        if all(ok for _, ok in c.met("condition-")) and c.met("condition-")
        else _section(c, "limitations", "where the findings may not hold")
    ),
    "title": lambda c, i: (
        ("reported", "title", "", True)
        if MODEL_TITLE.search(c.paper.title)
        else ("missing", "", "the title does not say a prediction model is studied", True)
    ),
    "abstract": lambda c, i: (
        ("reported", "abstract", "the abstract checklist is the method reviewer's", True)
        if c.paper.abstract
        else ("missing", "", "", True)
    ),
    "intended_use": lambda c, i: _found(
        c,
        r"\b(intended|support|decision|users?)\b",
        ("introduction", "discussion", "methods"),
    ),
    "fairness": lambda c, i: _held(
        _found(
            c,
            r"\b(fair\w*|groups? of|between groups|sex|gender)\b",
            ("discussion", "limitations", "methods"),
        ),
        False,
    ),
    "objective": lambda c, i: _objective(c),
    "dates": lambda c, i: _found(c, r"\b(19|20)\d\d\b", ("data",), gap=r"date"),
    "imbalance": lambda c, i: _found(
        c, r"\b(imbalance|base rate|rate of|class)\b", ("methods", "data", "results")
    ),
    "output": lambda c, i: _found(
        c, r"\b(rank\w*|flag\w*|probabilit\w*|threshold)\b", ("methods",)
    ),
    "evaluation_only": lambda c, i: (
        "not_applicable",
        "",
        "the study develops and validates internally; it evaluates no existing model",
        True,
    ),
    "ethics": lambda c, i: (
        ("placeholder", where, "the authors complete it", False)
        if (where := c.placeholder(r"ethic"))
        else _found(c, r"\bethic\w*\b", ("declarations",))
    ),
    "declaration": lambda c, i: (
        ("placeholder", where, "the authors complete it", False)
        if (where := c.placeholder(r"funding|competing"))
        else ("missing", "", "", False)
    ),
    "protocol": lambda c, i: _found(
        c, r"\b(protocol|plan)\b.*\b(lock|fixed|before)\w*\b", ("methods",)
    ),
    "registration": lambda c, i: _author(c, i),
    "data_availability": lambda c, i: _found(c, r"\bavailable\b", ("data_availability",)),
    "performance": lambda c, i: (
        ("reported", ok[0][0], "", True)
        if (ok := [x for x in c.met("report-") if x[1]])
        else ("missing", "", "no planned result is reported with its interval", True)
    ),
    "author": _author,
}


def checklist(paper: Paper, frame: Frame, matter: list[WrittenSection]) -> list[Row]:
    """Every item of every checklist the study answers, with its state."""
    c = Context(paper, frame, matter)
    items = [
        i
        for standard in standards_for(c.pkg.protocol.specification, frame.design_standards)
        for i in (
            REFORMS
            if standard == "REFORMS"
            else TRIPOD_AI
            if standard == "TRIPOD+AI"
            else (whole_checklist(standard),)
        )
    ]
    out = []
    for i in items:
        state, where, note, record = RESOLVERS[i.how](c, i)
        out.append(Row(i, state, where, note, record))
    return out


def faults(rows: list[Row]) -> list[str]:
    """The missing items the record could answer: the paper's to report."""
    return [
        f"{r.item.standard} {r.item.item_id} ({r.item.text}) is not reported"
        + (f": {r.note}" if r.note else "")
        for r in rows
        if r.state == "missing" and r.record
    ]


def authors_items(rows: list[Row]) -> list[str]:
    """What the authors must report that the record cannot supply."""
    return [
        f"{r.item.standard} {r.item.item_id}: {r.item.text}"
        for r in rows
        if r.state == "placeholder" or (r.state == "missing" and not r.record)
    ]


def markdown(rows: list[Row]) -> str:
    lines = ["# Reporting checklist", ""]
    for standard in dict.fromkeys(r.item.standard for r in rows):
        own = [r for r in rows if r.item.standard == standard]
        lines += [
            f"## {standard}",
            "",
            (
                f"Items as listed in {STANDARDS[standard]}, said in our own words; selection "
                f"version {SELECTION_VERSION}."
                if standard in ITEMISED
                else f"The items of {STANDARDS[standard]} are not stated here: the authors check "
                f"the paper against each; selection version {SELECTION_VERSION}."
            ),
            "",
            "| Item | Topic | What it asks | State | Where | Note |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.item.item_id} | {r.item.topic} | {r.item.text} | {r.state.replace('_', ' ')} "
            f"| {r.where} | {r.note.replace('|', '/')} |"
            for r in own
        ]
        counts = {
            s: sum(r.state == s for r in own)
            for s in ("reported", "placeholder", "not_applicable", "missing")
        }
        lines += ["", ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in counts.items()), ""]
    return "\n".join(lines).rstrip() + "\n"


def summary(rows: list[Row]) -> str:
    """One line for the editor: how far the paper meets its checklists."""
    counts = {
        s: sum(r.state == s for r in rows)
        for s in ("reported", "placeholder", "not_applicable", "missing")
    }
    return ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts.items()) + (
        f" of {len(rows)} items"
    )
