"""The handling editor: the first reader of a finished draft, before any reviewer.

An editor decides three things before sending a paper out (Gastel and Day, *How to Write and
Publish a Scientific Paper*, 9th ed., "The Review Process (How to Deal with Editors)"): whether it
falls within the journal's scope, whether it is complete and in form, and whether it is worth a
reviewer's time. "Most journal editors will not waste the time of their valued peer reviewers by
sending poorly prepared manuscripts to them." The desk does the same in six steps:

1. form: the shared gates, in code;
2. journal fit: what the journal profile and the journal-fit stage say, read, never built here;
3. editorial screen: one model call in the editor's role, every reason quoted from the paper;
4. design: code holds each design concern against the record, and checks on every run that the
   record states what a reviewer needs to judge the method;
5. decision: code decides, and asks the researcher only what the record cannot settle;
6. routing: the paper goes back to the stage that made the fault, to the reviewers, or it stops.

The model only says what the manuscript describes; whether the study ran that way is the record's
to say. A concern whose quotes do not check out is never shown as proven, and a scientific or
integrity concern is never dropped for a bad quote either. An agent's assumption never stands in
for an editor's decision: in auto mode every case an editor would hold ends in a stop, not a send.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from logos_contract.artifacts import ExperimentResultPackage
from logos_engine import RunContext
from pydantic import BaseModel, Field

from logos_writing import studies
from logos_writing.argument import rested_on
from logos_writing.evidence import fits_models
from logos_writing.feedback import Feedback
from logos_writing.gates import GateResult
from logos_writing.journal import JournalProfile
from logos_writing.paper import Frame, Paper, problem_locator
from logos_writing.style import words
from logos_writing.tokens import token_keys

LETTER_JSON = "DeskLetter.json"
LETTER_MD = "DeskLetter.md"
LETTER_SCHEMA = "writing.desk_letter/v1"
STATE = "desk"  # the feedback file the desk keeps its rounds in: a send back archives outputs

Criterion = Literal[
    "scope",
    "answers_question",
    "contribution",
    "claims_vs_evidence",
    "readability",
    "title_abstract",
    "completeness_judgement",
    "audience_fit",
    "responsible_use",
    "soundness",
    "form",
    "requirement",
    "record_mismatch",
]
Severity = Literal["fatal", "flag", "note", "ok", "not_checked"]
ProblemKind = Literal["missing", "insufficient", "incorrect", "inconsistent", "unclear"]
Topic = Literal[
    "selection_on_test",
    "fit_on_test",
    "no_baseline",
    "population_mismatch",
    "outcome_mismatch",
    "unplanned_basis",
]
FixAt = Literal["evaluate", "contracts", "draft"]
ReasonType = Literal["technical", "editorial", "scientific", "integrity", "journal"]
EvidenceStatus = Literal["verified", "unverified", "contradicted", "not_assessable"]
ErpCheck = Literal["design_ok", "silent-minor", "silent-essential", "design_flawed", "undecidable"]
Applicability = Literal["applicable", "not_applicable", "unknown"]
Outcome = Literal[
    "skipped",
    "send",
    "send_by_researcher",
    "send_with_open_fatal",
    "return",
    "stopped_design",
    "stopped_record",
    "stopped_journal",
    "stopped_fatal",
]

MAX_QUOTE_WORDS = 25
ABSENT = "absent"
#: Where a fault is fixed, earliest first: a claim, then the plan of a section, then its text.
FIX_ORDER = ("evaluate", "contracts", "draft")
#: The questions the desk may ask in one run of the review stage; the rest are the reviewers'.
DESK_ASKS = 2


# ---------- what the model answers ----------
class DeskEvidence(BaseModel):
    locator: str = Field(
        description='A paragraph id as given in angle brackets, a section id, "title", '
        '"abstract" or "aims_scope"'
    )
    quote: str = Field(
        description='At most 25 words copied exactly from that place, or "absent" when that '
        "place lacks what it should have"
    )


class DeskReason(BaseModel):
    criterion: Criterion
    severity: Severity
    problem_kind: ProblemKind | None = None
    topic: Topic | None = Field(default=None, description="Only for soundness")
    requirement_id: str | None = Field(default=None, description="Only for a journal requirement")
    answer: Literal["met", "not_met", "not_applicable"] | None = Field(
        default=None, description="Only for a journal requirement"
    )
    evidence: list[DeskEvidence] = Field(default_factory=list, max_length=4)
    issue: str
    fix_at: FixAt | None = None
    #: Kept in the letter for a person to weigh; never used to decide or route.
    confidence: Literal["low", "medium", "high"] | None = None


class DeskDecision(BaseModel):
    decision: Literal["send", "return"]
    summary: str
    reasons: list[DeskReason] = Field(default_factory=list, max_length=8)


# ---------- the kinds of a reason ----------
#: A reason's kind, from its criterion: what it is about, for routing and counting. It never
#: sets how serious the reason is.
REASON_TYPE: dict[str, ReasonType] = {
    "form": "technical",
    "requirement": "technical",
    "answers_question": "editorial",
    "contribution": "editorial",
    "claims_vs_evidence": "editorial",
    "readability": "editorial",
    "title_abstract": "editorial",
    "completeness_judgement": "editorial",
    "audience_fit": "editorial",
    "soundness": "scientific",
    "record_mismatch": "scientific",
    "responsible_use": "integrity",
    "scope": "journal",
    "article_type": "journal",
}
#: The gates whose failure is an integrity reason; every other gate is a technical one.
INTEGRITY_GATES = {"citations", "source_overlap"}
#: Only the editor's own scope and design judgements may flag; they never return a paper.
FLAGGING = {"soundness", "scope"}


def reason_type(criterion: str, gate: str | None = None) -> ReasonType:
    if gate is not None:
        return "integrity" if gate in INTEGRITY_GATES else "technical"
    return REASON_TYPE[criterion]


# ---------- the record: what it says of the design ----------
@dataclass(frozen=True)
class Essential:
    """A fact of the method without which a reviewer cannot judge it, and what the record says.

    ``applicability``: ``applicable`` when the record shows the step exists, ``not_applicable``
    when it states plainly that it does not, ``unknown`` when it cannot tell. Unknown is held
    like applicable (a record cannot pass by staying silent), but never written as done."""

    item: str
    path: str
    applicability: Applicability
    value: str | None
    #: The step whether it was done is unknown, in words for "whether <step> was performed".
    step: str = ""

    @property
    def missing(self) -> bool:
        return self.applicability != "not_applicable" and self.value is None

    def as_json(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "path": self.path,
            "applicability": self.applicability,
            "value": self.value,
            "missing": self.missing,
        }


#: The version of the list of essential facts and their conditions; a change is the user's call.
ESSENTIALS_VERSION = "1"
#: Where a step was fitted or chosen, in the record's words, that keeps the test data out.
TRAIN_ONLY = re.compile(r"\b(train|training|inner|validation|nested)\b", re.I)
#: … and that lets the test data in.
TOUCHES_TEST = re.compile(r"\b(test|all|full|whole|entire|complete)\b", re.I)


def tuning_of(pkg: ExperimentResultPackage) -> Any:
    """The record's hyperparameter tuning: ``{"procedure", "data", "selection_metric"}``,
    ``"none"`` when nothing was tuned, None when the record does not say."""
    return getattr(pkg.protocol.specification, "tuning", None)


def preprocessing_of(pkg: ExperimentResultPackage) -> Any:
    """The record's learned preprocessing steps: ``[{"step", "fitted_on"}]``, ``[]`` when no
    step learns from the data, None when the record does not say."""
    return getattr(pkg.protocol.specification, "preprocessing", None)


def task_of(pkg: ExperimentResultPackage) -> str | None:
    """The kind of pipeline: "classification" or "regression", the kinds the desk supports; None
    when the record does not tell."""
    stated = getattr(pkg.protocol.specification, "task", None)
    if stated:
        return str(stated)
    if any(getattr(d, "classes", None) for d in pkg.provenance.data):
        return "classification"
    return None


def _tuning_text(t: dict) -> str | None:
    if not isinstance(t, dict) or not t.get("procedure") or not t.get("data"):
        return None
    metric = f", by {t['selection_metric']}" if t.get("selection_metric") else ""
    return f"{t['procedure']} on {t['data']}{metric}"


def _steps(steps: list) -> str | None:
    rows = [s for s in steps if isinstance(s, dict) and s.get("step") and s.get("fitted_on")]
    if len(rows) != len(steps):
        return None
    return "; ".join(f"{s['step']} fitted on {s['fitted_on']}" for s in rows)


def essentials(pkg: ExperimentResultPackage) -> list[Essential]:
    """Every essential fact of the method, each with when it applies, as the record states it."""
    spec = pkg.protocol.specification
    data = pkg.provenance.data
    personal = {getattr(d, "personal_data", None) for d in data}
    if True in personal:
        people: Applicability = "applicable"
    elif personal == {False}:
        people = "not_applicable"
    else:
        people = "unknown"
    outcome = getattr(spec, "outcome", None)
    classes = [c for d in data for c in (getattr(d, "classes", None) or {})]
    if isinstance(outcome, dict) and outcome.get("definition"):
        outcome_value: str | None = str(outcome["definition"])
    elif classes and task_of(pkg) == "classification":
        outcome_value = "the classes the data label: " + ", ".join(classes)
    else:
        outcome_value = None
    splits = pkg.design.randomization.splits
    grids = any(t.grid for t in spec.treatments) or any(s.tuned for s in pkg.studies)
    tuning = tuning_of(pkg)
    if studies.several(pkg):
        each = [
            f"{s.name}: {told}"
            for s in pkg.studies
            if (told := "none" if s.tuning == "none" else _tuning_text(s.tuning))
        ]
        tuned: tuple[Applicability, str | None] = (
            "applicable" if grids else "not_applicable",
            "; ".join(each) if len(each) == len(pkg.studies) else None,
        )
    elif tuning == "none" and not grids:
        tuned = ("not_applicable", "none")
    elif grids:
        tuned = ("applicable", _tuning_text(tuning))
    else:
        tuned = ("unknown", _tuning_text(tuning) if tuning else None)
    steps = preprocessing_of(pkg)
    if steps == []:
        fitted: tuple[Applicability, str | None] = ("not_applicable", "none")
    elif isinstance(steps, list):
        fitted = ("applicable", _steps(steps))
    else:
        fitted = ("unknown", None)
    primary = [m.name for m in spec.metrics if m.primary]
    return [
        Essential(
            "the data source",
            "provenance.data",
            "applicable",
            "; ".join(f"{d.name} ({getattr(d, 'citation', None) or d.uri})" for d in data) or None,
        ),
        Essential(
            "the population and who was excluded",
            "protocol.specification.population, protocol.specification.exclusion_rule",
            people,
            f"{spec.population}; {spec.exclusion_rule}"
            if spec.population and spec.exclusion_rule
            else None,
        ),
        Essential(
            "the definition of the outcome",
            "protocol.specification.outcome",
            "applicable",
            outcome_value,
        ),
        Essential(
            "how the data were split",
            "design.randomization.splits",
            "applicable"
            if splits or pkg.design.randomization.method
            else "unknown"
            if fits_models(spec) or not spec.treatments
            else "not_applicable",
            # A study with no sealed split still says how it was divided: rolling origins, folds.
            f"{len(splits)} splits: {splits[0].method}"
            if splits and not studies.several(pkg)
            else pkg.design.randomization.method or None,
            "out-of-sample evaluation",
        ),
        Essential(
            "how the hyperparameters were chosen",
            "protocol.specification.tuning",
            tuned[0],
            tuned[1],
            "hyperparameter tuning",
        ),
        Essential(
            "on which data each preprocessing step was fitted",
            "protocol.specification.preprocessing",
            fitted[0],
            fitted[1],
            "a preprocessing step learned from the data",
        ),
        Essential(
            "the primary metric",
            "protocol.specification.metrics",
            "applicable",
            ", ".join(primary) or None,
        ),
    ]


def essential_gaps(pkg: ExperimentResultPackage) -> list[Essential]:
    return [e for e in essentials(pkg) if e.missing]


def gap_line(e: Essential) -> str:
    """How the letter and the open issues say what the record lacks."""
    if e.applicability == "unknown" and e.step:
        return (
            f"The record does not say whether {e.step} was performed ({e.path}): the record's "
            "owner states the procedure, or states that there was none."
        )
    return f"The record does not state {e.item} ({e.path})."


@dataclass(frozen=True)
class RecordCheck:
    check: ErpCheck
    path: str
    value: str
    #: The ledger key prefixes of the record facts the concern is about, when a paragraph's plan
    #: could carry them.
    atoms: tuple[str, ...] = ()

    @property
    def fact(self) -> str:
        return f"the record states: {self.path} = {self.value}"


def erp_check(topic: str, pkg: ExperimentResultPackage, frame: Frame | None = None) -> RecordCheck:
    """A design concern held against the record: it bears the concern out, rejects it, is silent,
    or cannot judge it (a question of meaning, for a person)."""
    spec = pkg.protocol.specification
    if topic == "selection_on_test":
        tuning = tuning_of(pkg)
        path = "protocol.specification.tuning"
        if tuning is None:
            gap = next(e for e in essentials(pkg) if e.path == path)
            return RecordCheck("silent-essential" if gap.missing else "silent-minor", path, "—")
        if tuning == "none":
            return RecordCheck("design_ok", path, "none")
        data = str(tuning.get("data", "")) if isinstance(tuning, dict) else str(tuning)
        if TOUCHES_TEST.search(data) and not TRAIN_ONLY.search(data):
            return RecordCheck("design_flawed", path, data)
        if TRAIN_ONLY.search(data):
            return RecordCheck("design_ok", path, data)
        return RecordCheck("silent-essential", path, data or "—")
    if topic == "fit_on_test":
        steps = preprocessing_of(pkg)
        path = "protocol.specification.preprocessing"
        if steps is None:
            return RecordCheck("silent-essential", path, "—")
        if steps == []:
            return RecordCheck("design_ok", path, "[] (no step learns from the data)")
        fits = [str(s.get("fitted_on", "")) for s in steps if isinstance(s, dict)]
        shown = "; ".join(f"{s.get('step')}: {s.get('fitted_on')}" for s in steps)
        if any(TOUCHES_TEST.search(f) and not TRAIN_ONLY.search(f) for f in fits):
            return RecordCheck("design_flawed", path, shown)
        if fits and all(TRAIN_ONLY.search(f) for f in fits):
            return RecordCheck("design_ok", path, shown)
        return RecordCheck("silent-essential", path, shown or "—")
    if topic == "no_baseline":
        path = "results.comparisons"
        refs = [
            c
            for c in pkg.results.comparisons
            if c.control_treatment_id
            and any(
                t.treatment_id == c.control_treatment_id and t.role in ("baseline", "control")
                for t in spec.treatments
            )
        ]
        if refs:
            shown = ", ".join(
                f"{c.comparison_id} ({c.target_treatment_id} vs {c.control_treatment_id})"
                for c in refs
            )
            return RecordCheck("design_ok", path, shown, tuple(c.comparison_id for c in refs))
        return RecordCheck("design_flawed", path, "no comparison against a reference model")
    if topic in ("population_mismatch", "outcome_mismatch"):
        path = (
            "protocol.specification.population"
            if topic == "population_mismatch"
            else "protocol.specification.question"
        )
        value = spec.population if topic == "population_mismatch" else spec.question
        return RecordCheck("undecidable", path, value)
    if topic == "unplanned_basis":
        added = {a.analysis_id for a in pkg.results.added_analyses}
        path = "results.added_analyses"
        if not added:
            return RecordCheck("design_ok", path, "[] (every analysis was planned before the lock)")
        rests = set()
        for sid, st in frame.statements.items() if frame else ():
            if st.type == "conclusion":
                # Down the argument: a conclusion said in words names no analysis itself.
                keys, analyses = rested_on(frame.statements, [sid])
                rests |= analyses | {k.split(".")[0] for k in keys}
        hit = sorted(rests & added)
        if hit:
            return RecordCheck("design_flawed", path, ", ".join(hit) + " added after the lock")
        return RecordCheck(
            "design_ok", path, ", ".join(sorted(added)) + " (no conclusion rests on them)"
        )
    raise ValueError(f"unknown topic {topic}")


# ---------- the paper as the editor reads it ----------
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", " ": " "})


def normal(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(QUOTES)).strip().lower()


@dataclass
class Reading:
    """The texts of the paper as a reader sees them, by locator, and where each came from."""

    texts: dict[str, str]
    #: The origin of each body sentence, by sentence id.
    origins: dict[str, str]
    #: The statements each body sentence carries, by sentence id.
    carries: dict[str, list[str]]
    #: Each sentence id with its rendered text, by paragraph id.
    sentences: dict[str, list[tuple[str, str]]]
    #: The ledger keys each body sentence prints, by sentence id.
    keys: dict[str, list[str]]

    def section_of(self, locator: str) -> str | None:
        if locator in ("title", "abstract", "aims_scope", "paper"):
            return None
        return paragraph_section(locator) or (locator if locator in self.texts else None)

    def sentence_ids(self, locator: str) -> list[str]:
        """The body sentences a locator covers."""
        if ".s" in locator:
            return [locator] if locator in self.origins else []
        if locator in self.sentences:
            return [sid for sid, _ in self.sentences[locator]]
        return [
            sid
            for pid, rows in self.sentences.items()
            if pid.rsplit("-", 1)[0] == locator
            for sid, _ in rows
        ]


def reading(paper: Paper, show, aims_scope: str | None = None) -> Reading:
    """``show``: renders a raw text as the reader sees it."""
    texts = {"title": show(paper.title), "abstract": show(paper.abstract)}
    origins, carries, sentences, keys = {}, {}, {}, {}
    for sec in paper.sections:
        body = []
        for p in sec.paragraphs:
            rows = []
            for n, s in enumerate(p.sentences, start=1):
                sid = f"{p.paragraph_id}.s{n}"
                rows.append((sid, show(s.text)))
                origins[sid] = s.origin
                carries[sid] = list(s.statements)
                keys[sid] = [k for k, _ in token_keys(s.text)]
                texts[sid] = rows[-1][1]
            sentences[p.paragraph_id] = rows
            texts[p.paragraph_id] = " ".join(t for _, t in rows)
            body.append(texts[p.paragraph_id])
        texts[sec.section_id] = " ".join(body)
        texts.setdefault(sec.heading, texts[sec.section_id])
    if aims_scope:
        texts["aims_scope"] = aims_scope
    return Reading(texts, origins, carries, sentences, keys)


def quote_found(e: DeskEvidence, read: Reading) -> bool:
    """A quote is good when it stands word for word at its place, and is short; "absent" is good
    when the place exists."""
    where = read.texts.get(e.locator)
    if where is None:
        return False
    if e.quote.strip().lower() == ABSENT:
        return True
    q = normal(e.quote).strip(" .\"'")
    return bool(q) and words(e.quote) <= MAX_QUOTE_WORDS and q in normal(where)


def quoted_sentences(e: DeskEvidence, read: Reading) -> list[str]:
    """The body sentences a found quote stands in."""
    if e.quote.strip().lower() == ABSENT:
        return []
    q = normal(e.quote).strip(" .\"'")
    return [
        sid
        for sid in read.sentence_ids(e.locator)
        if q in normal(read.texts[sid]) or normal(read.texts[sid]) in q
    ] or read.sentence_ids(e.locator)


# ---------- the validator of the model's answer ----------
def desk_problems(
    d: DeskDecision,
    read: Reading,
    profile: JournalProfile,
    *,
    quotes: bool = True,
) -> list[str]:
    """What the answer breaks. ``quotes``: whether a quote that does not stand at its place is
    sent back (once; after that code weighs the reason by its kind)."""
    out = []
    fatal = [r for r in d.reasons if r.severity == "fatal"]
    if d.decision == "return" and not fatal:
        out.append("return needs at least one fatal reason")
    if d.decision == "send" and fatal:
        out.append("send must have no fatal reason; return instead")
    asked = {q.req_id for q in profile.submission_requirements if q.check == "editor"}
    answered = {r.requirement_id for r in d.reasons if r.criterion == "requirement"}
    out += [f"answer the journal requirement {q}" for q in sorted(asked - answered)]
    for n, r in enumerate(d.reasons, start=1):
        at = f"reason {n} ({r.criterion})"
        if r.criterion == "record_mismatch":
            out.append(f"{at}: record_mismatch is code's to raise; use another criterion")
            continue
        if r.criterion in FLAGGING and r.severity == "fatal":
            out.append(f"{at}: {r.criterion} is never fatal; at most flag")
        if r.severity == "flag" and r.criterion not in FLAGGING:
            out.append(f"{at}: only soundness and scope flag; say fatal or note")
        if r.criterion == "scope" and profile.aims_scope is None and r.severity != "not_checked":
            out.append(f"{at}: no aims and scope are given, so scope is not_checked")
        if r.criterion == "soundness" and r.severity == "flag" and r.topic is None:
            out.append(f"{at}: name the topic of the design concern")
        if r.topic is not None and r.criterion != "soundness":
            out.append(f"{at}: a topic is only for soundness")
        if r.criterion == "requirement" and r.requirement_id not in asked:
            out.append(f"{at}: unknown journal requirement {r.requirement_id}")
        if r.criterion == "requirement" and r.answer is None:
            out.append(f"{at}: answer met, not_met or not_applicable")
        if r.severity == "fatal" and r.fix_at is None:
            out.append(f"{at}: say where a fatal reason is fixed (evaluate, contracts or draft)")
        if r.severity in ("ok", "not_checked"):
            continue
        if not r.evidence:
            out.append(f"{at}: give one to four places with a quote")
            continue
        if r.problem_kind is None and r.criterion != "requirement":
            out.append(f"{at}: name the kind of problem")
        real = [e for e in r.evidence if e.quote.strip().lower() != ABSENT]
        if r.problem_kind == "missing" and len(real) == len(r.evidence):
            out.append(f'{at}: a missing thing needs a place marked "absent"')
        if r.problem_kind in ("insufficient", "incorrect", "unclear") and not real:
            out.append(f"{at}: quote what is there")
        if r.problem_kind == "inconsistent" and len({e.locator for e in real}) < 2:
            out.append(f"{at}: an inconsistency needs quotes from two different places")
        for e in r.evidence:
            if e.locator not in read.texts:
                out.append(f"{at}: unknown place {e.locator}")
            elif words(e.quote) > MAX_QUOTE_WORDS:
                out.append(f"{at}: the quote at {e.locator} is over {MAX_QUOTE_WORDS} words")
            elif quotes and not quote_found(e, read):
                out.append(f"{at}: the quote is not at {e.locator} word for word: {e.quote!r}")
    return out


# ---------- the reasons, as code checks them ----------
@dataclass
class Checked:
    """A reason after code checked it: the fields the model does not answer are code's."""

    criterion: str
    severity: str
    issue: str
    reason_type: ReasonType
    problem_kind: str | None = None
    topic: str | None = None
    requirement_id: str | None = None
    evidence: list[dict] = field(default_factory=list)
    evidence_checked: list[bool] = field(default_factory=list)
    evidence_status: EvidenceStatus = "verified"
    fix_at: str | None = None
    fix_at_corrected: str | None = None
    erp_check: str | None = None
    erp_fact: str | None = None
    downgraded: str | None = None
    confidence: str | None = None
    gate: str | None = None
    #: For a reason that needs no return but must not be lost: who settles it and how.
    route: str | None = None
    kind: str | None = None
    #: The sections the reason points into.
    sections: list[str] = field(default_factory=list)
    source: Literal["gate", "model", "code"] = "model"

    @property
    def effective(self) -> bool:
        return self.evidence_status == "verified"

    @property
    def fatal(self) -> bool:
        return self.severity == "fatal" and self.effective

    def as_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], "")} | {
            "severity": self.severity,
            "evidence_status": self.evidence_status,
        }

    def line(self) -> str:
        where = ", ".join(dict.fromkeys(e["locator"] for e in self.evidence)) or "paper"
        to = f"; fix at {self.fix_at}" if self.fix_at else ""
        return f"[{self.reason_type}] {self.criterion} at {where}: {self.issue}{to}"


#: An editor's words for literature the run did not read.
LITERATURE = re.compile(
    r"\b(literature|prior (stud|work|research)|previous (stud|work|research)|related work|"
    r"citations?|cite|references?|state of the art)\w*",
    re.I,
)


def paragraph_section(locator: str) -> str | None:
    """The section of a paragraph or sentence id ("results-6.s2" is in Results)."""
    head = locator.split(".s")[0]
    return head.rsplit("-", 1)[0] if re.match(r"^[a-z_]+-\d+$", head) else None


def from_gate(g: GateResult) -> list[Checked]:
    """A fatal gate that failed: one reason for each problem, quoted from the gate, sent back to
    the section that holds the paragraph it names."""
    from logos_writing.package.reporting import front_fault

    fix = {"revision": "draft"}.get(g.fix_at or "", g.fix_at)
    out = []
    for p in g.problems:
        front = front_fault(p) if g.gate == "reporting_checklist" else None
        loc = front or problem_locator(p)
        section = paragraph_section(loc)
        out.append(
            Checked(
                sections=[section] if section else [],
                criterion="form",
                severity="fatal",
                issue=f"{g.title}: {p}",
                reason_type=reason_type("form", g.gate),
                evidence=[{"locator": loc, "quote": p}],
                evidence_checked=[True],
                # a checklist item the title or the abstract answers is mended where they are
                # written, the draft step, whatever the gate's own place
                fix_at="draft" if front else fix,
                gate=g.gate,
                source="gate",
            )
        )
    return out


#: A sentence the authors complete, as the paper prints it.
TO_COMPLETE = re.compile(r"\[\[To be completed by the authors: [^\]]+\]\]")


def left_to_authors(r: DeskReason, read: Reading) -> bool:
    """A reason that finds missing, at each paragraph it names, what that paragraph leaves to the
    authors in a placeholder sentence: the editor quotes nothing there ("absent"). A whole section
    named is not enough: a placeholder in one of its paragraphs answers for that paragraph only."""
    if r.problem_kind not in ("missing", "insufficient") or not r.evidence:
        return False
    for e in r.evidence:
        pid = e.locator.split(".s")[0]
        if e.quote.strip().lower() != ABSENT or pid not in read.sentences:
            return False
        sids = read.sentence_ids(pid)
        texts = [t for rows in read.sentences.values() for sid, t in rows if sid in sids]
        if not any(TO_COMPLETE.search(t) for t in texts):
            return False
    return True


def check_reason(
    r: DeskReason, read: Reading, frame: Frame, pkg: ExperimentResultPackage
) -> Checked:
    """Code's reading of one of the model's reasons: its kind, its quotes, the record."""
    rtype = reason_type(r.criterion)
    found = [quote_found(e, read) for e in r.evidence]
    c = Checked(
        criterion=r.criterion,
        severity=r.severity,
        issue=r.issue,
        reason_type=rtype,
        problem_kind=r.problem_kind,
        topic=r.topic,
        requirement_id=r.requirement_id,
        evidence=[e.model_dump() for e in r.evidence],
        evidence_checked=found,
        fix_at=r.fix_at,
        confidence=r.confidence,
    )
    c.sections = sorted({s for e in r.evidence if (s := read.section_of(e.locator)) is not None})
    if r.criterion == "scope" and frame.profile.aims_scope is None:
        c.severity, c.evidence_status = "not_checked", "not_assessable"
        return c
    # Without the literature cards the authors add the literature themselves: an editor's call
    # for it is a note, never a return.
    if not frame.cards and r.severity in ("fatal", "flag") and LITERATURE.search(r.issue):
        c.severity, c.downgraded = "note", "cards-missing"
    # What the paper already leaves to the authors is theirs to complete after the writing: a
    # note for the reviewers, never a return.
    if r.severity in ("fatal", "flag") and left_to_authors(r, read):
        c.severity, c.downgraded = "note", "author-placeholder"
    if r.severity in ("ok", "not_checked") or all(found):
        pass
    elif rtype in ("technical", "editorial"):
        # A reason no quote bears out may be made up: it must not cost a whole round.
        c.severity, c.downgraded, c.evidence_status = "note", "unverified-quote", "unverified"
    elif rtype == "scientific":
        # The record is checked without the quotes: a bad quote never silences the concern.
        c.evidence = [e for e, ok in zip(c.evidence, found, strict=True) if ok]
        c.evidence_checked = [True] * len(c.evidence)
    else:
        c.evidence_status = "unverified"
    if r.criterion == "soundness" and r.severity == "flag" and r.topic:
        rc = erp_check(r.topic, pkg, frame)
        c.erp_check, c.erp_fact = rc.check, rc.fact
        if rc.check == "design_ok":
            c.evidence_status = "contradicted"
        elif rc.check == "design_flawed":
            c.evidence_status = "verified"
        elif rc.check == "undecidable":
            c.evidence_status = "not_assessable"
        else:
            c.evidence_status = "not_assessable"
    return c


def record_mismatch(
    c: Checked,
    r: DeskReason,
    read: Reading,
    frame: Frame,
    pkg: ExperimentResultPackage,
    planned: dict[str, dict],
) -> Checked | None:
    """A design concern the record rejects, raised on words the paper does print: the paper says
    otherwise than the record, wherever it says it. Its own reason, verified by the record, routed
    by where the words came from. None when the quotes do not stand in the paper (the concern was
    about words the paper never wrote), or when the editor found model words only unclear: they
    neither state the record wrong nor leave it out."""
    real = [e for e in r.evidence if e.quote.strip().lower() != ABSENT]
    good = [e for e in real if quote_found(e, read)]
    missing = r.problem_kind in ("missing", "insufficient")
    if not missing and not good:
        return None
    if missing and not any(quote_found(e, read) for e in r.evidence):
        return None
    rc = erp_check(r.topic or "", pkg, frame)
    used = good or [e for e in r.evidence if quote_found(e, read)]
    sentences = sorted({sid for e in good for sid in quoted_sentences(e, read)})
    out = Checked(
        criterion="record_mismatch",
        severity="fatal",
        issue=f"The paper says otherwise than the record ({r.topic}): {r.issue}",
        reason_type="scientific",
        problem_kind=r.problem_kind or "incorrect",
        topic=r.topic,
        evidence=[e.model_dump() for e in used] + [{"locator": "record", "quote": rc.fact}],
        evidence_checked=[True] * (len(used) + 1),
        erp_check="design_ok",
        erp_fact=rc.fact,
        sections=sorted({s for e in used if (s := read.section_of(e.locator)) is not None}),
        source="code",
    )
    if sentences and all(read.origins.get(s) == "code" for s in sentences):
        # Words a template wrote that contradict the record: the template is wrong.
        out.severity, out.route, out.kind = "critical", "system", "render_conflict"
        out.fix_at = None
        return out
    carried = {st for s in sentences for st in read.carries.get(s, [])}
    approved = [
        frame.statements[s].approved_text
        for s in carried
        if s in frame.statements and frame.statements[s].approved_text
    ]
    if any(normal(e.quote).strip(" .\"'") in normal(t) for e in good for t in approved):
        out.fix_at = "evaluate"
    elif r.problem_kind == "unclear":
        # A doubt the record settles, on words that state nothing against it: the concern goes
        # to the design checks, the paper is not returned for it.
        return None
    elif not missing:
        out.fix_at = "draft"
    else:
        paragraphs = {
            e.locator.split(".s")[0] for e in r.evidence if read.section_of(e.locator) is not None
        }
        slots = {
            k.split(".")[0]
            for pid in paragraphs
            for s in (planned.get(pid) or {}).get("sentences", [])
            for k in s.get("keys", [])
        }
        out.fix_at = "draft" if slots & set(rc.atoms) else "contracts"
    return out


def correct_fix_at(c: Checked, read: Reading, frame: Frame) -> Checked:
    """Where a fatal reason is fixed, as code reads the place: a model's choice is kept only when
    the place agrees with it. The first rule that matches wins."""
    if not c.fatal or c.source != "model":
        return c
    chosen = c.fix_at
    real = [e for e in c.evidence if e["quote"].strip().lower() != ABSENT]
    hit = sorted({sid for e in real for sid in quoted_sentences(DeskEvidence(**e), read)})
    # Only words the editor quoted can show a claim is wrong; a place that lacks something shows
    # a gap in the plan.
    carried = {st for s in hit for st in read.carries.get(s, [])}
    claims = {
        s
        for s in carried
        if s in frame.statements and frame.statements[s].type in ("conclusion", "implication")
    }
    code = bool(hit) and all(read.origins.get(s) == "code" for s in hit)
    if c.problem_kind == "inconsistent" and code:
        return c  # handled by the record check of two code sentences
    if code:
        fix = "evaluate" if carried else "contracts"
    elif c.criterion in ("contribution", "claims_vs_evidence", "answers_question") and claims:
        fix = "evaluate"
    elif c.problem_kind in ("missing", "insufficient"):
        fix = "contracts"
    elif c.problem_kind in ("incorrect", "unclear", "inconsistent"):
        fix = "draft"
    else:
        fix = chosen or "draft"
    if fix != chosen:
        c.fix_at_corrected, c.fix_at = chosen, fix
    return c


def code_conflict(c: Checked, read: Reading, frame: Frame) -> Checked | None:
    """Two code sentences that disagree. Two record values for one quantity that differ: the
    record contradicts itself, for its owner. Values that agree, printed differently: the
    templates are wrong. Either way the paper contradicts itself, so it cannot be ready; neither
    is the writer's to fix."""
    if c.problem_kind != "inconsistent" or not c.effective:
        return None
    real = [DeskEvidence(**e) for e in c.evidence if e["quote"].strip().lower() != ABSENT]
    hit = [quoted_sentences(e, read) for e in real]
    flat = [s for group in hit for s in group]
    if len(hit) < 2 or not flat or not all(read.origins.get(s) == "code" for s in flat):
        return None
    sides = [{k for s in group for k in read.keys.get(s, [])} for group in hit]
    ledger = frame.ledger
    labels = [{ledger[k].label: ledger[k].value for k in side if k in ledger} for side in sides]
    clash = [
        label
        for label, value in labels[0].items()
        if any(label in other and other[label] != value for other in labels[1:])
    ]
    out = Checked(
        criterion=c.criterion,
        severity="critical",
        issue=c.issue,
        reason_type=c.reason_type,
        problem_kind="inconsistent",
        evidence=c.evidence,
        evidence_checked=c.evidence_checked,
        sections=c.sections,
        source="code",
    )
    if clash:
        out.kind, out.route = "source_data_conflict", "author"
        out.issue += (
            f" (two record values for {', '.join(clash)} differ; the record must settle it)"
        )
    else:
        out.kind, out.route = "render_conflict", "system"
        out.issue += " (the record values agree; two templates print them differently)"
    return out


def earliest(reasons: list[Checked]) -> str | None:
    fixes = [r.fix_at for r in reasons if r.fix_at in FIX_ORDER]
    return min(fixes, key=FIX_ORDER.index) if fixes else None


def redo_of(reasons: list[Checked]) -> tuple[list[str], bool]:
    """The sections a send back writes again, and whether the title and abstract are among them."""
    sections = sorted({s for r in reasons for s in r.sections})
    front = any(e["locator"] in ("title", "abstract") for r in reasons for e in r.evidence)
    return sections, front or not sections


# ---------- the letter ----------
def letter_markdown(rounds: list[dict]) -> str:
    """The editor's letter, as a person reads it: each round's decision, its reasons by kind with
    their evidence, the design checks with the record's facts, and the journal fit."""
    lines = ["# Editor's letter", ""]
    for r in rounds:
        lines += [f"## Round {r['round']}: {r['outcome'].replace('_', ' ')}", ""]
        if r.get("diagnostic"):
            lines += [
                "**Diagnostic review: sent to reviewers without an editor's approval.**",
                "",
            ]
        if r["outcome"] == "skipped":
            lines += ["The desk screen is turned off for this run.", ""]
            continue
        lines += [r.get("summary") or "", ""]
        fatal = [
            x
            for x in r["reasons"]
            if x["severity"] == "fatal" and x["evidence_status"] == "verified"
        ]
        if fatal:
            lines += [f"### Reasons to return ({len(fatal)})", ""]
            for kind in ("technical", "editorial", "scientific", "integrity", "journal"):
                own = [x for x in fatal if x["reason_type"] == kind]
                for x in own:
                    lines.append(
                        f"- **{kind}**, {x['criterion']}: {x['issue']}"
                        + (f" Fix at: {x['fix_at']}." if x.get("fix_at") else "")
                    )
                    for e in x.get("evidence", []):
                        lines.append(f"  - {e['locator']}: “{e['quote']}”")
            lines.append("")
        held = [x for x in r["reasons"] if x["severity"] == "critical"]
        if held:
            lines += ["### The paper contradicts itself (not the writer's to fix)", ""]
            lines += [f"- {x['issue']} ({x.get('kind')}, for {x.get('route')})" for x in held]
            lines.append("")
        unverified = [x for x in r["reasons"] if x["evidence_status"] == "unverified"]
        if unverified:
            lines += [
                "### Unverified concerns (not verified)",
                "",
                "No quote bears these out yet. They are not shown as faults; the researcher "
                "confirms or dismisses each one at sign-off.",
                "",
            ]
            lines += [f"- {x['criterion']}: {x['issue']}" for x in unverified]
            lines.append("")
        # The editor's design concerns as the record answers them; a mismatch code made from one
        # is listed with the reasons to return.
        design = [
            x for x in r["reasons"] if x.get("erp_check") and x["criterion"] != "record_mismatch"
        ]
        if design or r.get("essential"):
            lines += ["### Design checks", ""]
            lines += [
                f"- {x['topic']}: {x['erp_check']}; {x['erp_fact']}. {x['issue']}" for x in design
            ]
            lines += [f"- essential: {g}" for g in r.get("essential", [])]
            lines.append("")
        notes = [
            x
            for x in r["reasons"]
            if x["severity"] in ("note", "flag")
            and x["evidence_status"] != "unverified"
            and not x.get("erp_check")
        ]
        if notes:
            lines += ["### Notes for the reviewers", ""]
            lines += [f"- {x['criterion']}: {x['issue']}" for x in notes]
            lines.append("")
        journal = r.get("journal") or {}
        lines += ["### Journal fit", "", journal.get("scope_line", ""), ""]
        checklist = r.get("checklist")
        if checklist:
            lines += ["### Reporting checklist", "", checklist, ""]
        for q in r.get("questions", []):
            lines.append(f"- Asked: {q['question']} Answer: {q['answer']} (by {q['by']}).")
        if r.get("questions"):
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def summary_of(outcome: str, fatal: int, notes: int, target: str | None) -> str:
    if outcome == "return":
        return f"Editor returned the manuscript: {fatal} fatal reason{'s' if fatal != 1 else ''}"
    if outcome == "stopped_design":
        return "Editor stopped review: design question for the experiment owner"
    if outcome == "stopped_record":
        return "Editor stopped review: the record lacks what reviewers need to judge the method"
    if outcome == "stopped_journal":
        return "Editor stopped review: the paper falls outside the journal's scope"
    if outcome == "stopped_fatal":
        return f"Editor stopped review: {fatal} fatal reason{'s' if fatal != 1 else ''} still open"
    if outcome == "send_with_open_fatal":
        return f"Editor sent the manuscript to review with {fatal} open fatal reasons"
    if outcome == "skipped":
        return "Desk screen skipped"
    return f"Editor sent the manuscript to review with {notes} note{'s' if notes != 1 else ''}"


# ---------- what the rest of the run reads of the desk ----------
def held_back(state: dict | None) -> tuple[str, list[str]] | None:
    """Who acts and why, when the editor held the paper back or sent it without an editor's
    approval; None when the editor sent it, or never read it."""
    hold = (state or {}).get("hold")
    return (hold["owner"], list(hold["problems"])) if hold else None


def open_items(state: dict | None) -> dict[str, list[str]]:
    """What the letter leaves for people after the run: concerns to confirm or dismiss, and facts
    for the record's owner."""
    state = state or {}
    return {
        "concerns": list(state.get("concerns", [])),
        "record": list(state.get("record_owner", [])),
    }


# ---------- what a send back reruns ----------
def redo(feedback: Feedback, ctx: RunContext) -> dict | None:
    """The send back the stages now rerun for, None when there is none."""
    state = feedback.load(ctx, STATE) or {}
    return state.get("redo") if state.get("snapshot") else None


def kept_section(feedback: Feedback, ctx: RunContext, section_id: str) -> tuple[dict, Any] | None:
    """The section as it was before the send back, when the editor did not name it; None when
    it is written again."""
    r = redo(feedback, ctx)
    if r is None or r["all"] or section_id in r["sections"]:
        return None
    snap = (feedback.load(ctx, STATE) or {})["snapshot"]
    if section_id not in snap["sections"]:
        return None
    return snap["sections"][section_id], snap.get("wording")


def kept_plan(feedback: Feedback, ctx: RunContext, section_id: str) -> list[dict] | None:
    """The section's paragraph plan as it was, when the send back is to the plan and the editor
    did not name the section; None when it is planned again."""
    r = redo(feedback, ctx)
    if r is None or r["target"] != "contracts" or section_id in r["sections"]:
        return None
    snap = (feedback.load(ctx, STATE) or {})["snapshot"]
    own = [p for p in snap["paragraphs"] if p["section_id"] == section_id]
    return own or None


def editor_comments(
    feedback: Feedback, ctx: RunContext, section_id: str | None = None
) -> list[str]:
    """What the editor sent the paper back for: all of it, or what points into one section."""
    r = redo(feedback, ctx)
    if r is None:
        return []
    return [
        c.get("line") or f"{c['criterion']}: {c['issue']}"
        for c in r["comments"]
        if section_id is None or section_id in c.get("sections", []) or not c.get("sections")
    ]
