"""S03 Scientific Axis-4 Labelling: every scientific statement with its type and epistemic
status, linked into a lifecycle (gap, question, hypothesis, finding, conclusion, implication) that
limitations bound. Code seeds what the package fixes; the Statement Scientist words them and adds
the rest; code blocks what the claim ceiling forbids."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal

from logos_contract.artifacts.experiment_result import WITHDRAWN
from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing import studies
from logos_writing.argument import Statement, StatementType, Status
from logos_writing.citing import Studies
from logos_writing.craft import NEAR_REPEAT, content_words
from logos_writing.evidence import (
    COMPARED,
    EXPLORED,
    EXPLORED_ADDED,
    EXPLORED_WHY,
    RECORD_WORDED,
    Evidence,
    ceiling_of_package,
    said_by_flag,
    treatment_means,
)
from logos_writing.feedback import Feedback
from logos_writing.frame import BOUNDING
from logos_writing.journal import REASONS_BACKGROUND
from logos_writing.paper import (
    STILL_OPEN,
    Frame,
    direction_problems,
    exploratory_keys,
    foreign_verdict_problems,
    own_words,
    records_told,
    shared_verdict_problems,
    source_spans,
    source_statement_problems,
    typed_verdict_problems,
    untested_use_problems,
)
from logos_writing.parallel import Ahead, side_by_side
from logos_writing.prompts import SOURCE_CHECK, STATEMENTS
from logos_writing.steps.common import (
    DATA_REPORT,
    DECISIONS,
    LIFECYCLE,
    RECORD_PROSE,
    ask,
    brief,
    case_of,
    ceiling_of,
    frame_of,
    ledger_lines,
    prior_keys,
    running,
    sources_brief,
    stage_event,
)
from logos_writing.steps.common import (
    STATEMENTS as REGISTRY,
)
from logos_writing.steps.record import record_prose
from logos_writing.steps.threats import threats_read
from logos_writing.story import deferred_gap
from logos_writing.structure import IMPLICATION_LAST, left_open
from logos_writing.style import CAUSAL, places, plain, setting_nouns, split_sentences
from logos_writing.synthesis import SETS_BESIDE, comparable_results, untested_measures
from logos_writing.threat_reading import (
    bank_feedback,
    limitation_text,
    standard_items,
    statement_id,
    stating,
    unchecked,
)
from logos_writing.threat_reading import checklist_items as threat_checklist
from logos_writing.threat_reading import unchecked as unchecked_threats
from logos_writing.tokens import TOKEN, UNRESOLVED, render, token_keys
from logos_writing.verbalize import _join as listed

GATE = "lock_claims"
NEW_PREFIX = {
    "gap": "GAP",
    "background": "BG",
    "conclusion": "C",
    "implication": "IMP",
    "limitation": "LIM",
    "comparison": "CMP",
}
#: A finding's status from its hypothesis's verdict. An equivalence the rule shows is the claim
#: holding (supported; the verdict's own word, "equivalent", is what the paper says); a trivial
#: effect is a real one below the minimum that matters, so the claim of a gain is not shown.
STATUS_OF = {
    "supported": "supported",
    "equivalent": "supported",
    "not_shown": "inconclusive",
    "trivial": "inconclusive",
    "open": "inconclusive",
    "contradicted": "contradicted",
}


def exploratory_claim_problems(sid: str, statements: dict, explored: set[str]) -> list[str]:
    """A conclusion or an implication rests on a confirmatory result: one whose every value, down
    the statements it is drawn from, is of an exploratory analysis (added after the lock, or
    marked exploratory) raises a claim no locked analysis tested."""
    from logos_writing.argument import rested_on

    keys, _ = rested_on(statements, [sid])
    results = {k for k in keys if not k.endswith(".verdict")}
    if not results or not results <= explored:
        return []
    return [
        "it rests only on exploratory analyses ("
        + ", ".join(sorted(results))
        + "), which raise no claim: report them as an exploratory note in the Results, and draw "
        "the conclusions from the confirmatory findings"
    ]


#: The way a threat that applies with no full check is followed up, as the researcher decides.
CHECK_WAYS = ("future_work", "request")


def check_requests(ctx: RunContext, table: list[dict], pkg=None) -> list[dict]:
    """For each threat that applies and no check of the record tests fully, whether to ask the
    experiment design for the check its mitigation names: a check planned after the results were
    seen, so it is recorded with the outcome accessed, is exploratory, and raises no claim. Only
    the researcher may ask for it (a guided run); otherwise it is the paper's next step."""
    from logos_engine import StepError

    from logos_writing.steps.common import research_decision

    primary = {
        h.hypothesis_id
        for h in (pkg.protocol.specification.hypotheses if pkg is not None else [])
        if h.priority == "primary"
    }
    out = []
    for t in unchecked(table):
        if not (t.get("mitigation") or "").strip():
            continue
        # A threat at the root of the design: approved in the bank, applying, checked by nothing,
        # and bearing on a primary hypothesis. Sending the study back is the researcher's to
        # choose, as for a question the plan does not answer.
        root = (
            t.get("status") == "approved"
            and t["coverage"] == "none"
            and (not t.get("bears_on") or bool(set(t["bears_on"]) & primary))
        )
        decided = research_decision(
            ctx,
            f"D-check-{t['threat']}",
            f"The threat '{t['name']}' applies ({t['ground']}) and no check of the record "
            "tests it fully. Ask the experiment design for the check its mitigation names?",
            [
                AskOption(
                    id="future_work",
                    label="State it as a limitation, with the check as the next step",
                    description="The Limitations name the check as what would resolve it; "
                    "no analysis is added",
                    source_refs=[t["threat"], *t.get("refs", [])],
                ),
                AskOption(
                    id="request",
                    label=f"Ask the experiment design for the check: {t['mitigation']}",
                    description="The request is recorded with the outcome already seen; the "
                    "check is exploratory and raises no claim of this paper",
                    source_refs=[t["threat"], *t.get("refs", [])],
                ),
                *(
                    [
                        AskOption(
                            id="send_back",
                            label="Send the study back to the experiment design to plan for "
                            "the threat before the paper is written",
                            description="Writing stops here; the design plans how to rule "
                            "the threat out, locks it, and the study runs again",
                            source_refs=[t["threat"], *t.get("refs", [])],
                        )
                    ]
                    if root
                    else []
                ),
            ],
            "future_work",
            "a check chosen after the results were seen is exploratory; asking for one, or "
            "sending the study back, is the researcher's to decide",
            researchers_own=root,
        )
        out.append(decided)
        if decided["answer"] == "send_back":
            raise StepError(
                "SEND_BACK_TO_DESIGN",
                f"The researcher sent the study back: the threat '{t['name']}' applies, no check "
                "of the record tests it, and it bears on a primary hypothesis. Send the run back "
                "to the experiment design to plan for it, then write the paper.",
            )
    return out


def check_amendments(taken: list[dict], table: list[dict]) -> list[dict]:
    """The checks the researcher asked the experiment design for, as amendment requests: each
    planned after the outcome was seen, exploratory, and raising no claim."""
    by = {f"D-check-{t['threat']}": t for t in table}
    return [
        {
            "threat": by[d["stop"]]["threat"],
            "check": by[d["stop"]].get("mitigation"),
            "why": d.get("why", ""),
            "requested_by": d.get("by"),
            "outcome_accessed": True,
            "analysis_class": "exploratory",
            "raises_claim": False,
        }
        for d in taken
        if d.get("stop") in by and d.get("answer") == "request"
    ]


def wider(extra: tuple[str, ...] = ()) -> re.Pattern[str]:
    """A claim about other sites or everyone, which one site cannot carry; ``extra``: the setting
    nouns the record states (``style.setting_nouns``)."""
    return re.compile(
        rf"\b(other|any|all|every)\s+({places(extra)})\b|\bgenerali[sz](e|es|ed|ation)\b",
        re.I,
    )


WIDER = wider()


#: The study's own setting, as the researchers' case states it: the statement the paper opens on.
CASE_BACKGROUND = "BG-case"
#: How much of the case's own words the setting keeps: it says the case's situation, not another.
CASE_KEPT = 0.3


def reanchored(registry: dict[str, Statement]) -> dict[str, Statement]:
    """Each implication drawn from the conclusions the paper keeps. One linked only to a blocked
    conclusion (a claim beyond the record's one site) would be labelled out with it, and the
    Discussion and the Conclusion would lose the point they end on; what the study can conclude
    is what any use of it follows from, so it is linked to the conclusions that stand instead."""
    kept = [
        s.statement_id
        for s in registry.values()
        if s.type == "conclusion" and s.status != "blocked"
    ]
    out = dict(registry)
    for sid, s in registry.items():
        if s.type != "implication" or s.status == "blocked":
            continue
        links = [x for x in s.links_from if x in registry and registry[x].status != "blocked"]
        if not any(registry[x].type == "conclusion" for x in links):
            links = [*links, *(c for c in kept if c not in links)]
        if links != s.links_from:
            out[sid] = s.model_copy(update={"links_from": links})
    return out


#: How many prior studies the paper reviews before what they show together is a statement of its
#: own: with fewer, each is said on its own.
REVIEWED_TOGETHER = 3


#: A background that sets one study's finding beside another's lists them, whatever it cites:
#: "One study reported …, while another reported …" (v128), joined by "whereas" or a semicolon.
LISTED = re.compile(
    r"\b(?:one|a first|the first)\s+(?:study|paper|report|analysis)\b.*\b(?:another|the other|"
    r"a second|the second)\b|\b(?:while|whereas)\b|;",
    re.I,
)


def reviewed_together_problems(statements, reviewed: list[str]) -> list[str]:
    """What the reviewed studies show together is a background statement, locked with the claims:
    the Introduction's sentence on them all rests on it. Without one, every sentence that said
    how they stand together was taken by the verifier for a claim nothing supports and dropped,
    and the paragraph was left a list of studies. ``reviewed``: the keys of the readable prior
    studies."""
    if len(reviewed) < REVIEWED_TOGETHER:
        return []
    together = [
        s
        for s in statements
        if s.type == "background"
        and s.status != "blocked"
        and len(set(s.sources) & set(reviewed)) > 1
    ]
    if together and not all(LISTED.search(getattr(s, "text", "") or "") for s in together):
        return []
    if together:
        return [
            f"statement {together[0].statement_id}: it sets the studies' findings side by side "
            "(“one study reported …, while another …”), a list in one sentence; say in one claim "
            "what the studies share, about them all (what each found that the others found "
            "too, or what none of them reports), citing each"
        ]
    return [
        "add one background statement (BG…) that says how the reviewed studies stand together on "
        "the paper's question (what they measured or studied, and what none of them reports), "
        "citing at least two of them, each resting on a sentence of its own (spans)"
    ]


def case_background(case) -> Statement | None:
    """The situation the study serves, from the researchers' own case: who decides what, and
    when (its context), and the decision the answer informs (its intent). It is the opening of
    the paper's story (Schimel, Writing Science, 4.3: the opening names the problem and its
    characters), a fact of the study's own case that cites no source; the writer words it."""
    context, intent = ((x or "").strip() for x in (case.context, case.intent.text))
    # A case whose context already states its intent says it once.
    said = context if intent in context else " ".join(x for x in (context, intent) if x)
    if not said:
        return None
    return Statement(
        statement_id=CASE_BACKGROUND, type="background", status="established", text=said
    )


def case_background_problems(text: str, case_text: str, others: dict[str, str]) -> list[str]:
    """The study's own setting is one sentence, a fact of its case: it reports no prior work
    and keeps the case's own words; no other background that cites no source says it again.
    ``others``: each new background that cites no source, with its words."""
    where = f"statement {CASE_BACKGROUND}"
    out = []
    if len(split_sentences(text)) > 1:
        out.append(
            f"{where}: word the study's setting in one sentence: who decides what, and when, and "
            "the decision the study serves"
        )
    out += [
        f"{where}: {p}" for p in source_statement_problems("background", text, [], [], {}, set())
    ]
    case = own_words(case_text)
    if case and len(case & own_words(text)) < CASE_KEPT * len(case):
        out.append(
            f"{where}: say the setting the case states, in its words (who decides what, when, "
            "and the decision the study serves)"
        )
    mine = content_words(text)
    for sid, other in others.items():
        theirs = content_words(other)
        if mine and theirs and len(mine & theirs) >= NEAR_REPEAT * min(len(mine), len(theirs)):
            out.append(
                f"statement {sid}: it says the study's own setting again, which {CASE_BACKGROUND} "
                "states; a new background reports what prior studies or the data's own source "
                "report, and cites it"
            )
    return out


def recorded_reasoning(pkg) -> dict[str, dict[str, str]]:
    """The reasoning each hypothesis was stated from, as recorded with it before the run."""
    return {
        h.hypothesis_id: held
        for h in pkg.protocol.specification.hypotheses
        if (held := {k: v for k in ("mechanism", "theory") if (v := (h.model_extra or {}).get(k))})
    }


def reasons_background(pkg) -> Statement | None:
    """Why the study expected what its hypotheses state, when a tested one records a theory. The
    first paper on three studies said that a constant would undo the class weights and never why
    it should, which its reviewer asked for, while the record held the reasoning."""
    tested = [h for h in pkg.protocol.specification.hypotheses if h.status == "planned"]
    if not any((h.model_extra or {}).get("theory") for h in tested):
        return None
    return Statement(statement_id=REASONS_BACKGROUND, type="background", status="established")


def reasons_background_problems(text: str) -> list[str]:
    """The reasoning is the study's own, recorded before the run: no result of it, no work of
    others."""
    where = f"statement {REASONS_BACKGROUND}"
    out = [
        f"{where}: {p}" for p in source_statement_problems("background", text, [], [], {}, set())
    ]
    if token_keys(text):
        out.append(
            f"{where}: it is what was expected before the run, so it prints no value of the study"
        )
    return out


def deferred_text(hypothesis_id: str, reason: str, statement: str = "") -> str:
    """A deferred hypothesis with why, its verdict printed from its mark as in every text a
    writer copies; a reason that opens with the verdict word goes on from the mark ("… was
    {{H5.verdict}} in the plan"). The hypothesis is named by what it says ("The hypothesis that
    … was {{H5.verdict}}"), which a reader follows wherever the sentence is copied; the Methods
    introduce its label too, with why it was put off."""
    said = statement.strip().rstrip(".")
    head = said.split(" ", 1)[0]
    if head and not (len(head) > 1 and head[1].isupper()):
        said = said[:1].lower() + said[1:]
    subject = f"The hypothesis that {said}" if said else "A planned hypothesis"
    mark = f"{subject} was {{{{{hypothesis_id}.verdict}}}}"
    rest = re.sub(r"^\s*deferred\b\s*", "", reason, flags=re.I)
    if rest != reason:
        return f"{mark} {rest}".rstrip()
    return f"{mark}: {reason}" if reason else mark


def model_means(evidence: Evidence) -> list[str]:
    """The ledger keys of each treatment's mean of the primary metric (the metric of the first
    confirmatory analysis), in the order of the treatments."""
    spec = evidence.pkg.protocol.specification
    metric = next((a.metric_id for a in spec.analyses if a.analysis_class == "confirmatory"), None)
    if metric is None:
        return []
    out = []
    for t in spec.treatments:
        own = re.compile(rf"(^|[-_.]){re.escape(t.treatment_id)}[-_.]{re.escape(metric)}($|[-_.])")
        key = next(
            (
                d.descriptive_id
                for d in evidence.pkg.results.descriptives
                if own.search(d.descriptive_id) and d.descriptive_id in evidence.ledger
            ),
            None,
        )
        if key:
            out.append(key)
    return out


#: Seeds whose text code writes from figures it computed.
WORDED_BY_CODE = ("N-ceiling", "LIM-ceiling", "LIM-near-ceiling")
#: Each threat the bank ties to the study, as read against the record.
THREAT_TABLE = "ThreatTable.json"


def ceiling_statements(evidence: Evidence, left_out: Iterable[str] = ()) -> list[Statement]:
    """What the ceiling means for the results, in figures code computes: how much of it the best
    compared treatment reaches and the room left above it, which bounds any gain a model could
    show over that treatment. A comparison against that treatment is bounded the same way."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ceiling = ceiling_of_package(pkg)
    if ceiling is None or ceiling.metric_id is None:
        return []
    metric = running(next(m.name for m in spec.metrics if m.metric_id == ceiling.metric_id))
    roles = {t.treatment_id: t.role for t in spec.treatments}
    means = treatment_means(pkg, ceiling.metric_id)
    compared = {t: d for t, d in means.items() if roles.get(t) in COMPARED}
    if not compared:
        return []
    top = max(compared, key=lambda t: compared[t].value)
    mean = compared[top].descriptive_id
    keys = ["ceiling", f"{mean}.of-ceiling", f"{mean}.room"]
    text = (
        f"{top} reached {{{{{mean}.of-ceiling|pct}}}} of the highest {metric} the data allow "
        f"as the experiment computed it ({{{{ceiling}}}}), so no model's mean could pass its mean "
        f"by more than {{{{{mean}.room}}}}"
    )
    base = next(
        (
            c.control_treatment_id
            for c in pkg.results.comparisons
            if c.role == "primary"
            and c.target_treatment_id == top
            and c.control_treatment_id in means
        ),
        None,
    )
    if base:
        room = f"{means[base].descriptive_id}.room"
        keys.append(room)
        text += f"; {base} lay {{{{{room}}}}} below the ceiling"
    out = [
        Statement(
            statement_id="N-ceiling",
            type="note",
            status="established",
            text=text + ".",
            keys=[k for k in keys if k in evidence.ledger],
        )
    ]
    bounded = [
        c
        for c in pkg.results.comparisons
        if c.role == "primary"
        and c.control_treatment_id == top
        and c.metric_id == ceiling.metric_id
        and c.analysis_id not in left_out
    ]
    if bounded:
        names = ", ".join(f"{c.label} ({c.comparison_id})" for c in bounded)
        out.append(
            Statement(
                statement_id="LIM-ceiling",
                type="limitation",
                status="bounded",
                # The bound holds for the mean over the splits; an interval that resamples
                # students may pass it, since the number of dropouts changes with the resample.
                text=f"The ceiling leaves {{{{{mean}.room}}}} above the mean of {top}, so the mean "
                f"gain of {names} over the splits could not exceed that amount, whatever the "
                "models.",
                keys=[f"{mean}.room"],
                analysis_ids=[c.analysis_id for c in bounded],
            )
        )
    # A result this close to the most the data allow asks what brings it there; when no analysis
    # of the record looks at which inputs the model relies on, the paper says that it is not
    # shown, rather than leave the reader to take it as understood, and what would show it: the
    # next inquiry, never a mechanism the record does not hold (an external review of v126 asked
    # for the ablation as the next step, not as an explanation).
    share = evidence.ledger.get(f"{mean}.of-ceiling")
    looked = any(
        INPUTS_LOOKED_AT.search(f"{a.analysis_id} {getattr(a, 'estimand', '') or ''}")
        for a in [*spec.analyses, *pkg.results.added_analyses]
    )
    if share is not None and share.value >= NEAR_CEILING and not looked:
        out.append(
            Statement(
                statement_id="LIM-near-ceiling",
                type="limitation",
                status="bounded",
                text=f"{top} came within {{{{{mean}.room}}}} of the highest {metric} the data "
                "allow, and no analysis of the study looked at which single inputs bring it this "
                "close, so what drives that result within its inputs is not shown; leaving out "
                "each input in turn would show it.",
                keys=[f"{mean}.room"],
            )
        )
    return out


#: How much of the ceiling a mean reaches before what brings it there needs saying.
NEAR_CEILING = 0.95
#: An analysis that looks at which inputs a model relies on.
INPUTS_LOOKED_AT = re.compile(
    r"\b(?:importance|ablation|ablated|contribution|attribution|shap|permutation|without the|"
    r"leave-one-out|removing|removed)\b",
    re.I,
)


def scope_sentence(pkg, explored: bool, reading: dict | None = None) -> str:
    """What the paper answers of a question that asks a kind of claim no confirmatory analysis
    answers (``reading``: the question read against the bank's claim types): what the locked
    analyses estimate, and that the part of the question asking that kind, in the question's own
    words, is answered only by exploratory analyses added after the lock, or not at all. No
    value: the Introduction names results, the Results report them."""
    from logos_writing.question_reading import open_parts

    estimands = list(
        dict.fromkeys(a.estimand for a in pkg.analyses() if a.analysis_class == "confirmatory")
    )
    asked = open_parts(reading) or "the rest of it"
    text = "This study answers the question through " + "; ".join(estimands) + ", which the "
    text += f"locked analyses estimate; it does not answer by a confirmatory analysis {asked}"
    if explored:
        return text + (
            ": analyses added after the lock address that, and so are exploratory and reported "
            "as such."
        )
    return text + ", which the study leaves unanswered."


#: How many estimates of each analysis a note on several of them names.
NOTED = 2


def seed(evidence: Evidence, left_out: list[str]) -> list[Statement]:
    """The statements the package fixes, with their keys and obligations."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ob = {o.obligation_id: o for o in evidence.obligations}
    out = [
        Statement(statement_id="Q1", type="question", status="approved", text=spec.question),
        Statement(
            statement_id="O1",
            type="objective",
            status="approved",
            text=spec.objective,
            links_from=["Q1"],
        ),
    ]
    # The question as asked stays the question; when the locked analyses answer only part of it,
    # the Introduction says which part the paper answers and which it does not, beside it.
    scope = ob.get("question-scope")
    if scope is not None:
        out.append(
            Statement(
                statement_id="O-scope",
                type="objective",
                status="approved",
                text=scope_sentence(pkg, bool(scope.requires), evidence.question),
                links_from=["Q1"],
            )
        )
    findings = 0
    for j in evidence.judgements:
        h = next(x for x in spec.hypotheses if x.hypothesis_id == j.hypothesis_id)
        out.append(
            Statement(
                statement_id=h.hypothesis_id,
                type="hypothesis",
                status="deferred" if j.verdict == "deferred" else "tested",
                text=h.statement,
                keys=[f"{h.hypothesis_id}.verdict"],
                links_from=["Q1"],
                hypothesis_id=h.hypothesis_id,
            )
        )
        if j.verdict == "deferred":
            # A hypothesis put off is reported once, where the Methods says why (code writes it,
            # with its verdict mark), and asked again in the Conclusion as research left open: no
            # Limitations paragraph tells the reader again what it was and why it waited.
            continue
        if j.verdict == "untested":
            continue
        findings += 1
        o = ob.get(f"report-{h.hypothesis_id}")
        keys = [k for group in (o.requires if o else []) for k in group[:1]]
        # The parts a difference is taken between (the gain below and above a median): the
        # finding is read through them, which way each went, so it keeps their keys.
        keys += [
            c.comparison_id
            for c in pkg.results.comparisons
            if c.analysis_id in j.analysis_ids
            and c.role == "component"
            and c.comparison_id in evidence.ledger
            and c.comparison_id not in keys
        ]
        # what the models gain over a constant, beside an equivalence whose margin is wider
        beside = ob.get(f"skill-{h.hypothesis_id}")
        keys += [k for group in (beside.requires if beside else []) for k in group]
        out.append(
            Statement(
                statement_id=f"F{findings}",
                type="finding",
                status=STATUS_OF[j.verdict],
                keys=keys,
                links_from=[h.hypothesis_id],
                hypothesis_id=h.hypothesis_id,
                analysis_ids=j.analysis_ids,
                obligations=[x.obligation_id for x in (o, beside) if x is not None],
            )
        )
    out += ceiling_statements(evidence, left_out)
    means = model_means(evidence)
    if len(means) > 1:
        # What the first table shows: the overview of Results needs a statement to open with.
        out.append(
            Statement(statement_id="N-models", type="note", status="established", keys=means)
        )
    # The robustness checks of each planned analysis: Results reports them after the planned
    # results, with what the check is for. Those of the analyses every recheck of which the locked
    # rule reads as the analysis itself are one point, said once for all of them: a note for each
    # had three sentences say it alike, each refused for the words of the last, and the reader of
    # the whole paper ask for two of them to go while the plan held them (COIL run 7).
    checked = {
        a.analysis_id: [
            c.comparison_id
            for c in pkg.results.comparisons
            if c.analysis_id == a.analysis_id and c.role == "robustness"
        ]
        for a in pkg.analyses()
        if a.analysis_class != "exploratory" and a.analysis_id not in left_out
    }
    checked = {a: keys for a, keys in checked.items() if keys}
    kept = [a for a in checked if rechecks_kept(pkg, a)]
    for a in checked:
        together = kept if len(kept) > 1 and a in kept else [a]
        if a != together[0]:
            continue
        out.append(
            Statement(
                statement_id=RECHECKS_TOGETHER if len(together) > 1 else f"R-{a}",
                type="note",
                status="established",
                text=rechecks_read(pkg, *together),
                keys=[k for x in together for k in checked[x]],
                analysis_ids=together,
                obligations=[
                    f"check-{c.check_id}"
                    for x in together
                    for c in pkg.results.checks
                    if c.analysis_id == x and f"check-{c.check_id}" in ob
                ],
            )
        )
    told: list[tuple[Any, list[str]]] = []
    for a in pkg.analyses():
        if a.analysis_class != "exploratory" or a.analysis_id in left_out:
            continue
        keys = [c.comparison_id for c in pkg.results.comparisons if c.analysis_id == a.analysis_id]
        keys += [
            d.descriptive_id for d in pkg.results.descriptives if d.analysis_id == a.analysis_id
        ]
        # an analysis with no result (its code stopped, or it was withdrawn): the Methods say
        # what it was and why it has none; no note in the Results is planned around it (I05
        # v3: the plan opened a Results paragraph on a withdrawn analysis, twice)
        if keys:
            told.append((a, keys))
    # Of several studies, a note for each question their plans held beside the hypotheses, the
    # studies side by side, then what they explored that adds to the tests; the supplementary
    # tables hold it all.
    if studies.several(pkg):
        for mine in studies.same_question([a for a, _ in told if a.secondary]):
            ids = [a.analysis_id for a in mine]
            out.append(
                Statement(
                    statement_id=f"N-{ids[0]}",
                    type="note",
                    status="established",
                    # what bears on the hypotheses of each; the supplementary tables hold it all
                    keys=[k for a in mine for k in studies.told_of(pkg, a, NOTED)],
                    analysis_ids=ids,
                    obligations=[x for i in ids if (x := f"secondary-{i}") in ob],
                )
            )
        out += explored_note(pkg, ob, left_out)
        out += explored_why_note(pkg, ob, left_out)
    for a, keys in told if not studies.several(pkg) else ():
        out.append(
            Statement(
                statement_id=f"N-{a.analysis_id}",
                type="note",
                # one locked with the plan is reported with the planned checks, before what was
                # explored, and is not marked exploratory
                status="established" if a.secondary else "exploratory",
                # one locked with the plan is reported whatever it shows, so all it found may be
                # said (COIL's P1 holds 19 values, and the twelfth ended before its calibration)
                keys=keys if a.secondary else keys[:12],
                analysis_ids=[a.analysis_id],
                obligations=[f"added-{a.analysis_id}"] if f"added-{a.analysis_id}" in ob else [],
            )
        )
    for c in pkg.results.checks:
        if c.status == "met":
            out.append(
                Statement(
                    statement_id=f"AS-{c.check_id}",
                    type="assumption",
                    status="assumed",
                    text=c.assumption,
                    analysis_ids=[c.analysis_id],
                )
            )
        elif c.status == "violated":
            o = ob.get(f"check-{c.check_id}")
            out.append(
                Statement(
                    statement_id=f"LIM-{c.check_id}",
                    type="limitation",
                    status="bounded",
                    keys=[k for group in (o.requires if o else []) for k in group[:1]],
                    analysis_ids=[c.analysis_id],
                    obligations=[o.obligation_id] if o else [],
                )
            )
    for d in pkg.protocol.deviations:
        # analyses set aside and never reported limit no claim (I16: "other post-reading work
        # included withdrawn interface probes" in the Limitations)
        if d.ran == WITHDRAWN:
            continue
        o = ob.get(f"deviation-{d.deviation_id}")
        out.append(
            Statement(
                statement_id=f"LIM-{d.deviation_id}",
                type="limitation",
                status="bounded",
                keys=[k for group in (o.requires if o else []) for k in group[:4]],
                obligations=[o.obligation_id] if o else [],
            )
        )
    # a condition that repeats a flag is that flag's statement: one limit, stated once
    twice = said_by_flag(pkg, evidence.obligations)
    for alike in studies.kin_flags(pkg):
        ids = [f.flag_id for f in alike]
        mine = [o for i in ids if (o := ob.get(f"flag-{i}")) is not None]
        out.append(
            Statement(
                statement_id=f"LIM-{ids[0]}",
                type="limitation",
                status="bounded",
                keys=[k for o in mine for group in o.requires for k in group[:2]],
                obligations=[o.obligation_id for o in mine]
                + [x for x, flag in twice.items() if flag in ids],
            )
        )
    for o in evidence.obligations:
        if o.obligation_id not in twice and o.kind in (
            "condition",
            "missing_item",
            "failure",
            "overlap",
            "withheld_claim",
            "question_scope",
        ):
            out.append(
                Statement(
                    statement_id=f"LIM-{o.obligation_id}",
                    type="limitation",
                    status="bounded",
                    text=o.what,
                    keys=list(dict.fromkeys(k for k, _ in token_keys(o.what))),
                    obligations=[o.obligation_id],
                )
            )
    return out


def explored_note(pkg, ob: dict, left_out: set[str]) -> list[Statement]:
    """The one note on what several studies explored: the results its two obligations name."""
    first = [c for c in studies.repeats_apart(pkg) if c.analysis_id not in left_out]
    beside = [c for c in studies.beside_tests(pkg) if c.analysis_id not in left_out]
    added = [(a, held) for a, held in studies.added_on_sealed(pkg) if a.analysis_id not in left_out]
    if not (first or beside or added):
        return []
    return [
        Statement(
            statement_id="N-explored",
            type="note",
            status="exploratory",
            keys=[
                *(c.comparison_id for c in (*first, *beside)),
                *(held[0].descriptive_id for _, held in added),
            ],
            analysis_ids=list(
                dict.fromkeys(
                    [
                        *(c.analysis_id for c in (*first, *beside)),
                        *(a.analysis_id for a, _ in added),
                    ]
                )
            ),
            obligations=[x for x in (EXPLORED, EXPLORED_ADDED) if x in ob],
        )
    ]


def explored_why_note(pkg, ob: dict, left_out: set[str]) -> list[Statement]:
    """The note on what the analyses added over the development rows found of why a result came
    out as it did. It names no result of its own: the studies asked many things there, and the
    one that words the note says which of their estimates it rests on."""
    if EXPLORED_WHY not in ob:
        return []
    added = [(a, r) for a, r in studies.added_on_development(pkg) if a.analysis_id not in left_out]
    if not added:
        return []
    return [
        Statement(
            statement_id="N-explored-why",
            type="note",
            status="exploratory",
            analysis_ids=[a.analysis_id for a, _ in added],
            obligations=[EXPLORED_WHY],
        )
    ]


def record_key_problems(s: Statement, seeds: dict[str, Statement], evidence: Evidence) -> list[str]:
    """A limitation worded from the record's own words (a condition, a violated check, a claim
    the producer withholds) cites only the keys the record names: a number the record states is
    the record's, so no other key stands for it."""
    seed = seeds.get(s.statement_id)
    own = {o.obligation_id: o for o in evidence.obligations}
    mine = [own[o] for o in seed.obligations if o in own] if seed is not None else []
    # a flag names the results it bears on, and is worded with what it measured of them
    if (
        seed is None
        or not any(o.kind in RECORD_WORDED for o in mine)
        or any(o.kind == "flag" for o in mine)
    ):
        return []
    named = set(seed.keys) | {k for k, _ in token_keys(seed.text)}
    named |= {k for o in mine for group in o.requires for k in group}
    # A hypothesis the record's words name ("H3 deferred") has its verdict printed by its mark,
    # as every verdict is: that mark is the record's word for it.
    named |= {
        f"{h.hypothesis_id}.verdict"
        for h in evidence.pkg.protocol.specification.hypotheses
        if re.search(rf"\b{re.escape(h.hypothesis_id)}\b", seed.text)
    }
    extra = sorted({k for k, _ in token_keys(s.text)} - named)
    if not extra:
        return []
    allowed = ", ".join(f"{{{{{k}}}}}" for k in sorted(named)) or "no key"
    return [
        f"it cites {', '.join(extra)}, which the record of this limitation does not name: keep "
        "the record's own numbers as its words give them and cite only "
        f"{allowed}"
    ]


def stated_by_record(code: str, groups: str | None, pkg) -> bool:
    """A data-report bound the record already states in its own words, so the paper says it
    once: units that share a group, when a violated assumption of the record belongs to an
    analysis with an interval (its own or its robustness check's) that resamples by that
    group."""
    if code != "groups-checked" or not groups:
        return False
    by_group = {
        c.analysis_id for c in pkg.results.comparisons if groups.lower() in (c.method or "").lower()
    }
    return any(c.status == "violated" and c.analysis_id in by_group for c in pkg.results.checks)


#: The version of the standard statements of a model that ranks people.
LIBRARY = "predictive_people.v1"


def library_statements(pkg) -> list[Statement]:
    """The standard statements a predictive study of people makes about its model: who decides,
    what it is not for, what a wrong flag costs, and which groups were examined. Only when the
    unit is a person and the data are personal."""
    spec = pkg.protocol.specification
    if spec.claim_kind != "predictive" or not any(d.personal_data for d in pkg.provenance.data):
        return []
    unit = (spec.units[0].name if spec.units else "person").lower()
    texts = {
        "LIB-use-1": "A ranking supports a decision by people; it does not decide who receives "
        "support.",
        "LIB-use-2": f"The ranking is not intended for any other decision about a {unit}: not to "
        f"deny a {unit} a service, nor to assess or sanction one.",
        "LIB-harm-1": f"A {unit} wrongly flagged may receive unneeded contact, and a {unit} "
        "wrongly not flagged may miss support.",
        "LIB-fair-1": f"Performance may differ between groups of {unit}s that this study did not "
        "compare.",
    }
    return [
        Statement(statement_id=sid, type="limitation", status="bounded", text=t, origin="library")
        for sid, t in texts.items()
    ]


class StatementOut(BaseModel):
    statement_id: str
    type: StatementType
    status: Status
    text: str = Field(min_length=1)
    keys: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    spans: list[str] = Field(
        default_factory=list,
        description="For a gap or background that cites sources: the ids of the source "
        "sentences it rests on (e.g. smith2020#abstract.3), at least one of each cited source.",
    )
    from_gaps: list[str] = Field(
        default_factory=list,
        description="For a gap, when the task gives research_gaps: the ids of the research gaps "
        "it is worded from (e.g. G2).",
    )
    links_from: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None


#: How many content words a new limitation may share with one the record states before it
#: says that limitation again.
RESTATED_LIMIT = 5


def restated_limit_problems(text: str, seeds: dict) -> list[str]:
    """A limitation the model adds says what no limitation of the record says: one that shares
    most of its words with a record limitation is that limitation again, and the paper would
    state it twice (in the Limitations, two paragraphs on later cohorts)."""
    words = own_words(text)
    same = [
        sid
        for sid, x in seeds.items()
        if x.type == "limitation" and len(words & own_words(x.text)) >= RESTATED_LIMIT
    ]
    return (
        [f"it says again what the record's {same[0]} says; leave it out, the record states it"]
        if same
        else []
    )


def from_gap_problems(
    s: StatementOut, research: dict, pkg=None, metrics: list[dict] = ()
) -> list[str]:
    """A gap says only what the study answers: every measure it names is one a confirmatory
    analysis of a tested hypothesis reports (``pkg``: the package that says which), known by its
    protocol name, by the names of the bank entry it is, or by an aspect of prediction, so
    a reader is never promised what no result of the paper speaks to. With ``research``, the
    gaps the hypothesis stage found before the study, a gap is worded from them: it names them,
    each known, and cites only sources of the cards that show them."""
    out: list[str] = []
    named = untested_measures(s.text, pkg, metrics) if pkg is not None else []
    if named:
        out.append(
            f"it names {', '.join(f'“{m}”' for m in named)}, which no confirmatory analysis of "
            "a tested hypothesis reports: a gap promises only what the study answers, so name "
            "only the measures its tested hypotheses are judged on"
        )
    if not research:
        return out
    return out + _from_research(s, research)


def _from_research(s: StatementOut, research: dict) -> list[str]:
    if not s.from_gaps:
        return [
            f"word it from research_gaps, the gaps found before the study: name in from_gaps the "
            f"ones it states ({', '.join(sorted(research))})"
        ]
    unknown = [g for g in s.from_gaps if g not in research]
    if unknown:
        return [f"from_gaps names {unknown}, which are not research gaps ({sorted(research)})"]
    allowed = {k for g in s.from_gaps for k in research[g].keys}
    outside = [k for k in s.sources if k not in allowed]
    if outside:
        return [
            f"it cites {outside}, which the gaps it is worded from ({', '.join(s.from_gaps)}) do "
            f"not rest on; cite only {sorted(allowed) or 'their sources'}"
        ]
    return []


#: A claim that says what its evidence does not show ("do not establish a larger gain", "were
#: not demonstrated").
NOT_SHOWN = re.compile(
    r"\b(?:do|does|did)\s+not\s+(?:establish|show|demonstrate)\b|"
    r"\b(?:was|were|is|are)\s+not\s+(?:demonstrated|shown|established)\b|\buntested\b",
    re.I,
)


#: A claim that speaks of answering the question instead of giving the answer ("…, answering
#: affirmatively whether …", "the findings answer that …").
META_ANSWER = re.compile(
    r"\banswer(?:s|ed|ing)?\b(?:\s+\w+){0,4}?\s+(?:that|whether|the\s+(?:\w+\s+)?question)\b|"
    r"\banswering\s+affirmatively\b|\bthe\s+question\s+of\s+whether\b",
    re.I,
)


#: What a claim verb introduces, less an opening phrase set off by commas ("that, on these
#: rows, …"), up to the end of its first clause.
FIRST_CLAUSE = re.compile(r"\bthat\b(?:\s*,[^,;.]*,)?([^,;.]*)", re.I)
ONLY_POSSIBLE = re.compile(r"\b(?:can|could|may|might)\s+(?:not\s+)?(?:\w+ly\s+)?\w+", re.I)


def only_possible_problems(text: str) -> list[str]:
    """A conclusion that opens on what can be ("the results suggest that accuracy and ranking can
    respond differently", "that its cost can be addressed by a correction") answers nothing: it
    holds of any study. Two COIL runs proposed one, and the researcher worded it again at the
    lock, which had the whole argument made twice."""
    clause = FIRST_CLAUSE.search(plain(TOKEN.sub(" ", text)))
    said = ONLY_POSSIBLE.search(clause[1]) if clause else None
    if not said:
        return []
    return [
        f"a conclusion says what the findings show, not what can be (“{said[0]}”): answer the "
        "question part by part, in the direction the findings have (“the handling worsened … and "
        "left … within its margin”)"
    ]


def open_in_conclusion_problems(text: str) -> list[str]:
    """A conclusion says what the findings answer about the question. What they leave open (a
    finding with no clear difference, a question not tested) is said by those findings and the
    limitations: a conclusion that says it too carries it into every sentence that states the
    main point, from the Introduction to the Conclusion, and the paper says it five times."""
    text = plain(TOKEN.sub(" ", text))
    out = []
    open_ = STILL_OPEN.search(text) or NOT_SHOWN.search(text)
    if open_:
        out.append(
            f"a conclusion says what the findings answer, not what they leave open "
            f"(“{open_[0]}”): the findings with no clear difference and the limitations say "
            "that; keep here what the findings show about the question"
        )
    meta = META_ANSWER.search(text)
    if meta:
        out.append(
            f"a conclusion says the answer, never that the findings answer the question "
            f"(“{meta[0]}”): say what is so, in the question's own words (“the first set of "
            "inputs adds to the second for …”)"
        )
    return out


#: A source named by no one: "The source reported …", "A prior study found …".
ANONYMOUS = re.compile(
    r"^\s*(?:the|a|one|this|that|another)\s+(?:prior\s+)?(?:source|study|paper|report|work)\b", re.I
)


#: Words that say how two studies' results stand to each other: a comparison statement sets the
#: two side by side and leaves the stance to the synthesis plan, which reads it from the
#: direction of both ("while" joins two results as if they parted, whatever each found).
STANCE_WORDS = re.compile(
    rf"{SETS_BESIDE.pattern}|\b(?:while|so did|confirm\w*|replicat\w*)\b", re.I
)


def source_named_problems(s, sources) -> list[str]:
    """A comparison names its source by its first author, as the paper cites it: a result given
    with no study named reads as this study's or as no one's (v144: CMP2 "The ROC-AUC values
    were 0.836, 0.917 and 0.935, respectively", Feng's values with neither Feng nor the models
    they belong to)."""
    by_key = {x.key: x for x in sources}
    out = []
    for key in s.sources:
        source = by_key.get(key)
        family = source.authors[0].split(",")[0].strip() if source and source.authors else ""
        if family and family.lower() not in plain(s.text).lower():
            out.append(
                f"it sets {key}'s result beside this study's without naming the study: name it by "
                f"its first author (“{family} …”) and say what each of its values is of"
            )
    return out


def comparison_statement_problems(
    s: StatementOut, given: dict[str, StatementOut], pairs: list[dict]
) -> list[str]:
    """A comparison sets one prior study's result beside one finding of this study, on the same
    metric: it cites the one source, links from the one finding, and is one of the prior results
    the task gave for that finding. Two studies that only share the population or the outcome
    are never compared."""
    findings = [x for x in s.links_from if given.get(x) and given[x].type == "finding"]
    if len(s.sources) != 1 or len(findings) != 1:
        return [
            "a comparison cites the one prior study it sets beside this study (sources) and links "
            "from the one finding it is set beside (links_from)"
        ]
    if ANONYMOUS.search(plain(s.text)):
        return [
            "a comparison names the source by its authors, as the paper cites it (“Smith et al. "
            "(2020) reported …”), never “the source” or “a study”"
        ]
    stance = STANCE_WORDS.search(plain(s.text))
    if stance:
        return [
            "a comparison says what the source reported and what this study found, joined by a "
            "semicolon (“X et al. reported …; this study found …”), with no word on how the two "
            f"stand (“{stance[0]}”): whether they run the same way or apart is read from both "
            "results in the synthesis plan and said in the Discussion"
        ]
    if not any(p["finding"] == findings[0] and p["source"] == s.sources[0] for p in pairs):
        offered = sorted({f"{p['source']} for {p['finding']}" for p in pairs})
        return [
            f"{s.sources[0]} reports no result on the metric of {findings[0]}, so the two are not "
            "compared: a comparison is only one of comparable_results ("
            + ("; ".join(offered) if offered else "none was given")
            + "); leave it out"
        ]
    return []


def borne_out(
    sources: list[str], rests: list[str], labels: dict[str, str], spans: dict[str, dict]
) -> tuple[list[str], list[str]]:
    """The sources and source sentences a statement keeps after its last reading: a sentence
    the reader found not to say what the statement says of it is dropped, and with it a source
    left with no sentence that bears the statement out, so the paper never cites a source for
    what it does not say. A statement no sentence bears out keeps what it was given: what the
    reader found stays among the open issues, for the authors."""
    off = {x for x in rests if labels.get(x) in OFF_SOURCE}
    kept = [x for x in rests if x not in off]
    if not off or not kept:
        return list(sources), list(rests)
    still = {spans[x]["source"] for x in kept if x in spans}
    gone = {spans[x]["source"] for x in off if x in spans} - still
    return [k for k in sources if k not in gone], kept


def unreviewed_work_problems(given: dict, research: dict, unreadable: set[str]) -> list[str]:
    """The hypothesis stage found the prior studies in lines of work: each of its gaps, with the
    studies that show it. A review that leaves a line out is thinner than its own evidence, so
    each line with two or more readable studies is said in a gap or a background that cites at
    least two of them (``research``: the gaps by id; ``given``: the statements by id)."""
    told = [
        set(s.sources)
        for s in given.values()
        if s.type in ("gap", "background") and s.status != "blocked"
    ]
    out = []
    for gap in research.values():
        read = [k for k in gap.keys if k not in unreadable]
        if len(read) < 2 or any(len(have & set(read)) >= 2 for have in told):
            continue
        out.append(
            f"no gap or background says how the studies of {gap.gap_id} stand together "
            f"({', '.join(read)}): add a background that says what they studied and found, "
            "citing at least two of them, each on a sentence of its own, and promising nothing "
            "of this study"
        )
    return out


def left_out_study_problems(given: dict, research: dict, unreadable: set[str]) -> list[str]:
    """A gap of the hypothesis stage rests on every study of its cards. The paper's gap worded
    from it is held to all of them: a study left out may be the one that already reports part of
    what the gap calls unknown, and a reader who knows it reads the gap as overstated (The Craft
    of Research, 16.2: the gap is what the cited work leaves open). So each readable study of a
    gap the paper words its own from is a source of some gap or background."""
    told = {
        k
        for s in given.values()
        if s.type in ("gap", "background") and s.status != "blocked"
        for k in s.sources
    }
    worded = {
        g
        for s in given.values()
        if s.type == "gap" and s.status != "blocked"
        for g in s.from_gaps
        if g in research
    }
    out = []
    for gap_id in sorted(worded):
        left = [k for k in research[gap_id].keys if k not in unreadable and k not in told]
        if left:
            out.append(
                f"{gap_id} rests on {len(research[gap_id].keys)} studies and no gap or background "
                f"cites {', '.join(left)}: say in a gap or a background what each reports on the "
                "gap's question, on a sentence of its own. A study that reports part of what the "
                "gap calls unknown narrows the gap: say what it reports, then what stays open"
            )
    return out


def compared_study_problems(given: dict, compared: list[str], unreadable: set[str]) -> list[str]:
    """A study the supplementary comparison sets beside this study's result (``compared``) is
    read by the reviewer of the paper as part of its literature: one the text never discusses
    reads as listed and not weighed (The Craft of Research, 6.3: say how the result stands to
    the work the reader knows). So each readable one is a source of some gap, background or
    comparison, which says what it studied and reports, and how it differs from this study."""
    told = {
        k
        for s in given.values()
        if s.type in ("gap", "background", "comparison") and s.status != "blocked"
        for k in s.sources
    }
    left = [k for k in compared if k not in unreadable and k not in told]
    if not left:
        return []
    return [
        f"the supplementary comparison sets {', '.join(left)} beside this study's result and no "
        "gap, background or comparison cites it: add for each a background that says what it "
        "studied and reports, from its own sentences, and how its data, measure or way of "
        "testing differ from this study's, on a sentence of its own"
    ]


def twin_conclusion_problems(given: dict) -> list[str]:
    """A conclusion drawn from some of the findings a broader conclusion is drawn from: the
    broader one, concluding from them too, says its point again (a main point that ended on
    the paper's second conclusion). Each finding is drawn into one conclusion. Two conclusions
    drawn from the same findings may still claim different things, and are left to the readers."""
    drawn = {
        s.statement_id: {x for x in s.links_from if x in given and given[x].type == "finding"}
        for s in given.values()
        if s.type == "conclusion" and s.status != "blocked"
    }
    return [
        f"statement {broad}: it is drawn from {', '.join(sorted(mine))}, which {part} concludes "
        f"from, so it says {part}'s point again: draw each finding into one conclusion (take "
        f"them out of {broad}'s links_from and words, leaving them to {part}), or make the two "
        "one conclusion"
        for part, mine in drawn.items()
        for broad, theirs in drawn.items()
        if mine and mine < theirs
    ]


def _compared(s) -> list[str]:
    """The sources a comparison sets beside this study: it may state their figures as they do."""
    return list(s.sources) if s.type == "comparison" else []


def left_uncompared(given: dict, pairs: list[dict]) -> dict[str, list[str]]:
    """The findings a prior result stands beside (``pairs``) that no comparison links from, each
    with the sources of those results."""
    compared = {
        x
        for s in given.values()
        if s.type == "comparison" and s.status != "blocked"
        for x in s.links_from
    }
    left: dict[str, list[str]] = {}
    for p in pairs:
        if p["finding"] not in compared and p["source"] not in left.setdefault(p["finding"], []):
            left[p["finding"]].append(p["source"])
    return left


def uncompared_problems(given: dict, pairs: list[dict], declined: dict[str, str]) -> list[str]:
    """A finding with prior results beside it is set beside one of them, or the writer says why
    none of them is on the finding's own question (``declined``, by finding): how a result
    stands to prior work is never left out in silence (The Craft of Research, 6.3)."""
    return [
        f"finding {fid}: comparable_results give prior results beside it ({', '.join(sources)}) "
        "and no comparison links from it: add the comparison with the source result on its own "
        'question, or name the finding in "uncompared" with why none of those results is on '
        "its question"
        for fid, sources in left_uncompared(given, pairs).items()
        if not (declined.get(fid) or "").strip()
    ]


class Uncompared(BaseModel):
    finding: str = Field(description="A finding comparable_results give prior results for")
    why: str = Field(max_length=400, description="Why none of them is on its own question")


class RegistryOut(BaseModel):
    statements: list[StatementOut] = Field(min_length=1)
    #: Statements an earlier answer gave that this one takes back (a fixed one goes back to its
    #: draft): every other statement an earlier answer gave stays as last given.
    withdrawn: list[str] = Field(default_factory=list)
    #: The findings with prior results beside them that the writer sets beside none, with why.
    uncompared: list[Uncompared] = Field(default_factory=list)


def merged(out: RegistryOut, kept: dict[str, StatementOut]) -> RegistryOut:
    """The answer with the statements an earlier answer gave and this one leaves out, as last
    given: a writer that sends only what it changes never loses the rest, its wording of a
    fixed statement included (COIL run 31aa998e: a third answer that sent only what was refused
    lost H1's accepted words and every link to the findings, and the whole answer was written
    again, four minutes later). A statement it withdraws is gone."""
    given = {s.statement_id for s in out.statements}
    gone = set(out.withdrawn)
    held = [s for sid, s in kept.items() if sid not in given and sid not in gone]
    return out.model_copy(update={"statements": [*out.statements, *held], "withdrawn": []})


def back_to_draft(
    kept: dict[str, StatementOut], problems: list[str], drafts: Iterable[str]
) -> list[str]:
    """The fixed statements whose words as last given broke a rule, among those whose draft can
    stand (``drafts``): left out of the next answer, each goes back to its draft."""
    return [
        sid for sid in drafts if sid in kept and any(f"statement {sid}:" in p for p in problems)
    ]


class SpanCheck(BaseModel):
    statement_id: str
    span_id: str
    label: Literal["supported", "partial", "unsupported", "contradicted", "already_known"]
    reason: str = Field(min_length=1, description="One sentence, quoting the words that decide")

    def finding(self) -> str:
        return (
            f"statement {self.statement_id}: {self.span_id} {self.label.replace('_', ' ')}: "
            f"{self.reason}"
        )


class SpanChecks(BaseModel):
    checks: list[SpanCheck]


#: What a source sentence says of a statement that sends the statement back to be worded again.
OFF_SOURCE = ("unsupported", "contradicted", "already_known")


#: How many pairs of a statement and a source sentence one reader reads.
PAIRS_A_CALL = 6

#: What names a pair of a conclusion and a finding of this study it is drawn from.
FINDING_PAIR = "FINDING:"


def finding_pairs(statements: Iterable[StatementOut], registry: dict, ledger: dict) -> list[dict]:
    """Each conclusion beside each finding it is drawn from, both as the paper prints them, so
    the second reader sees one that says other than its findings do: a conclusion "probability
    accuracy and ranking differ" was drawn from a finding whose verdict was equivalence in
    ranking, and stood until the researcher read it at the lock (COIL run 31aa998e)."""

    def printed(text: str) -> str:
        return render(text, ledger, {}, lambda keys: "")

    return [
        {
            "statement_id": s.statement_id,
            "type": s.type,
            "statement": printed(s.text),
            "span_id": f"{FINDING_PAIR}{x}",
            "source_sentence": printed(registry[x].text),
        }
        for s in statements
        if s.type == "conclusion" and s.status != "blocked"
        for x in dict.fromkeys(s.links_from)
        if x in registry and registry[x].type == "finding"
        # a mark the ledger does not hold prints nothing; the statement is refused for it
        if all(k in ledger for t in (s.text, registry[x].text) for k, _ in token_keys(t))
    ]


def source_checks(
    ctx: RunContext,
    name: str,
    statements: list[StatementOut],
    spans: dict[str, dict],
    research: dict[str, str] | None = None,
    abstracts: dict[str, str] | None = None,
    drawn: list[dict] | None = None,
) -> tuple[list[SpanCheck], list[str]]:
    """Each pair of a gap or background and a source sentence it rests on, as a reader who never
    wrote it judges it, and what that reading left unlabelled. A gap worded from the hypothesis
    stage's gaps (``research``: their words by id) is also read against each of them: it may
    call unknown no more than they do. ``abstracts``: each source's abstract by its key, in
    which the reader reads the sentence (what its "respectively" or "these models" refer to).
    ``drawn``: each conclusion beside a finding it is drawn from (``finding_pairs``)."""
    research = research or {}
    abstracts = abstracts or {}
    pairs = [
        {
            "statement_id": s.statement_id,
            "type": s.type,
            "statement": s.text,
            "span_id": x,
            "source_sentence": spans[x]["text"],
            **(
                {"source_context": told}
                if (told := abstracts.get(spans[x]["source"], "")).strip()
                and told.strip() != spans[x]["text"].strip()
                else {}
            ),
        }
        for s in statements
        if s.type in ("gap", "background", "comparison") and s.status != "blocked"
        for x in s.spans
        if x in spans
    ]
    pairs += [
        {
            "statement_id": s.statement_id,
            "type": s.type,
            "statement": s.text,
            "span_id": f"GAP:{g}",
            "source_sentence": research[g],
        }
        for s in statements
        if s.type == "gap" and s.status != "blocked"
        for g in dict.fromkeys(s.from_gaps)
        if g in research
    ]
    pairs += drawn or []
    if not pairs:
        return [], []
    types = {p["statement_id"]: p["type"] for p in pairs}

    def read(k: int, mine: list[dict]):
        want = {(p["statement_id"], p["span_id"]) for p in mine}

        def check(out: SpanChecks, final: bool) -> list[str]:
            got = [(c.statement_id, c.span_id) for c in out.checks]
            problems = [f"label {sid} against {x}" for sid, x in sorted(want - set(got))]
            problems += [f"{sid} against {x} is not a pair given" for sid, x in set(got) - want]
            problems += [
                f"{c.statement_id} against {c.span_id}: only a gap is already known"
                for c in out.checks
                if c.label == "already_known" and types.get(c.statement_id) != "gap"
            ]
            problems += [
                f"{c.statement_id} against {c.span_id}: a conclusion says what its finding says "
                "(supported), more besides (partial) or otherwise (contradicted)"
                for c in out.checks
                if c.span_id.startswith(FINDING_PAIR) and c.label == "unsupported"
            ]
            return problems

        def job() -> tuple[list[SpanCheck], list[str]]:
            out, left = ask(
                ctx,
                f"{name}-{k}",
                role="review",
                system=SOURCE_CHECK,
                task={"kind": "source_check", "pairs": mine},
                schema=SpanChecks,
                check=check,
            )
            return [c for c in out.checks if (c.statement_id, c.span_id) in want], left

        return job

    # A pair is judged on its own words: the pairs are read in parts, at once.
    parts = [pairs[n : n + PAIRS_A_CALL] for n in range(0, len(pairs), PAIRS_A_CALL)]
    answers = side_by_side(ctx, [read(k, x) for k, x in enumerate(parts, 1)])
    return [c for got, _ in answers for c in got], [
        f"source check: {p}" for _, left in answers for p in left
    ]


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    """The statements, with the prose of Data and Methods written beside them: it is said from the
    record alone, and written after the claims were locked it kept the whole paper waiting (48 s
    of COIL run 8e6e2995). The outline writes what this leaves undone."""
    frame = frame_of(ctx, frozen=False)
    with Ahead(ctx) as ahead:
        ahead.begin(RECORD_PROSE, lambda: record_prose(ctx, frame_of(ctx, frozen=False)))
        result = label_statements(ctx, feedback, frame)
        if written := ahead.spare(RECORD_PROSE):
            result.outputs[RECORD_PROSE] = written[0]
    return result


#: The note of the rechecks of several planned analyses, every one read as its analysis.
RECHECKS_TOGETHER = "R-planned"


def _rechecks(pkg: Any, analysis_id: str) -> tuple[str | None, dict[str, str | None]]:
    """What the locked rule read of an analysis, and of each of its rechecks (``read_as``)."""
    mine = [c for c in pkg.results.comparisons if c.analysis_id == analysis_id]
    read = {c.comparison_id: (c.model_extra or {}).get("read_as") for c in mine}
    main = next((read[c.comparison_id] for c in mine if c.role == "primary"), None)
    return main, {c.comparison_id: read[c.comparison_id] for c in mine if c.role == "robustness"}


def rechecks_kept(pkg: Any, analysis_id: str) -> bool:
    """The record says the locked rule read every recheck of the analysis as the analysis."""
    main, checks = _rechecks(pkg, analysis_id)
    return bool(main and checks) and all(x == main for x in checks.values())


def rechecks_read(pkg: Any, *analysis_ids: str) -> str:
    """What the locked rule read of an analysis's rechecks beside the analysis itself, as the
    record holds it (``read_as``); "" when it holds none. Without it "the checked contrasts
    remained within the margin" was planned, written, refused by the verifier for want of a
    source and written again (COIL run 8e6e2995). Of several analyses, whose rechecks all kept
    their reading: that, and what each was read as."""
    if len(analysis_ids) > 1:
        by_reading: dict[str, list[str]] = {}
        for a in analysis_ids:
            by_reading.setdefault(_rechecks(pkg, a)[0] or "", []).append(a)
        read = "; ".join(f"{listed(ids)}: {main}" for main, ids in by_reading.items())
        return (
            f"The locked rule reads every recheck of {listed(list(analysis_ids))} as it reads the "
            f"analysis itself ({read})."
        )
    (analysis_id,) = analysis_ids
    main, checks = _rechecks(pkg, analysis_id)
    if not main or not checks or not all(checks.values()):
        return ""
    apart = "; ".join(f"{k} ({x})" for k, x in checks.items() if x != main)
    if not apart:
        return (
            f"The locked rule reads every recheck of {analysis_id} as it reads {analysis_id}: "
            f"{main}."
        )
    return (
        f"The locked rule reads {analysis_id} and its rechecks alike ({main}), except {apart}."
        if any(x == main for x in checks.values())
        else f"The locked rule reads no recheck of {analysis_id} as it reads {analysis_id} "
        f"({main}): {apart}."
    )


def label_statements(ctx: RunContext, feedback: Feedback, frame: Frame) -> StepResult:
    evidence = frame.evidence
    left_out = ctx.read_json("data_report", DECISIONS).get("left_out_analyses", [])
    seeds = {s.statement_id: s for s in seed(evidence, left_out)}
    # A data-report warning that bounds the claims is a limitation the paper must state.
    report = ctx.read_json("data_report", DATA_REPORT)
    for r in report["rules"]:
        bounds = r["status"] == "warn" and r["code"] in BOUNDING
        if bounds and not stated_by_record(
            r["code"], report["profile"].get("groups"), evidence.pkg
        ):
            sid = f"LIM-{r['code']}"
            seeds[sid] = Statement(
                statement_id=sid, type="limitation", status="bounded", text=r["text"]
            )
    # A model that ranks people carries the standard statements of its use, harm and fairness;
    # the researcher approves their words with the claims.
    for st in library_statements(evidence.pkg):
        seeds[st.statement_id] = st
    # The situation the study serves opens the paper: the case states it, so the plan never
    # lacks an opening the record holds.
    case = case_of(ctx)
    setting = case_background(case)
    if setting is not None:
        seeds[setting.statement_id] = setting
    if (reasons_given := reasons_background(evidence.pkg)) is not None:
        seeds[reasons_given.statement_id] = reasons_given
    # The threats the bank ties to the design and the paper's steps, read against the record: one
    # that applies, or may, and that no analysis checks is a limitation the paper states.
    read = threats_read(ctx, evidence, feedback.load(ctx, GATE) or [])
    threat_table, standards = read["threats"], read["standards"]
    limits = {sid: s for sid, s in seeds.items() if s.type == "limitation"}
    stated = set(limits)
    # the statement that carries each obligation: a condition may be a flag's
    carrying = {o: sid for sid, s in limits.items() for o in s.obligations}
    for t in unchecked_threats(threat_table):
        # A threat whose ground is a limit the record states itself (a condition, a violated
        # check, the exclusion rule) is that limitation: the paper states it once, there.
        if told := stating(t.get("refs") or [], stated, carrying):
            t["stated_by"] = told
            # What the record computed that tests the threat in part is that limitation's to
            # show: its statement may print those results.
            first = seeds[told[0]]
            shown = [k for k in t.get("checks") or [] if k in evidence.ledger]
            if [k for k in shown if k not in first.keys]:
                seeds[told[0]] = first.model_copy(
                    update={"keys": list(dict.fromkeys([*first.keys, *shown]))}
                )
            continue
        sid = statement_id(t["threat"])
        seeds[sid] = Statement(
            statement_id=sid,
            type="limitation",
            status="bounded",
            text=limitation_text(t, evidence.ledger),
        )
    # Statements code words itself, from figures it computed or a rule it applied: the model
    # sees them but never rewords them.
    worded = {
        sid
        for sid in seeds
        if sid in WORDED_BY_CODE
        or sid.removeprefix("LIM-") in BOUNDING
        or seeds[sid].origin == "library"
    }
    ceiling = ceiling_of(ctx)
    sites = report["profile"]["sites"]
    # What the study asks, and what it left untested: a gap is worded from the first.
    spec = evidence.pkg.protocol.specification
    hypotheses = [s for s in seeds.values() if s.type == "hypothesis"]
    asked = " ".join(
        [spec.question, spec.objective] + [h.text for h in hypotheses if h.status != "deferred"]
    )
    reasons = {h.hypothesis_id: h.reason or "" for h in spec.hypotheses}
    deferred = {
        h.statement_id: f"{h.text} {reasons.get(h.statement_id, '')}"
        for h in hypotheses
        if h.status == "deferred"
    }
    comments = feedback.load(ctx, GATE) or []
    # The sentences each source states: a gap or a background rests on them one by one.
    spans = {x["span_id"]: x for x in source_spans(frame.sources)}
    unreadable = {x.key for x in frame.sources if x.unreadable}
    reviewed = [x.key for x in frame.sources if x.card_id and x.key not in unreadable]
    # The gaps the hypothesis stage found before the study: the paper's gap is worded from them,
    # those whose cards the paper may cite (a gap cites at least one source).
    research = {g.gap_id: g for g in frame.research_gaps if g.keys}
    # The studies the supplementary comparison sets beside this study's result: each is said in
    # the text too.
    compared = prior_keys(ctx, frame)
    # The prior results on the metric of one of the findings: the only ones a comparison sets
    # beside this study's.
    pairs = (
        comparable_results(frame.atoms, seeds, evidence.pkg, frame.bank_metrics)
        if frame.cards
        else []
    )

    def seed_problems(s: Statement) -> list[str]:
        where = f"statement {s.statement_id}"
        return frame.text_problems(where, s.text, sources=_compared(s), about=records_told(s)) + [
            f"{where}: {p}" for p in typed_verdict_problems(s.text, frame.ledger)
        ]

    explored = exploratory_keys(evidence, secondary=True)

    def recorded_words(sid: str) -> list[str]:
        """The record's own words of a limitation it states itself: their figures are the
        record's, so the statement may give them as those words do."""
        return frame.recorded_words(seeds[sid]) if sid in seeds else []

    def check(out: RegistryOut, final: bool) -> list[str]:
        for s in out.statements:
            # the year of a study it names, and which clause each study it cites stands behind
            own = [x for x in frame.sources if x.key in s.sources]
            s.text = Studies.of(own or frame.sources).mend(s.text)
        problems = found_in(remember(out))
        for sid in back_to_draft(kept, problems, [x for x in seeds if x not in to_word]):
            del kept[sid]
        return problems

    def found_in(out: RegistryOut) -> list[str]:
        problems: list[str] = []
        sent = {s.statement_id: s for s in out.statements}
        # A fixed statement left out of the answer stands as code has it: a link to it holds.
        given = {**seeds, **sent}
        # A fixed statement the answer leaves out stays as code has it, when its draft can stand
        # as it is; one whose draft cannot is worded by the writer.
        for sid in seeds:
            if sid in sent or sid in worded:
                continue
            draft = seed_problems(seeds[sid])
            if draft:
                problems.append(
                    f"{sid} is not in the answer, and its draft cannot stand as it is "
                    f"({draft[0]}): word it"
                )
        for sid, s in seeds.items():
            got = sent.get(sid)
            if got is None:
                continue
            elif (got.type, got.status) != (s.type, s.status):
                problems.append(f"{sid} keeps its type {s.type} and status {s.status}")
        for s in out.statements:
            where = f"statement {s.statement_id}"
            problems += frame.text_problems(
                where,
                s.text,
                sources=_compared(s),
                recorded=recorded_words(s.statement_id),
                about=records_told(seeds.get(s.statement_id, s)),
            )
            problems += [f"{where}: {p}" for p in typed_verdict_problems(s.text, frame.ledger)]
            problems += [f"{where}: {p}" for p in shared_verdict_problems(s.text, frame.ledger)]
            problems += [f"{where}: {p}" for p in foreign_verdict_problems(s.text, frame)]
            if s.type in ("conclusion", "implication") and len(split_sentences(s.text)) > 1:
                # The claim is approved, and printed, as one sentence under one claim verb.
                problems.append(
                    f"{where}: a {s.type} is one sentence, since it is approved and printed as "
                    "one under its claim verb; join its parts in one sentence, or make each a "
                    f"{s.type} of its own"
                )
            if s.type == "implication" and left_open(s.text):
                problems.append(f"{where}: “{left_open(s.text)}” {IMPLICATION_LAST}")
            if s.type == "implication" and s.status != "blocked":
                problems += [f"{where}: {p}" for p in untested_use_problems(s.text, seeds)]
            if s.statement_id in seeds:
                problems += [f"{where}: {p}" for p in record_key_problems(s, seeds, evidence)]
                continue
            prefix = NEW_PREFIX.get(s.type)
            if prefix is None or not re.fullmatch(rf"{prefix}\d+", s.statement_id):
                problems.append(
                    f"{where}: a new {s.type} is named {prefix or '?'}<n>; "
                    f"new statements are only {sorted(NEW_PREFIX)}"
                )
            bad = [k for k in s.sources if k not in frame.keys]
            if bad:
                problems.append(f"{where}: {bad} are not verified sources")
            if s.type == "limitation":
                problems += [f"{where}: {p}" for p in restated_limit_problems(s.text, seeds)]
            if s.type == "gap" and s.status != "blocked":
                for hid, words in deferred_gap(s.text, asked, deferred).items():
                    problems.append(
                        f"{where}: it is worded from {hid}, which this study deferred "
                        f"({', '.join(words)}): a gap is the condition the question asks about "
                        "and the main point resolves (The Craft of Research, 16.4); what the "
                        f"study left untested is a limitation, stated as LIM-{hid}"
                    )
            if s.type == "gap" and s.status != "blocked":
                problems += [
                    f"{where}: {p}"
                    for p in from_gap_problems(s, research, evidence.pkg, frame.bank_metrics)
                ]
            if s.type == "comparison" and s.status != "blocked":
                problems += [
                    f"{where}: {p}" for p in comparison_statement_problems(s, given, pairs)
                ]
                problems += [
                    f"{where}: {p}"
                    for p in source_named_problems(s, [*frame.sources, *frame.candidates])
                ]
            if s.status != "blocked":
                # A direction said of a value whose interval includes 0 (v144: CMP3, CMP4 "GB-E
                # had a higher estimated recall than LR-E", A3's interval spanning 0, reached the
                # researcher's lock).
                problems += [f"{where}: {p}" for p in direction_problems(s.text, evidence.ledger)]
            if s.type == "conclusion" and s.status != "blocked":
                problems += [f"{where}: {p}" for p in open_in_conclusion_problems(s.text)]
                problems += [f"{where}: {p}" for p in only_possible_problems(s.text)]
            if s.type in ("conclusion", "implication") and s.status != "blocked":
                problems += [
                    f"{where}: {p}"
                    for p in exploratory_claim_problems(
                        s.statement_id, {**seeds, **given}, explored
                    )
                ]
            if s.type == "gap" and not frame.cards and s.status != "blocked":
                problems.append(
                    f"{where}: no gap without literature cards: what prior studies leave open is "
                    "written by the authors"
                )
            elif s.type == "gap" and frame.cards and not s.sources and s.status != "blocked":
                problems.append(f"{where}: a gap cites at least one verified source")
            if s.type in ("gap", "background", "comparison") and s.status != "blocked":
                problems += [
                    f"{where}: {p}"
                    for p in source_statement_problems(
                        s.type, s.text, s.sources, s.spans, spans, unreadable
                    )
                ]
            if (
                s.type == "conclusion"
                and s.status != "blocked"
                and not any(given.get(x) and given[x].type == "finding" for x in s.links_from)
            ):
                problems.append(f"{where}: a conclusion links from at least one finding")
            if (
                s.type == "implication"
                and s.status != "blocked"
                and not any(given.get(x) and given[x].type == "conclusion" for x in s.links_from)
            ):
                problems.append(f"{where}: an implication links from a conclusion")
            if s.status == "blocked" and not (s.blocked_reason or "").strip():
                problems.append(f"{where}: a blocked statement says why")
            bad_keys = [k for k in s.keys if k not in frame.ledger]
            if bad_keys:
                problems.append(f"{where}: {bad_keys} are not ledger keys")
        problems += reviewed_together_problems(out.statements, reviewed)
        problems += twin_conclusion_problems(given)
        problems += unreviewed_work_problems(given, research, unreadable)
        problems += left_out_study_problems(given, research, unreadable)
        problems += compared_study_problems(given, compared, unreadable)
        problems += uncompared_problems(given, pairs, declined)
        unknown = sorted({x for s in out.statements for x in s.links_from} - set(given))
        if unknown:
            problems.append(f"links from unknown statements {unknown}")
        if worded_reasons := sent.get(REASONS_BACKGROUND):
            problems += reasons_background_problems(worded_reasons.text)
        if setting is not None and (worded_setting := sent.get(setting.statement_id)):
            problems += case_background_problems(
                worded_setting.text,
                setting.text,
                {
                    s.statement_id: s.text
                    for s in out.statements
                    if s.type == "background"
                    and s.statement_id not in seeds
                    and not s.sources
                    and s.status != "blocked"
                },
            )
        return problems

    # The statements as last given, across the writer's answers and its calls: one it leaves
    # out of a later answer stays, one it withdraws is gone. A fixed one is kept with the words
    # it was given, unless they broke a rule its draft does not.
    kept: dict[str, StatementOut] = {}
    # Why a finding with prior results beside it is set beside none, as the writer last said.
    declined: dict[str, str] = {}

    def remember(out: RegistryOut) -> RegistryOut:
        whole = merged(out, kept)
        kept.clear()
        kept.update({s.statement_id: s for s in whole.statements})
        declined.update({u.finding: u.why for u in out.uncompared})
        return whole

    # The fixed statements whose draft breaks a rule of every statement: the writer words them in
    # its first answer, told why, rather than learning it from a rejected answer.
    to_word = {
        sid: found[0]
        for sid, s in seeds.items()
        if sid not in worded and (found := seed_problems(s))
    }
    # The studies the check asks for (``compared_study_problems``), told before the first answer:
    # learned from what came back, they cost two more answers (COIL run 52a0fa62: 62 s after the
    # first's 36).
    to_tell = [k for k in compared if k not in unreadable]
    task = {
        "kind": "statements",
        "fixed": [s.model_dump(mode="json", exclude={"origin"}) for s in seeds.values()],
        **({"to_word": to_word} if to_word else {}),
        "obligations": [o.as_json() for o in evidence.obligations],
        "ceiling": ceiling.model_dump(mode="json"),
        "study": brief(evidence, case_of(ctx)),
        # why each verdict is what it is, in the record's words: a hypothesis not answered for a
        # reason of the rows (models that do not beat a constant) is concluded on by that reason
        "verdict_reasons": {j.hypothesis_id: j.reason for j in evidence.judgements if j.reason},
        # the reasoning each hypothesis was stated from, recorded before the run
        "hypotheses_reasoning": recorded_reasoning(evidence.pkg),
        "ledger": ledger_lines(evidence),
        "sources": sources_brief(frame.sources, by_span=True),
        "source_sentences": list(spans.values()),
        "literature_cards": frame.cards,
        "research_gaps": [
            {"gap_id": g.gap_id, "text": g.text, "sources": g.keys} for g in research.values()
        ],
        "comparable_results": pairs,
        **({"compared_studies": to_tell} if to_tell else {}),
        "researcher_comments": comments,
    }
    name = f"statements-{len(comments)}"
    out, left = ask(
        ctx, name, role="stage", system=STATEMENTS, task=task, schema=RegistryOut, check=check
    )
    out = remember(out)
    # A second reader, who never wrote them, reads each source sentence and then what a
    # statement says of it; a statement its sentences do not bear out is worded again once.
    words = {g.gap_id: g.text for g in research.values()}
    abstracts = {x.key: x.abstract for x in frame.sources if x.abstract}

    def read_again(name: str, out: RegistryOut) -> tuple[list[SpanCheck], list[str]]:
        drawn = finding_pairs(
            out.statements, {**seeds, **{s.statement_id: s for s in out.statements}}, frame.ledger
        )
        return source_checks(ctx, name, out.statements, spans, words, abstracts, drawn)

    checks, unchecked = read_again(f"source-check-{len(comments)}", out)
    # What the writer could not mend in its repairs, or the reader found, is put to it afresh.
    if left or any(c.label in OFF_SOURCE for c in checks):
        told = [*left, *(c.finding() for c in checks if c.label in OFF_SOURCE)]
        out, left = ask(
            ctx,
            f"{name}-sources",
            role="stage",
            system=STATEMENTS,
            task={
                **task,
                "source_findings": told,
                "your_statements": [s.model_dump(mode="json") for s in kept.values()],
            },
            schema=RegistryOut,
            check=check,
        )
        out = remember(out)
        checks, unchecked = read_again(f"source-check-{len(comments)}-again", out)
    labels: dict[str, dict[str, str]] = {}
    for c in checks:
        labels.setdefault(c.statement_id, {})[c.span_id] = c.label
    left = [*left, *(c.finding() for c in checks if c.label in OFF_SOURCE), *unchecked]
    registry: dict[str, Statement] = dict(seeds)
    for s in out.statements:
        # A mark the ledger does not hold prints no value: no later step can read the statement.
        invented = [
            k for k, _ in token_keys(s.text) if k not in frame.ledger and k not in frame.labels
        ]
        if invented and s.statement_id in seeds:
            continue
        if invented:
            s = s.model_copy(
                update={
                    "text": TOKEN.sub(
                        lambda m, gone=tuple(invented): (
                            m[0] if m[1] not in gone else UNRESOLVED.format(m[1])
                        ),
                        s.text,
                    ),
                    "status": "blocked",
                    "blocked_reason": f"it prints {invented}, which the ledger does not hold",
                }
            )
        if s.statement_id in seeds:
            fixed = seeds[s.statement_id]
            registry[s.statement_id] = fixed.model_copy(
                update={
                    # Code's own wording of what it computed or ruled stays as code wrote it.
                    "text": fixed.text if s.statement_id in worded else s.text,
                    "keys": list(
                        dict.fromkeys(fixed.keys + [k for k in s.keys if k in frame.ledger])
                    ),
                    "sources": [k for k in s.sources if k in frame.keys],
                    "links_from": list(
                        dict.fromkeys(
                            fixed.links_from
                            + [
                                x
                                for x in s.links_from
                                if x in seeds or x in {o.statement_id for o in out.statements}
                            ]
                        )
                    ),
                }
            )
        else:
            status = s.status
            borne = borne_out(s.sources, s.spans, labels.get(s.statement_id, {}), spans)
            if s.type in ("conclusion", "implication", "comparison") and status != "blocked":
                status = "proposed"
            if s.type in ("gap", "background") and status != "blocked":
                status = "established"
            if s.type == "limitation" and status != "blocked":
                status = "bounded"
            registry[s.statement_id] = Statement(
                statement_id=s.statement_id,
                type=s.type,
                status=status,
                text=s.text,
                keys=[k for k in s.keys if k in frame.ledger],
                sources=[k for k in borne[0] if k in frame.keys],
                spans=[x for x in borne[1] if x in spans],
                span_checks={
                    x: label for x, label in labels.get(s.statement_id, {}).items() if x in borne[1]
                },
                from_gaps=[g for g in dict.fromkeys(s.from_gaps) if g in research]
                if s.type == "gap"
                else [],
                links_from=s.links_from,
                origin="model",
                blocked_reason=s.blocked_reason,
            )
    # What the ceiling forbids is blocked, whoever wrote it.
    settings = tuple(setting_nouns(evidence.pkg.protocol.specification.population))
    for sid, s in list(registry.items()):
        if s.type not in ("conclusion", "implication") or s.status == "blocked":
            continue
        reason = None
        if ceiling.causes == "never" and CAUSAL.search(s.text):
            reason = "a causal claim the study design cannot carry"
        elif sites <= 1 and wider(settings).search(s.text):
            reason = "a claim beyond the one site the record covers"
        elif ceiling.strength == "none":
            reason = "the data report is blocked, so nothing may be concluded"
        if reason:
            registry[sid] = s.model_copy(update={"status": "blocked", "blocked_reason": reason})
    registry = reanchored(registry)

    decisions = check_requests(ctx, threat_table, evidence.pkg)
    decisions += [
        {
            "stop": "comparison",
            "statement": fid,
            "answer": "not_compared",
            "sources": sources,
            "why": declined.get(fid, ""),
            "by": "assistant",
        }
        for fid, sources in left_uncompared(registry, pairs).items()
    ]
    asked = 0
    for s in list(registry.values()):
        if s.type != "finding" or s.status != "inconclusive" or asked >= 3:
            continue
        asked += 1
        answer = ctx.ask(
            f"What is {s.statement_id} ({s.hypothesis_id}, an inconclusive result)?",
            [
                AskOption(
                    id="finding",
                    label="A finding with an inconclusive result, in Results with its interval",
                ),
                AskOption(id="limitation", label="A limitation, in Limitations"),
            ],
            "finding",
            f"It answers {s.hypothesis_id} directly; a result that shows no clear difference is "
            "still a result.",
            action="axis_outcome",
        )
        decisions.append(
            {
                "stop": "K03",
                "statement": s.statement_id,
                "answer": answer.option_id,
                "by": answer.by,
            }
        )
        if answer.option_id == "limitation":
            registry[s.statement_id] = s.model_copy(
                update={"type": "limitation", "status": "bounded"}
            )
    links = [
        {"from": x, "to": s.statement_id}
        for s in registry.values()
        for x in s.links_from
        if x in registry
    ]
    blocked = [s for s in registry.values() if s.status == "blocked"]
    counts: dict[str, int] = {}
    for s in registry.values():
        counts[s.type] = counts.get(s.type, 0) + 1
    stage_event(
        ctx,
        "statements_labelled",
        {"statements": len(registry), "by_type": counts, "blocked": len(blocked)},
        summary=f"Labelled {len(registry)} statements; {len(blocked)} blocked by the ceiling",
    )
    return StepResult(
        outputs={
            REGISTRY: {"statements": [s.model_dump(mode="json") for s in registry.values()]},
            LIFECYCLE: {"links": links},
            DECISIONS: {"decisions": decisions},
            THREAT_TABLE: {
                "threats": threat_table,
                "checklist": threat_checklist(threat_table) + standard_items(standards),
                "bank_feedback": bank_feedback(threat_table)
                + [
                    {"standard": s["name"], "kind": "proposed", "ground": s["ground"]}
                    for s in standards
                ],
                "proposed_standards": standards,
            },
        },
        gaps=[f"statements: {p}" for p in left],
    )
