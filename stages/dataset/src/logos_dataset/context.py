"""The context of the data: the domain and the datasheet, settled by the agent with evidence.

Code holds no classifier of domains: the agent infers and settles; code only requires that every
settlement rests on evidence of the record. No person has to confirm it ("ask for context, not
technical classification"): the researcher answers plain questions about where the data came from,
and corrects the context whenever they like; a correction is a new version, and what was built on
the old one goes stale.

An item of evidence names one object of the record by ``ref``: the id of any stored object (a
finding, a column, a meaning), ``column:<name>`` for a column of the data version, or a document
by its id or sha256 (the catalogue's description, a codebook, the researcher's answer kept as a
document). A document's item carries a ``quote``, checked word for word (``quotes.quoted``). Every
number of the domain, the alternatives, the datasheet and the understanding should be a number of
that evidence, else it is warned about (``numbers.unknown``). The datasheet answers the questions of
Datasheets for Datasets (Gebru et al. 2021); a question nobody answered reads ``unknown``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
import pyarrow as pa

from logos_data.objects import NO_REASON, Column, DataContext, Document, Finding
from logos_data.reads import AGENT, context_of  # noqa: F401 - read here by the stage
from logos_data.record import StudyRecord
from logos_dataset.cleaning import CleaningError
from logos_dataset.findings import CLEAR, DOUBTED, READINGS
from logos_dataset.numbers import unknown, warn
from logos_dataset.quotes import quoted
from logos_dataset.recheck import RULES, breaks
from logos_dataset.seal import SealGate

UNKNOWN = "unknown"
#: The questions of the datasheet, after Gebru et al. 2021 (motivation, composition, collection,
#: uses), as the Workspace keeps them.
DATASHEET = (
    "creator",
    "purpose",
    "funding",
    "unit_of_observation",
    "sampling",
    "collection",
    "time_and_place",
    "intended_uses",
)
COLUMN = "column:"


class ContextRefused(CleaningError):
    """A settlement or a correction of the context that is not taken, with why."""


def resolve(record: StudyRecord, item: dict[str, Any]) -> Any:
    """The payload an item of evidence points to; refused when it points to nothing."""
    ref = str(item.get("ref") or "").strip()
    if not ref:
        raise ContextRefused("an item of evidence needs a ref to the record")
    if ref.startswith("person:") and item.get("said"):  # their correction, kept as they wrote it
        return {"said": item["said"]}
    if ref.startswith(COLUMN):
        name = ref.removeprefix(COLUMN)
        for column in record.items(Column):
            if column.name == name:  # type: ignore[attr-defined]
                return column.model_dump(mode="json")
        raise ContextRefused(f"no column {name} in the record")
    for stored in record.items():
        if stored.id == ref or (isinstance(stored, Document) and stored.sha256 == ref):
            if isinstance(stored, Document):
                quote = item.get("quote")
                if not quoted(quote, stored.text):
                    raise ContextRefused(f"the quote is not in the document {stored.name}")
                return {"quote": quote, "name": stored.name}
            return stored.model_dump(mode="json")
    raise ContextRefused(f"no object {ref} in the record")


def _datasheet(given: dict[str, Any] | None) -> dict[str, str]:
    given = dict(given or {})
    strange = sorted(set(given) - set(DATASHEET))
    if strange:
        raise ContextRefused(f"no question {', '.join(strange)}; one of {', '.join(DATASHEET)}")
    return {q: str(given.get(q) or "").strip() or UNKNOWN for q in DATASHEET}


CERTAINTIES = ("settled", "uncertain")
#: What understanding the data means: the topics the agent concludes on, each with its
#: evidence, how confident, what stays unknown and what it implies for the analysis.
UNDERSTANDING = (
    "domain",
    "environment",
    "entity",
    "observation_unit",
    "data_generation",
    "attribute_semantics",
    "provenance",
    "potential_problems",
)
CONFIDENCES = ("high", "medium", "low")


def _understanding(record: StudyRecord, given: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The items of understanding, each checked: a topic of ``UNDERSTANDING``, a conclusion,
    evidence of the record (a conclusion of "not known" too rests on the search that found
    nothing), a confidence, what stays unknown and what that implies."""
    out: list[dict[str, Any]] = []
    for item in given or []:
        topic = str(item.get("topic") or "")
        if topic not in UNDERSTANDING:
            raise ContextRefused(f"a topic is one of {', '.join(UNDERSTANDING)}")
        conclusion = str(item.get("conclusion") or "").strip()
        implication = str(item.get("implication") or "").strip()
        confidence = str(item.get("confidence") or "")
        evidence = [dict(e) for e in item.get("evidence") or []]
        unknowns = [str(u).strip() for u in item.get("unknowns") or [] if str(u).strip()]
        if not conclusion:
            raise ContextRefused(f"{topic}: say what you conclude")
        if confidence not in CONFIDENCES:
            raise ContextRefused(f"{topic}: confidence is one of {', '.join(CONFIDENCES)}")
        if not evidence:
            raise ContextRefused(f"{topic}: a conclusion rests on evidence of the record")
        for e in evidence:
            resolve(record, e)
        out.append({"topic": topic, "conclusion": conclusion, "evidence": evidence,
                    "confidence": confidence, "unknowns": unknowns,
                    "implication": implication or NOT_SAID})  # fmt: skip
    return out


def understood(context: DataContext | None) -> list[str]:
    """The topics of ``UNDERSTANDING`` the context does not conclude on yet."""
    have = {x["topic"] for x in (context.understanding if context else [])}
    return [t for t in UNDERSTANDING if t not in have]


#: what a reader sees where the assistant did not say what a point means for the analysis
NOT_SAID = "what this means for the analysis was not said"
HISTORIES = ("raw", "cleaned", "unknown")
#: The evidence a person or a document gives (the researcher's answers and messages are kept as
#: documents): what makes a domain documented and what alone can say a file is raw.
SAID = Document


def _unknowns(given: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    out = []
    for item in given or []:
        what = str(item.get("what") or "").strip()
        implication = str(item.get("implication") or "").strip()
        if not what:
            raise ContextRefused("an unknown names what is not known")
        out.append({"what": what, "implication": implication or NOT_SAID})
    return out


def _history(
    record: StudyRecord,
    history: str,
    evidence: list[dict[str, Any]],
    prior: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The history checked against its evidence: ``raw`` rests on a document or the researcher's
    words saying the file is the source as collected (the absence of traces is no evidence);
    ``cleaned`` on such words too, or on a prior operation with evidence of the record."""
    if history not in HISTORIES:
        raise ContextRefused(f"history is one of {', '.join(HISTORIES)}")
    said = [dict(item) for item in evidence]
    for item in said:
        if not isinstance(_said(record, item), SAID):
            raise ContextRefused(
                "a history rests on a document or the researcher's words: a column or a finding "
                "shows what the file holds, not what was done to it before it came"
            )
    if history == "raw" and not said:
        raise ContextRefused(
            "raw needs evidence that the file is the source as collected; with none it is unknown"
        )
    operations = []
    for item in prior:
        operation = str(item.get("operation") or "").strip()
        backing = [dict(e) for e in item.get("evidence") or []]
        if not operation or not backing:
            raise ContextRefused("a prior operation names what was done and its evidence")
        for e in backing:
            resolve(record, e)
        operations.append({"operation": operation, "evidence": backing})
    if history == "cleaned" and not (said or operations):
        raise ContextRefused(
            "cleaned needs what shows it: an operation done before the data came, or the words "
            "that say so; with neither it is unknown"
        )
    if history == "raw" and operations:
        raise ContextRefused("a file with prior operations is not raw")
    return said, operations


def _said(record: StudyRecord, item: dict[str, Any]) -> Any:
    """The stored object an item points to, after its quote is checked."""
    resolve(record, item)
    ref = str(item.get("ref") or "").strip()
    for stored in record.items():
        if stored.id == ref or (isinstance(stored, Document) and stored.sha256 == ref):
            return stored
    return None


def _alternatives(given: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    out = []
    for item in given or []:
        reading = str(item.get("reading") or "").strip()
        why_not = str(item.get("why_not") or "").strip()
        if not reading:
            raise ContextRefused("an alternative names its reading")
        out.append({"reading": reading, "why_not": why_not or NO_REASON})
    return out


def settle_context(
    record: StudyRecord,
    *,
    domain: str,
    evidence: list[dict[str, Any]],
    certainty: str,
    by: str,
    alternatives: list[dict[str, Any]] | None = None,
    datasheet: dict[str, Any] | None = None,
    reason: str | None = None,
    unknowns: list[dict[str, Any]] | None = None,
    history: str = "unknown",
    history_evidence: list[dict[str, Any]] | None = None,
    prior_processing: list[dict[str, Any]] | None = None,
    understanding: list[dict[str, Any]] | None = None,
    compares: str = "",
) -> DataContext:
    """The agent settles the context, as a new version of the one before when there is one.
    Refused without evidence, with an item that points to nothing or a quote not in its document;
    a number no evidence gives is warned about. ``uncertain`` when the evidence leaves it open (the
    researcher could not say, no document): it is settled all the same. ``history``
    (``_history``): ``unknown`` unless evidence says."""
    if domain.strip() in ("", UNKNOWN):  # the next stages read it, it is no stop
        domain, certainty = UNKNOWN, "uncertain"
    if certainty not in CERTAINTIES:
        raise ContextRefused("certainty is settled or uncertain")
    if not evidence:
        raise ContextRefused("a context needs evidence from the record")
    sources = [resolve(record, dict(item)) for item in evidence]
    documented = any(isinstance(_said(record, dict(item)), SAID) for item in evidence)
    open_ = _unknowns(unknowns)
    said, operations = _history(record, history, history_evidence or [], prior_processing or [])
    items = _understanding(record, understanding)
    weighed = _alternatives(alternatives)
    sheet = _datasheet(datasheet)
    texts = [domain, *(a["reading"] for a in weighed), *(a["why_not"] for a in weighed)]
    strange = unknown(" ".join([*texts, *sheet.values()]), *sources)
    for x in items:  # a topic rests on its own evidence too
        said_of_it = " ".join([x["conclusion"], x["implication"], *x["unknowns"]])
        strange += unknown(said_of_it, *sources, *(resolve(record, e) for e in x["evidence"]))
    before = context_of(record)
    made = DataContext(
        domain=domain.strip(),
        evidence=[dict(item) for item in evidence],
        alternatives=weighed,
        certainty=certainty,  # type: ignore[arg-type]
        datasheet=sheet,
        by=by,
        reason=(reason or "").strip() or None,
        domain_source="documented" if documented else "inferred",
        unknowns=open_,
        history=history,  # type: ignore[arg-type]
        history_evidence=said,
        prior_processing=operations,
        understanding=items,
        compares=compares.strip(),
        based_on=[before.id] if before is not None else [],
    )
    stored = record.append(made)
    warn(record, stored, list(dict.fromkeys(strange)))
    return stored  # type: ignore[return-value]


def correct_context(
    record: StudyRecord,
    *,
    by: str,
    reason: str,
    domain: str | None = None,
    datasheet: dict[str, Any] | None = None,
) -> DataContext:
    """A person corrects the context: a new version with their domain and datasheet answers over
    the old ones, and their words as evidence. Settled: the person knows the data. An agent
    settles again instead (``settle_context``)."""
    if by.startswith(AGENT):
        raise ContextRefused(
            "an agent settles the context again with evidence; it does not correct"
        )
    before = context_of(record)
    if before is None:
        raise ContextRefused("no context to correct yet")
    given = _datasheet(datasheet)  # refuses a question that is not one of the datasheet
    sheet = {
        q: given[q] if given[q] != UNKNOWN else before.datasheet.get(q, UNKNOWN) for q in DATASHEET
    }
    made = DataContext(
        domain=(domain or "").strip() or before.domain,
        evidence=[*before.evidence, {"ref": f"person:{by}", "said": reason.strip() or NO_REASON}],
        alternatives=list(before.alternatives),
        certainty="settled",
        datasheet=sheet,
        by=by,
        reason=reason.strip() or NO_REASON,
        domain_source="documented",  # a person's words
        unknowns=list(before.unknowns),
        history=before.history,
        history_evidence=list(before.history_evidence),
        prior_processing=list(before.prior_processing),
        understanding=list(before.understanding),
        compares=before.compares,
        based_on=[before.id],
    )
    return record.append(made)  # type: ignore[return-value]


# ---- what the agent says must hold for every value of a column -----------------------------------

#: the source of a range the data contract holds: no answer of the person, who is still asked
CONTRACT = "contract"
#: Where a valid range comes from: a document (quoted word for word), the settled context, the
#: agent's own reasoning written out, or the data contract. Code holds no list of ranges.
RANGE_SOURCES = ("document", "context", "reasoning", CONTRACT)
OUT_OF_RANGE = "out_of_range"


def one_doubt(findings: Iterable[Finding]) -> list[Finding]:
    """``findings`` without the range of the data contract on a column of which a source gives
    another one, or anyone the same, and without a range given again since and judged alike: the
    same values would be told as two doubts."""
    findings = list(findings)
    ranges = [f for f in findings if f.check == "agent:valid_range" and f.source != "rejected"]
    given = [f for f in ranges if f.statistics["range_source"]["kind"] != CONTRACT]

    def alike(f: Finding, other: Finding) -> bool:
        said = all(f.statistics.get(k) == other.statistics.get(k) for k in RULES)
        return said and f.columns == other.columns

    def told_by(f: Finding, other: Finding) -> bool:
        sourced = other.statistics["range_source"]["kind"] != "reasoning" and any(
            other.statistics.get(k) is not None for k in ("low", "high")
        )
        limits = f.statistics.get("written") is None and f.statistics.get("follows") is None
        return alike(f, other) or f.columns == other.columns and sourced and limits

    twice = {
        f.id for f in ranges
        if f.statistics["range_source"]["kind"] == CONTRACT and any(told_by(f, o) for o in given)
    } | {
        f.id for i, f in enumerate(given)
        if any(alike(f, o) and f.status == o.status for o in given[i + 1:])
    }  # fmt: skip
    return [f for f in findings if f.id not in twice]


def range_source(record: StudyRecord, source: dict[str, Any]) -> dict[str, str]:
    """The source of a valid range, checked: a document by its id or sha256 with a quote found in
    it, a context of the record by its id, or reasoning written out. Refused otherwise."""
    kind = str(source.get("kind") or "")
    if kind not in RANGE_SOURCES:
        raise ContextRefused(
            "a valid range needs its source: a document and its quote, the context, or the "
            "reasoning written out"
        )
    if kind in ("reasoning", CONTRACT):
        said = str(source.get("said") or "").strip()
        if not said:
            raise ContextRefused("a range from reasoning writes the reasoning out")
        return {"kind": kind, "said": said}
    ref = str(source.get("ref") or "").strip()
    if kind == "context":
        if not any(c.id == ref for c in record.items(DataContext)):
            raise ContextRefused(f"no context {ref} in the record")
        return {"kind": kind, "ref": ref}
    found = next(
        (d for d in record.items(Document) if ref in (d.id, d.sha256)),  # type: ignore[attr-defined]
        None,
    )
    if found is None:
        raise ContextRefused(f"no document {ref} in the record")
    quote = str(source.get("quote") or "")
    if not quoted(quote, found.text):  # type: ignore[attr-defined]
        raise ContextRefused(f"the quote is not in the document {found.name}")  # type: ignore[attr-defined]
    return {"kind": kind, "ref": found.sha256, "quote": quote}  # type: ignore[attr-defined]


def add_range_check(
    cleaning: Any,
    *,
    column: str,
    low: float | None,
    high: float | None,
    source: dict[str, Any],
    evidence: list[str],
    reason: str,
    written: str | None = None,
    follows: str | None = None,
) -> Any:
    """The values of ``column`` that are not what must hold for every one of them, as the table
    stands after the approved steps, as a finding of the agent with what was said (a valid range,
    how a value is written, the column it follows: ``recheck.breaks``), its source, the
    ``evidence`` it cites and the readings of a value outside it. The data are not changed. The
    values outside are counted here on the exploration rows: with none, the check passed and its
    finding is clear, with nothing to classify. On the outcome it is a look like any other: read
    through the gate, on the ledger."""
    said = {"low": low, "high": high, "written": written, "follows": follows}
    if not any(v is not None for v in said.values()):
        raise ContextRefused("say what holds: a bound, how it is written, or the column it follows")
    if low is not None and high is not None and low > high:
        raise ContextRefused("the lower bound of a range is above its upper bound")
    checked = range_source(cleaning.record, source)
    frame = cleaning.tier2(cleaning.head())
    if absent := [c for c in (column, follows) if c is not None and c not in frame.columns]:
        raise ContextRefused(cleaning.no_column(absent[0]))
    read = column in cleaning.protected
    if follows in cleaning.protected or (read and follows):
        raise ContextRefused("whether a column follows another is not read on the outcome")
    if read:
        gate = SealGate(cleaning.frame, cleaning.seal, cleaning.record, allow_unsealed=True)
        opened = gate.exploration("valid_range", [column])
        rows = frame.loc[frame.index.isin(opened.index)]
    else:
        rows = cleaning.exploration(frame)
    try:
        broken = breaks(rows, column, said)
    except pa.ArrowInvalid as error:
        raise ContextRefused(f"{written!r} is no regular expression RE2 reads: {error}") from error
    outside = broken.any(axis=1)
    ranged = written is None and follows is None
    values = pd.to_numeric(rows[column], errors="coerce") if ranged else rows[column]
    readings, skill = READINGS[OUT_OF_RANGE]
    statistics: dict[str, Any] = {
        "low": low,
        "high": high,
        **{k: v for k, v in said.items() if k in ("written", "follows") and v is not None},
        "range_source": checked,
        "readings": list(readings),
        "skill": skill,
    }
    parts = {f"n_{k}": int(n) for k, n in broken.sum().items()} if broken.shape[1] > 1 else {}
    return cleaning.add_finding(
        name="valid_range",
        kind=OUT_OF_RANGE if outside.any() else CLEAR,
        columns=[column],
        evidence_id=evidence,
        measured={"n_rows": int(values.notna().sum()), "n_outside": int(outside.sum()), **parts},
        statistics=statistics,
        reads_outcome=read,
        reason=reason,
    )


def doubt(cleaning: Any, values: list[float], reason: str, by: str) -> list[Any]:
    """The values of the numeric outcome nobody can say are real, as findings left unknown: the
    table keeps them, and the locked analysis is run without them as well
    (``multiverse.choices_of``). One a check found already is that finding, with the reason. Counted
    on the exploration rows, read through the gate."""
    y = cleaning.outcome
    frame = cleaning.tier2(cleaning.head())
    gate = SealGate(cleaning.frame, cleaning.seal, cleaning.record, allow_unsealed=True)
    opened = gate.exploration("doubted_value", [y])
    cells = pd.to_numeric(frame.loc[frame.index.isin(opened.index), y], errors="coerce").dropna()
    if absent := [v for v in values if not (cells == v).any()]:
        raise ContextRefused(f"no open row holds {absent[0]:,} in {y}: copy the value as the "
                             "question gave it")  # fmt: skip
    found = {
        f.statistics["value"]: f
        for f in cleaning.findings()
        if f.kind == "end_code" and f.columns == [y] and f.source != "rejected"
    }
    return [
        cleaning.classify(found[v].id, "unknown", reason, by) if v in found
        else cleaning.add_finding(
            name=DOUBTED.removeprefix("agent:"), kind="end_code", columns=[y], evidence_id=[],
            measured={"n_rows": len(cells), "n_value": int((cells == v).sum())},
            statistics={"value": v}, reads_outcome=True, reason=reason,
        )
        for v in dict.fromkeys(map(float, values))
    ]  # fmt: skip
