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
number of the domain, the alternatives and the datasheet must be a number of that evidence
(``numbers.unknown``). The datasheet answers the questions of Datasheets for Datasets (Gebru et al.
2021); a question nobody answered reads ``unknown``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from logos_data.objects import Column, DataContext, Document
from logos_data.reads import AGENT, context_of  # noqa: F401 - read here by the stage
from logos_data.record import StudyRecord
from logos_dataset.cleaning import CleaningError
from logos_dataset.findings import CLEAR, READINGS
from logos_dataset.numbers import unknown, warn
from logos_dataset.quotes import quoted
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
    """The items of understanding, each checked: a topic of ``UNDERSTANDING`` once, a
    conclusion, evidence of the record (a conclusion of "not known" too rests on the search
    that found nothing), a confidence, what stays unknown and what that implies."""
    out: list[dict[str, Any]] = []
    for item in given or []:
        topic = str(item.get("topic") or "")
        if topic not in UNDERSTANDING:
            raise ContextRefused(f"a topic is one of {', '.join(UNDERSTANDING)}")
        if any(x["topic"] == topic for x in out):
            raise ContextRefused(f"the topic {topic} is given twice")
        conclusion = str(item.get("conclusion") or "").strip()
        implication = str(item.get("implication") or "").strip()
        confidence = str(item.get("confidence") or "")
        evidence = [dict(e) for e in item.get("evidence") or []]
        unknowns = [str(u).strip() for u in item.get("unknowns") or [] if str(u).strip()]
        if not conclusion or not implication:
            raise ContextRefused(f"{topic}: a conclusion and what it implies for the analysis")
        if confidence not in CONFIDENCES:
            raise ContextRefused(f"{topic}: confidence is one of {', '.join(CONFIDENCES)}")
        if not evidence:
            raise ContextRefused(f"{topic}: a conclusion rests on evidence of the record")
        for e in evidence:
            resolve(record, e)
        if confidence != "high" and not unknowns:
            raise ContextRefused(
                f"{topic}: a conclusion short of high confidence names what is unknown"
            )
        out.append({"topic": topic, "conclusion": conclusion, "evidence": evidence,
                    "confidence": confidence, "unknowns": unknowns,
                    "implication": implication})  # fmt: skip
    return out


def understood(context: DataContext | None) -> list[str]:
    """The topics of ``UNDERSTANDING`` the context does not conclude on yet."""
    have = {x["topic"] for x in (context.understanding if context else [])}
    return [t for t in UNDERSTANDING if t not in have]


HISTORIES = ("raw", "cleaned", "unknown")
#: The evidence a person or a document gives (the researcher's answers and messages are kept as
#: documents): what makes a domain documented and what alone can say a file is raw.
SAID = Document


def _unknowns(given: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    out = []
    for item in given or []:
        what = str(item.get("what") or "").strip()
        implication = str(item.get("implication") or "").strip()
        if not what or not implication:
            raise ContextRefused("an unknown names what is not known and what that implies")
        out.append({"what": what, "implication": implication})
    return out


def _history(
    record: StudyRecord,
    history: str,
    evidence: list[dict[str, Any]],
    prior: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The history checked against its evidence: ``raw`` rests on a document or the researcher's
    words saying the file is the source as collected (the absence of traces is no evidence);
    ``cleaned`` on at least one prior operation, each with evidence of the record."""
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
    if history == "cleaned" and not operations:
        raise ContextRefused("cleaned names at least one operation done before the data came")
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
        if not reading or not why_not:
            raise ContextRefused("an alternative names its reading and why it was set aside")
        out.append({"reading": reading, "why_not": why_not})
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
    researcher could not say, no document): it is settled all the same, naming what stays
    unknown and what that implies. ``history`` (``_history``): ``unknown`` unless evidence says."""
    if not domain.strip():
        raise ContextRefused("a context needs its domain")
    if certainty not in CERTAINTIES:
        raise ContextRefused("certainty is settled or uncertain")
    if not evidence:
        raise ContextRefused("a context needs evidence from the record")
    sources = [resolve(record, dict(item)) for item in evidence]
    documented = any(isinstance(_said(record, dict(item)), SAID) for item in evidence)
    open_ = _unknowns(unknowns)
    if certainty == "uncertain" and not open_:
        raise ContextRefused(
            "an uncertain context names what stays unknown after the search and what it implies"
        )
    said, operations = _history(record, history, history_evidence or [], prior_processing or [])
    items = _understanding(record, understanding)
    weighed = _alternatives(alternatives)
    sheet = _datasheet(datasheet)
    texts = [domain, *(a["reading"] for a in weighed), *(a["why_not"] for a in weighed)]
    strange = unknown(" ".join([*texts, *sheet.values()]), *sources)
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
    warn(record, stored, strange)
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
    if not reason.strip():
        raise ContextRefused("a correction needs its reason")
    before = context_of(record)
    if before is None:
        raise ContextRefused("no context to correct yet")
    given = _datasheet(datasheet)  # refuses a question that is not one of the datasheet
    sheet = {
        q: given[q] if given[q] != UNKNOWN else before.datasheet.get(q, UNKNOWN) for q in DATASHEET
    }
    made = DataContext(
        domain=(domain or "").strip() or before.domain,
        evidence=[*before.evidence, {"ref": f"person:{by}", "said": reason.strip()}],
        alternatives=list(before.alternatives),
        certainty="settled",
        datasheet=sheet,
        by=by,
        reason=reason.strip(),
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


# ---- valid ranges the agent writes from the settled context --------------------------------------

#: Where a valid range comes from: a document (quoted word for word), the settled context, or the
#: agent's own reasoning written out. Code holds no list of ranges.
RANGE_SOURCES = ("document", "context", "reasoning")
OUT_OF_RANGE = "out_of_range"


def range_source(record: StudyRecord, source: dict[str, Any]) -> dict[str, str]:
    """The source of a valid range, checked: a document by its id or sha256 with a quote found in
    it, a context of the record by its id, or reasoning written out. Refused otherwise."""
    kind = str(source.get("kind") or "")
    if kind not in RANGE_SOURCES:
        raise ContextRefused(
            "a valid range needs its source: a document and its quote, the context, or the "
            "reasoning written out"
        )
    if kind == "reasoning":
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
) -> Any:
    """What lies outside a valid range of ``column``, as the table stands after the approved steps,
    as a finding of the agent with the range, its source, the ``evidence`` it cites and the
    readings of a value outside it. The data are not changed. The values outside are counted
    here on the exploration rows: with none, the check passed and its finding
    is clear, with nothing to classify. On the outcome it is a look like any other: read through
    the gate, on the ledger."""
    if low is None and high is None:
        raise ContextRefused("a valid range has a lower bound, an upper bound or both")
    if low is not None and high is not None and low > high:
        raise ContextRefused("the lower bound of a range is above its upper bound")
    checked = range_source(cleaning.record, source)
    frame = cleaning.tier2(cleaning.head())
    if column not in frame.columns:
        raise ContextRefused(cleaning.no_column(column))
    read = column in cleaning.protected
    if read:
        gate = SealGate(cleaning.frame, cleaning.seal, cleaning.record, allow_unsealed=True)
        opened = gate.exploration("valid_range", [column])
        rows = frame.loc[frame.index.isin(opened.index)]
    else:
        rows = cleaning.exploration(frame)
    values = pd.to_numeric(rows[column], errors="coerce")
    outside = pd.Series(False, index=values.index)
    if low is not None:
        outside |= values < low
    if high is not None:
        outside |= values > high
    readings, skill = READINGS[OUT_OF_RANGE]
    statistics: dict[str, Any] = {
        "low": low,
        "high": high,
        "range_source": checked,
        "readings": list(readings),
        "skill": skill,
    }
    return cleaning.add_finding(
        name="valid_range",
        kind=OUT_OF_RANGE if outside.any() else CLEAR,
        columns=[column],
        evidence_id=evidence,
        measured={"n_rows": int(values.notna().sum()), "n_outside": int(outside.sum())},
        statistics=statistics,
        reads_outcome=read,
        reason=reason,
    )
