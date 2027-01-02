"""The literature survey on the study's record: every search with its papers, every paper opened
with its text, its decision and its findings, then what they add up to. The same writers as a note
of the assistant's are used, so a survey's evidence passes the same checks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards, families, studies, synthesis
from logos_question.literature import survey, trace
from logos_question.literature.note import PaperNote, note_paper
from logos_question.objects import (
    EvidenceFinding,
    FullText,
    Gap,
    GapJustification,
    PublishedSize,
    Question,
    Survey,
    TriedOpening,
    UnreadText,
)


def log_searches(
    record: StudyRecord, reports: Iterable[tuple[str, Any]], *, by: str, filters: dict[str, Any]
) -> dict[str, str]:
    """Put the searches on the record; the id each of their papers has there, by its own."""
    ids: dict[str, str] = {}
    for purpose, report in reports:
        # works looked up by DOI answer no query: what was asked is each one's own address
        asked = list(report.per_query) or [p.doi or p.title for p in report.papers]
        if not asked:
            continue
        rules = studies.protocol(record)
        kept = trace.explain(report, purpose=purpose, target="", filters=filters)
        records = [cards.found_paper(p) for p in report.papers]
        made = studies.log_search(
            record, queries=asked, records=records, errors=report.errors, by=by,
            found=max(sum(s.papers for s in report.per_source.values()), len(records)),
            sources=sorted(report.per_source),
            trace=kept | {"protocol_id": rules.id if rules else None},
        )  # fmt: skip
        ids |= {r.id: made.trace.get("aliases", {}).get(r.id, r.id) for r in records}
    return ids


def note_reads(
    record: StudyRecord, reads: Sequence[survey.Read], ids: dict[str, str], *, by: str,
    closest: survey.Row | None = None,
) -> tuple[dict[str, list[str]], list[str]]:  # fmt: skip
    """Write what was read of each paper; the ids of its findings by the paper's own id, in the
    order of its reading, and what could not be kept."""
    found, missed = {}, []
    set_aside, had = studies.screening_exclusions(record), studies.full_texts(record)
    for r in reads:
        paper = ids.get(r.paper.paper_id, r.paper.paper_id)
        # by whoever decided while the survey read it; what an assistant set aside with no text to
        # read is judged anew once there is one
        if paper in set_aside and not (
            set_aside[paper].by == by and r.depth == "full_text" and paper not in had
        ):
            missed.append(f"{r.paper.title}: set aside meanwhile")
            continue
        if r.unread and paper not in studies.fetched_texts(record):
            record.append(UnreadText(paper=paper, why=r.unread, by=by))
        if r.reading is None:
            continue
        if r.depth == "full_text":
            for url, text in reversed(r.pages):
                record.append(FullText(paper=paper, url=url, text=text, by=by, ahead=True))
            record.append(FullText(paper=paper, url=r.url, text=r.text, by=by))
        findings = [row.finding for row in survey.table([r])]
        if closest is not None and closest.read is r:
            findings = [
                f.model_copy(update={"answers": list(dict.fromkeys(["closest", *f.answers]))})
                if f.quote == closest.finding.quote
                else f
                for f in findings
            ]
        keep = r.reading.keep and bool(findings)
        if not keep and paper in studies.papers_kept(record):  # nor is what somebody kept undone
            missed.append(f"{r.paper.title}: kept by somebody else, and no result of it was quoted")
            continue
        why = r.reading.no_finding or "no result of it that bears on the study could be quoted"
        try:
            made = note_paper(record, PaperNote(
                paper_id=paper, keep=keep, reason=r.reading.reason if keep else why,
                read=r.depth, findings=findings if keep else [], stance=r.reading.stance,
                appraisal=r.reading.appraisal if keep else None), by=by)  # fmt: skip
        except ValueError as error:
            missed.append(f"{r.paper.title}: {error}")
            continue
        found[r.paper.paper_id] = made.get("findings", [])
        missed += [f"{r.paper.title}: {m['why']}" for m in made.get("not_saved", [])]
    return found, missed


def _ids(rows: Sequence[survey.Row], found: dict[str, list[str]]) -> dict[str, str]:
    """The record's id of each row of the table. A paper's findings are written in the order of
    its rows; when one was not kept, none of that paper's is matched by place."""
    out: dict[str, str] = {}
    papers: dict[str, list[survey.Row]] = {}
    for row in rows:
        papers.setdefault(row.read.paper.paper_id, []).append(row)
    for paper, its in papers.items():
        made = found.get(paper, [])
        if len(made) == len(its):
            out |= {row.key: i for row, i in zip(its, made, strict=True)}
    return out


def answered_by(found: survey.Found) -> tuple[list[str], list[str]]:
    """The sources that answered, the web among them, and those that gave nothing but errors."""
    gave, silent = set(), set()
    for _, report in found.reports:
        for name, s in report.per_source.items():
            if s.papers or s.errors or s.requests:  # else it was not asked
                (silent if s.errors and not s.papers else gave).add(name)
    if found.web:
        gave.add(survey.WEB)
    return sorted(gave), sorted(silent - gave)


def _closed(out: survey.Outcome) -> list[str]:
    """The papers, three at most, that could change the answer and that nobody could open: those
    whose abstract gives a size first, then those with no abstract either."""
    shut = [r for r in out.reads if r.depth != "full_text"]
    told = [r for r in shut if survey.gives_size(r)] + [r for r in shut if r.reading is None]
    return [f"{r.paper.title} ({r.paper.year or 'no year'})"
            + (f", https://doi.org/{r.paper.doi}" if r.paper.doi else "") for r in told[:3]]


def conclude(
    record: StudyRecord, out: survey.Outcome, *, asked: str, of: Question | None,
    findings: dict[str, list[str]], missed: Sequence[str], by: str, web_searches: int = 0,
    mattered: dict[str, Any] | None = None, data: str = "", documents: Sequence[str] = (),
) -> Survey:  # fmt: skip
    """Write what the evidence adds up to: the gaps left standing, the size to expect, and what was
    looked for and not found, by the sources that did answer."""
    found, terms, weighed = out.found, out.found.terms, out.weighed
    ids, by_id = _ids(out.rows, findings), {r.key: r for r in out.rows}
    where, silent = answered_by(found)
    how = f"searched {', '.join(where)} under: {'; '.join(terms.names)}"
    openings, stands = [], 0
    for t in out.tested:
        attack, opening, gap = t.attack, t.opening, ""
        status, why = t.status, t.why
        if opening is not None:
            rests = [ids[k] for k in opening.rests_on if k in ids]
            held = {f.id: f.card for f in record.items(EvidenceFinding)}
            made, wrong = None, ["nothing kept shows it"]
            try:  # one the model left half said costs that one, not what was read
                made = Gap(
                    kind=opening.kind, text=opening.open, proposed_by=by,
                    scope=(f"tried to answer it under {', '.join(attack.names_tried)}" if attack
                           else "nobody could try to answer it from other fields"),
                    based_on=sorted({held[i] for i in rests if i in held}),
                    justification=GapJustification(
                        known=opening.known, established_by=rests, open_problem=opening.open,
                        supporting_evidence=rests, contribution=opening.adds),
                    corpus=studies.corpus_basis(record),
                ) if rests else None  # fmt: skip
                wrong = synthesis.gap_issues(record, made) if made else wrong
            except ValueError:
                wrong = ["it was not fully said"]
            if made is not None and not wrong:
                gap, stands = record.append(made).id, stands + 1
            else:
                status, why = "unfinished", f"{why}; not kept: {'; '.join(map(str, wrong))}"
        openings.append(TriedOpening(
            first=t.first.open, gap=gap, why=why, status=status,
            question=opening.question if opening else "",
            columns=opening.columns if opening else [],
            if_yes=opening.if_yes if opening else "", if_no=opening.if_no if opening else "",
            names_tried=attack.names_tried if attack else [],
            against=[f"{survey.bare(a.title)} ({a.year or 'no year'}): {survey.unlinked(a.found)}"
                     for a in attack.against]
            if attack else []))  # fmt: skip
    # nothing found is no absence where what was found could not be read
    assessed = not out.reads or any(r.reading is not None for r in out.reads)
    if where and assessed and studies.protocol(record) is not None:
        for need in studies.owed(record):
            studies.not_found(record, need=need, searched=how, by=by)
        if not stands and studies.scoped(record) is None:
            why = "; ".join(t.why for t in out.tested if t.why) or (
                weighed.settled if weighed and ids
                else "no paper read gave a result that could be quoted")  # fmt: skip
            studies.scope_note(record, reason=f"{why} ({how})", by=by)
    expected = weighed.expected if weighed else None
    sizes = [
        PublishedSize(
            finding=ids[s.row.key], low=s.low, high=s.high, low_from=s.step.low,
            high_from=s.step.high, how=s.step.how,
            study=f"{s.row.read.paper.title} ({s.row.read.paper.year or '?'})")
        for s in out.sizes if s.row.key in ids
    ]  # fmt: skip
    left_out = [(by_id[x.finding], x.why) for x in expected.left_out
                if x.finding in by_id] if expected else []  # fmt: skip
    limits = [*found.limits, *out.limits, *missed]
    if not assessed:
        limits.append("none of the papers found could be read: what they hold is not known")
    whole = len(sizes) == len(out.sizes)  # else what was said of them all is not true of these
    if any(r.reading is not None for r in out.reads):
        limits.append("published work alone was searched: studies that found nothing are published "
                      "less often, so the sizes may be too large")  # fmt: skip
    if silent:
        limits.append(f"no answer from {', '.join(silent)}")
    if weighed and (lost := {r.read.paper.title for r in out.rows if r.key not in ids}):
        limits.append("the summary also weighed results that could not be kept, from: "
                      + "; ".join(sorted(lost)))  # fmt: skip
    return record.append(Survey(
        asked=asked, question=terms.question, practice=terms.practice, names=terms.names, by=by,
        of=of.id if of else "", outcome=families.outcomes(of.targets) if of else [],
        compared=families.compared(of.targets) if of else [],
        closest=ids.get(weighed.closest, "") if weighed else "",
        settled=weighed.settled if weighed and ids else "",
        unsettled=weighed.unsettled if weighed and ids else "",
        unit=expected.unit if expected else "", sizes=sizes,
        left_out=[f"{row.read.paper.title}: {why}" for row, why in [*left_out, *out.unsized]],
        above_zero=expected.above_zero if expected and sizes else "",
        mattered=mattered or {}, data=data, closed=_closed(out),
        documents=list(documents),
        against_what_matters=expected.against_what_matters if expected and sizes and whole else "",
        trust=("none" if not (expected and sizes) else expected.trust if whole else "weak"),
        trust_why=("" if not expected else expected.why if whole
                   else "A study behind the range could not be kept."),
        openings=openings,
        counts={"found": len(found.papers), "opened": sum(r.reading is not None for r in out.reads),
                "without_text": sum(r.reading is None for r in out.reads),
                "read_whole": sum(r.whole and r.reading is not None for r in out.reads),
                "read_in_part": sum(r.depth == "full_text" and not r.whole
                                    and r.reading is not None for r in out.reads),
                "read_by_abstract": sum(r.depth == "abstract" and r.reading is not None
                                        for r in out.reads),
                "kept": sum(bool(v) for v in findings.values()), "web_searches": web_searches,
                "named_apart": out.apart, "held_of_them": out.held},
        limits=limits, based_on=sorted(ids.values()),
    ))  # fmt: skip
