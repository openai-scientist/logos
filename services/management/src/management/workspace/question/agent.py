"""The tools of a question Workspace's agent.

The agent reads what the data stage settled, searches the literature, screens studies into source
cards (code checks each quote against the text it came from), names the gaps those cards ground,
and proposes questions and hypotheses. It proposes only: code sets every ceiling and every
hypothesis's look, and a person chooses the main question (a route, never a tool).

Each tool loads the Workspace's record (the data Workspace's lines and its own), runs the question
core and writes what the core appended to the question Workspace.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from logos_agent import Option, Refused, Result, ToolSpec, answer_of, call_identity, tool
from logos_question import (
    cards,
    data_view,
    decisions,
    ethics,
    framing,
    phases,
    proposals,
    review,
    sources,
)
from logos_question import library as qlibrary
from logos_question import sources as sources_of
from logos_question.data_view import ATTRIBUTE, ROW_ORDER
from logos_question.literature.models import LiteraturePort, Paper
from logos_question.literature.search import build_literature
from logos_question.objects import Gap, QuestionInteraction, SourceCard, Stopped

from management.workspace import objects
from management.workspace.data.agent import Context, asks_for, waits
from management.workspace.data.store import Actor, object_id
from management.workspace.models import Workspace
from management.workspace.question import library, store
from management.workspace.record import study_reads, study_writes

#: The stops the agent may ask the researcher at (``phases``).
STOPS = frozenset(
    {
        phases.GOAL,
        phases.DECIDES,
        phases.DOMAIN,
        phases.SENSITIVE,
        phases.ETHICS,
        phases.GAP,
        phases.REFINE,
        phases.THEORY,
        phases.RIVALS,
        ethics.ETHICS_REVIEW,
        ATTRIBUTE,
        ROW_ORDER,
        review.LIBRARY_PROTOCOL,
        phases.PURPOSE_FIT,
    }
)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _shape(value: Any) -> Any:
    """One field in a shape the disclosure check passes: a count is a cell, a float a string, a
    list or an object its lines of text."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return {"n": value}
    if isinstance(value, float):
        return _text(round(value, 6))
    if isinstance(value, dict):
        return [f"{k}: {_text(v)}" for k, v in value.items()]
    return [_text(v) for v in value]


def shown(data: dict[str, Any], refs: Any = (), words: Any = ()) -> Result:
    """A result of this stage's tools. They return what the Study Record holds (ids, the words of
    questions and cards, column names, counts), never a row of the data, so every key and string
    is an allowed word once each field has a shape the disclosure check reads."""
    out = {key: _shape(value) for key, value in data.items()}
    said = [s for v in out.values() for s in ([v] if isinstance(v, str) else
            v if isinstance(v, list) else []) if isinstance(s, str)]  # fmt: skip
    return Result(out, refs=refs, words=[*words, *out, *said])


@dataclass(frozen=True)
class SearchSettings:
    """The literature search of the question agent: open sources, no key needed."""

    literature_timeout_sec: float = 20.0
    literature_max_retries: int = 2
    literature_sources: tuple[str, ...] = ("openalex", "crossref")
    #: a source's whole share of one search call: longer than one request may take, or every
    #: answer is cut before it arrives
    literature_source_wait_sec: float = 30.0
    openalex_email: str = ""
    literature_cache: bool = False
    literature_inter_query_delay_sec: float = 0.0
    literature_published_before: Any = None


def literature_of(app_state) -> LiteraturePort:
    """``app.state.question_literature`` when set (tests), else the open sources."""
    port = getattr(app_state, "question_literature", None)
    if port is None:
        port = app_state.question_literature = build_literature(SearchSettings())
    return port


def _papers(app_state, workspace_id: UUID) -> dict[str, Paper]:
    """The papers the searches of a Workspace found, by id, so a card can name one."""
    found = getattr(app_state, "question_papers", None)
    if found is None:
        found = app_state.question_papers = {}
    return found.setdefault(workspace_id, {})


def _json(text: str, what: str) -> Any:
    try:
        return json.loads(text or "{}")
    except json.JSONDecodeError as error:
        raise Refused(f"{what} is not JSON: {error.msg}") from error


def question_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"

    async def run(work) -> tuple[Any, list[dict[str, Any]]]:
        """Run ``work(record, data)`` on the record, with the data stage's readiness; a refusal of
        the core goes back to the agent."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.data_workspace(db, workspace)
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        async with study_writes(context.app_state, context.workspace_id) as db:
            record = await store.load(db, workspace)
            try:
                result = work(record, data_view.read(record, readiness))
            except ValueError as error:
                raise Refused(str(error)) from error
            refs = await store.flush(db, workspace, record, actor)
            return result, refs

    async def outside_search_snapshot() -> tuple[tuple[str, ...], str | None]:
        def checked(record, _data):
            review.require_library_ready(record)
            current = review.protocol(record)
            return tuple(review.library_files(record)), None if current is None else current.id

        snapshot, _ = await run(checked)
        return snapshot

    def log_outside(record, snapshot, **fields):
        review.require_library_ready(record)
        current = review.protocol(record)
        now = tuple(review.library_files(record)), None if current is None else current.id
        if now != snapshot:
            raise ValueError("the project library or protocol changed during search; retry")
        return review.log_search(record, **fields)

    def ref(item) -> dict[str, Any]:
        return objects.ref(store.object_kind(item), object_id(item.id, context.workspace_id), 1)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc dữ liệu đã chốt")
    async def question_read_data() -> Result:
        """What the data stage settled: the data version, its columns and their confirmed roles,
        whether a person confirmed the domain, the looks at the outcome so far, and the questions
        the data stage left, what its checks found (``issues``: carry them as limitations, never
        build a question on a column they make unusable) and the checks it skipped for want of an
        outcome, and the columns code reads as sensitive (``sensitive``: column -> kind). Read it
        first: a question names only these columns. When the domain is not
        confirmed, ask the researcher before proposing anything but a describe, explore or
        structure question."""

        def work(record, data):
            return {
                "version": data.version,
                "readiness": data.readiness,
                "columns": sorted(data.columns),
                "roles": data.roles,
                "confirmed": data.confirmed,
                "domain": data.domain,
                "domain_known": data.domain_known,
                "looks": len(data.looks),
                "candidates": [
                    {"pattern": c.pattern, "question": c.text, "columns": list(c.columns)}
                    for c in data.candidates
                ],
                "issues": [
                    {"kind": i.kind, "columns": list(i.columns), "counts": i.counts}
                    for i in data.issues
                ],
                "skipped_checks": sorted(data.skipped),
                "row_order_verified": data.order_verified,
                "sensitive": data.sensitive,
                "phase": phases.current_phase(record),
                "sources": sources.available(record, data),
            }

        found, _ = await run(work)
        return shown(found, words=[*found["columns"], *found["roles"].values()])

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Phác đồ thị nhân quả")
    async def question_draw_dag(question_id: str, edges_json: str) -> Result:
        """For an effect question: its causal graph (DAG) as a JSON list of arrows
        ``{"cause", "effect", "source"}``, ``source`` a kept card id or null when no study backs
        the arrow yet. Name confounders, mediators and colliders; the graph must be acyclic."""
        edges = _json(edges_json, "edges_json")
        if not isinstance(edges, list):
            raise Refused("edges_json is a list of arrows")
        made, refs = await run(
            lambda r, _d: framing.draw(r, proposals.find(r, question_id), edges, by=by)
        )
        return shown(
            {"sketch": made.id, "edges": len(made.edges), "unsourced": framing.unsourced(made)},
            refs=refs or [ref(made)],
            words=[made.id, *[f"{e.cause}->{e.effect}" for e in made.edges]],
        )

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Dừng stage câu hỏi")
    async def question_stop(reason: str, needs: list[str]) -> Result:
        """End the stage without a question, once the researcher agrees: the data cannot answer
        what they care about (``reason``), and what would let it (``needs``, sent back to the data
        stage). A valid result, handed on as such; the researcher approves this call, so do not
        ask them first whether to stop. Choosing a main question later replaces it."""
        made, refs = await run(
            lambda r, _d: r.append(Stopped(why=reason, needs=list(needs), by=str(context.user_id)))
        )
        return shown(
            {"stopped": made.id}, refs=refs or [ref(made)], words=[made.id, reason, *needs]
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Ghi mục đích")
    async def question_write_purpose(
        use: str, if_a: str = "", if_b: str = "", users: str = ""
    ) -> Result:
        """Record, in the researcher's own words from their answer at the goal stop, what the
        answer is for (``use``, for ``users``). Once a question exists and the researcher said it
        at the decides stop, pass the same use with what answer A and answer B each lead to.
        Write only what the researcher said; never invent it. Same action for A and B is kept
        and shown as a warning."""
        made, refs = await run(
            lambda r, _d: framing.write_purpose(
                r, use=use, if_a=if_a, if_b=if_b, users=users, by=by
            )
        )
        return shown(
            {"purpose": made.id, "same_action": made.same_action},
            refs=refs or [ref(made)],
            words=[made.id, use],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["papers"],
        title="Tìm tài liệu",
    )
    async def question_search_literature(queries: list[str], limit: int = 10) -> Result:
        """Search the open literature for ``queries`` (one idea each, in English). Returns each
        paper's id, title, year, doi and abstract; screen them with question_add_source. Every
        search is logged on the record, so code counts the review's flow."""
        if not queries:
            raise Refused("name at least one query")
        snapshot = await outside_search_snapshot()
        report = await literature_of(context.app_state).search(
            list(queries), limit=max(1, min(limit, 25))
        )
        papers = []
        for paper in report.papers:
            papers.append(
                {
                    "id": paper.paper_id,
                    "title": paper.title,
                    "year": paper.year,
                    "doi": paper.doi,
                    "retracted": paper.is_retracted,
                    "abstract": paper.abstract,
                }
            )
        found = sum(stats.papers for stats in report.per_source.values())
        await run(
            lambda r, _d: log_outside(r, snapshot,
                queries=list(queries), found=max(found, len(papers)),
                papers=[p["id"] for p in papers], errors=report.errors, by=by,
            )
        )  # fmt: skip
        kept = _papers(context.app_state, context.workspace_id)
        for paper in report.papers:
            kept[paper.paper_id] = paper
        return shown(
            {"papers": papers, "errors": report.errors},
            words=[w for p in papers for w in (p["id"], p["title"], p["doi"], p["abstract"])],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Sàng lọc nghiên cứu")
    async def question_add_source(
        paper_id: str, included: bool, criterion: str, reason: str, quote: str = ""
    ) -> Result:
        """Screen a paper the search found into a source card: kept or set aside, by which line
        of the protocol (``criterion``, copied from its include or exclude list), and why. Write
        the protocol first with question_write_protocol. To be cited, a kept card needs
        ``quote``: a passage copied word for word from its abstract; code checks it, and a quote
        it cannot find leaves the card uncitable. A retracted paper is set aside whatever you
        say."""
        paper = _papers(context.app_state, context.workspace_id).get(paper_id)
        if paper is None:
            raise Refused(f"no paper {paper_id} in this Workspace's searches: search first")
        if included and paper.doi:  # a cited card carries the title its DOI resolves to
            registered = getattr(literature_of(context.app_state), "registered", None)
            found = await registered(paper.doi) if registered is not None else None
            if found is not None and found.title.strip() and found.title != paper.title:
                paper = dataclasses.replace(paper, title=found.title)
        def screen_paper(record, _data):
            made = cards.card(
                paper, included=included, reason=reason, by=by, quote=quote, criterion=criterion
            )
            linked = review.paper_library_sources(record, paper_id)
            if linked:
                fields = made.model_dump(exclude={"id"})
                made = SourceCard(**{**fields, "paper_id": paper_id,
                                     "related_to_library": linked})  # fmt: skip
            return review.screen(record, made)

        made, refs = await run(screen_paper)
        return shown(
            {"card": made.id, "included": made.included, "quote_checked": made.quote_checked},
            refs=refs or [ref(made)],
            words=[made.id],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Viết tiêu chí sàng lọc")
    async def question_write_protocol(
        include: list[str],
        exclude: list[str] | None = None,
        queries: list[str] | None = None,
        reason: str = "",
        library_sources_json: str = "",
        library_fallback: str = "",
    ) -> Result:
        """Write the review's criteria before screening any study: what a study must be to be
        kept (``include``), what sets it aside (``exclude``), and the ``queries``. Once studies
        were screened, a change keeps the old version and needs ``reason``. Show the criteria to
        the researcher; they may change them."""
        raw = _json(library_sources_json, "library_sources_json")
        if not isinstance(raw, dict) or any(not isinstance(v, list) for v in raw.values()):
            raise Refused("library_sources_json maps each criterion/query to card:<id> refs")
        made, refs = await run(
            lambda r, _d: review.write_protocol(
                r, include=list(include), exclude=list(exclude or []),
                queries=list(queries or []), by=by, reason=reason,
                library_sources={str(k): list(v) for k, v in raw.items()},
                library_fallback=library_fallback,
            )
        )  # fmt: skip
        return shown(
            {"protocol": made.id, "version": made.version},
            refs=refs or [ref(made)],
            words=[made.id, *made.include, *made.exclude],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đánh giá nghiên cứu")
    async def question_appraise_source(
        card: str, design: str, risk_of_bias: str, applies: str, reason: str
    ) -> Result:
        """Propose how far a kept study can be trusted and carried over: its ``design``, its
        ``risk_of_bias`` (low, some concerns, high, unclear, in the words of RoB 2 or ROBINS-I),
        whether it ``applies`` to this data (yes, partly, no, unclear) and the ``reason``
        (``why`` is the runtime's own word for a call, never a tool's argument). A person
        confirms it; a study from another setting frames the question, it does not lend its
        numbers."""
        made, refs = await run(
            lambda r, _d: review.appraise(
                r, card=card, by=by, design=design, risk_of_bias=risk_of_bias, applies=applies,
                why=reason,
            )
        )  # fmt: skip
        return shown(
            {"appraisal": made.id, "confirmed": made.confirmed_by is not None},
            refs=refs or [ref(made)],
            words=[made.id],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Ghi khoảng trống")
    async def question_add_gap(kind: str, text: str, sources: list[str]) -> Result:
        """Name what the literature has not answered. ``kind``: context, conflict, method,
        measurement or new. ``sources``: the ids of the cards it rests on, each kept with a
        checked quote; a ``new`` gap cites the cards screened in the search that found nothing."""

        def work(record, _data):
            gap = Gap(kind=kind, text=text, proposed_by=by, based_on=list(sources))
            if problems := cards.gap_problems(gap, record):
                raise ValueError("; ".join(problems))
            return record.append(gap)

        made, refs = await run(work)
        return shown({"gap": made.id}, refs=refs or [ref(made)], words=[made.id])

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đề xuất câu hỏi")
    async def question_propose(
        text: str,
        kind: str,
        family: str,
        sources: list[str],
        why_it_matters: str = "",
        targets_json: str = "{}",
        unit: str = "",
        population: str = "",
        done_when: str = "",
    ) -> Result:
        """Propose a question for the researcher to choose from. ``family``: describe, monitor,
        measure, explore, structure, compare, associate, predict, effect or other.
        ``targets_json``: the columns by role, e.g. {"outcome": ["y"], "exposure": ["pdays"]}.
        Code sets the ceiling of the claim and refuses a question the data cannot carry; it
        tells you why. ``sources``: where the question comes from, each one on the record and
        listed by ``question_read_data``: "purpose", "pattern:<id>", "column:<name>",
        "card:<id>" or "gap:<id>"; at least one. The researcher sees them under the question, so
        name only what the question really rests on. Propose, never choose: the researcher picks
        the main question."""
        targets = _json(targets_json, "targets_json")

        def work(record, data):
            return proposals.new_question(
                record,
                data,
                text=text,
                source="agent",
                sources=list(sources),
                why_it_matters=why_it_matters,
                kind=kind,
                family=family,
                unit=unit,
                population=population,
                targets=targets,
                done_when=done_when,
                proposed_by=by,
            )

        made, refs = await run(work)
        return shown(
            {"question": made.id, "ceiling": made.ceiling, "why_not_higher": made.ceiling_reasons},
            refs=refs or [ref(made)],
            words=[made.id, made.ceiling, *made.ceiling_reasons],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đề xuất giả thuyết")
    async def question_propose_hypothesis(
        question_id: str,
        form: Literal["effect", "performance", "structure", "equivalence"],
        statement: str,
        theory: str,
        theory_grounds: list[str],
        mechanism: str,
        prediction: str = "",
        refuted_if: str = "",
        secondary: list[str] | None = None,
        columns_json: str = "{}",
        sesoi_json: str = "",
        reasoning: list[str] | None = None,
        grounds: list[str] | None = None,
        rival: bool = False,
        rival_prediction: str = "",
    ) -> Result:
        """Propose a hypothesis for a question whose family takes them (describe takes none), as
        the last link of a chain. ``form``: effect (a factor changes the outcome), performance
        (a model predicts at least this well), structure (the data holds these groups or this
        shape) or equivalence (two things differ by less than what matters).
        ``theory`` with ``theory_grounds`` (ids of kept cards with a
        checked quote), the ``mechanism`` here, and ``secondary`` predictions nobody looked at.
        ``prediction`` (one of "> 0", "< 0", "!= 0", "≈ 0") on the pair of columns of the
        question's family: code then writes what would refute it, so leave ``refuted_if`` out;
        without a pair, state ``refuted_if`` in words. ``sesoi_json``: {"value", "metric",
        "source"} only when the researcher gave the smallest effect that matters to the decision;
        never invent one. ``rival``: a rival explanation, with ``rival_prediction`` saying how
        its prediction differs. Code computes whether it is stated before or after its columns
        were looked at."""
        columns = _json(columns_json, "columns_json")
        sesoi = _json(sesoi_json, "sesoi_json") if sesoi_json else None
        chain = {
            "theory": theory,
            "theory_grounds": list(theory_grounds),
            "mechanism": mechanism,
            "secondary": list(secondary or []),
        }
        optional = {
            k: v
            for k, v in (("prediction", prediction), ("refuted_if", refuted_if), ("sesoi", sesoi))
            if v
        }

        def work(record, data):
            return proposals.new_hypothesis(
                record,
                data,
                question_id=question_id,
                form=form,
                reasoning=list(reasoning or []),
                statement=statement,
                chain=chain,
                rival=rival,
                rival_prediction=rival_prediction,
                columns=columns,
                grounds=list(grounds or []),
                proposed_by=by,
                **optional,
            )

        made, refs = await run(work)
        return shown(
            {
                "hypothesis": made.id,
                "look": made.look,
                "looked": made.looked,
                "refuted_if": made.refuted_if,
            },
            refs=refs or [ref(made)],
            words=[made.id, made.look, made.refuted_if],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Mài lại câu hỏi")
    async def question_revise(
        question_id: str,
        aims_at: str,
        text: str = "",
        family: str = "",
        targets_json: str = "",
        population: str = "",
        unit: str = "",
        sources: list[str] | None = None,
    ) -> Result:
        """Revise a candidate question so it aims at the gap the researcher confirmed: a new
        version of it, not a new candidate, so it keeps its history and does not count against
        the five an agent may propose. ``aims_at``: the gap it now aims at and what changed. Give
        only the fields that change. Code sets the ceiling again; a change of meaning drops the
        researcher's choice. ``sources``: the full list of sources of the new version (add the
        gap as "gap:<id>"); left out, the old ones stay. Then ask the researcher at the
        ``refine`` stop to take it, edit it or keep the old one: never take it for them."""
        changes: dict[str, Any] = {"why_it_matters": aims_at}
        for key, value in (
            ("text", text), ("family", family), ("population", population), ("unit", unit)
        ):  # fmt: skip
            if value:
                changes[key] = value
        if targets_json:
            changes["targets"] = _json(targets_json, "targets_json")
        if sources is not None:
            changes["sources"] = list(sources)
        if len(changes) == 1:
            raise Refused(
                "give at least one field that changes: text, family, columns, population or unit"
            )
        made, refs = await run(lambda r, d: proposals.revise_question(r, d, question_id, **changes))
        return shown(
            {
                "question": made.id,
                "based_on": made.based_on,
                "text": made.text,
                "ceiling": made.ceiling,
                "why_not_higher": made.ceiling_reasons,
            },
            refs=refs or [ref(made)],
            words=[made.id, made.text, made.ceiling, *made.ceiling_reasons],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Nêu đe dọa và đối thủ")
    async def question_name_threats(
        question_id: str,
        threats: list[str],
        sources_json: str,
        rivals: list[str] | None = None,
    ) -> Result:
        """For a compare, associate or effect question: what else could explain its answer
        (confounders, selection, reverse direction, measurement) and the rival theories.
        ``sources_json``: each threat and rival, word for word, with the sources it rests on,
        e.g. {"year of study": ["column:nam_hoc", "card:<id>"]}: a column that may confound, a
        finding of the data stage, a study that names it. Every one needs at least one; code
        refuses a source not on the record. Then ask the researcher to review them (stop
        ``rivals``), naming the same sources."""
        given = _json(sources_json, "sources_json")
        if not isinstance(given, dict):
            raise Refused('sources_json maps each threat to its sources: {"threat": ["ref"]}')
        made, refs = await run(
            lambda r, d: proposals.name_threats(
                r, d, question_id, list(threats), list(rivals or []), by=by,
                threat_sources={str(k): list(v) for k, v in given.items()},
            )
        )  # fmt: skip
        return shown(
            {"question": made.id, "threats": made.threats, "rivals": made.rivals},
            refs=refs or [ref(made)],
            words=[made.id, *made.threats, *made.rivals],
        )

    asked_well = asks_for(context.app_state, context.workspace_id)

    def question_call_key() -> str:
        identity = call_identity()
        if identity is None:
            raise Refused("the runtime must identify the question call")
        return json.dumps(
            [str(context_of_tool.workspace_id), identity.turn_id, identity.call_id],
            separators=(",", ":"),
        )

    def prompt_fields(arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "stop": arguments.get("stop", ""),
            "subject": arguments.get("subject", ""),
            "asked": arguments.get("question", ""),
            **{key: arguments[key] for key in (
                "options", "explanation", "safe_default", "kind", "context", "sources"
            ) if key in arguments},
        }

    async def asks_with_sources(arguments: dict[str, Any]) -> str | None:
        """The question's own checks, after its sources: at a choice among gaps, studies or
        rivals it names where the options come from, and every source is on the record."""
        problem = await asked_well(arguments)
        if problem is not None:
            return problem
        stop, refs = str(arguments.get("stop") or ""), list(arguments.get("sources") or [])

        def capture(record, data):
            if stop not in STOPS:
                raise ValueError(f"stop is one of {sorted(STOPS)}")
            if stop == phases.SENSITIVE and data.version is not None:
                raise ValueError(
                    "the study has data: code reads its sensitive columns from the data "
                    "(question_read_data 'sensitive'), so do not ask the researcher about the data "
                    "again; ask the ethics checklist when a question uses one of them"
                )
            bound = (
                phases.review_bindings(record, stop, str(arguments.get("subject") or ""))
                if stop in (phases.RIVALS, phases.PURPOSE_FIT) else {}
            )
            if stop == phases.PURPOSE_FIT and "purpose" not in refs:
                raise ValueError("purpose-fit review cites the current purpose")
            sources_of.check_ask(stop, refs, record, data)
            framed = Context.model_validate(arguments.get("context"))
            return decisions.record_interaction(
                record, state="asked", call_key=question_call_key(),
                by=by, **{**prompt_fields(arguments), "sources": refs,
                          "context": framed.model_dump(), **bound},
            )

        try:
            await run(capture)
        except Refused as error:
            return str(error)
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=asks_with_sources,
        waits=waits,
        words=["response", "answer", "stop", "decision", "next"],
        title="Hỏi bạn",
    )
    async def ask_researcher(
        stop: str,
        subject: str,
        question: str,
        kind: Literal["self_answerable", "method", "fact", "value"],
        context: Context,
        options: list[Option],
        explanation: str,
        safe_default: str,
        sources: list[str] | None = None,
    ) -> Result:
        """Ask the researcher at a stop of the stage, in plain words for someone new to research:
        ``stop`` is goal (what the answer is for), domain (what the data is about, when it is not
        confirmed), sensitive ("yes" or "no": sensitive data or a vulnerable group; only when the
        study has no data), ethics (one of the five checklist items as ``subject``: purpose,
        identify, harm, overreach,
        transparency), ethics_review (the checklist again before the handoff), attribute (a
        column nobody can change, as ``subject``), gap (which gap is worth the study), theory or
        rivals. Give options with their consequences,
        one recommended, and a safe default. The researcher may answer "Tôi không biết" or leave
        it to the system: that is kept as not known, never as an answer you invent.
        For ``rivals`` name the current question ID as subject after drawing its DAG, and ask
        for ``approve`` or changes. For ``purpose_fit`` name the chosen main question ID as
        subject, cite ``purpose``, and ask whether it is ``aligned`` or not aligned.
        ``sources``: where the question and its options come from, as question_propose names
        them ("gap:<id>", "card:<id>", "pattern:<id>", "column:<name>", "purpose"); at the gap,
        refine, theory and rivals stops name at least one. The researcher sees them beside the
        question; code refuses one that is not on the record."""
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        if stop == review.LIBRARY_PROTOCOL:
            await run(lambda r, _d: review.check_protocol_approval(r, subject, "approve"))
        refs = list(sources or [])
        if stop == phases.SENSITIVE:
            has_data, _ = await run(lambda _r, data: data.version is not None)
            if has_data:
                raise Refused(
                    "the study has data: code reads its sensitive columns from the data "
                    "(question_read_data 'sensitive'), so do not ask the researcher about the data "
                    "again; ask the ethics checklist when a question uses one of them"
                )
        arguments = {
            "stop": stop, "subject": subject, "sources": refs, "question": question,
            "kind": kind, "context": context.model_dump(),
            "options": [o.model_dump() for o in options],
            "explanation": explanation, "safe_default": safe_default,
        }
        given = answer_of()
        if given is None:
            problem = await asks_with_sources(arguments)
            raise Refused(problem or "the researcher gave no answer")
        response, answer = given["response"], str(given.get("text") or "")
        fields = {
            **prompt_fields(arguments),
            "by": str(context_of_tool.user_id),
            "call_key": question_call_key(),
            "own_reason": given.get("own_reason", ""),
        }
        if response in ("clarify", "defer"):
            await run(lambda r, _d: decisions.record_interaction(
                r, state=response, text=answer, **fields
            ))
            later = (
                "answer the researcher's question in plain words, then ask again"
                if response == "clarify"
                else "go on with other work; ask again later"
            )
            return shown({"response": response, "answer": answer, "next": later},
                          words=[answer, later])  # fmt: skip
        known = response in ("choose", "answer") and bool(answer.strip())
        if stop == review.LIBRARY_PROTOCOL and known and answer == "approve":
            await run(lambda r, _d: review.check_protocol_approval(r, subject, answer))
        def final_review(record, _data):
            bound = (
                phases.review_bindings(record, stop, subject)
                if stop in (phases.RIVALS, phases.PURPOSE_FIT) else {}
            )
            if bound:
                offered = next((
                    item for item in record.items(QuestionInteraction)
                    if item.state == "asked" and item.call_key == fields["call_key"]
                ), None)
                if offered is None or any(
                    getattr(offered, name) != value for name, value in bound.items()
                ):
                    raise ValueError(
                        "the review changed while the researcher was answering; ask again"
                    )
            return decisions.record_decision(
                record, **fields, **bound, choice=answer if known else safe_default,
                reason=question, known=known, response=response,
            )

        made, refs = await run(final_review)
        return shown(
            {"response": response, "answer": made.choice, "known": known, "decision": made.id},
            refs=refs or [ref(made)],
            words=[made.choice, made.id, stop],
        )

    context_of_tool = context

    async def _library_file(file_id: str):
        """A PDF of this Workspace's project library with its text, or a refusal."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            try:
                row = await library.pdf_file(db, workspace.project_id, file_id)
            except ValueError as error:
                raise Refused(str(error)) from error
            try:
                return row, await library.text_of(context.app_state, row)
            except ValueError as error:
                raise Refused(str(error)) from error

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Xem thư viện tài liệu")
    async def question_read_library() -> Result:
        """The PDFs the researcher uploaded to the project's library: each file's id, name, how
        much text it holds, the DOI it prints and its opening words. Read the ones that fit with
        question_read_file before screening them with question_add_library_source; a library
        is the researcher's own reading, so screen every file in it against the protocol."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            rows = await library.pdf_files(db, workspace.project_id)
        files = []
        for row in rows:
            try:
                files.append(library.listed(row, await library.text_of(context.app_state, row)))
            except ValueError as error:
                files.append({"id": str(row.id), "name": row.original_filename,
                              "error": str(error)})  # fmt: skip
        return shown(
            {"files": [json.dumps(f, ensure_ascii=False) for f in files]},
            words=[w for f in files for w in f.values() if isinstance(w, str)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc tài liệu")
    async def question_read_file(file_id: str, start: int = 0) -> Result:
        """Read a PDF of the library from character ``start``: at most a part of it per call,
        with where the next part starts. Copy a quote word for word from what you read here."""
        row, text = await _library_file(file_id)
        start = max(0, min(start, len(text)))
        part = text[start : start + library.PART]
        end = start + len(part)
        return shown(
            {
                "file": str(row.id),
                "text": part,
                "next": end if end < len(text) else None,
                "characters": len(text),
            },  # fmt: skip
            words=[str(row.id), part],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Sàng lọc tài liệu riêng")
    async def question_add_library_source(
        file_id: str,
        title: str,
        included: bool,
        criterion: str,
        reason: str,
        quote: str = "",
        doi: str = "",
    ) -> Result:
        """Screen a PDF of the library into a source card, like question_add_source: kept or set
        aside, by which line of the protocol, and why. ``title``: the study's title as the file
        prints it. ``quote``: a passage copied word for word from the file; code checks it
        against the text the server reads from the stored PDF, and a quote it cannot find leaves
        the card uncitable. ``doi`` defaults to the one the file prints."""
        row, text = await _library_file(file_id)
        made = qlibrary.card_from_file(
            file_id=str(row.id), text=text, title=title, quote=quote, included=included,
            reason=reason, by=by, doi=doi or None, criterion=criterion,
        )  # fmt: skip
        made, refs = await run(lambda r, _d: review.screen(r, made))
        return shown(
            {
                "card": made.id,
                "included": made.included,
                "quote_checked": made.quote_checked,
                "doi": made.doi,
            },  # fmt: skip
            refs=refs or [ref(made)],
            words=[made.id, made.doi or ""],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Loại PDF không đọc được")
    async def question_exclude_unreadable_library_file(file_id: str, reason: str) -> Result:
        """Record why a project PDF with no extractable text cannot be screened as a study."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            try:
                row = await library.pdf_file(db, workspace.project_id, file_id)
            except ValueError as error:
                raise Refused(str(error)) from error
        try:
            text = await library.text_of(context.app_state, row)
        except ValueError:
            text = ""
        if text.strip():
            raise Refused(
                "this PDF has extractable text; screen it with question_add_library_source"
            )
        made, refs = await run(
            lambda r, _d: review.exclude_unreadable(r, file=file_id, reason=reason, by=by)
        )
        return shown({"file": file_id, "exclusion": made.id}, refs=refs or [ref(made)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["papers"],
        title="Tìm bài liên quan",
    )
    async def question_find_related(
        cards_ids: list[str], directions: list[str] | None = None, limit: int = 10
    ) -> Result:
        """Find studies related to kept cards with a DOI (the researcher's library first): the
        works each one cites (``references``) and the works that cite it (``cited_by``). Screen
        what comes back with question_add_source, as any search; the search is logged so the
        review's flow counts it."""
        directions = [d for d in (directions or ["references", "cited_by"])
                      if d in ("references", "cited_by")]  # fmt: skip
        if not directions:
            raise Refused("directions: references, cited_by or both")
        snapshot = await outside_search_snapshot()

        def seeds_of(record, _data):
            held = {c.id: c for c in cards.current(record)}
            found = [(i, held[i].doi) for i in cards_ids
                     if i in held and held[i].included and held[i].doi]
            if not found:
                raise ValueError("name kept cards that carry a DOI")
            return found

        seeds, _ = await run(seeds_of)
        port = literature_of(context.app_state)
        chase = getattr(port, "chase", None)
        if chase is None:
            raise Refused("the literature sources of this Workspace cannot follow citations")
        report = await chase(seeds, directions, limit=max(1, min(limit, 25)))
        actual_seeds = review.chase_paper_seeds(
            report, [card_id for card_id, _ in seeds], directions
        )
        papers = []
        for paper in report.papers:
            papers.append({"id": paper.paper_id, "title": paper.title, "year": paper.year,
                           "doi": paper.doi, "retracted": paper.is_retracted,
                           "abstract": paper.abstract})  # fmt: skip
        queries = [f"{d}:{i}" for i, _ in seeds for d in directions]
        await run(
            lambda r, _d: log_outside(
                r, snapshot, queries=queries, found=len(papers), papers=[p["id"] for p in papers],
                errors=report.errors, by=by, origin="related", seed_cards=[i for i, _ in seeds],
                paper_seeds=actual_seeds,
            )
        )  # fmt: skip
        kept = _papers(context.app_state, context.workspace_id)
        for paper in report.papers:
            kept[paper.paper_id] = paper
        return shown(
            {"papers": papers, "errors": report.errors},
            words=[w for p in papers for w in (p["id"], p["title"], p["doi"], p["abstract"])],
        )

    return [
        ask_researcher,
        question_revise,
        question_name_threats,
        question_draw_dag,
        question_write_purpose,
        question_stop,
        question_read_data,
        question_search_literature,
        question_write_protocol,
        question_add_source,
        question_read_library,
        question_read_file,
        question_add_library_source,
        question_exclude_unreadable_library_file,
        question_find_related,
        question_appraise_source,
        question_add_gap,
        question_propose,
        question_propose_hypothesis,
    ]
