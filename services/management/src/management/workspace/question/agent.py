"""The tools of a question Workspace's agent.

The agent reads what the data stage settled, searches the literature, screens studies into source
cards (code checks each quote against the text it came from), names the gaps those cards ground,
and proposes questions and hypotheses. It proposes only: code sets every ceiling and every
hypothesis's look, and a person chooses the main question (a route, never a tool).

Each tool loads the Workspace's record (the data Workspace's lines and its own), runs the question
core and writes what the core appended to the question Workspace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_question import cards, data_view, phases, rules
from logos_question.families import HYPOTHESES
from logos_question.literature.models import LiteraturePort, Paper
from logos_question.literature.search import build_literature
from logos_question.objects import Gap, Hypothesis, Question

from management.workspace import objects
from management.workspace.data.store import Actor, object_id
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import study_writes


@dataclass(frozen=True)
class SearchSettings:
    """The literature search of the question agent: open sources, no key needed."""

    literature_timeout_sec: float = 20.0
    literature_max_retries: int = 2
    literature_sources: tuple[str, ...] = ("openalex", "crossref")
    literature_source_wait_sec: float = 1.0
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
        """Run ``work`` on the record; a refusal of the core goes back to the agent."""
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record = await store.load(db, workspace)
            try:
                result = work(record)
            except ValueError as error:
                raise Refused(str(error)) from error
            refs = await store.flush(db, workspace, record, actor)
            return result, refs

    def ref(item) -> dict[str, Any]:
        return objects.ref(store.object_kind(item), object_id(item.id, context.workspace_id), 1)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc dữ liệu đã chốt")
    async def question_read_data() -> Result:
        """What the data stage settled: the data version, its columns and their confirmed roles,
        whether a person confirmed the domain, the looks at the outcome so far, and the questions
        the data stage left. Read it first: a question names only these columns. When the domain
        is not confirmed, ask the researcher before proposing anything but a describe, explore or
        structure question."""

        def work(record):
            data = data_view.read(record)
            return {
                "version": data.version,
                "columns": sorted(data.columns),
                "roles": data.roles,
                "confirmed": data.confirmed,
                "domain": data.domain,
                "domain_known": data.domain_known,
                "looks": len(data.looks),
                "candidates": [c.text for c in data.candidates],
                "phase": phases.current_phase(record),
            }

        found, _ = await run(work)
        return Result(found, words=[*found["columns"], *found["roles"].values()])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["papers"],
        title="Tìm tài liệu",
    )
    async def question_search_literature(queries: list[str], limit: int = 10) -> Result:
        """Search the open literature for ``queries`` (one idea each, in English). Returns each
        paper's id, title, year, doi and abstract; screen them with question_add_source."""
        if not queries:
            raise Refused("name at least one query")
        report = await literature_of(context.app_state).search(
            list(queries), limit=max(1, min(limit, 25))
        )
        kept = _papers(context.app_state, context.workspace_id)
        papers = []
        for paper in report.papers:
            kept[paper.paper_id] = paper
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
        return Result(
            {"papers": papers, "errors": report.errors},
            words=[w for p in papers for w in (p["id"], p["title"], p["doi"], p["abstract"])],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Sàng lọc nghiên cứu")
    async def question_add_source(
        paper_id: str, included: bool, reason: str, quote: str = ""
    ) -> Result:
        """Screen a paper the search found into a source card: kept or set aside, and why. To be
        cited, a kept card needs ``quote``: a passage copied word for word from its abstract; code
        checks it, and a quote it cannot find leaves the card uncitable. A retracted paper is set
        aside whatever you say."""
        paper = _papers(context.app_state, context.workspace_id).get(paper_id)
        if paper is None:
            raise Refused(f"no paper {paper_id} in this Workspace's searches: search first")
        made = cards.card(paper, included=included, reason=reason, by=by, quote=quote)
        _, refs = await run(lambda r: r.append(made))
        return Result(
            {"card": made.id, "included": made.included, "quote_checked": made.quote_checked},
            refs=refs or [ref(made)],
            words=[made.id],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Ghi khoảng trống")
    async def question_add_gap(kind: str, text: str, sources: list[str]) -> Result:
        """Name what the literature has not answered. ``kind``: context, conflict, method,
        measurement or new. ``sources``: the ids of the cards it rests on, each kept with a
        checked quote; a ``new`` gap cites the cards screened in the search that found nothing."""

        def work(record):
            gap = Gap(kind=kind, text=text, proposed_by=by, based_on=list(sources))
            if problems := cards.gap_problems(gap, record):
                raise ValueError("; ".join(problems))
            return record.append(gap)

        made, refs = await run(work)
        return Result({"gap": made.id}, refs=refs or [ref(made)], words=[made.id])

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đề xuất câu hỏi")
    async def question_propose(
        text: str,
        kind: str,
        family: str,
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
        tells you why. Propose, never choose: the researcher picks the main question."""
        targets = _json(targets_json, "targets_json")

        def work(record):
            data = data_view.read(record)
            claim, reasons = rules.ceiling(family, data)
            question = Question(
                text=text,
                source="agent",
                why_it_matters=why_it_matters,
                kind=kind,
                family=family,
                unit=unit,
                population=population,
                targets=targets,
                done_when=done_when,
                ceiling=claim,
                ceiling_reasons=reasons,
                proposed_by=by,
            )
            if problems := rules.question_problems(question, data):
                raise ValueError("; ".join(problems))
            return record.append(question)

        made, refs = await run(work)
        return Result(
            {"question": made.id, "ceiling": made.ceiling, "why_not_higher": made.ceiling_reasons},
            refs=refs or [ref(made)],
            words=[made.id, made.ceiling, *made.ceiling_reasons],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đề xuất giả thuyết")
    async def question_propose_hypothesis(
        question_id: str,
        form: str,
        statement: str,
        refuted_if: str,
        columns_json: str = "{}",
        reasoning: list[str] | None = None,
        grounds: list[str] | None = None,
        rival: bool = False,
    ) -> Result:
        """Propose a hypothesis for a question whose family takes them (describe takes none).
        ``refuted_if``: what result would show it wrong. ``grounds``: ids of kept cards with a
        checked quote. ``rival``: a rival explanation of the main hypothesis. Code computes
        whether it is stated before or after its columns were looked at."""
        columns = _json(columns_json, "columns_json")

        def work(record):
            data = data_view.read(record)
            known = {q.id for q in phases.latest(list(record.items(Question)))}
            if question_id not in known:
                raise ValueError(f"no question {question_id}")
            if bad := cards.uncited(record, list(grounds or [])):
                raise ValueError(f"grounds are not kept cards with a checked quote: {bad}")
            look, looked = rules.look_of(columns, data)
            hypothesis = Hypothesis(
                question=question_id,
                form=form,
                reasoning=list(reasoning or []),
                statement=statement,
                refuted_if=refuted_if,
                rival=rival,
                columns=columns,
                look=look,
                looked=looked,
                grounds=list(grounds or []),
                proposed_by=by,
            )
            question = next(
                q for q in phases.latest(list(record.items(Question))) if q.id == question_id
            )
            mine = phases.latest(list(record.items(Hypothesis)))
            limit = HYPOTHESES[question.family][1]
            if sum(h.question == question_id for h in mine) >= limit:
                raise ValueError(f"a {question.family} question holds at most {limit} hypotheses")
            return record.append(hypothesis)

        made, refs = await run(work)
        return Result(
            {"hypothesis": made.id, "look": made.look, "looked": made.looked},
            refs=refs or [ref(made)],
            words=[made.id, made.look],
        )

    return [
        question_read_data,
        question_search_literature,
        question_add_source,
        question_add_gap,
        question_propose,
        question_propose_hypothesis,
    ]
