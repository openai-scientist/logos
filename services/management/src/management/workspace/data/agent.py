"""The data agent's own tools, beside the cleaning tools of ``tools``: findings with evidence,
rejections, the column dictionary, questions to the researcher, and choosing and taking in a
public dataset.

- A finding of the agent and a rejection need evidence on the same data version (a run of the
  sandbox that ended ok, or a finding of the library). The core refuses otherwise and the model
  gets why. A number of their text that the evidence does not give is warned about
  (``NumberWarning``), not refused.
- A rejection is written at once (no approval); the researcher takes it back by a route.
- ``ask_researcher`` waits like any approval; its answer comes with the decision. "Tôi không
  biết" is always offered; chosen, code writes the question's safe default, a lowered claim, a
  limitation and a question for the instructor.
- A chart the agent writes (a Vega-Lite spec, made with Altair in the sandbox) rests on one run:
  it must keep the honesty rules and the pinned schema, and draw only the run's numbers. A chart
  of the outcome is the gate's own (``outcome_view``): it needs the researcher's prediction,
  asked with ``ask_researcher`` first; without an answer no spec comes back.
- The search and the metadata come from the catalogues' APIs; the choice is a decision (it always
  waits); the download runs in management through ``fetch`` and the Platform's intake of public
  datasets, refused while the search or the package leaves the version to pick unanswered.
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import os
from typing import Any, Literal
from uuid import UUID, uuid4

from logos_agent import DONT_KNOW, Refused, Result, Skill, ToolSpec, answer_of, tool
from logos_data.cleaning import CleaningError
from logos_data.context import add_range_check
from logos_data.dictionary import add_document, confirm_role, extract_text, propose_meaning
from logos_data.objects import DatasetVersion, Document
from sqlalchemy import select

from management.core.sessions import Principal
from management.datasets.dataset_ingest import create_dataset_with_version, upload_target
from management.datasets.models import DatasetVersion as PlatformVersion
from management.datasets.service import receive_csv
from management.identity.models import User
from management.skills import service as skills
from management.workspace import objects
from management.workspace.data import fetch, service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import opening
from management.workspace.data.store import Actor, core_id, object_id
from management.workspace.data.tables import TABLE_NAME, parent_table
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes

ASK = "ask_researcher"
SKILLS_ENV = "LOGOS_AGENT_SKILLS"
SKILL_READ = "skill.read"
SKILL_UPGRADE_OFFERED = "skill.upgrade_offered"
SKILL_UPGRADED = "skill.upgraded"
KINDS = ("fact", "value")
CLAIM_LOWERED = "claim.lowered"
#: What "Tôi không biết" writes: the safe default, the lowered claim, the limitation, the question
#: for the instructor. A question about some columns lowers only them (``CLAIM_SCOPED``).
DONT_KNOW_RECORDS = ("ask.safe_default", CLAIM_LOWERED, "ask.limitation", "ask.instructor")
CLAIM_SCOPED = "claim.scoped"
DOCUMENT_SOURCE = "catalogue"
ANSWER_SOURCE = "researcher"  # the researcher's answer to a question, kept to be quoted


def skills_off(app_state) -> bool:
    """The ablation of the value bench: ``app.state.workspace_skills`` is False, or
    ``LOGOS_AGENT_SKILLS=off``. The agents then read no Skill."""
    chosen = getattr(app_state, "workspace_skills", None)
    return chosen is False or (chosen is None and os.environ.get(SKILLS_ENV, "").lower() == "off")


async def ensure_seeded(app_state) -> None:
    """The repository's Skills in the Registry, once per process (start-up does it too)."""
    if getattr(app_state, "skills_seeded", False):
        return
    async with study_writes(app_state) as db:
        await skills.seed(db, skills.seed_directories(app_state))
    app_state.skills_seeded = True


async def skill_entries(
    app_state, workspace: Workspace, *, platform_only: bool = False
) -> list[skills.Entry]:
    """The Skills of the Workspace's agents for its stage, at their pinned versions; a newer
    version of a pinned one is offered once in the Study Record (``skill.upgrade_offered``)."""
    await ensure_seeded(app_state)
    async with study_writes(app_state, workspace.id) as db:
        found = await skills.entries(
            db,
            workspace_id=workspace.id,
            project_id=workspace.project_id,
            stage=workspace.kind,
            platform_only=platform_only,
        )
        offers = [e for e in found if e.offer is not None]
        if offers:
            told = {
                (r.payload.get("name"), r.payload.get("version"))
                for r in await db.scalars(
                    select(StudyRecord).where(
                        StudyRecord.workspace_id == workspace.id,
                        StudyRecord.kind == SKILL_UPGRADE_OFFERED,
                    )
                )
            }
            for e in offers:
                assert e.offer is not None
                if (e.skill.name, e.offer.number) in told:
                    continue
                await append_record(
                    db,
                    workspace.id,
                    kind=SKILL_UPGRADE_OFFERED,
                    payload={
                        "name": e.skill.name,
                        "scope": e.skill.scope,
                        "pinned": e.version.number,
                        "version": e.offer.number,
                        "sha256": e.offer.sha256,
                    },
                    actor_kind="agent",
                    actor_user_id=None,
                    actor_label="skill-registry",
                )
    return found


@dataclasses.dataclass
class WorkspaceSkills:
    """The Skills of one Workspace's agent (a ``SkillSource``): the index, fixed when the agent
    is built, and the text of the pinned version. The first read pins the version; every read
    is a ``skill.read`` record with its version and hash."""

    app_state: Any
    workspace: Workspace
    actor: Actor
    entries: list[skills.Entry]
    platform: bool = False

    def index(self) -> list[Skill]:
        return [e.as_skill() for e in self.entries]

    def platform_only(self) -> WorkspaceSkills:
        kept = [e for e in self.entries if e.skill.scope == skills.PLATFORM]
        return dataclasses.replace(self, entries=kept, platform=True)

    async def read(self, name: str, *, turn_id: str | None) -> Skill | None:
        if name not in {e.skill.name for e in self.entries}:
            return None
        async with study_writes(self.app_state, self.workspace.id) as db:
            found = await skills.entries(
                db,
                workspace_id=self.workspace.id,
                project_id=self.workspace.project_id,
                stage=self.workspace.kind,
                platform_only=self.platform,
            )
            entry = next((e for e in found if e.skill.name == name), None)
            if entry is None:  # left the index since the agent was built
                return None
            pinned = await skills.pin(db, self.workspace.id, entry, self.actor.user_id)
            read = entry.as_skill(text=True)
            await append_record(
                db,
                self.workspace.id,
                kind=SKILL_READ,
                payload={
                    "name": read.name,
                    "scope": read.scope,
                    "version": read.version,
                    "sha256": read.sha256,
                    "turn_id": turn_id,
                    "pinned_now": pinned is not None,
                    "deprecated": read.warning is not None,
                },
                actor_kind=self.actor.kind,
                actor_user_id=self.actor.user_id,
                actor_label=self.actor.label,
            )
        return read


async def skill_source(
    app_state, workspace: Workspace, actor: Actor, *, platform_only: bool = False
) -> WorkspaceSkills | None:
    """The Skills a Workspace's agent reads, from the Registry; None under the ablation."""
    if skills_off(app_state):
        return None
    found = await skill_entries(app_state, workspace, platform_only=platform_only)
    return WorkspaceSkills(app_state, workspace, actor, found, platform=platform_only)


def question_problem(arguments: dict[str, Any]) -> str | None:
    """Why a question is not fit to ask, or None. A question on a value or a goal needs a
    recommendation and its consequence; every question declares its safe default."""
    if not str(arguments.get("question") or "").strip():
        return "a question needs its text"
    if arguments.get("kind") not in KINDS:
        return "kind is fact (only the data's source knows) or value (a value or a goal)"
    if arguments.get("kind") == "value" and not (
        str(arguments.get("recommendation") or "").strip()
        and str(arguments.get("consequence") or "").strip()
    ):
        return "a question about a value needs a recommendation and its consequence"
    if not str(arguments.get("safe_default") or "").strip():
        return "a question needs the safe default that applies when the researcher does not know"
    return None


async def answered(app_state, workspace_id: UUID, answer: str) -> bool:
    """Whether the researcher answered a question of this Workspace with ``answer``."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord).where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind == "approval.decided",
            )
        )
        return any(
            (r.payload or {}).get("tool") == ASK and (r.payload or {}).get("answer") == answer
            for r in rows
        )


def agent_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"
    reviewer = str(context.user_id)  # a decision runs once this person said yes

    async def run(work) -> Any:
        try:
            return await jobs_of(context.app_state).run(
                context.app_state, context.workspace_id, work, actor
            )
        except KNOWN as error:
            raise Refused(str(error)) from error

    def ref(kind: str, core: str) -> dict[str, Any]:
        return objects.ref(f"data.{kind}", object_id(core, context.workspace_id), 1)

    async def note(kind: str, summary: str, **payload: Any) -> None:
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db,
                context.workspace_id,
                kind=kind,
                payload={"summary": summary, **payload},
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )

    # ---- findings ---------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["added", "runs", "looks"],
        title="Thêm phát hiện {name}",
    )
    async def data_add_finding(
        name: str,
        kind: str,
        columns: list[str],
        evidence: list[str],
        reason: str,
        statistics_json: str = "{}",
    ) -> Result:
        """Add a finding of yours, backed by evidence on this data version: run ids of your code
        (that ended ok) or ids of findings of the library. Write only numbers they give."""
        try:
            statistics = json.loads(statistics_json or "{}")
        except ValueError as error:
            raise Refused("statistics_json is not JSON") from error
        made = await run(
            lambda r: service.cleaning(r).add_finding(
                name=name,
                kind=kind,
                columns=columns,
                evidence_id=[core_id(e) for e in evidence],
                statistics=statistics if isinstance(statistics, dict) else {},
                reason=reason,
            )
        )
        return Result(
            {"added": {"n": 1}, "runs": {"n": made.attempts["runs"]},
             "looks": {"n": made.attempts["looks"]}},
            refs=[ref("finding", made.id)],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rejected", "runs", "looks"],
        title="Bác bỏ phát hiện {finding_id}",
    )
    async def data_reject_finding(finding_id: str, evidence: list[str], reason: str) -> Result:
        """Reject a finding of the library with evidence on this data version (run ids, or ids
        of findings of the library); written at once, the researcher can restore it."""
        made = await run(
            lambda r: service.cleaning(r).reject_finding(
                core_id(finding_id),
                [core_id(e) for e in evidence],
                reason,
                by,
                check_numbers=True,
            )
        )
        return Result(
            {"rejected": {"n": 1}, "runs": {"n": made.attempts["runs"]},
             "looks": {"n": made.attempts["looks"]}},
            refs=[ref("finding", made.id)],
        )  # fmt: skip

    # ---- the dictionary ---------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["sourced", "unsourced"],
        title="Đề xuất nghĩa của cột {column}",
    )
    async def data_propose_meaning(
        column: str,
        meaning: str,
        role: str,
        unit: str = "",
        document: str = "",
        quote: str = "",
    ) -> Result:
        """Propose what a column means, its unit and role, quoting a source document word for
        word (``document`` is its sha256). A quote not found leaves the column unsourced."""
        made = await run(
            lambda r: propose_meaning(
                service.cleaning(r),
                column=column,
                meaning=meaning,
                role=role,
                by=by,
                unit=unit or None,
                document_sha256=document or None,
                quote=quote or None,
            )
        )
        state = "sourced" if made.sourced else "unsourced"
        return Result({state: {"n": 1}}, refs=[ref("columnmeaning", made.id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["confirmed"],
        title="Xác nhận vai trò {role} của cột {column}",
    )
    async def data_confirm_role(column: str, role: str) -> Result:
        """The role of an important column (the outcome above all), once the researcher agrees.
        Role outcome declares the outcome, as the check's declaration does."""

        def confirm(r) -> tuple[Any, int]:
            cleaning = service.cleaning(r)
            made = confirm_role(cleaning, column, role, str(context.user_id))
            late = cleaning.declare_outcome(column)[1] if role == "outcome" else []
            return made, len(late)

        made, late = await run(confirm)
        if late:
            await note(
                CLAIM_LOWERED,
                f"{late} runs of code read {column} before it was declared the outcome: the "
                "Workspace's claims are exploratory.",
                column=column,
                claim="exploratory",
            )
        return Result({"confirmed": {"n": 1}}, refs=[ref("columnmeaning", made.id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["declared"],
        title="Khai báo dữ liệu chưa có outcome",
    )
    async def data_declare_no_outcome() -> Result:
        """Once the researcher says the data has no outcome (yet): code may then run on every
        column. Declaring an outcome later turns every run before into a look at it."""
        made = await run(lambda r: service.cleaning(r).declare_no_outcome())
        return Result({"declared": {"n": 1}}, refs=[ref("constraint", made.id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["documents"],
        title="Đọc danh sách tài liệu nguồn",
    )
    async def data_documents() -> Result:
        """The source documents of the dictionary: name and sha256 (quote them by sha256). Read
        them (data_search_document, data_read_document) and keep what they say with
        data_extract_from_document before you propose meanings or ask what they answer. When
        there is none, ask the researcher once, in plain words (ask_researcher), whether they have
        a file that describes the data, which they can upload; then go on either way."""
        docs = await run(lambda r: [d for d in r.items(Document)])
        group = {d.sha256: {"n": len(d.text), "label": d.name} for d in docs}
        return Result(
            {"documents": group},
            words=[*group, *(d.name for d in docs)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["text", "start", "end", "total", "withheld"],
        title="Read a source document from {start}",
    )
    async def data_read_document(sha256: str, start: int = 0, length: int = 0) -> Result:
        """The text of a source document from character ``start`` (``end`` says where to go on,
        ``total`` how long it is; length 0 reads as much as one call gives). A line that holds a
        row of the data is withheld."""
        got = await run(lambda r: service.read_document(r, sha256, start, length))
        position = {k: str(got[k]) for k in ("start", "end", "total")}
        return Result(
            {"text": got["text"], **position, "withheld": {"n": got["withheld"]}},
            words=[got["text"], *position.values()],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["matches", "passages", "withheld"],
        title="Search a source document for {query}",
    )
    async def data_search_document(sha256: str, query: str) -> Result:
        """The passages of a source document around a phrase, each under its position (read
        more there with data_read_document). A line that holds a row of the data is withheld."""
        got = await run(lambda r: service.find_in_document(r, sha256, query))
        group = {str(at): {"n": len(text), "label": text} for at, text in got["passages"]}
        return Result(
            {"matches": {"n": got["matches"]}, "passages": group,
             "withheld": {"n": got["withheld"]}},
            words=[*group, *(cell["label"] for cell in group.values())],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["extracted", "sourced", "findings"],
        title="Record what a document says ({kind})",
    )
    async def data_extract_from_document(
        sha256: str,
        kind: Literal[
            "column_meaning", "unit", "code", "timing", "sampling", "collection", "other"
        ],
        content: str,
        quote: str,
        columns: list[str] | None = None,
        role: str = "",
        unit: str = "",
        code: str = "",
    ) -> Result:
        """Keep one thing a source document says, quoting it word for word (a quote not in the
        document is refused). column_meaning (with columns and role, unit if it has one) goes into
        the column dictionary as sourced. code (with the column and the value, such as 999) says
        what a special value stands for and attaches to its finding: classify with it. timing says
        when a column is known (settle it yourself, and ask the researcher in plain words only
        when the documents leave it open). sampling and collection go into the data context."""
        made = await run(
            lambda r: service.extract_from_document(
                r, by, document_sha256=sha256, kind=kind, content=content, quote=quote,
                columns=columns or [], role=role or None, unit=unit or None, code=code or None,
            )
        )  # fmt: skip
        if made["context"] is not None:
            await service.mark_stale_after_context(
                context.app_state,
                context.workspace_id,
                made["context"]["context"],
                made["context"]["replaced"],
            )
        return Result(
            {"extracted": {"n": 1}, "sourced": {"n": made["sourced"]},
             "findings": {"n": len(made["findings"])}},
            refs=[
                ref("documentextract", made["extract"]["id"]),
                *(ref("columnmeaning", m) for m in made["meanings"]),
                *(ref("finding", f) for f in made["findings"]),
            ],
        )  # fmt: skip

    # ---- the question -----------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=question_problem,
        words=["answer", "dont_know"],
        title="Hỏi bạn",
    )
    async def ask_researcher(
        question: str,
        kind: Literal["fact", "value"],
        options: list[str],
        safe_default: str,
        recommendation: str = "",
        consequence: str = "",
        columns: list[str] | None = None,
    ) -> Result:
        """Ask the researcher what only they know: a fact only the data's source knows (kind
        fact) or a value or a goal (kind value, with your recommendation and its consequence).
        Answer what you can find yourself; choose methods yourself and explain. "Tôi không biết"
        is always offered; ``safe_default`` is what applies then. ``columns``: the columns the
        question is about; then not knowing lowers only those columns, not the Workspace."""
        problem = question_problem(
            {"question": question, "kind": kind, "recommendation": recommendation,
             "consequence": consequence, "safe_default": safe_default}
        )  # fmt: skip
        if problem:
            raise Refused(problem)
        answer = answer_of()
        if answer is None:
            raise Refused("the researcher gave no answer")
        if answer != DONT_KNOW:
            return Result({"answer": answer}, words=[answer])
        await note(
            "ask.safe_default",
            f"Bạn không biết; áp dụng mặc định an toàn: {safe_default}.",
            question=question,
            safe_default=safe_default,
        )
        scope = list(columns or [])
        if scope:
            await note(
                CLAIM_SCOPED,
                f"Unknown: {question}; only {', '.join(scope)} is lowered to exploration.",
                question=question,
                claim="exploratory",
                columns=scope,
            )
        else:
            await note(
                CLAIM_LOWERED,
                "Hạ mức khẳng định của Workspace xuống khám phá.",
                question=question,
                claim="exploratory",
            )

        def limit(record) -> Any:
            if list(record.items(DatasetVersion)):
                service.cleaning(record).add_limitation(
                    "unanswered_question", f"Chưa biết: {question}", scope
                )

        await run(limit)
        await note(
            "ask.limitation",
            f"Giới hạn: chưa biết {question}",
            question=question,
        )
        await note(
            "ask.instructor",
            f"Câu hỏi cho giảng viên: {question}",
            question=question,
        )
        return Result({"answer": DONT_KNOW, "dont_know": {"n": 1}}, words=[DONT_KNOW])

    # ---- charts -----------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded", "values"],
        title="Ghi biểu đồ từ lần chạy {run_id}",
    )
    async def data_add_chart(run_id: str, spec_json: str) -> Result:
        """Record a Vega-Lite 5 chart you built with Altair (``chart.to_dict()``) from the numbers
        of one run of yours (not one that read the outcome). Data inline, fields named as
        summaries (label, count, value...), bars from 0, the subtitle stating n and the rows read,
        usermeta.logos with n and part; every number it draws must be one the run gave."""
        try:
            spec = json.loads(spec_json)
        except ValueError as error:
            raise Refused("spec_json is not JSON") from error
        if not isinstance(spec, dict):
            raise Refused("spec_json is no Vega-Lite object")
        made = await run(lambda r: service.chart(r, core_id(run_id), spec))
        chart = await context.create_object(
            object_kind="data.chart",
            data={"run": object_id(made["run"], context.workspace_id), "spec": made["spec"]},
        )
        return Result(
            {"recorded": {"n": 1}, "values": {"n": made["values"]}},
            refs=[chart, ref("run", made["run"])],
        )

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["above_noise", "columns"],
        title="Biểu đồ quan hệ với outcome (sau dự đoán)",
    )
    async def data_outcome_chart(prediction: str) -> Result:
        """The chart of each column's relation with the outcome against the noise bar. First ask
        the researcher what they expect (ask_researcher); ``prediction`` is their answer, word for
        word. Without that answer it is refused and no chart is made."""
        if (
            not prediction.strip()
            or prediction == DONT_KNOW
            or not await answered(context.app_state, context.workspace_id, prediction)
        ):
            raise Refused(
                "no prediction: ask the researcher what they expect of the outcome "
                "(ask_researcher) and pass their answer"
            )
        async with study_reads(context.app_state, context.workspace_id) as db:
            unsealed = await opening(db, await db.get(Workspace, context.workspace_id)) is not None
        view = await run(lambda r: service.outcome(r, [], prediction, allow_unsealed=unsealed))
        chart = await context.create_object(
            object_kind="data.chart",
            data={"spec": view["item"]["spec"], "look": view["look"],
                  "prediction": view["prediction"]["id"]},
        )  # fmt: skip
        return Result(
            {"above_noise": {"n": len(view["above_noise"])},
             "columns": {"n": len(view["prediction"]["columns"])}},
            refs=[chart, ref("look", view["look"])],
        )  # fmt: skip

    # ---- choosing and taking in a dataset ---------------------------------------------------

    def fetcher() -> fetch.Fetcher:
        state = context.app_state
        settings = getattr(state, "settings", None)
        return fetch.Fetcher(
            hosts=tuple(getattr(state, "workspace_data_hosts", None) or fetch.DEFAULT_HOSTS),
            max_bytes=getattr(settings, "dataset_max_upload_bytes", 200 * 1024 * 1024),
            transport=getattr(state, "workspace_data_transport", None),
            resolver=getattr(state, "workspace_data_resolver", None),
        )

    async def search(name: str) -> list[fetch.Candidate]:
        found: list[fetch.Candidate] = []
        try:
            found += await asyncio.to_thread(fetch.openml_search, name)
        except Exception:  # noqa: BLE001 - a catalogue that does not answer leaves the other
            pass
        try:
            found += await fetch.uci_search(fetcher(), name)
        except fetch.FetchRefused:
            pass
        return found

    async def candidate(key: str) -> tuple[fetch.Candidate, str]:
        source, _, dataset_id = key.partition(":")
        try:
            if source == "openml":
                return await asyncio.to_thread(fetch.openml_described, dataset_id)
            if source == "uci":
                return await fetch.uci_candidate(fetcher(), dataset_id)
        except fetch.FetchRefused as error:
            raise Refused(error.reason) from error
        raise Refused("a dataset is named openml:<id> or uci:<id>")

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["candidates"],
        title="Tìm dữ liệu {name} trên OpenML và UCI",
    )
    async def data_search(name: str) -> Result:
        """Search OpenML and UCI by name: each candidate's key, rows, columns and licence from the
        catalogues' metadata (key: openml:<id> or uci:<id>)."""
        found = await search(name)
        made = await context.create_object(
            object_kind="data.candidates",
            data={"name": name, "candidates": [c.as_dict() for c in found]},
        )
        group = {
            c.key: {
                "n": c.rows or 0,
                "count": c.columns or 0,
                "label": f"{c.name} v{c.version}" if c.version else c.name,
            }
            for c in found
        }
        words = [*group, *(cell["label"] for cell in group.values())]
        return Result({"candidates": group}, refs=[made], words=words)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["chosen"],
        title="Chọn dữ liệu {chosen}",
    )
    async def data_choose(
        chosen: str, criteria: list[str], scores_json: str, reason: str
    ) -> Result:
        """Record the choice of a dataset: the criteria (variables, sample size, properties,
        licence) and, for every candidate key, a score per criterion (scores_json:
        {"openml:1": {"rows": 1, ...}}). It waits for the researcher."""
        try:
            scores = json.loads(scores_json or "{}")
        except ValueError as error:
            raise Refused("scores_json is not JSON") from error
        if chosen not in scores:
            raise Refused("the chosen dataset needs its scores")
        missing = [k for k, s in scores.items() if set(criteria) - set(s)]
        if missing:
            raise Refused(f"every criterion needs a score, for {missing[0]}")
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.object_kind == "data.candidates",
                )
                .order_by(StudyRecord.seq.asc())
            )
            known = {
                c["key"]: c
                for row in rows
                for c in ((row.payload or {}).get("data") or {}).get("candidates", [])
            }
        absent = [k for k in scores if k not in known]
        if absent:
            raise Refused(f"{absent[0]} is no candidate of a search of this Workspace")
        made = await context.create_object(
            object_kind="data.choice",
            data={
                "chosen": chosen,
                "criteria": criteria,
                "scores": scores,
                "candidates": [known[k] for k in scores],
                "reason": reason,
            },
        )
        return Result({"chosen": {"n": 1}}, refs=[made])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["taken_in", "rows", "findings"],
        title="Tải dữ liệu {key}",
    )
    async def data_intake(key: str, table: str = "") -> Result:
        """Download a dataset (key openml:<id> or uci:<id>) through the Platform's intake, then
        run the checks. When the search found several datasets of that name, or the package holds
        several tables, ask the researcher first with ask_researcher (options: the keys, or the
        table names); it is refused until they answered."""
        found, description = await candidate(key)
        others = await search(found.name)
        if fetch.ambiguous(others, found) and not await answered(
            context.app_state, context.workspace_id, key
        ):
            raise Refused(
                "several datasets have this name: ask the researcher which one "
                "(ask_researcher, options: their keys) before taking one in"
            )
        if not found.url:
            raise Refused("the catalogue gives no file for this dataset")
        getter = fetcher()
        try:
            got = await getter.get(found.url)
        except fetch.FetchRefused as error:
            raise Refused(error.reason) from error
        data, filename = got.data, f"{found.name}.csv"
        tables = fetch.tables_in(data)
        if len(tables) > 1:
            if not table or not await answered(context.app_state, context.workspace_id, table):
                raise Refused(
                    "the package holds several tables: ask the researcher which one "
                    "(ask_researcher, options: the table names) before taking one in"
                )
            if table not in tables:
                raise Refused("no such table in the package")
        if tables:
            chosen = table or tables[0]
            try:
                data = fetch.member(got.data, chosen, getter.max_bytes)
            except fetch.FetchRefused as error:
                raise Refused(error.reason) from error
            filename = chosen.rsplit("/", 1)[-1]
        version_id, data, filename = await _take_in(
            context, found, got, data, filename, chosen_table=table
        )
        page = await fetch.description_page(getter, found)
        checks = await run(
            lambda r: _checked(r, data, filename, str(version_id), found, description, page)
        )
        return Result(
            {"taken_in": {"n": 1}, "rows": {"n": checks["rows"]},
             "findings": {"n": checks["findings"]}},
            refs=[objects.ref("dataset_version", str(version_id), 1)],
        )  # fmt: skip

    # ---- the context of the data and the thresholds ------------------------------------------

    async def answer_text(call_id: str) -> str:
        """The researcher's answer to a question of this Workspace, by its call id."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.kind == "approval.decided",
                )
            )
            for r in rows:
                payload = r.payload or {}
                if payload.get("call_id") == call_id and payload.get("answer"):
                    return str(payload["answer"])
        raise Refused(f"no answer of the researcher to {call_id}")

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled", "uncertain"],
        title="Chốt bối cảnh dữ liệu: {domain}",
    )
    async def data_settle_context(
        domain: str,
        certainty: str,
        evidence_json: str,
        alternatives_json: str = "[]",
        datasheet_json: str = "{}",
        reason: str = "",
    ) -> Result:
        """Settle the context of the data yourself (no one has to confirm it): the domain, the
        evidence (a JSON list of items, each {"ref": ...}: "column:<name>", a finding id, a
        document's sha256 with a word-for-word "quote", or "answer:<call_id>" with a "quote" of
        the researcher's answer to a plain question you asked), the readings you set aside
        (JSON list of {"reading", "why_not"}), certainty "settled" or "uncertain" (the evidence
        leaves it open, the researcher could not say), and the datasheet (JSON object of
        creator, purpose, funding, unit_of_observation, sampling, collection, time_and_place,
        intended_uses; leave out what nobody knows). Read the Skill dataset-context first."""
        try:
            evidence = json.loads(evidence_json or "[]")
            alternatives = json.loads(alternatives_json or "[]")
            datasheet = json.loads(datasheet_json or "{}")
        except ValueError as error:
            raise Refused("evidence_json, alternatives_json and datasheet_json are JSON") from error
        if not isinstance(evidence, list) or not all(isinstance(e, dict) for e in evidence):
            raise Refused("evidence_json is a list of objects with a ref")
        kept: list[dict[str, Any]] = []
        answers: list[tuple[str, str]] = []
        for item in evidence:
            target = str(item.get("ref") or "")
            if target.startswith("answer:"):
                call_id = target.removeprefix("answer:")
                answers.append((call_id, await answer_text(call_id)))
            kept.append(item)

        def settle(r):
            items = []
            for item in kept:
                target = str(item.get("ref") or "")
                if target.startswith("answer:"):
                    call_id = target.removeprefix("answer:")
                    text = dict(answers)[call_id]
                    doc = add_document(r, f"researcher answer {call_id}", text, ANSWER_SOURCE)
                    item = {**item, "ref": doc.sha256}
                items.append(item)
            return service.settle_data_context(
                r, by, domain=domain, certainty=certainty, evidence=items,
                alternatives=alternatives if isinstance(alternatives, list) else [],
                datasheet=datasheet if isinstance(datasheet, dict) else {},
                reason=reason or None,
            )  # fmt: skip

        made = await run(settle)
        await service.mark_stale_after_context(
            context.app_state, context.workspace_id, made["context"], made["replaced"]
        )
        state = made["context"]["certainty"]
        return Result({state: {"n": 1}}, refs=[ref("datacontext", made["context"]["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["added", "runs", "looks"],
        title="Kiểm khoảng hợp lệ của {column}",
    )
    async def data_add_range_check(
        column: str,
        evidence: list[str],
        source_json: str,
        reason: str,
        low: float | None = None,
        high: float | None = None,
        counts_json: str = "{}",
    ) -> Result:
        """Record what your own code found outside a valid range of a column (an age of 0 to
        120, a count never below 0), set from the settled context, never from a list. Run the
        check in the sandbox first and print the bounds you used and the counts: ``evidence`` is
        that run's id. ``source_json`` says where the range comes from: {"kind": "document",
        "ref": <sha256>, "quote": <word for word>}, {"kind": "context", "ref": <context id>} or
        {"kind": "reasoning", "said": <your reasoning>}. A range without a source is refused.
        Nothing is changed in the data; the finding keeps its readings open."""
        try:
            source = json.loads(source_json or "{}")
            counts = json.loads(counts_json or "{}")
        except ValueError as error:
            raise Refused("source_json and counts_json are JSON") from error
        if not isinstance(source, dict):
            raise Refused("source_json is an object with a kind")
        if isinstance(source.get("ref"), str):
            source = {**source, "ref": core_id(source["ref"])}
        made = await run(
            lambda r: add_range_check(
                service.cleaning(r), column=column, low=low, high=high, source=source,
                evidence=[core_id(e) for e in evidence], reason=reason,
                counts=counts if isinstance(counts, dict) else {},
            )
        )  # fmt: skip
        return Result(
            {"added": {"n": 1}, "runs": {"n": made.attempts["runs"]},
             "looks": {"n": made.attempts["looks"]}},
            refs=[ref("finding", made.id)],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["changed", "stale"],
        title="Đổi ngưỡng {field} thành {value}",
    )
    async def data_propose_params(field: str, value: str, reason: str) -> Result:
        """Propose a change of one threshold of this Workspace (a field of Params; ``value`` as
        JSON, e.g. 10 or 0.05), with why. It waits for the researcher; approved, it is written to
        the Study Record and what the old threshold made goes stale. The bounds of the integrity
        rules (min_cell, the false discovery rate of a correction) cannot be crossed."""
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        who = f"{reviewer} (proposed by {by})"
        made = await run(lambda r: service.change_param(r, field, parsed, reason, who))
        stale = await service.mark_stale_after_params(
            context.app_state, context.workspace_id, made["change"], made["computed"]
        )
        return Result(
            {"changed": {"n": 1}, "stale": {"n": stale}},
            refs=[ref("paramschange", made["change"]["id"])],
        )

    return [
        data_add_finding,
        data_reject_finding,
        data_settle_context,
        data_add_range_check,
        data_propose_params,
        data_propose_meaning,
        data_confirm_role,
        data_declare_no_outcome,
        data_documents,
        data_read_document,
        data_search_document,
        data_extract_from_document,
        ask_researcher,
        data_add_chart,
        data_outcome_chart,
        data_search,
        data_choose,
        data_intake,
    ]


def _checked(record, data, filename, version_id, found, description, page) -> dict[str, Any]:
    checked = service.run_checks(
        record, data, filename, version_id, outcome=found.target, positive=None
    )
    if description:
        add_document(record, f"{found.key} description", description, DOCUMENT_SOURCE)
    if page is not None:
        try:
            text = extract_text("page.html", page.data)
            add_document(record, f"{found.key} page", text, DOCUMENT_SOURCE, page.sha256)
        except CleaningError:
            pass  # a page without text, or too long to keep: the data are taken in all the same
    latest = service.latest(record)
    return {"rows": latest.rows, "findings": checked["findings"]}


async def _take_in(
    context, found, got, data: bytes, filename: str, *, chosen_table: str
) -> tuple[UUID, bytes, str]:
    """The file as a version of a project dataset, by the Platform's intake (the raw file, then
    its Intake): the URL, the date, the hash and the licence in its source. The version the
    Workspace reads, with its table: the Intake when the core built one, else the raw file."""
    state = context.app_state
    store = state.file_store
    async with state.session_factory() as db:
        name = f"{found.name} ({found.key})"[:200]
        settings, dataset_id = await upload_target(db, context.study_id, name)
        await db.rollback()
        csv = await receive_csv(
            filename,
            io.BytesIO(data),
            store,
            uuid4(),
            context.study_id,
            dataset_id,
            state.settings.dataset_max_upload_bytes,
            settings,
        )
        csv = dataclasses.replace(
            csv,
            source_type="public",
            source_details={
                "source": found.source,
                "record_id": found.id,
                "version": found.version,
                "file_url": got.url,
                "fetched_at": got.fetched_at,
                "sha256": got.sha256,
                "license": found.license,
                "table": chosen_table or None,
            },
            audit_details={"source": found.source, "record_id": found.id, "file_url": got.url},
        )
        # After the rollback, which expires what the session held, as the public import does.
        creator = await db.get(User, context.user_id)
        principal = Principal(user=creator, session=None, raw_secret="")
        _, version, _ = await create_dataset_with_version(
            db,
            store,
            project_id=context.study_id,
            principal=principal,
            dataset_id=dataset_id,
            name=name,
            description=None,
            csv=csv,
            request_id=None,
        )
        intake = await db.scalar(
            select(PlatformVersion).where(
                PlatformVersion.parent_version_id == version.id, PlatformVersion.kind == "intake"
            )
        )
        if intake is None:
            return version.id, data, filename
        return intake.id, await parent_table(db, store, intake), TABLE_NAME
