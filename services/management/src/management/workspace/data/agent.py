"""The data agent's own tools, beside the cleaning tools of ``tools``: findings with evidence,
rejections, the column dictionary, questions to the researcher, and choosing and taking in a
public dataset.

- A finding of the agent and a rejection need evidence on the same data version (a run of the
  sandbox that ended ok, or a finding of the library). The core refuses otherwise and the model
  gets why. A number of their text that the evidence does not give is warned about
  (``NumberWarning``), not refused.
- A rejection is written at once (no approval); the researcher takes it back by a route.
- ``ask_researcher`` follows Question -> Context -> Options -> Explanation -> Response. Its kind
  is ``self_answerable`` (refused: find it yourself), ``method`` (the agent chose; it does not
  wait, the researcher may change it later), ``fact`` (only the data's source knows: asked in
  plain words) or ``value`` (a goal or a value: a recommended option and each option's
  consequence). A question already answered in this Workspace is refused with its answer. The
  response is one of five: ``choose``, ``answer``, ``clarify`` (the agent answers, then asks
  again), ``delegate`` (code writes the safe default, a claim lowered on the question's scope
  only, a limitation and a question for the instructor) or ``defer`` (the question stays open
  and the tools that depend on it are refused until it is answered). An answer of fact is
  checked by the independent critic against the documents and the data (``critic.check_answer``);
  a contradiction comes back with its evidence and the answer is never overwritten.
- The agent settles a column's role (``data_confirm_role``) and when a column is known
  (``data_settle_timing``) itself, with evidence; the researcher corrects either by a route, and
  the record keeps who settled (``agent:<role>``) apart from who corrected.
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

from logos_agent import (
    Option,
    PhaseNow,
    Refused,
    Result,
    Skill,
    ToolSpec,
    answer_of,
    approved_of,
    option_value,
    tool,
)
from logos_data import decisions as decisions_core
from logos_data import handoff as handoff_core
from logos_data.cleaning import CleaningError
from logos_data.context import add_range_check
from logos_data.dictionary import (
    add_document,
    confirm_role,
    extract_text,
    propose_meaning,
    roles_of,
)
from logos_data.objects import DatasetVersion, Document
from pydantic import BaseModel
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
from management.workspace.data.lifecycle import opening, published_from_recipe
from management.workspace.data.store import Actor, core_id, object_id
from management.workspace.data.tables import TABLE_NAME, cached_parent
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record, study_reads, study_writes

ASK = "ask_researcher"
SKILLS_ENV = "LOGOS_AGENT_SKILLS"
SKILL_READ = "skill.read"
SKILL_UPGRADE_OFFERED = "skill.upgrade_offered"
SKILL_UPGRADED = "skill.upgraded"
KINDS = ("self_answerable", "method", "fact", "value")
CLAIM_LOWERED = "claim.lowered"
#: What a ``delegate`` response writes: the safe default, the claim lowered on the question's
#: scope, the limitation, the question for the instructor.
DELEGATE_RECORDS = ("ask.safe_default", CLAIM_LOWERED, "ask.limitation", "ask.instructor")
DEFERRED = "ask.deferred"
RESOLVED = "ask.resolved"
CLARIFIED = "ask.clarified"
METHOD_CHOSEN = "ask.method_chosen"
#: A question asked: the recommended option applies provisionally until the researcher answers.
ASK_OPEN = "ask.open"
#: The researcher's answer to a question, given later from the list of decisions.
ASK_ANSWERED = "ask.answered"
PROVISIONAL_NEXT = (
    "go on now with the recommended option: apply it with its tool, which records it "
    "provisional; the researcher may answer later from their list of decisions"
)
#: where the agent looks before it asks what it could find itself
SOURCES = (
    "data_documents: the source documents, quoted word for word",
    "the findings and the column profile of the library's checks",
    "your own code in the sandbox, on the data version",
)
ASK_DESCRIPTION = """Ask the researcher, framed as Question -> Context -> Options -> Explanation.
``kind``: ``self_answerable`` (you could find it yourself: this is refused, look it up), ``method``
(you choose how to do something: give your choice as the recommended option; it does not wait,
the researcher is told and may change it later), ``fact`` (only the data's source knows it) or
``value`` (a goal or a value: options with the recommended one and each one's consequence).
``context``: what you saw that leads to the question, with the ids of the records (findings,
runs, documents). ``explanation``: why the researcher, not you, must decide. ``safe_default``:
what applies when they hand the decision to the system. ``scope``: the columns the question is
about. ``blocks``: the tools that must wait if they leave it for later. ``items``: the ids of the
researcher's items of the list of work this question serves, all of one kind (the timing of
several columns goes in one question, one line each); a question that serves no open item of the
researcher is refused. A step waiting is decided on its own approval card, never by a question.
An option the researcher fills in with their own words (``own_words``) is no answer until they
write them.

Ask for context, not technical classification: ask what the researcher knows in plain words and
settle the technical class (the domain, a column's role, why values are missing, whether a value
leaks the outcome) yourself, with evidence.
Right: "Where does this data come from, and what is one row?" / "When is this value written
down: before or after the moment you want to predict?"
Wrong: "Is the missingness MCAR, MAR or MNAR?" / "Is this a leakage feature?" / "What is
the role of column y?"
A question already answered in this Workspace is refused with its answer: do not ask it again."""


class MeaningItem(BaseModel):
    """One column of ``data_propose_meaning``: its meaning, role and unit, and the document
    (its sha256) with the words that say so."""

    column: str
    meaning: str
    role: str
    unit: str = ""
    document: str = ""
    quote: str = ""


class Context(BaseModel):
    """What the agent saw, and the records it saw it in."""

    seen: str
    refs: list[str]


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


def _refusal(code: str, message: str, **more: Any) -> str:
    return json.dumps({"code": code, "message": message, **more}, ensure_ascii=False)


def _text(value: Any) -> str:
    return str(value or "").strip()


def question_problem(arguments: dict[str, Any]) -> str | None:
    """Why a question is not fit to ask (a JSON refusal with its ``code``), or None. Every
    question needs its text, its context and its explanation; a ``self_answerable`` one is sent
    back with where to look; a ``value`` one needs options, each with its consequence, one of them
    recommended; a ``method`` one needs the option chosen (the recommended one)."""
    kind = arguments.get("kind")
    if not _text(arguments.get("question")):
        return _refusal("missing_question", "a question needs its text")
    if kind not in KINDS:
        return _refusal("unknown_kind", "kind is self_answerable, method, fact or value")
    if kind == "self_answerable":
        return _refusal(
            "find_it_yourself",
            "you can find this yourself: look it up, then settle it with its evidence",
            sources=list(SOURCES),
        )
    context = arguments.get("context")
    seen = context.get("seen") if isinstance(context, dict) else context
    if not _text(seen):
        return _refusal("missing_context", "say what you saw that leads to the question")
    if not _text(arguments.get("explanation")):
        return _refusal("missing_explanation", "say why the researcher, not you, must decide")
    if not _text(arguments.get("safe_default")):
        return _refusal("missing_safe_default", "say what applies if the system decides")
    options = [o for o in arguments.get("options") or [] if isinstance(o, dict)]
    recommended = [o for o in options if o.get("recommended")]
    if (
        len(options) < 2
        or len(recommended) != 1
        or not all(_text(o.get("label")) and _text(o.get("consequence")) for o in options)
    ):
        return _refusal(
            "needs_options",
            "every question offers two or more options, each with its consequence, and exactly "
            "one recommended: the researcher picks one or writes their own, never has to type",
        )
    if kind == "fact" and not any(_text(o.get("value")) == UNKNOWN_OPTION for o in options):
        return _refusal(
            "fact_needs_unknown",
            f"a question of fact offers an option with value {UNKNOWN_OPTION!r} (the researcher "
            "does not know), with its safe consequence",
        )
    return None


#: The value of the option a question of fact offers for "I do not know".
UNKNOWN_OPTION = "unknown"


def waits(arguments: dict[str, Any]) -> bool:
    """No question waits: the recommended option applies provisionally and the researcher
    answers whenever they want, from their list of decisions."""
    return False


async def _decisions(app_state, workspace_id: UUID) -> list[dict[str, Any]]:
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_(("approval.requested", "approval.decided")),
            )
            .order_by(StudyRecord.seq.asc())
        )
        return [{**(r.payload or {}), "record": r.kind} for r in rows]


async def answer_given(app_state, workspace_id: UUID, question: str) -> str | None:
    """The researcher's answer (``choose`` or ``answer``) to the same question asked before in
    this Workspace, or None."""
    rows = await _decisions(app_state, workspace_id)
    asked = {
        r.get("call_id"): _text(r.get("question"))
        for r in rows
        if r["record"] == "approval.requested" and r.get("tool") == ASK
    }
    for r in reversed(rows):
        if (
            r["record"] == "approval.decided"
            and r.get("response") in ("choose", "answer")
            and asked.get(r.get("call_id")) == _text(question)
        ):
            return str(r.get("answer"))
    return None


async def open_items(app_state, workspace_id: UUID, actor: Actor) -> list[dict[str, Any]]:
    """The items the researcher decides and has not, in any phase
    (``service.researcher_items``)."""
    known = await known_of(app_state, workspace_id)
    return await jobs_of(app_state).run(
        app_state, workspace_id, lambda r: service.researcher_items(r, known=known), actor,
    )  # fmt: skip


quoted_evidence = service.quoted_evidence
#: The seal the agent proposed, waiting for the researcher's click; an item left for later.
SEAL_PROPOSED = "seal.proposed"
DECISION_DEFERRED = "decision.deferred"


async def _rows_of(app_state, workspace_id: UUID, kinds: tuple[str, ...]) -> list[Any]:
    async with study_reads(app_state, workspace_id) as db:
        return list(
            await db.scalars(
                select(StudyRecord)
                .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind.in_(kinds))
                .order_by(StudyRecord.seq.asc())
            )
        )


async def answer_record(app_state, workspace_id: UUID, call_id: str) -> dict[str, Any] | None:
    """The researcher's answer by the call id of its question (``approval.decided``), or by the
    id of an answer given later from the list of decisions (``ask.answered``)."""
    for r in reversed(await _rows_of(app_state, workspace_id, ("approval.decided", ASK_ANSWERED))):
        payload = r.payload or {}
        if call_id in (payload.get("call_id"), payload.get("answer_id")) and payload.get("answer"):
            return {**payload, "record": r.kind}
    return None


async def answer_binds(app_state, workspace_id: UUID, call_id: str, item: str, value: str) -> bool:
    """Whether the answer ``call_id`` answers the item ``item`` choosing ``value``: an answer
    given from the list of decisions names its item and value; one given to a question waiting
    in a turn counts when the question named the item and the option chosen carries the value."""
    found = await answer_record(app_state, workspace_id, call_id)
    if found is None:
        return False
    if found["record"] == ASK_ANSWERED:
        return found.get("item") == item and str(found.get("value")) == value
    for r in await _rows_of(app_state, workspace_id, ("tool.started",)):
        payload = r.payload or {}
        if payload.get("call_id") != call_id or payload.get("tool") != ASK:
            continue
        arguments = payload.get("arguments") or {}
        chosen = option_value(arguments, str(found.get("answer")))
        return item in (arguments.get("items") or []) and chosen == value
    return False


async def propose_seal(app_state, workspace_id: UUID, user_id: UUID, proposal: dict) -> None:
    """Record the seal the agent proposes: it waits for the researcher's click."""
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=SEAL_PROPOSED,
            payload={"summary": f"Agent đề xuất niêm phong theo {proposal['method']}; chờ bạn "
                     "bấm.", **proposal},
            actor_kind="agent", actor_user_id=user_id, actor_label=str(proposal.get("by")),
        )  # fmt: skip


async def defer_item(app_state, workspace_id: UUID, user_id: UUID, item: str, on: bool) -> None:
    """The researcher leaves an item for later (``on``), or takes it back."""
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=DECISION_DEFERRED,
            payload={"summary": f"Để sau: {item}" if on else f"Bỏ để sau: {item}",
                     "item": item, "deferred": on},
            actor_kind="user", actor_user_id=user_id, actor_label=None,
        )  # fmt: skip


def item_of_call(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """The id of the item of work a call of the agent decides, by the same rules the items
    take their ids (``decisions``), None for a call that decides none."""
    a = arguments or {}
    if tool_name in ("data_approve_step", "data_reject_step"):
        return f"step:{core_id(str(a.get('step_id')))}"
    if tool_name in ("data_approve_feature", "data_reject_feature"):
        return f"feature:{core_id(str(a.get('feature_id')))}"
    if tool_name == "data_confirm_role" and a.get("role") == "outcome":
        return "outcome"
    if tool_name == "data_declare_no_outcome":
        return "outcome"
    if tool_name == "data_settle_timing":
        return f"timing:{a.get('column')}"
    if tool_name == "data_propose_params":
        return f"params:{a.get('field')}"
    if tool_name == "propose_phase_change":
        return f"phase:{a.get('to')}"
    if tool_name == "data_choose":
        return "data_version"
    return None


async def waiting_calls(app_state, workspace_id: UUID) -> dict[str, dict[str, Any]]:
    """The calls of the agent waiting for the researcher now, by the item they decide: each its
    ``turn_id`` (its session's waiting turn) and ``call_id``."""
    rows = await _rows_of(app_state, workspace_id, ("approval.requested", "approval.decided"))
    asked: dict[str, Any] = {}
    for r in rows:
        payload = r.payload or {}
        call = str(payload.get("call_id"))
        if r.kind == "approval.requested":
            asked[call] = r
        else:
            asked.pop(call, None)
    out: dict[str, dict[str, Any]] = {}
    for call, r in asked.items():
        payload = r.payload or {}
        item = item_of_call(str(payload.get("tool")), payload.get("arguments") or {})
        if item is not None:
            out[item] = {"turn_id": payload.get("turn_id"), "call_id": call}
    return out


async def known_of(app_state, workspace_id: UUID) -> decisions_core.Known:
    """What the platform knows of the items of work (``decisions.Known``)."""
    from management.workspace.data import critic  # it imports this module

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        published = await published_from_recipe(db, workspace)
        unsealed = await opening(db, workspace) is not None
        latest = await critic.latest(db, workspace)
    found = await critic.state_of(app_state, workspace)
    disagreements = []
    if latest is not None and latest["state"] == "done":
        for i, d in enumerate(latest["critique"].get("disagreements", [])):
            if d.get("status") == critic.OPEN and not d.get("resolved"):
                disagreements.append({"index": i, "text": d.get("text")})
    deferred: dict[str, bool] = {}
    seal = None
    for r in await _rows_of(app_state, workspace_id, (DECISION_DEFERRED, SEAL_PROPOSED)):
        payload = r.payload or {}
        if r.kind == DECISION_DEFERRED:
            deferred[str(payload.get("item"))] = bool(payload.get("deferred"))
        else:
            seal = {k: payload.get(k) for k in ("method", "fraction", "columns", "by")}
    return decisions_core.Known(
        published=published,
        critique=None if found is None else found["state"],
        deferred=frozenset(k for k, on in deferred.items() if on),
        waiting={
            k: v["call_id"] for k, v in (await waiting_calls(app_state, workspace_id)).items()
        },
        disagreements=tuple(disagreements),
        seal_proposed=seal,
        failed=await entry_failures(app_state, workspace_id),
        unsealed=unsealed,
    )


def item_problem(asked: list[str], open_: list[dict[str, Any]]) -> str | None:
    """Why the items a question names are not ones a question may serve, or None: each an open
    item of the researcher of a kind a question serves (``handoff.ASKED``), all of one kind."""
    askable = [i for i in open_ if i["kind"] in service.ASKED]
    by_id = {i["id"]: i for i in askable}
    shown = [f"{i['id']} ({i['kind']}): {i['text']}" for i in askable]
    carded = [i["id"] for i in open_ if i["kind"] not in service.ASKED]
    if not asked or any(a not in by_id for a in asked):
        return _refusal(
            "no_researcher_item",
            "a question serves an open item of the researcher, named by its id; what code can "
            "check or a document says is no question, and a step waiting is decided on its own "
            "approval card",
            open_items=shown, on_cards=carded,
        )  # fmt: skip
    if len({by_id[a]["kind"] for a in asked}) > 1:
        return _refusal(
            "one_kind_per_question", "one question serves items of one kind", open_items=shown
        )
    return None


def asks_for(app_state, workspace_id: UUID, actor: Actor | None = None):
    """The check of a question in this Workspace: ``question_problem``, then the items it serves
    (``item_problem``; a method the agent chose informs and serves none), then a question already
    answered here is refused with its answer."""

    async def check(arguments: dict[str, Any]) -> str | None:
        problem = question_problem(arguments)
        if problem is not None:
            return problem
        if arguments.get("kind") != "method" and actor is not None:
            asked = [str(i) for i in arguments.get("items") or []]
            problem = item_problem(asked, await open_items(app_state, workspace_id, actor))
            if problem is not None:
                return problem
        given = await answer_given(app_state, workspace_id, str(arguments.get("question")))
        if given is not None:
            return _refusal(
                "already_answered", "the researcher answered this already", answer=given
            )
        return None

    return check


async def open_questions(app_state, workspace_id: UUID) -> list[dict[str, Any]]:
    """The questions left for later and not answered since, each with the tools it blocks."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_((DEFERRED, RESOLVED)),
            )
            .order_by(StudyRecord.seq.asc())
        )
        found: dict[str, dict[str, Any]] = {}
        for r in rows:
            question = _text((r.payload or {}).get("question"))
            if r.kind == DEFERRED:
                found[question] = dict(r.payload or {})
            else:
                found.pop(question, None)
        return list(found.values())


def blocked_of(app_state, workspace_id: UUID):
    """Why a tool may not run now: a question it depends on was left for later."""

    async def blocked(name: str) -> str | None:
        for item in await open_questions(app_state, workspace_id):
            if name in (item.get("blocks") or []):
                return (
                    f"this waits on a question the researcher left for later: "
                    f"{item.get('question')}; do other work, or ask it again later"
                )
        return None

    return blocked


async def answered(app_state, workspace_id: UUID, answer: str) -> bool:
    """Whether a question of this Workspace settled ``answer``: the researcher answered it (on a
    card, or in their list of decisions), or it was asked and ``answer`` is the recommended
    option the agent goes on with provisionally (decision-rights-1: a question never waits)."""
    async with study_reads(app_state, workspace_id) as db:
        rows = await db.scalars(
            select(StudyRecord).where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_(("approval.decided", ASK_OPEN, ASK_ANSWERED)),
            )
        )
        carded = False
        last: dict[str, str] = {}  # per item, the last word: an answer replaces the choice
        for r in rows:
            p = r.payload or {}
            if r.kind == "approval.decided":
                carded = carded or (p.get("tool") == ASK and p.get("answer") == answer)
            elif r.kind == ASK_OPEN:
                for item in p.get("items") or [""]:
                    last[str(item)] = str(p.get("value") or p.get("chosen"))
            else:
                last[str(p.get("item"))] = str(p.get("value"))
        return carded or answer in last.values()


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

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["classified", "status"],
        title="Phân loại phát hiện {finding_id}",
    )
    async def data_classify_finding(
        finding_id: str,
        status: Literal["error", "signal", "unknown"],
        reason: str,
        evidence_json: str,
    ) -> Result:
        """Classify a finding yourself: an error (a step must answer it), a signal (it is
        real), or unknown (the evidence leaves it open). ``evidence_json``: a JSON list of items
        with a ``ref``: a run id of yours that ended ok, a finding id of the library, an
        Evidence id, ``column:<name>``, or a document's sha256 with a word-for-word ``quote``.
        Without evidence it is refused. The researcher may correct it."""
        try:
            evidence = json.loads(evidence_json or "[]")
        except ValueError as error:
            raise Refused("evidence_json is JSON") from error
        if (
            not isinstance(evidence, list)
            or not evidence
            or not all(isinstance(e, dict) and _text(e.get("ref")) for e in evidence)
        ):
            raise Refused("classifying needs evidence: a JSON list of objects, each with a ref")

        def classify(r) -> Any:
            problem = service.classification_evidence(r, evidence)
            if problem:
                raise CleaningError(problem)
            return service.cleaning(r).classify(core_id(finding_id), status, reason, by)

        made = await run(classify)
        return Result(
            {"classified": {"n": 1}, "status": status}, refs=[ref("finding", made.id)],
            words=[status],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded"],
        title="Ghi lý do không cần bước cho {finding_id}",
    )
    async def data_no_step(finding_id: str, reason: str) -> Result:
        """Say why an error needs no cleaning step (its item ``answer:<finding>``): the reason is
        kept and shown in the handoff."""
        if not reason.strip():
            raise Refused("say why the error needs no step")
        made = await run(
            lambda r: service.decide(
                r, f"answer:{core_id(finding_id)}", "not_applicable", None, reason, by
            )
        )
        return Result({"recorded": {"n": 1}}, refs=[ref("decisionnote", made["note"]["id"])])

    # ---- the dictionary ---------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["sourced", "unsourced", "refused"],
        title="Đề xuất nghĩa của cột",
    )
    async def data_propose_meaning(items: list[MeaningItem]) -> Result:
        """Propose what several columns mean in one call: each item a column, its meaning, unit
        and role, quoting a source document word for word (``document`` is its sha256). Each
        item is checked on its own: a quote not found leaves that column unsourced, an item
        that is wrong (no such column or document) is refused, and neither touches the
        others."""
        if not items:
            raise Refused("give at least one item")

        def propose_all(r) -> list[tuple[str, Any]]:
            work = service.cleaning(r)
            out: list[tuple[str, Any]] = []
            for item in items:
                try:
                    out.append((item.column, propose_meaning(
                        work, column=item.column, meaning=item.meaning, role=item.role, by=by,
                        unit=item.unit or None, document_sha256=item.document or None,
                        quote=item.quote or None,
                    )))  # fmt: skip
                except CleaningError as error:
                    out.append((item.column, str(error)))
            return out

        made = await run(propose_all)
        counts: dict[str, Any] = {}
        refused: list[str] = []
        for column, got in made:
            if isinstance(got, str):
                refused.append(f"{column}: {got}")
                state = "refused"
            else:
                state = "sourced" if got.sourced else "unsourced"
            counts.setdefault(state, {"n": 0})["n"] += 1
        if refused:
            counts["why_refused"] = refused
        return Result(
            counts,
            refs=[ref("columnmeaning", got.id) for _, got in made if not isinstance(got, str)],
            words=["why_refused", *refused],
        )

    async def by_researcher(evidence: list[dict[str, Any]], item: str, value: str) -> bool:
        """Whether the evidence holds the researcher's answer to this very item with this very
        value (``answer_binds``): only then is their word the decision; any other answer quoted
        leaves the agent's choice provisional."""
        for e in evidence:
            target = str(e.get("ref") or "")
            if target.startswith("answer:") and await answer_binds(
                context.app_state, context.workspace_id, target.removeprefix("answer:"), item,
                value,
            ):  # fmt: skip
                return True
        return False

    async def evidenced(evidence_json: str) -> list[dict[str, Any]]:
        """The evidence of something the agent settles: a JSON list of items with a ``ref`` (a
        finding id, ``column:<name>``, a document's sha256 with a word-for-word ``quote``, or
        ``answer:<call_id>`` of the researcher's answer). An answer must exist."""
        try:
            items = json.loads(evidence_json or "[]")
        except ValueError as error:
            raise Refused("evidence_json is JSON") from error
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(i, dict) and _text(i.get("ref")) for i in items)
        ):
            raise Refused("settling needs evidence: a JSON list of objects, each with a ref")
        for item in items:
            target = str(item["ref"])
            if target.startswith("answer:"):
                await answer_text(target.removeprefix("answer:"))
        return items

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled", "provisional"],
        title="Chốt vai trò {role} của cột {column}",
    )
    async def data_confirm_role(column: str, role: str, evidence_json: str, reason: str) -> Result:
        """Settle the role of an important column yourself, with evidence (``evidence_json``: a
        JSON list of {"ref": ...}, a finding id, "column:<name>", a document's sha256 with a
        word-for-word "quote", or "answer:<call_id>" of what the researcher told you). A role is
        one of: outcome, measure (measured on the unit), unit (names the unit a row belongs to),
        time (when the row was observed: a date, a year, a wave), weight, stratum and cluster
        (the survey's design), identifier (names the row), other. The structural roles set how
        the rows are split and checked, with or without an outcome: the profile and the checks
        run again, and what the old roles made goes stale. Ask them about the context in plain
        words if you need it, never "what is the role of this column"; they may correct your
        choice. Role outcome declares an outcome, as the check's declaration does; a table may
        have several (heating and cooling): the first is the one the cleaning follows, and each is
        sealed and hidden from code alike. Which column is the outcome is the researcher's
        decision: without their answer to the item ``outcome`` choosing this column
        (``answer:<id>``) it is recorded provisional and only adds a protected column while
        another outcome holds; with it, it changes the outcome to this column."""
        evidence = await evidenced(evidence_json)
        decided = role == "outcome" and (
            approved_of() or await by_researcher(evidence, "outcome", column)
        )
        who = str(context.user_id) if decided else decisions_core.PROVISIONAL_BY

        def confirm(r) -> tuple[Any, int, list[str]]:
            cleaning = service.cleaning(r)
            before = roles_of(r, cleaning.version.id)
            made = confirm_role(cleaning, column, role, by)
            late = []
            if role == "outcome":
                if decided and cleaning.declaration() is not None:
                    late = cleaning.change_outcome(column, who)[1]
                else:
                    late = cleaning.declare_outcome(column, by=who, provisional=not decided)[1]
            stale = service.rerun_after_roles(r, before, force=role == "outcome")
            return made, len(late), stale

        made, late, stale = await run(confirm)
        await service.mark_stale_after_role(
            context.app_state, context.workspace_id, made.model_dump(mode="json"), stale
        )
        await note(
            "role.settled", f"Agent chốt vai trò {role} của cột {column}; bạn có thể sửa.",
            column=column, role=role, evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        if late:
            await note(
                CLAIM_LOWERED,
                f"{late} runs of code read {column} before it was declared the outcome: the "
                "Workspace's claims are exploratory.",
                column=column,
                claim="exploratory",
            )
        provisional = int(role == "outcome" and not decided)
        return Result(
            {"settled": {"n": 1}, "provisional": {"n": provisional}},
            refs=[ref("columnmeaning", made.id)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled", "forbidden", "provisional"],
        title="Chốt thời điểm biết cột {column}",
    )
    async def data_settle_timing(
        column: str, known_before: bool, evidence_json: str, reason: str
    ) -> Result:
        """Settle yourself whether ``column`` is known before the outcome, with evidence (as for
        data_confirm_role); a column known only after it is handed on as a forbidden predictor.
        Ask the researcher about the context in plain words ("when is this value written down:
        before or after the moment you want to predict?"), never "is this column leakage"; they
        may correct it. "Known only after" (the safe side) is yours with evidence. "Known before"
        needs a word-for-word quote of a document or the researcher's answer to this item
        choosing ``known_before``; without either the column is recorded provisionally as known
        only after (forbidden), and "known before" is offered to the researcher."""
        evidence = await evidenced(evidence_json)
        item = f"timing:{column}"
        settled_by = by
        provisional = False
        if known_before and not (
            approved_of()
            or await by_researcher(evidence, item, "known_before")
            or await run(lambda r: quoted_evidence(r, evidence))
        ):
            known_before, provisional = False, True
            settled_by = decisions_core.PROVISIONAL_BY
            reason = f"{reason} (proposed: known before; no quote nor answer of the researcher)"
        made = await run(
            lambda r: service.answer_timing(r, column, known_before, reason, settled_by)
        )
        await note(
            "timing.settled",
            f"Agent chốt: cột {column} {'có' if known_before else 'không có'} trước outcome; "
            "bạn có thể sửa.",
            column=column, known_before=known_before, evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        forbidden = 0 if made["constraint"] is None else 1
        return Result(
            {
                "settled": {"n": 1},
                "forbidden": {"n": forbidden},
                "provisional": {"n": int(provisional)},
            },
            refs=[ref("timinganswer", made["answer"]["id"])],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Chốt mỗi dòng là một trường hợp",
    )
    async def data_declare_one_row_per_case(evidence_json: str, reason: str) -> Result:
        """Settle, with evidence (as for data_confirm_role), that each row is one case and no
        unit repeats: the unit of observation is the row. Use it when no column names a unit;
        a description of a population needs the unit settled one way or the other."""
        evidence = await evidenced(evidence_json)
        made = await run(lambda r: service.one_row_per_case(r, by))
        await note(
            "unit.settled", "Agent chốt: mỗi dòng là một trường hợp; bạn có thể sửa.",
            evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        return Result({"settled": {"n": 1}}, refs=[ref("constraint", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        guided=True,
        words=["declared", "provisional"],
        title="Khai báo dữ liệu chưa có outcome",
    )
    async def data_declare_no_outcome(evidence_json: str = "[]") -> Result:
        """Declare that the data has no outcome (yet): code may then run on every column.
        Declaring an outcome later turns every run before into a look at it. It is the
        researcher's decision: without their answer to the item ``outcome`` choosing none
        (value ``none``, in ``evidence_json`` as ``answer:<id>``) it is recorded provisional."""
        evidence = json.loads(evidence_json or "[]") if evidence_json.strip() else []
        if not isinstance(evidence, list):
            raise Refused("evidence_json is a JSON list")
        decided = approved_of() or await by_researcher(evidence, "outcome", "none")
        who = str(context.user_id) if decided else decisions_core.PROVISIONAL_BY

        def declare(r):
            work = service.cleaning(r)
            if work.declaration() is None:
                return work.declare_no_outcome(by=who, provisional=not decided)
            return work.change_outcome(None, who, provisional=not decided)[0]

        made = await run(declare)
        return Result(
            {"declared": {"n": 1}, "provisional": {"n": int(not decided)}},
            refs=[ref("constraint", made.id)],
        )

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
        the column dictionary as sourced. code (with the column and the value, such as -1) says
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
        asks=asks_for(context.app_state, context.workspace_id, actor),
        waits=waits,
        words=["response", "answer", "chosen", "clarify", "safe_default", "blocked", "next",
               "contradiction", "evidence", "method", "choose", "delegate", "defer", "quotes",
               "provisional", "value"],
        title="Hỏi bạn",
    )  # fmt: skip
    async def ask_researcher(
        question: str,
        kind: Literal["self_answerable", "method", "fact", "value"],
        context: Context,
        options: list[Option],
        explanation: str,
        safe_default: str,
        scope: list[str],
        blocks: list[str],
        items: list[str] | None = None,
    ) -> Result:
        arguments = {
            "question": question, "kind": kind, "context": context.model_dump(),
            "options": [o.model_dump() for o in options], "explanation": explanation,
            "safe_default": safe_default, "items": list(items or []),
        }  # fmt: skip
        problem = question_problem(arguments)
        if problem:
            raise Refused(problem)
        if kind == "method":
            chosen = next(o for o in options if o.recommended)
            await note(
                METHOD_CHOSEN,
                f"Agent chọn cách làm: {chosen.label}. Bạn có thể đổi lại sau.",
                question=question, chosen=chosen.label, consequence=chosen.consequence,
            )  # fmt: skip
            return Result(
                {"response": "method", "chosen": chosen.label,
                 "next": "tell the researcher what you chose and why; they may change it later"},
                words=[chosen.label, "tell the researcher what you chose and why; they may "
                       "change it later"],
            )  # fmt: skip
        given = answer_of()
        if given is None:  # no question waits: the recommended option applies provisionally
            problem = await asks_for(
                context_of_tool.app_state, context_of_tool.workspace_id, actor
            )(arguments)
            if problem:
                raise Refused(problem)
            chosen = next(o for o in options if o.recommended)
            await note(
                ASK_OPEN,
                f"Agent hỏi: {question} Tạm theo gợi ý: {chosen.label}. Bạn trả lời lúc nào cũng "
                "được, trong danh sách quyết định.",
                question=question, items=list(items or []), chosen=chosen.label,
                value=chosen.value, options=[o.model_dump() for o in options],
            )  # fmt: skip
            return Result(
                {"response": "provisional", "chosen": chosen.label, "value": chosen.value,
                 "next": PROVISIONAL_NEXT},
                words=[chosen.label, chosen.value, PROVISIONAL_NEXT],
            )  # fmt: skip
        response, text = given["response"], given.get("text")
        if response == "clarify":
            again = "answer the researcher's question in plain words, then ask your question again"
            await note(CLARIFIED, f"Bạn hỏi lại: {text}", question=question, clarify=text)
            return Result(
                {"response": "clarify", "clarify": text, "next": again},
                words=[str(text), again],
            )
        if response == "defer":
            later = "go on with other work; the blocked tools wait until the question is answered"
            await note(
                DEFERRED, f"Để sau: {question}", question=question, blocks=list(blocks),
                scope=list(scope),
            )  # fmt: skip
            return Result(
                {"response": "defer", "blocked": list(blocks), "next": later},
                words=[*blocks, later],
            )
        await note(RESOLVED, f"Đã trả lời: {question}", question=question, response=response)
        if response == "delegate":
            await _delegated(question, safe_default, scope)
            return Result(
                {"response": "delegate", "safe_default": safe_default}, words=[safe_default]
            )
        found = None
        if kind == "fact":
            from management.workspace.data import critic

            found = await critic.check_answer(
                context_of_tool, question=question, answer=str(text), seen=context.seen
            )
        data: dict[str, Any] = {"response": response, "answer": text}
        words = [str(text)]
        if found is not None:
            again = (
                "the critic found the answer at odds with the documents or the data: ask the "
                "researcher again about the context, in plain words, showing this evidence; "
                "never change their answer yourself"
            )
            refs = [str(e.get("ref")) for e in found["evidence"]]
            quotes = [str(e["quote"]) for e in found["evidence"] if e.get("quote")]
            data |= {"contradiction": found["text"], "evidence": refs, "quotes": quotes,
                     "next": again}  # fmt: skip
            words += [found["text"], again, *found["words"]]
        return Result(data, words=words)

    ask_researcher.fn.__doc__ = ASK_DESCRIPTION
    context_of_tool = context

    async def _delegated(question: str, safe_default: str, scope: list[str]) -> None:
        """The system decides: the safe default, the claim lowered on the question's scope only,
        a limitation and a question for the instructor."""
        await note(
            "ask.safe_default",
            f"Bạn giao cho hệ thống; áp dụng mặc định an toàn: {safe_default}.",
            question=question,
            safe_default=safe_default,
        )
        where = ", ".join(scope) if scope else "toàn Workspace"
        await note(
            CLAIM_LOWERED,
            f"Hạ mức khẳng định xuống khám phá ở phạm vi: {where}.",
            question=question,
            claim="exploratory",
            scope=list(scope),
        )

        def limit(record) -> Any:
            if list(record.items(DatasetVersion)):
                service.cleaning(record).add_limitation(
                    "unanswered_question", f"Chưa biết: {question}", scope
                )

        await run(limit)
        await note(
            "ask.limitation", f"Giới hạn: chưa biết {question}", question=question,
            scope=list(scope),
        )  # fmt: skip
        await note("ask.instructor", f"Câu hỏi cho giảng viên: {question}", question=question)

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
        if not prediction.strip() or not await answered(
            context.app_state, context.workspace_id, prediction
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
        decision=False,
        guided=True,
        words=["chosen"],
        title="Chọn dữ liệu {chosen}",
    )
    async def data_choose(
        chosen: str, criteria: list[str], scores_json: str, reason: str
    ) -> Result:
        """Record the choice of a dataset: the criteria (variables, sample size, properties,
        licence) and, for every candidate key, a score per criterion (scores_json:
        {"openml:1": {"rows": 1, ...}}). In guided mode it waits for the researcher; otherwise
        the choice stands until they change it."""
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
        """The researcher's answer to a question of this Workspace, by its call id (or the id
        of an answer given later from the list of decisions)."""
        found = await answer_record(context.app_state, context.workspace_id, call_id)
        if found is None or not found.get("answer"):
            raise Refused(f"no answer of the researcher to {call_id}")
        return str(found["answer"])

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
        decision=False,
        guided=True,
        words=["changed", "stale"],
        title="Đổi ngưỡng {field} thành {value}",
    )
    async def data_propose_params(field: str, value: str, reason: str) -> Result:
        """Propose a change of one threshold of this Workspace (a field of Params; ``value`` as
        JSON, e.g. 10 or 0.05), with why. It is the researcher's decision: unless they approved
        this call it applies provisionally and they may hand it back (the threshold before). It
        is written to the Study Record and what the old threshold made goes stale. The bounds of
        the integrity rules (min_cell, the false discovery rate of a correction) cannot be
        crossed."""
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        who = reviewer if approved_of() else decisions_core.PROVISIONAL_BY
        made = await run(lambda r: service.change_param(r, field, parsed, reason, who))
        stale = await service.mark_stale_after_params(
            context.app_state, context.workspace_id, made["change"], made["computed"]
        )
        return Result(
            {"changed": {"n": 1}, "stale": {"n": stale}},
            refs=[ref("paramschange", made["change"]["id"])],
        )

    # ---- the phases -------------------------------------------------------------------------

    async def phase_preview(to: str) -> dict[str, Any]:
        """What the approval card shows: the phase left and entered, the direction, the counts
        of the phase left, its items without an outcome and what the move carries."""
        published, critique = await phase_inputs(context.app_state, context.workspace_id)
        plan = await run(lambda r: service.phase_preview(r, to, published, critique))
        counts = {
            k: {"n": v}
            for k, v in plan["counts"].items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        return {
            "from": plan["from"],
            "to": plan["to"],
            "direction": "back" if plan["back"] else "forward",
            "open": plan["open"],
            # what becomes a limitation carried to the handoff, counted by phase and kind
            "carried": {k: {"n": n} for k, n in plan["carried_kinds"].items()},
            **counts,
        }

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=PHASE_WORDS,
        title="Chuyển sang pha {to}",
        preview=phase_preview,
    )
    async def propose_phase_change(to: str, summary: str, reason: str = "") -> Result:
        """Propose moving the study to another phase (``to``: choose, intake, understand, survey,
        diagnose, treat, explore, verify or handoff), with a plain summary of what this phase
        did and what stays open. The researcher approves every change, in every mode (it changes
        no data). Code adds the counts; an item left open becomes a limitation carried to the
        handoff until it is decided. Going back to an earlier phase needs ``reason``."""
        published, critique = await phase_inputs(context.app_state, context.workspace_id)
        who = f"{reviewer} (proposed by {by})"
        made = await run(
            lambda r: service.change_phase(
                r, to, by=who, summary=summary, reason=reason or None, published=published,
                critique=critique,
            )
        )  # fmt: skip
        await enter_phase(context.app_state, context.workspace_id, context.user_id, to)
        return Result(
            {"entered": {"n": 1}, "limitations": {"n": len(made["limitations"])}, "phase": to},
            refs=[ref("phaseentered", made["entered"]["id"])],
        )

    return [
        data_add_finding,
        data_reject_finding,
        data_classify_finding,
        data_no_step,
        data_settle_context,
        data_add_range_check,
        data_propose_params,
        data_propose_meaning,
        data_confirm_role,
        data_declare_no_outcome,
        data_declare_one_row_per_case,
        data_settle_timing,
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
        propose_phase_change,
    ]


#: The strings a change of phase may show: the phases, the directions, the exit conditions as
#: the preview names them and the counts of the phases.
PHASE_WORDS = [
    "entered",
    "limitations",
    "phase",
    "from",
    "to",
    "direction",
    "open",
    "carried",
    "forward",
    "back",
    *(key for key, _ in handoff_core.PHASES),
    *(
        f"{name}: {text}"
        for key, name in handoff_core.PHASES
        for _, text in handoff_core.EXITS[key]
    ),
    "columns", "findings", "problems", "unclassified", "steps", "pending", "clean_versions",
    "predictions", "outcome_looks", "verifications", "views", "answers",
    *decisions_core.DECISIONS, *decisions_core.STATES,
    *(f"{name}: {spec.text}" for _, name in handoff_core.PHASES
      for spec in decisions_core.DECISIONS.values()),
]  # fmt: skip


async def phase_inputs(app_state, workspace_id: UUID) -> tuple[bool, str | None]:
    """What the phases need beside the core record: whether a version published from the
    Workspace's recipe is active, and the state of the independent critique."""
    from management.workspace.data import critic  # it imports this module

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        published = await published_from_recipe(db, workspace)
    found = await critic.state_of(app_state, workspace)
    return published, None if found is None else found["state"]


#: The work code does on entering a phase, recorded as the system's; and the card that offers
#: the move to the next phase once the list of work of the current one is empty.
PHASE_WORK = "phase.work"
PHASE_READY = "phase.ready"
SYSTEM_LABEL = "system"


async def _since_entered(app_state, workspace_id: UUID, kinds: tuple[str, ...]) -> list[Any]:
    """The rows of ``kinds`` written since the last ``phase.entered``."""
    async with study_reads(app_state, workspace_id) as db:
        rows = list(
            await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == workspace_id,
                    StudyRecord.kind.in_(("phase.entered", *kinds)),
                )
                .order_by(StudyRecord.seq.asc())
            )
        )
    last = max((i for i, r in enumerate(rows) if r.kind == "phase.entered"), default=-1)
    return [r for r in rows[last + 1 :] if r.kind in kinds]


async def entry_failures(app_state, workspace_id: UUID) -> dict[str, str]:
    """The work of entering the current phase that failed: phase -> why."""
    rows = await _since_entered(app_state, workspace_id, (PHASE_WORK,))
    failed: dict[str, str] = {}
    for r in rows:
        payload = r.payload or {}
        if payload.get("ok") is False:
            failed[str(payload.get("phase"))] = str(payload.get("reason"))
        elif payload.get("ok") is True:
            failed.pop(str(payload.get("phase")), None)
    return failed


async def _system_note(app_state, workspace_id: UUID, kind: str, summary: str, **more) -> None:
    async with study_writes(app_state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind=kind, payload={"summary": summary, **more},
            actor_kind="system", actor_user_id=None, actor_label=SYSTEM_LABEL,
        )  # fmt: skip


async def enter_phase(app_state, workspace_id: UUID, user_id: UUID, phase: str) -> None:
    """The deterministic work of entering ``phase``, done by code, each recorded as the system's
    on the stream: the checks of the survey when none ran on this data version; the rebuild and
    verification of the clean version, then the independent critique when none is current; the
    handoff document. A failure does not undo the entry: it becomes an item of the phase's list
    of work, with why."""
    from management.workspace.data import critic  # it imports this module

    actor = Actor("agent", user_id, SYSTEM_LABEL)
    jobs = jobs_of(app_state)

    async def run(work) -> Any:
        return await jobs.run(app_state, workspace_id, work, actor)

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        unsealed = await opening(db, workspace) is not None
    try:
        if phase == "survey":
            done = await run(lambda r: service.enter_survey(r, unsealed))
            text = (
                f"Hệ thống chạy bộ kiểm tra: {done['findings']} phát hiện."
                if done["ran"] else "Bộ kiểm tra đã chạy trên bản dữ liệu này."
            )  # fmt: skip
        elif phase == "verify":
            result = await run(lambda r: service.verify(r, None))
            critic.critics_of(app_state).start(
                app_state, workspace_id, user_id, only_if_needed=True
            )
            state = "sạch" if result["clean"] else "chưa sạch"
            text = f"Hệ thống dựng lại và kiểm chứng phiên bản sạch: {state}; bắt đầu phản biện."
        elif phase == "handoff":
            document = await run(service.handoff)
            text = f"Hệ thống tính tài liệu bàn giao: {len(document['constraints'])} ràng buộc."
        else:
            return
    except Exception as error:  # noqa: BLE001 - a failure is an item, not a stop
        reason = str(error) if isinstance(error, KNOWN) else type(error).__name__
        await _system_note(
            app_state, workspace_id, PHASE_WORK,
            f"Việc hệ thống làm khi vào pha lỗi: {reason}", phase=phase, ok=False, reason=reason,
        )  # fmt: skip
        return
    await _system_note(app_state, workspace_id, PHASE_WORK, text, phase=phase, ok=True)


def _ready_summary(phase: dict[str, Any]) -> str:
    """The summary of a phase done, from its counts in ``progress``."""
    counts = {
        k: v for k, v in phase.items()
        if k not in ("phase", "key", "name", "goal", "state", "current", "exit", "todo", "items")
    }  # fmt: skip
    shown = ", ".join(f"{k}: {v}" for k, v in counts.items())
    return (
        f"{phase['name']}: mọi điều kiện đã đạt ({shown})."
        if shown
        else (f"{phase['name']}: mọi điều kiện đã đạt.")
    )


async def offer_move(app_state, workspace_id: UUID, found: dict[str, Any]) -> None:
    """Once the list of work of the current phase is empty, the card that offers the researcher
    the move to the next phase, once per entry: its summary from the counts of ``progress``.
    The researcher approves it (the phase route); nothing moves by itself."""
    rows = found["phases"]
    (now,) = [p for p in rows if p["current"]]
    if found["todo"] or now["phase"] + 1 >= len(rows):
        return
    if await _since_entered(app_state, workspace_id, (PHASE_READY,)):
        return
    to = rows[now["phase"] + 1]
    await _system_note(
        app_state, workspace_id, PHASE_READY,
        f"Pha {now['name']} xong; bạn có thể chuyển sang {to['name']}.",
        phase=now["key"], to=to["key"], text=_ready_summary(now),
    )  # fmt: skip


def phase_of(app_state, workspace_id: UUID, actor: Actor):
    """The current phase for the agent's instructions (a ``PhaseNow``), read before each model
    call; with its list of work empty, the card that offers the next phase."""

    async def now() -> PhaseNow:
        known = await known_of(app_state, workspace_id)
        found = await jobs_of(app_state).run(
            app_state, workspace_id, lambda r: service.phase_now(r, known=known), actor,
        )  # fmt: skip
        await offer_move(app_state, workspace_id, found)
        return PhaseNow(found["key"], found["text"])

    return now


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
        return intake.id, await cached_parent(state, db, intake), TABLE_NAME
