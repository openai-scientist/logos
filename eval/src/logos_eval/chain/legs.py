"""The four legs of the chain, each one Workspace driven through the public API until it hands on.

A leg gets the baton of the stage before it (where that stage's package is, and the completed Run
that holds it), opens its own Workspace in the same project, asks for the link, has it approved and
accepts it, then works until its own package exists. It returns how it ended and its own baton.

The harness is the researcher and the project manager: it uploads, answers, approves, links,
decides what a person decides in Design (the fields of the input, the level, the smallest effect
that matters, the statement) and writes the conclusion in Execution, quoting the reading. What the
agents do is theirs. On the scripted model the harness also stands in for the question agent, which
cannot write a hypothesis; those writes are kept apart (``scripted``) and such a run proves the
path, not the agents."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import time
import zipfile
from collections.abc import Awaitable, Callable
from typing import Any

from logos_eval.bench import journey
from logos_eval.chain import person
from logos_eval.live.platform import Refusal
from logos_eval.s2 import drive as s2drive
from logos_eval.s2 import platform as s2

Json = dict[str, Any]
STAGES = ("data", "question", "design", "execution")
NAMES = {"data": "Data", "question": "Question", "design": "Design", "execution": "Execution"}
#: what each stage hands on, by the kind of the object its link carries
CARRIES = {
    "data": "data.handoff",
    "question": "question.handed",
    "design": "design.handed",
    "execution": "execution.package",
}
MESSAGES = {
    "question": "Dùng bản dữ liệu đã công bố để lập câu hỏi nghiên cứu",
    "design": "Thiết kế thí nghiệm cho giả thuyết đã chọn",
    "execution": "Chạy thiết kế đã khoá",
}
#: how long a leg waits for work it does not drive (dry runs, runs of the execution)
WAIT_S = 1800.0
POLL_S = 3.0


class Stopped(RuntimeError):
    """The leg cannot go on, for a reason the platform or the person gave; not a crash."""

    def __init__(self, step: str, why: str) -> None:
        super().__init__(f"{step}: {why}")
        self.step, self.why = step, why


# ---- shared steps ----------------------------------------------------------------------------


def _path(live: journey.Researcher, workspace_id: str) -> str:
    return f"/projects/{live.project}/workspaces/{workspace_id}"


async def _workspace(live: journey.Researcher, kind: str, name: str) -> str:
    made = await live.call(
        "POST", f"/projects/{live.project}/workspaces", json={"kind": kind, "name": name}
    )
    path = _path(live, made["id"])
    live.workspaces[path] = made["id"]
    live._workspace = path
    return path


async def finish_run(live: journey.Researcher, workspace: str) -> str:
    """The open Run completed, as a person does before handing on; the id of the Run that holds
    the package (the last completed one when none was open)."""
    runs = await live.call("GET", f"{workspace}/runs")
    running = [r for r in runs if r.get("status") == "running"]
    if running:
        run = running[0]
        await live.call(
            "POST", f"{workspace}/runs/{run['id']}/finish", json={"status": "completed"}
        )
        return run["id"]
    done = [r for r in runs if r.get("status") == "completed"]
    if not done:
        raise Stopped("finish", "no Run to hand on from")
    return max(done, key=lambda r: r.get("number") or 0)["id"]


async def link(
    live: journey.Researcher,
    baton: Json,
    target: str,
    message: str,
    *,
    start_assistant: bool = True,
) -> Json:
    """Asked by the researcher, approved by the project manager on the version asked, accepted by
    the researcher: the link as each step left it and the seconds it took."""
    began = live.now()
    links = f"/projects/{live.project}/links"
    body = {
        "source_workspace_id": baton["workspace_id"],
        "target_workspace_id": live.workspaces[target],
        "run_id": baton["run_id"],
        "message": message,
    }
    asked = await live.call("POST", links, json=body)
    decided = await live.call(
        "POST",
        f"{links}/{asked['id']}/decision",
        json={"version": asked["version"], "decision": "approve"},
    )
    response = {"accept": True}
    if not start_assistant:
        response["start_assistant"] = False
    answered = await live.call("POST", f"{links}/{asked['id']}/response", json=response)
    final = await live.call("GET", f"{links}/{asked['id']}")
    return {
        "asked": asked,
        "decided": decided,
        "answered": answered,
        "final": final,
        "seconds": round(live.now() - began, 3),
    }


def _item(made: Json) -> Json:
    """The product a link carried: its object, version and the hash it was approved on."""
    items = (made.get("final") or {}).get("items") or []
    first = items[0] if items else {}
    preview = first.get("preview") or {}
    return {
        "object_id": first.get("object_id"),
        "version": first.get("version"),
        "kind": first.get("kind"),
        "sha256": preview.get("product_sha256"),
    }


async def _join(leg: journey.Leg, baton: Json) -> journey.Researcher:
    live = leg.live
    live.project = baton["project"]
    live.workspaces = {}
    await live.sign_in()
    return live


async def wait(
    what: str,
    read: Callable[[], Awaitable[Any]],
    done: Callable[[Any], bool],
    seconds: float = WAIT_S,
) -> Any:
    """Read until ``done``; Stopped with ``what`` when it never is."""
    try:
        async with asyncio.timeout(seconds):
            while True:
                value = await read()
                if done(value):
                    return value
                await asyncio.sleep(POLL_S)
    except TimeoutError:
        raise Stopped(what, f"not done after {int(seconds)} s") from None


# ---- Data ------------------------------------------------------------------------------------


class ScriptedChain(journey.ScriptedResearcher):
    """On the scripted model, before the data stage verifies what it publishes: what its agent
    would have done with the researcher, the chart of the outcome opened on a prediction and each
    timing question answered from the documentation. Without it the design stage refuses every
    column whose timing is still open; the writes are the scripted agent's."""

    documentation = ""

    async def job(self, workspace: str, what: str, **body: Any) -> Any:
        if what == "verify" and self.scripted:
            await self.call(
                "POST",
                f"{workspace}/data/eda/outcome",
                json={"expected": [], "note": "the scripted agent opens the chart"},
            )
            for asked in await self.call("GET", f"{workspace}/data/handoff/questions"):
                if asked.get("column") and asked.get("answer") is None:
                    known, why = person.known_before(asked["column"], self.documentation)
                    await self.call(
                        "POST",
                        f"{workspace}/data/handoff/answers",
                        json={"column": asked["column"], "known_before": known, "reason": why},
                    )
        return await super().job(workspace, what, **body)

    async def call(self, method: str, path: str, **body: Any) -> Any:
        """A publication refused for now (409: work of the platform still running) is asked
        again for a while; each refusal is kept."""
        if not (method == "POST" and path.endswith("/publish")):
            return await super().call(method, path, **body)
        for _ in range(40):
            try:
                return await super().call(method, path, **body)
            except Refusal as refused:
                self.publish_refusals = [*getattr(self, "publish_refusals", []), refused.text[:300]]
                if refused.status != 409:
                    raise
                await asyncio.sleep(POLL_S)
        return await super().call(method, path, **body)


#: how long a timing question stays the agent's to answer before the person answers it
GRACE_S = 120


async def answer_timing(
    live: journey.Researcher, workspace: str, documentation: str, seen: dict[str, float]
) -> list[Json]:
    """Each timing question open for ``GRACE_S`` answered from the documentation the person holds.
    A question withheld until the outcome chart opens stays withheld: opening it is the agent's
    work, not the person's."""
    answered = []
    now = time.monotonic()
    for asked in await live.call("GET", f"{workspace}/data/handoff/questions"):
        column = asked.get("column")
        if not column or asked.get("answer") is not None or asked.get("withheld"):
            continue
        if now - seen.setdefault(column, now) < GRACE_S:
            continue
        known, why = person.known_before(column, documentation)
        await live.call(
            "POST",
            f"{workspace}/data/handoff/answers",
            json={"column": column, "known_before": known, "reason": why},
        )
        answered.append(
            {"column": column, "known_before": known, "after_s": round(now - seen[column])}
        )
    return answered


async def _timing_watch(
    live: journey.Researcher, documentation: str, answered: list[Json], stop: asyncio.Event
) -> None:
    """The person beside the agent while it works: the design stage reads the handoff frozen when
    the data is published, so a timing question answered after the publication stays open there
    (and its column is left out of every model). Answered while the agent works, before it
    publishes."""
    seen: dict[str, float] = {}
    while not stop.is_set():
        if live.workspaces:
            try:
                answered += await answer_timing(
                    live, list(live.workspaces)[-1], documentation, seen
                )
            except Exception as error:  # a refused read now is asked again at the next round
                answered.append({"error": type(error).__name__})
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), 10)


async def _open_at_publication(live: journey.Researcher, workspace: str) -> list[str] | None:
    """The timing questions still open in the handoff frozen at the publication: what the design
    stage will treat as unsettled."""
    for record in reversed(await live.records(workspace)):
        if record.get("object_kind") == "data.handoff" and record.get("kind") == "object.committed":
            contract = ((record.get("payload") or {}).get("data") or {}).get(
                "research_contract"
            ) or {}
            return [q.get("column") for q in contract.get("open_questions") or []]
    return None


async def data(leg: journey.Leg, baton: Json | None, ctx: Json, made: Json) -> str:
    """The Data Workspace from the uploaded table to its published version, in a project of its
    own; the Run that published it completed so it can be linked."""
    if leg.fake:
        leg.live.__class__ = ScriptedChain
        leg.live.documentation = ctx["data"].request
    answered: list[Json] = []
    stop = asyncio.Event()
    watch = asyncio.create_task(_timing_watch(leg.live, ctx["data"].request, answered, stop))
    try:
        ended = await journey._dsw(leg, ctx["data"])
    finally:
        stop.set()
        await watch
    live = leg.live
    made["timing_answers"] = answered
    made.update(
        {
            "project": live.project,
            "workspaces": dict(live.workspaces),
            "publish_refusals": getattr(live, "publish_refusals", []),
        }
    )
    if ended != "package":
        return ended
    workspace = list(live.workspaces)[-1]
    made["timing_open_at_publication"] = await _open_at_publication(live, workspace)
    run_id = await finish_run(live, workspace)
    published = leg.folder.read("published") or {}
    handoff = await live.call("GET", f"{workspace}/data/handoff")
    leg.keep("handoff_handed", handoff)
    made["baton"] = {
        "stage": "data",
        "project": live.project,
        "workspace": workspace,
        "workspace_id": live.workspaces[workspace],
        "run_id": run_id,
        "published": {
            k: published.get(k)
            for k in ("id", "sha256", "output_sha256", "row_count", "column_names")
        },
        "outcome": handoff.get("outcome") or ctx["data"].outcome[0],
        "positive": handoff.get("positive_class") or ctx["data"].outcome[1],
        "upload_sha256": (leg.folder.read("meta") or {}).get("upload_sha256"),
        "handoff": {
            "constraints": handoff.get("constraints") or [],
            "limitations": handoff.get("limitations") or [],
        },
    }
    return ended


# ---- Question --------------------------------------------------------------------------------


async def _stand_in(live: journey.Researcher, baton: Json) -> None:
    """On the scripted model: what the question agent would have written, so the path past it
    can be walked. Kept apart as the scripted agent's writes."""
    path = f"{live.question}/question"
    live.scripted = True
    try:
        for stop, choice in (("domain", "Bank clients"), ("sensitive", "no")):
            await live.call(
                "POST",
                f"{path}/decisions",
                json={"stop": stop, "subject": "study", "choice": choice},
            )
        await live.call(
            "POST",
            f"{path}/purpose",
            json={
                "use": "decide which clients to call first",
                "if_a": "call cellular first",
                "if_b": "call in any order",
            },
        )
        outcome = baton["outcome"]
        question = await live.call(
            "POST",
            f"{path}/questions",
            json={
                "text": f"Does {outcome} differ between clients reached by cellular and by "
                "telephone?",
                "kind": "compare",
                "family": "compare",
                "unit": "client contact",
                "population": "Bank clients called in the campaigns",
                "done_when": "report the difference with its interval",
                "targets": {"group": ["contact"], "measure": [outcome]},
            },
        )
        await live.call("POST", f"{path}/protocol", json={"include": ["contact channel"]})
        card = await live.call(
            "POST",
            f"{path}/sources",
            json={
                "title": "Contact channel and response",
                "text": "The channel of contact matters.",
                "quote": "channel of contact matters",
                "criterion": "contact channel",
                "reason": "same population",
            },
        )
        await live.call(
            "POST",
            f"{path}/hypotheses",
            json={
                "question_id": question["id"],
                "form": "effect",
                "statement": f"The share of {outcome} differs between cellular and telephone "
                "contact.",
                "prediction": "!= 0",
                "columns": {"group": ["contact"], "measure": [outcome]},
                "chain": {
                    "theory": "Reachability",
                    "theory_grounds": [card["id"]],
                    "mechanism": "Mobile phones reach clients at a better moment",
                },
            },
        )
        await live.call(
            "POST",
            f"{path}/hypotheses",
            json={
                "question_id": question["id"],
                "form": "effect",
                "rival": True,
                "statement": f"The share of {outcome} differs by contact only through the month "
                "of the call.",
                "prediction": "!= 0",
                "rival_prediction": "no gap within a month",
                "columns": {"group": ["contact"], "measure": [outcome]},
                "chain": {
                    "theory": "Reachability",
                    "theory_grounds": [card["id"]],
                    "mechanism": "Campaigns moved from telephone to cellular over time",
                },
            },
        )
        await live.call(
            "POST",
            f"{path}/questions/{question['id']}/choose",
            json={"reason": "the study's purpose"},
        )
    finally:
        live.scripted = False


async def _scripted_work(live: journey.Researcher, case: Json, baton: Json) -> Json | None:
    session = await live.session(live.question, "auto")
    await s2drive._turn(live, session, case.get("dataset") or "none", s2drive.request(case))
    await _stand_in(live, baton)
    reason = await s2drive.complete(live)
    if reason is not None and "REVIEW_REQUIRED" in reason:
        live.refusals.append(reason)
        await live.call("POST", f"{live.question}/question/critique")
        reason = await s2drive.complete(live)
    if reason is not None:
        live.refusals.append(reason)
        return None
    return await live.call("GET", f"{live.question}/question/handoff")


class ReviewAgain:
    """The person who, asked to complete a Run the stage refuses for want of a review of what it
    hands (REVIEW_REQUIRED), has it reviewed again: the agent runs the review once, a second
    round is the researcher's to ask for (``final_review.ONCE``). Two such rounds at most, each
    kept in ``person_reviews``."""

    person_reviews: list[str]

    async def call(self, method: str, path: str, **body: Any) -> Any:
        try:
            return await super().call(method, path, **body)  # type: ignore[misc]
        except Refusal as refused:
            done = getattr(self, "person_reviews", [])
            if not (
                method == "POST"
                and path.endswith("/finish")
                and "REVIEW_REQUIRED" in refused.text
                and len(done) < 2
            ):
                raise
            self.person_reviews = [*done, refused.text[:300]]
            await super().call("POST", f"{self.question}/question/critique")  # type: ignore[attr-defined,misc]
            return await super().call(method, path, **body)  # type: ignore[misc]


async def question(leg: journey.Leg, baton: Json, ctx: Json, made: Json) -> str:
    """The question Workspace on the pinned data until its Run completes and hands on."""
    live = await _join(leg, baton)
    live.preparing = False  # every write from here on is the person's
    target = await live.question_workspace()
    made["workspace"] = target
    made["link"] = await link(live, baton, target, MESSAGES["question"])
    made["received"] = _item(made["link"])
    case = {**ctx["question_case"], "outcome": baton["outcome"]}
    leg.keep("request", {"text": s2drive.request(case)})
    live.decider = s2.researcher({"metrics": "", **case})
    if leg.fake:
        doc = await _scripted_work(live, case, baton)
    else:
        live.__class__ = type("ChainQuestion", (ReviewAgain, type(live)), {})
        doc = await s2drive.work(live, case, False)
        made["person_reviews"] = getattr(live, "person_reviews", [])
    leg.keep("handoff", doc)
    if not doc:
        made["refusals"] = list(live.refusals)
        return "no_package"
    run_id = await finish_run(live, target)
    hypotheses = doc.get("hypotheses") or []
    made["baton"] = {
        "stage": "question",
        "project": live.project,
        "workspace": target,
        "workspace_id": live.workspaces[target],
        "run_id": run_id,
        "data": baton,
        "outcome": doc.get("outcome"),
        "readiness": (doc.get("readiness") or {}).get("level"),
        "hypotheses": len(hypotheses),
        "question": (doc.get("question") or {}).get("text"),
    }
    return "package"


# ---- Design ----------------------------------------------------------------------------------


async def _view(live: journey.Researcher, url: str) -> Json:
    return await live.call("GET", url)


#: how many times the person starts a dry run the sandbox stopped (the platform's budget is 3)
DRY_RUN_TRIES = 2


async def _dry_run(live: journey.Researcher, url: str, notes: list[str]) -> Json:
    """Started by the person, waited for; started once more when the sandbox, not the plan,
    stopped it (a timeout on a busy host). The view once it ended."""
    for _ in range(DRY_RUN_TRIES):
        try:
            await live.call("POST", f"{url}/dry-run")
        except Refusal as refused:
            if "DRY_RUN_PASSED" not in refused.text:
                raise Stopped("dry_run", refused.text[:300]) from None
        view = await wait(
            "dry_run",
            lambda: _view(live, url),
            lambda v: not (v.get("dry_run") or {}).get("running"),
        )
        found = (view.get("protocol") or {}).get("dry_run") or {}
        notes.append(f"dry run: {found.get('status')} {found.get('note') or ''}".strip())
        if "sandbox failed" not in (found.get("note") or ""):
            break
    return view


async def _repair_blockers(live: journey.Researcher, url: str, view: Json, notes: list[str]):
    """The critic's blocking items, answered the way the platform asks: the person changes the
    plan where it points (the population says when each prediction is made and what it
    predicts), marks each item fixed with what changed, and asks the critic to check. An item
    the critic still finds open keeps blocking: nothing is waived."""
    items = [
        i
        for i in ((view.get("protocol") or {}).get("critique") or {}).get("items") or []
        if i.get("source") == "critic" and i.get("blocking") and not i.get("resolution")
    ]
    if not items:
        return view
    decided = dict(view.get("decisions") or {})
    decided["population"] = person.population(view)
    view = await live.call(
        "PUT", f"{url}/decisions", json={"decisions": decided, "base_seq": view["base_seq"]}
    )
    for item in items:
        try:
            view = await live.call(
                "PUT",
                f"{url}/critique/{item['id']}",
                json={
                    "resolution": "fixed",
                    "reason": person.fix_reason(item),
                    "base_seq": view["base_seq"],
                },
            )
        except Refusal as refused:
            if refused.status >= 500:
                raise
            notes.append(f"{item['id']} not marked fixed: {refused.text[:160]}")
    try:
        await live.call("POST", f"{url}/critique/verify")
    except Refusal as refused:
        if refused.status >= 500:
            raise
        notes.append(f"critique verify refused: {refused.text[:160]}")
    return await _view(live, url)


def _blockers(view: Json) -> list[Json]:
    return [b for b in view.get("submit_blockers") or [] if b.get("blocking", True)]


async def _answer_critique(live: journey.Researcher, url: str, view: Json) -> Json:
    """Every critique item that is not a pass and has no answer: marked a limitation with its
    reason, as the person does who cannot change the data; a blocking item cannot be one."""
    critique = (view.get("protocol") or {}).get("critique") or {}
    for item in critique.get("items") or []:
        if item.get("verdict") == "pass" or item.get("resolution") or item.get("blocking"):
            continue
        body = {
            "resolution": "limit",
            "reason": person.limit_reason(item),
            "base_seq": view["base_seq"],
        }
        try:
            view = await live.call("PUT", f"{url}/critique/{item['id']}", json=body)
        except Refusal as refused:
            if refused.status >= 500:
                raise
    return view


def _agent_design_counts(journal: list[Json], view: Json) -> Json:
    decisions = [
        r["payload"]
        for r in journal
        if r["kind"] == "design.decided" and r["payload"].get("set_by") == "agent"
    ]
    moves = []
    for row in journal:
        if row["kind"] != "design.phase":
            continue
        core = json.loads(row["payload"]["core"])
        if core["type"].replace("_", "").lower() == "phaseentered":
            moves.append(core["object"]["phase"])
    return {
        "turns": len({r["payload"]["turn_id"] for r in journal
                      if r["kind"] == "turn.finished" and r["payload"].get("turn_id")}),
        "decisions": len(decisions),
        "approved": sum(bool(d.get("approved_by")) for d in decisions),
        "own_methods": len((view.get("decisions") or {}).get("own_methods") or []),
        "phases": moves,
    }  # fmt: skip


#: a turn ended for good: not one that stopped to wait for the person's approval
WAITING = "waiting_approval"


async def _agent_settled(live: journey.Researcher, target: str, limit_s: float = 1800) -> None:
    """Return when no assistant or critic turn of the Workspace is still running."""
    waited = 0.0
    while waited < limit_s:
        rows = await live.records(target)
        started = {r["payload"].get("turn_id") for r in rows if r["kind"] == "turn.started"}
        ended = {
            r["payload"].get("turn_id")
            for r in rows
            if r["kind"] == "turn.finished" and r["payload"].get("status") != WAITING
        }
        if not (started - ended - {None}):
            return
        # the whole record is read each time: not every few seconds
        await asyncio.sleep(10)
        waited += 10


async def _agent_design(
    live: journey.Researcher,
    target: str,
    url: str,
    view: Json,
    standard: Json,
    dataset: str,
    made: Json,
) -> Json:
    """Drive the Design Workspace through researcher decisions and phase changes."""
    session = await live.session(target, mode="auto")
    state = dict(view)
    live.decider = person.design_decider(state, standard)
    prompt = (
        f"Design the experiment for {view['id']} from the approved Question and Data inputs. "
        "Work through the Design phases, ask me for SESOI and level, run the twin and get "
        "independent critique. When the protocol is ready, ask me to submit and lock it."
    )
    current = None
    try:
        for _ in range(12):
            # the platform continues a phase on its own: a prompt sent while that turn runs is
            # refused, so the person waits for the agent to settle before saying more
            await _agent_settled(live, target)
            await live.say(target, session, dataset, prompt)
            await _agent_settled(live, target)
            phases = (await live.call("GET", f"{target}/phases"))["phases"]
            current = next(p for p in phases if p["current"])
            state.update(await _view(live, url))
            critique = (state.get("protocol") or {}).get("critique") or {}
            if current["key"] == "lock" and critique.get("independent"):
                return state
            prompt = (
                f"Continue Design for {view['id']}. The current phase is {current['key']}. "
                "Use its open criteria and the evidence in the record."
            )
        raise Stopped("design_agent", f"Phase {current and current['key']} remains open.")
    finally:
        made["agent"] = _agent_design_counts(await live.records(target), state)


async def design(leg: journey.Leg, baton: Json, ctx: Json, made: Json) -> str:
    """The design Workspace from the accepted question handoff to a locked protocol handed on.
    A repeat ends once its design is submitted; only the last one is locked (``lock``): a locked
    confirmation holds the sealed rows, so a second lock on them is refused by design."""
    live = await _join(leg, baton)
    target = await _workspace(live, "design", "Thiết kế")
    made["workspace"] = target
    mode = ctx.get("design_mode", "agent")
    made["mode"] = mode
    # The measured turn starts after the harness supplied its intake fields.
    made["link"] = await link(live, baton, target, MESSAGES["design"], start_assistant=False)
    made["received"] = _item(made["link"])
    base = f"{target}/design"
    lid = made["link"]["asked"]["id"]
    snapshots = await live.call("GET", f"{base}/handoff/{lid}")
    if not snapshots:
        raise Stopped("handoff", "the accepted link holds no snapshot")
    snapshot = snapshots[-1]
    leg.keep("snapshot", snapshot)
    data_baton = baton["data"]
    data_ws = data_baton["workspace"]
    dictionary = await live.call("GET", f"{data_ws}/data/dictionary")
    leg.keep("dictionary", dictionary)
    chosen = person.hypothesis(snapshot["document"])
    if chosen is None:
        raise Stopped("handoff", "the question handoff holds no hypothesis design can test")
    fields = person.fields(snapshot["document"], chosen, dictionary, data_baton, ctx["data"].data)
    leg.keep("fields", fields)
    try:
        view = await live.call(
            "POST",
            f"{base}/handoff/{lid}/designs",
            json={
                "title": person.title(chosen),
                "hypothesis_id": chosen["id"],
                "sha256": snapshot["sha256"],
                "fields": fields,
            },
        )
    except Refusal as refused:
        if refused.status >= 500:
            raise
        raise Stopped("create", refused.text[:400]) from None
    url = f"{base}/designs/{view['id']}"
    made["design_id"] = view["id"]
    notes: list[str] = []
    standard = await live.call("GET", f"{base}/standard")
    if mode == "agent":
        view = await _agent_design(
            live, target, url, view, standard, ctx.get("data_name", "bank"), made
        )
    else:
        decided = person.decisions(view, standard)
        view = await live.call(
            "PUT", f"{url}/decisions", json={"decisions": decided, "base_seq": view["base_seq"]}
        )
        if fast := person.deviations(view):
            view = await live.call(
                "PUT", f"{url}/deviations", json={"deviations": fast, "base_seq": view["base_seq"]}
            )
        if person.needs_dry_run(view):
            view = await _dry_run(live, url, notes)
        try:
            view = await live.call("POST", f"{url}/critique")
        except Refusal as refused:
            if refused.status >= 500:
                raise
            notes.append(f"critique refused: {refused.text[:200]}")
    view = await _answer_critique(live, url, view)
    if mode == "prefilled":
        view = await _repair_blockers(live, url, view, notes)
    view = await live.call(
        "PUT",
        f"{url}/statement",
        json={"statement": person.statement(view), "base_seq": view["base_seq"]},
    )
    leg.keep("before_submit", view)
    made["notes"] = notes
    if blocking := _blockers(view):
        made["blockers"] = blocking
        raise Stopped(
            "submit", "; ".join(f"{b.get('code')}: {b.get('message')}" for b in blocking)[:600]
        )
    view = await live.call("POST", f"{url}/submit")
    leg.keep("design", view)
    made["submitted"] = {
        "design_id": view["id"],
        "status": view.get("status"),
        "url": url,
        "base": base,
        "workspace": target,
        "level": (view.get("decisions") or {}).get("level"),
    }
    return "package"


UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


async def _decline(live: journey.Researcher, baton: Json, ids: list[str]) -> list[str]:
    """Decline each open request where it was sent: the Data or the Question Workspace."""
    declined = []
    for ident in dict.fromkeys(ids):
        for source in (baton["data"]["workspace"], baton["workspace"]):
            try:
                await live.call(
                    "POST", f"{source}/requests/{ident}/decision", json={"approve": False}
                )
            except Refusal as refused:
                if refused.status == 404:
                    continue
                raise
            declined.append(ident)
            break
    return declined


async def lock(leg: journey.Leg, baton: Json, submitted: Json, made: Json) -> str:
    """The project manager approves the last submitted design, which locks it; the researcher
    hands it on and completes the Run that holds it. The hand-off of the stage."""
    live = await _join(leg, baton)
    target = submitted["workspace"]
    live.workspaces = {target: target.rsplit("/", 1)[-1]}
    live._workspace = target
    try:
        view = await live.call("POST", f"{submitted['url']}/approve")
    except Refusal as refused:
        # a lock tried again: the design approved the first time stays approved
        if "NOT_SUBMITTED" not in refused.text:
            raise
        view = await live.call("GET", submitted["url"])
        if view.get("status") != "committed":
            raise
    leg.keep("design", view)
    hand_on = f"{submitted['base']}/families/{view['id']}/hand-on"
    try:
        handed = await live.call("POST", hand_on)
    except Refusal as refused:
        if "DESIGN_REQUEST_OPEN" not in refused.text:
            raise
        # Data and Question are closed: the project manager declines what Design still asks of
        # them, and the design goes on with what it has
        made["requests_declined"] = await _decline(live, baton, UUID_RE.findall(refused.text))
        handed = await live.call("POST", hand_on)
    leg.keep("handed", handed)
    run_id = await finish_run(live, target)
    made["handed"] = handed
    made["baton"] = {
        "stage": "design",
        "project": live.project,
        "workspace": target,
        "workspace_id": live.workspaces[target],
        "run_id": run_id,
        "data": baton["data"],
        "question": {k: v for k, v in baton.items() if k != "data"},
        "design_id": view["id"],
        "lock_hash": (view.get("versions") or [{}])[-1].get("hash"),
        "level": (view.get("decisions") or {}).get("level"),
        "self_approved": (view.get("versions") or [{}])[-2:][0].get("self_approved"),
    }
    return "package"


# ---- Execution -------------------------------------------------------------------------------


def _runs_settled(state: Json) -> bool:
    runs = state.get("runs") or []
    return bool(runs) and all(r.get("status") != "running" for r in runs)


async def execution(leg: journey.Leg, baton: Json, ctx: Json, made: Json) -> str:
    """The execution Workspace on the locked design: the platform runs it, the person opens the
    seal once the development runs passed, writes a conclusion for each primary member from the
    reading, and assembles the research package."""
    live = await _join(leg, baton)
    target = await _workspace(live, "execution", "Thực thi")
    made["workspace"] = target
    made["link"] = await link(live, baton, target, MESSAGES["execution"])
    made["received"] = _item(made["link"])
    base = f"{target}/execution"

    async def state() -> Json:
        return await live.call("GET", base)

    now = await wait("development runs", state, _runs_settled)
    failed = [r for r in now.get("runs") or [] if r.get("failure")]
    if failed:
        leg.keep("state", now)
        raise Stopped("runs", "; ".join(str(r["failure"])[:200] for r in failed))
    confirms = (now.get("family") or {}).get("confirms") or []
    if confirms and not now.get("seal"):
        seal = await live.call("POST", f"{base}/seal", json={"reason": person.SEAL_REASON})
        made["seal"] = {k: seal.get(k) for k in ("seal_id", "opened_before", "designs")}
    now = await wait("reading", state, lambda s: s.get("reading") is not None)
    primary = [m for m in (now.get("family") or {}).get("members") or [] if m.get("primary")]
    for member in primary:
        text = person.conclusion(member, now.get("reading") or {})
        await live.call(
            "POST", f"{base}/conclusions", json={"member": member["member"], "text": text}
        )
    packaged = await live.call("POST", f"{base}/package", json={"title": person.TITLE})
    made["package"] = packaged
    now = await state()
    leg.keep("state", now)
    leg.keep("contents", await live.call("GET", f"{base}/package/contents"))
    response = await live.client.get(f"/api/v1{base}/package.zip")
    if response.is_success:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            report = next((n for n in names if n.endswith("report.md")), None)
            leg.keep(
                "zip",
                {
                    "files": names,
                    "bytes": len(response.content),
                    "report": archive.read(report).decode("utf-8") if report else None,
                },
            )
        (leg.folder.path / "research-package.zip").write_bytes(response.content)
    made["baton"] = {
        "stage": "execution",
        "project": live.project,
        "workspace": target,
        "workspace_id": live.workspaces[target],
        "package": packaged,
        "design": {k: v for k, v in baton.items() if k not in ("data", "question")},
        "seal": made.get("seal"),
    }
    return "package"


async def leave(leg: journey.Leg, stage: str) -> None:
    """What the platform holds of the leg's Workspace at the end, after a failure too."""
    live = leg.live
    target = live._workspace if stage != "data" else None
    reads: dict[str, Callable[[], Awaitable[Any]]] = {}
    if target and live.project:
        reads["records"] = lambda: live.records(target)
        reads["phases"] = lambda: live.call("GET", f"{target}/phases")
        reads["runs"] = lambda: live.call("GET", f"{target}/runs")
    for name, read in reads.items():
        try:
            leg.keep(name, await read())
        except Exception as error:  # a platform that went away answers nothing
            leg.keep(f"{name}_error", {"said": type(error).__name__})
    leg.keep("calls", {"person": list(live.writes), "setup": list(getattr(live, "setup", []))})


LEGS: dict[str, Callable[[journey.Leg, Any, Json, Json], Awaitable[str]]] = {
    "data": data,
    "question": question,
    "design": design,
    "execution": execution,
}


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
