"""Drive one real research run through the Platform's HTTP API, from an uploaded table to the end
of the execution stage, and save the outcome of it.

    task e2e:run -- --file data.csv --out runs/e2e [--url http://127.0.0.1:8080/api/v1]

Everything goes over HTTP. The driver signs in as the development admin (the sign-in code is
emailed; on a developer machine the Platform writes it to its log, so pass it with ``--code`` or
type it when asked), sets the stage and review models of ``deploy/.env`` on the Platform, creates a
project, uploads the table and starts a ``dataset_first`` run. A scripted researcher answers every
open gate, and the driver accepts each completed stage. Keys travel to the Platform only; nothing
here prints or writes them. Only the hand-off objects and the events are saved, never a data row.

This module is the Platform branch's adapter: the outcome it saves is the experiment result
package, read by the graders of ``logos_eval.suite``. The one gate it answers on a researcher's
behalf beyond the scripted defaults is the unseal, and only in a project the driver itself created
with the eval tag (see ``answer_unseal``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.actions import CATALOGUE
from logos_contract.handoff import HANDOFF_SCHEMAS

from logos_eval.env import EnvError, RunEnv, load_run_env

STAGES = ("dataset", "hypothesis", "experiment_design", "execution", "writing")
RUN_FILE = "run.json"
RUN_PENDING_FILE = "run.pending.json"
EVENTS_FILE = "events.jsonl"
OBJECTS_DIR = "objects"
#: The tag that marks a project as one the eval created, and the action of the unseal gate.
EVAL_TAG = "logos-eval"
UNSEAL_ACTION = "execution.unseal"
UNSEAL_APPROVE = "approve"
DEFAULT_URL = "http://127.0.0.1:8080/api/v1"
DEFAULT_LOG_CONTAINER = "logos-dev-management-1"
DEFAULT_ORIGIN = "http://localhost:3000"
DEFAULT_EMAIL = "admin@example.com"
DEFAULT_PROBLEM = (
    "How do work setting and pay relate to the job satisfaction of professional developers?"
)
INTENT = {"kind": "explain", "text": "Understand what relates to the outcome in this table"}
LAST_STAGE = STAGES[-1]
#: A PI consultation that waits for the researcher to take its advice.
AWAITING_RESEARCHER = "awaiting_researcher"
PI_NOT_DONE = ("queued", "sent", AWAITING_RESEARCHER)
SELECT_SET = CATALOGUE["hypothesis.select_set"].name
LOCK_PLAN = CATALOGUE["experiment_design.lock_plan"].name
#: The lock option the design stage adds when the confirmation rows were already opened.
LOCK_EXPLORATORY = "exploratory_all"
#: The actions the engines name on the questions the researcher answers, in any language.
PRIOR_KNOWLEDGE = "experiment_design.record_prior_knowledge"
CONFIRM_TIMING = "experiment_design.confirm_timing"
ASK_MARGIN = "experiment_design.ask_margin"
STATE_CLAIM = CATALOGUE["hypothesis.state_claim"].name
#: The action the Platform names on the question that asks the researcher to accept the final
#: claim of a hypothesis, and the sentence the script types as its teach-back. The script writes
#: it, not a student, so the proof says so.
ACCEPT_CLAIM_ACTION = "execution.accept_claim"
SCRIPTED_TEACH_BACK = (
    "The result is the estimate and the verdict the code printed; it shows how the two columns "
    "go together in this table and it does not show that one causes the other."
)
#: The sentence the script types when it approves the lock, as the teach-back of the design. The
#: script writes it, not a student, so the proof says so.
SCRIPTED_LOCK_TEACH_BACK = (
    "This design can tell how the exposure and the outcome go together in this table after the "
    "adjustment the plan names; it cannot tell that one causes the other, and it speaks only for "
    "the people in the table."
)
#: The option of the timing question to answer column by column, and the start of each line that
#: lists a column.
TIMING_OPTION = "answer"
TIMING_LINE = re.compile(r"^- ([^\n]+?)(?: \(|:)", re.MULTILINE)
#: The option of the student's claim question to state it.
STATE_CLAIM_OPTION = "state"
#: The id of the margin question's option for a researcher with no value in mind.
MARGIN_NOT_KNOWN = "unknown"
#: The dissenting researcher (``--dissent``): the action of the question, and the reason it
#: types the one time it says no. Each reason fits any plan.
DISSENT = {
    "lock": (
        LOCK_PLAN,
        "Drop the last variable from the adjustment set of the primary hypothesis: it may be "
        "measured after the exposure.",
    ),
    "select": (
        SELECT_SET,
        "Select fewer hypotheses: keep the primary one and the strongest other one, and say in "
        "dropped why each of the rest is left out.",
    ),
}
#: The replies of the lock question that place columns: the word, a colon and the columns.
ORDER_REPLIES = {"order_before": "before", "order_after": "changed"}


def schema_filename(schema_id: str) -> str:
    return schema_id.replace("/", ".") + ".json"


def git_head() -> str | None:
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def order_reply(options: list[str], timing: dict[str, str]) -> str | None:
    """The reply of the lock question that places its columns as the script was told
    (``--timing``): the reply whose word every column it names shares; None when the script does
    not know them all, so it locks with "I do not know" (the approval)."""
    for option in options:
        head, _, named = option.partition(":")
        columns = [c for c in named.split(",") if c]
        if (
            head in ORDER_REPLIES
            and columns
            and all(timing.get(c) == ORDER_REPLIES[head] for c in columns)
        ):
            return option
    return None


#: The reports of a stage the driver saves beside the hand-off objects, by file name.
#: The pipeline that ends in a manuscript, and the one that ends when execution is accepted.
FULL_PIPELINE = "dataset_first"
RESEARCH_PIPELINE = "research"
REPORT_FILES = frozenset({"results.md", "story.json", "records.json", "review_findings.json"})
#: The files of the PI's close report that the driver saves.
CLOSE_FILES = frozenset({"report.json", "report.md"})
FINISHED = ("completed", "failed", "budget_exceeded", "stopped")
#: Polls in a row that may fail on a server error or a lost connection before the driver gives up.
TRANSIENT_POLLS = 5
EVENT_PAGE = 1000
#: The code of the Platform's refusal to accept a stage whose result the next stage cannot use.
NEXT_INPUT_MISSING = "NEXT_STAGE_INPUT_MISSING"
#: The reason of the attention the Platform raises when such a stage completes.
NEXT_INPUT_MISSING_REASON = "next_stage_input_missing"


def told_missing(events: Sequence[dict[str, Any]], stage_run_id: str) -> dict[str, Any] | None:
    """What the Platform said when the stage run completed without what the next stage needs:
    the payload of its latest attention with that reason, or None."""
    for event in reversed(events):
        payload = event.get("payload") or {}
        if (
            event.get("type") == "attention.required"
            and payload.get("reason") == NEXT_INPUT_MISSING_REASON
            and (payload.get("stage_run_id") or event.get("stage_run_id")) == stage_run_id
        ):
            return payload
    return None


class PlatformError(RuntimeError):
    """The Platform answered with an error (status 0: not at all); ``code`` is its stable code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class Platform:
    """The Platform API as one signed-in browser would call it."""

    def __init__(
        self,
        base_url: str,
        origin: str = DEFAULT_ORIGIN,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Origin": origin},
            timeout=httpx.Timeout(120.0),
            transport=transport,
        )
        self.csrf: str | None = None
        #: Asks for a confirmation code (the callable it is given) and returns the code it mailed,
        #: when a sensitive action asks for one (lock, accept).
        self.confirmation_code: Callable[[Callable[[], Any]], str] | None = None

    def call(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._call(method, path, **kwargs)
        except PlatformError as exc:
            if exc.code != "REAUTH_REQUIRED" or self.confirmation_code is None:
                raise
        code = self.confirmation_code(lambda: self._call("POST", "/auth/reauth/start"))
        self._call("POST", "/auth/reauth/verify", json={"code": code})
        return self._call(method, path, **kwargs)

    def _call(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {"X-CSRF-Token": self.csrf} if self.csrf and method != "GET" else {}
        try:
            response = self.http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise PlatformError(0, "UNREACHABLE", f"{path}: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            try:
                body = response.json()
                code = str((body.get("error") or {}).get("code") or "UNKNOWN")
                message = str(body.get("message") or "")
            except (ValueError, AttributeError):
                code, message = "UNKNOWN", response.text[:200]
            raise PlatformError(response.status_code, code, message)
        return response

    def envelope(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        return self.call(method, path, **kwargs).json()

    def data(self, method: str, path: str, **kwargs: Any) -> Any:
        return self.envelope(method, path, **kwargs)["data"]

    # -- sign-in and setup ----------------------------------------------------------------

    def start_sign_in(self, email: str) -> None:
        self.call("POST", "/auth/email/start", json={"email": email})

    def sign_in(self, email: str, code: str) -> None:
        self.csrf = self.data("POST", "/auth/email/verify", json={"email": email, "code": code})[
            "csrf_token"
        ]

    def set_models(self, env: RunEnv) -> None:
        for role, model in (("stage", env.stage), ("review", env.review)):
            self.call(
                "PUT", f"/admin/models/{role}", json={**model.as_request(), "extra": model.extra()}
            )
        for name, value in env.integrations.items():
            self.call("PUT", f"/admin/integrations/{name}", json={"value": value})

    def set_engine_settings(self, engine: str, overrides: dict[str, Any]) -> None:
        self.call("PUT", f"/admin/engines/{engine}/settings", json={"overrides": overrides})

    def create_project(self, name: str, tags: Sequence[str] = ()) -> str:
        body: dict[str, Any] = {"name": name}
        if tags:
            body["tags"] = list(tags)
        return self.data("POST", "/projects", json=body)["id"]

    def project_tags(self, project_id: str) -> list[str]:
        """The tags the Platform holds for the project now, read fresh."""
        return list(self.data("GET", f"/projects/{project_id}").get("tags") or [])

    def upload(self, project_id: str, name: str, path: Path) -> str:
        """The new dataset version's id."""
        with path.open("rb") as handle:
            envelope = self.envelope(
                "POST",
                f"/projects/{project_id}/datasets",
                data={"name": name},
                files={"file": (path.name, handle, "text/csv")},
            )
        return envelope["meta"]["upload"]["version_id"]

    def upload_file(self, project_id: str, path: Path) -> str:
        """The id of the project file (a PDF that documents the dataset)."""
        with path.open("rb") as handle:
            return self.data(
                "POST",
                f"/projects/{project_id}/files",
                files={"file": (path.name, handle, "application/pdf")},
            )["id"]

    def start_run(
        self,
        project_id: str,
        version_id: str,
        problem: str | None,
        domains: list[str],
        validation_version_id: str | None = None,
        mode: str = "light",
        pipeline: str = FULL_PIPELINE,
        documentation_file_ids: list[str] | None = None,
        intent: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        body = {
            "pipeline": pipeline,
            "intent": intent or INTENT,
            "dataset_version_id": version_id,
            "domains": domains,
            "interaction_mode": mode,
        }
        if problem is not None:
            body["problem"] = problem
        if documentation_file_ids:
            body["documentation_file_ids"] = documentation_file_ids
        if validation_version_id is not None:
            body["validation_dataset_version_id"] = validation_version_id
        return self.data("POST", f"/projects/{project_id}/runs", json=body)

    # -- one run -----------------------------------------------------------------------------

    def run(self, project_id: str, run_id: str) -> dict[str, Any]:
        return self.data("GET", f"/projects/{project_id}/runs/{run_id}")

    def stages(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        return self.data("GET", f"/projects/{project_id}/runs/{run_id}/stages")

    def events(self, project_id: str, run_id: str, after: int) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        while True:
            page = self.data(
                "GET",
                f"/projects/{project_id}/runs/{run_id}/events",
                params={"after": after, "limit": EVENT_PAGE},
            )
            found.extend(page)
            if len(page) < EVENT_PAGE:
                return found
            after = page[-1]["seq"]

    def answer_gate(
        self, project_id: str, run_id: str, stage_run_id: str, gate_id: str, body: dict[str, Any]
    ) -> None:
        path = f"/projects/{project_id}/runs/{run_id}/stages/{stage_run_id}/gates/{gate_id}"
        self.call("POST", path, json=body)

    def open_consultations(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        return self.data("GET", f"/projects/{project_id}/runs/{run_id}/pi")["open_consultations"]

    def consultations(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        return self.data("GET", f"/projects/{project_id}/runs/{run_id}/pi/consultations")

    def endorse(self, project_id: str, run_id: str, consultation_id: str) -> None:
        path = f"/projects/{project_id}/runs/{run_id}/pi/consultations/{consultation_id}/endorse"
        self.call("POST", path, json={"reason": "the scripted researcher takes the PI's advice"})

    def abandon(self, project_id: str, run_id: str) -> None:
        """Give up on the run: its open stage fails with ``ABANDONED`` and the engine is asked to
        cancel it, so the stage no longer holds a place of the engine."""
        self.call("POST", f"/projects/{project_id}/runs/{run_id}/abandon")

    def rerun(self, project_id: str, run_id: str, stage_run_id: str) -> None:
        path = f"/projects/{project_id}/runs/{run_id}/stages/{stage_run_id}/rerun"
        self.call("POST", path, json={"reason": "the driver resumed a failed stage"})

    def send_back(
        self, project_id: str, run_id: str, stage_run_id: str, stage_key: str, why: str
    ) -> None:
        """Send a completed stage back to ``stage_key`` (itself or an earlier stage) as the
        researcher, with ``why`` as the note."""
        path = f"/projects/{project_id}/runs/{run_id}/stages/{stage_run_id}/send-back"
        body = {"target_stage_key": stage_key, "note": why[:2000], "reason": why[:2000]}
        self.call("POST", path, json=body)

    def accept(
        self, project_id: str, run_id: str, stage_run_id: str, selection: dict[str, list[str]]
    ) -> dict[str, Any]:
        path = f"/projects/{project_id}/runs/{run_id}/stages/{stage_run_id}/accept"
        return self.data("POST", path, json={"selection": selection})

    def artifacts(self, project_id: str, run_id: str, stage_run_id: str) -> list[dict[str, Any]]:
        return self.data(
            "GET",
            f"/projects/{project_id}/runs/{run_id}/artifacts",
            params={"stage_run_id": stage_run_id},
        )

    def download(self, project_id: str, run_id: str, artifact_id: str) -> bytes:
        return self.call(
            "GET", f"/projects/{project_id}/runs/{run_id}/artifacts/{artifact_id}/download"
        ).content


# -- the scripted researcher ----------------------------------------------------------------


#: The three parts of the student's question that a stated claim carries with it.
QUESTION_PARTS = ("topic", "question", "why")


def claim_params(claim: dict[str, str]) -> dict[str, str]:
    """The answer of the claim question: the columns and direction of ``claim``, and the three
    parts of the student's question, each filled from the claim's columns when not given."""
    params = dict(claim)
    params.setdefault("topic", f"how {claim['exposure']} relates to {claim['outcome']}")
    params.setdefault("question", f"is {claim['outcome']} different with {claim['exposure']}?")
    params.setdefault("why", "the student expects this relation and wants to test it on data")
    return params


def endorses(row: dict[str, Any], answers: Sequence[dict[str, Any]]) -> tuple[bool, str]:
    """Whether the scripted researcher takes the PI's advice on a consultation, and the rule. A
    student who approved the lock of a stage does not send that stage back on the PI's word; every
    other piece of advice is taken."""
    # the Platform stores the PI's result as dumped, so the action is `result.decision.action`
    action = ((row.get("result") or {}).get("decision") or {}).get("action")
    if not action:
        return True, "endorse PI (action not readable)"
    decision = {"action": action}
    # the PI says the matter is not its own (the lock, a blocking risk): the scripted researcher
    # does not take its word and leaves the matter to the stage's own gate
    if reason := ((row.get("result") or {}).get("escalate") or {}).get("reason_code"):
        return False, f"PI escalated ({reason}): not endorsed; the stage's own gate decides"
    stage = row.get("stage_key")
    locked = any(
        a.get("stage") == stage and str(a.get("rule", "")).startswith(f"{LOCK_PLAN}: approve")
        for a in answers
    )
    if decision.get("action") == "send_back" and locked:
        return False, "PI send-back not endorsed: the student already approved this stage's lock"
    return True, "endorse PI"


def decide(
    gate: dict[str, Any],
    dissent: set[str] | None = None,
    claim: dict[str, str] | None = None,
    timing: dict[str, str] | None = None,
    margins: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    """The answer to an open gate and the rule that gave it. A review gate is approved. The pinned
    selection and lock questions are approved: the question offers approve or reject on the
    agent's own call, so the first two hypotheses cannot be picked here. The question for the
    student's claim is answered with ``claim`` (outcome, exposure, direction) when it is given.
    The margin question, whose default is "type the answer", is answered "no value in mind". Any
    other question takes the recommended option.

    ``dissent`` names the pinned questions ("lock", "select") the researcher still answers with a
    typed reason instead of an approval; each is taken out of the set when it is used, so every
    question is refused once and approved when it comes again."""
    if gate.get("kind") != "question":
        return {"action": "approve"}, "review gate: approve"
    options = [o["option_id"] for o in gate.get("options") or []]
    prompt = gate.get("prompt") or ""
    if placed := order_reply(options, timing or {}):
        return {"action": "answer", "option_id": placed}, (
            "lock: the script places the columns it was given, not a student"
        )
    named_action = gate.get("action")
    for kind, (pinned, reason) in DISSENT.items():
        if dissent and kind in dissent and named_action == pinned and "other" in options:
            dissent.discard(kind)
            return {"action": "answer", "option_id": "other", "text": reason}, (
                f"dissent {kind}: say no once with a typed reason"
            )
    if claim and named_action == STATE_CLAIM and STATE_CLAIM_OPTION in options:
        return (
            {"action": "answer", "option_id": STATE_CLAIM_OPTION, "params": claim_params(claim)},
            "state the claim of the student",
        )
    if timing and TIMING_OPTION in options and named_action == CONFIRM_TIMING:
        listed = set(TIMING_LINE.findall(prompt))
        known = {column: word for column, word in timing.items() if column in listed}
        if known:
            return (
                {"action": "answer", "option_id": TIMING_OPTION, "params": known},
                "timing: the script places the columns it was given, not a student",
            )
    decision = prompt.split("\n", 1)[0]
    for hid, value in (margins or {}).items():
        # a key is a hypothesis id, or a column the question names: the ids follow the order of
        # one run's hypotheses, a column of the outcome names the same question in every run
        named = named_action == ASK_MARGIN and re.search(rf"\b{re.escape(hid)}\b", decision)
        if named and "other" in options:
            return (
                {"action": "answer", "option_id": "other", "text": value},
                "margin: the script types the value it was given, not a student",
            )
    # the question opens with the decision words; an approval gate names the action instead
    # the lock question carries the plan's records as data, in whatever language the run writes
    holds_plan = bool((gate.get("data") or {}).get("records"))
    if (holds_plan or named_action == LOCK_PLAN) and LOCK_EXPLORATORY in options:
        # offered only when earlier runs opened the confirmation rows: a student who reads that a
        # test on them confirms nothing locks the plan as exploratory
        return (
            {"action": "answer", "option_id": LOCK_EXPLORATORY, "text": SCRIPTED_LOCK_TEACH_BACK},
            f"{LOCK_PLAN}: approve as exploratory, the confirmation rows being already opened",
        )
    if (holds_plan or named_action == LOCK_PLAN) and "approve" in options:
        return (
            {"action": "answer", "option_id": "approve", "text": SCRIPTED_LOCK_TEACH_BACK},
            f"{LOCK_PLAN}: approve with a teach-back written by the script, not by a student",
        )
    if named_action == SELECT_SET and "approve" in options:
        return {"action": "answer", "option_id": "approve"}, f"{SELECT_SET}: approve"
    if gate.get("action") == ACCEPT_CLAIM_ACTION and "approve" in options:
        return (
            {"action": "answer", "option_id": "approve", "text": SCRIPTED_TEACH_BACK},
            "accept claim: approve with a teach-back written by the script, not by a student",
        )
    if named_action == PRIOR_KNOWLEDGE and "approve" in options:
        return {"action": "answer", "option_id": "approve"}, "prior knowledge: none seen"
    recommended = gate.get("default_option_id")
    if named_action == ASK_MARGIN and MARGIN_NOT_KNOWN in options:
        # the margin question defaults to "type the answer"; this researcher has no value to type
        return {"action": "answer", "option_id": MARGIN_NOT_KNOWN}, "margin: no value in mind"
    if recommended not in options:
        raise PlatformError(0, "NO_RECOMMENDED_OPTION", f"gate {gate.get('gate_id')} has none")
    return {"action": "answer", "option_id": recommended}, "recommended option"


def answer_unseal(
    platform: Platform, project_id: str, gate: dict[str, Any], config: Config
) -> tuple[dict[str, Any] | None, str]:
    """The simulated researcher's answer to the unseal gate and the rule, or ``None`` and why the
    gate stays open. It answers only when the Platform, asked now, reports the eval tag on the
    project, and only through the researcher's own gate route, so the engine reads the answer as
    the researcher's. A run with a researcher's channel (``config.answerer``) puts the gate to
    that channel and never answers it from the policy; without one the answer is the task's
    scripted policy."""
    tags = platform.project_tags(project_id)
    if EVAL_TAG not in tags:
        return None, f"unseal left open: project {project_id} lacks the {EVAL_TAG} tag ({tags})"
    if config.answerer is not None:
        return config.answerer(gate, "execution")
    if config.unseal is None:
        return None, "unseal left open: the task's researcher policy has no answer for it"
    if config.unseal not in {o["option_id"] for o in gate.get("options") or []}:
        return None, f"unseal left open: the gate offers no option {config.unseal!r}"
    return (
        {"action": "answer", "option_id": config.unseal},
        f"unseal: the scripted researcher answers {config.unseal} in a {EVAL_TAG} project",
    )


def offered_ids(selection: dict[str, Any]) -> dict[str, list[str]]:
    """Every id a gate offers, under the key the accept route expects: a researcher who drops
    nothing."""
    return {selection["key"]: list(selection["valid_ids"])}


# -- the driver ---------------------------------------------------------------------------------


@dataclass
class Config:
    problem: str | None = DEFAULT_PROBLEM
    domains: list[str] = field(default_factory=list)
    limit_seconds: float = 3 * 3600
    poll_seconds: float = 10.0
    email: str = DEFAULT_EMAIL
    pi_seconds: float = 600.0
    #: Say no once to the lock and once to the selection, each with a typed reason.
    dissent: bool = False
    #: The claim of the student (outcome, exposure, direction) that answers the claim question.
    claim: dict[str, str] | None = None
    timing: dict[str, str] | None = None
    #: The smallest effect that matters the scripted researcher types, by hypothesis id.
    margins: dict[str, str] | None = None
    #: The interaction mode of the run: ``auto`` lets the Platform route signals into loops.
    mode: str = "light"
    #: The pipeline of the run: the one that ends at execution when the proof ends there.
    pipeline: str = FULL_PIPELINE
    #: The tags of the project the driver creates. The eval's own runs carry ``EVAL_TAG``.
    tags: tuple[str, ...] = ()
    #: The option the simulated researcher picks at the unseal gate; ``None``: it never answers
    #: that gate. It is used only in a project the Platform reports with ``EVAL_TAG``.
    unseal: str | None = None
    #: Answers a gate in place of ``decide``: ``(gate, stage_key) -> (body, rule)``.
    answerer: Callable[[dict[str, Any], str], tuple[dict[str, Any], str]] | None = None
    #: The researcher's intent: ``explore_dataset`` starts from the data and a topic, with no
    #: question stated beforehand.
    intent: dict[str, str] = field(default_factory=lambda: dict(INTENT))


@dataclass
class Record:
    run_id: str | None = None
    project_id: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)
    failure: dict[str, Any] | None = None
    #: The git commit of this checkout when the run started or was resumed.
    commit: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    #: The PI's close consultation after the last stage: its status, why it failed, and whether
    #: its report was saved.
    close: dict[str, Any] | None = None
    #: Each time a stage ended without what the next stage needs: the stage, its stage run, the
    #: missing inputs, the Platform's words, and where the driver learned it (``completion``: the
    #: Platform said so when the stage completed; ``accept``: only the accept refused it).
    handoff_missing: list[dict[str, Any]] = field(default_factory=list)

    def fail(self, stage: str | None, code: str, message: str) -> None:
        self.failure = {"stage": stage, "code": code, "message": message}
        print(f"FAILED stage={stage} code={code}: {message}", file=sys.stderr)


def save_objects(platform: Platform, record: Record, stage: dict[str, Any], out: Path) -> None:
    """Download the hand-off objects of a completed stage: the newest version of each schema. No
    other file is downloaded, so no dataset file reaches the out folder."""
    assert record.project_id and record.run_id
    wanted = {*HANDOFF_SCHEMAS.values(), PLATFORM_EXPERIMENT_RESULT}
    newest: dict[str, dict[str, Any]] = {}
    for item in platform.artifacts(record.project_id, record.run_id, stage["stage_run_id"]):
        schema = item.get("schema_id")
        if schema in wanted and (
            schema not in newest or (item["version"] or 0) >= (newest[schema]["version"] or 0)
        ):
            newest[schema] = item
    target = out / OBJECTS_DIR
    target.mkdir(parents=True, exist_ok=True)
    for schema, item in newest.items():
        body = platform.download(record.project_id, record.run_id, item["id"])
        if hashlib.sha256(body).hexdigest() != item["sha256"]:
            raise PlatformError(0, "ARTIFACT_HASH", f"{schema} does not match its listed sha256")
        json.loads(body)  # a hand-off object is JSON
        (target / schema_filename(schema)).write_bytes(body)
    # what the researcher reads: the reports a stage published, by name, newest version; they
    # hold computed results and words, never a data row
    reports: dict[str, dict[str, Any]] = {}
    for item in platform.artifacts(record.project_id, record.run_id, stage["stage_run_id"]):
        name = item.get("filename")
        if name in REPORT_FILES and (
            name not in reports or (item["version"] or 0) >= (reports[name]["version"] or 0)
        ):
            reports[name] = item
    for name, item in reports.items():
        folder = out / "reports" / str(stage.get("stage_key") or "stage")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(platform.download(record.project_id, record.run_id, item["id"]))


def write_run_files(record: Record, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    run = {
        "run_id": record.run_id,
        "project_id": record.project_id,
        "stages": record.stages,
        "answers": record.answers,
        "failure": record.failure,
        "commit": record.commit,
        "close": record.close,
        "handoff_missing": record.handoff_missing,
    }
    (out / RUN_FILE).write_text(json.dumps(run, indent=2), encoding="utf-8")
    lines = (json.dumps(e, ensure_ascii=False, sort_keys=True) for e in record.events)
    (out / EVENTS_FILE).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    (out / RUN_PENDING_FILE).unlink(missing_ok=True)


def append_events(out: Path, events: Sequence[dict[str, Any]]) -> None:
    """Add the events of one poll to the events file as they arrive, so a driver that dies midway
    keeps every event it saw; the end of the run writes the whole file again."""
    if not events:
        return
    out.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(e, ensure_ascii=False, sort_keys=True) for e in events)
    with (out / EVENTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write("".join(f"{line}\n" for line in lines))


def _latest(stages: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {s["stage_key"]: s for s in stages}


def await_close(
    platform: Platform,
    record: Record,
    config: Config,
    out: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Wait, up to ``config.pi_seconds``, for the PI's close consultation after the last stage and
    save its report (``report.json`` and ``report.md``) in the out folder. A close that failed or
    did not come in time is recorded in ``record.close``; it does not fail the run."""
    assert record.project_id and record.run_id
    deadline = clock() + config.pi_seconds
    row: dict[str, Any] | None = None
    while clock() <= deadline:
        found = [
            r
            for r in platform.consultations(record.project_id, record.run_id)
            if r["kind"] == "close"
        ]
        row = found[-1] if found else None
        if row is not None and row["status"] not in PI_NOT_DONE:
            break
        sleep(config.poll_seconds)
    if row is None or row["status"] in PI_NOT_DONE:
        record.close = {"status": row["status"] if row else "not_requested", "report": False}
        print("the PI's close report did not arrive in time", file=sys.stderr)
        return
    record.close = {"status": row["status"], "failure": row.get("failure"), "report": False}
    if row["status"] != "applied" or not row.get("stage_run_id"):
        return
    newest: dict[str, dict[str, Any]] = {}
    for item in platform.artifacts(record.project_id, record.run_id, row["stage_run_id"]):
        name = item.get("filename")
        if name in CLOSE_FILES and (
            name not in newest or item["created_at"] >= newest[name]["created_at"]
        ):
            newest[name] = item
    for name, item in newest.items():
        body = platform.download(record.project_id, record.run_id, item["id"])
        if hashlib.sha256(body).hexdigest() != item["sha256"]:
            raise PlatformError(0, "ARTIFACT_HASH", f"{name} does not match its listed sha256")
        (out / name).write_bytes(body)
    record.close["report"] = set(newest) == CLOSE_FILES


def send_back_missing(
    platform: Platform,
    record: Record,
    stage: dict[str, Any],
    missing: list[str],
    words: str,
    seen_at: str,
    target: str | None = None,
) -> bool:
    """A stage ended without what the next stage needs: record it, and send the stage back once
    with the Platform's words as the note: to ``target`` when the Platform names the stage that
    makes it (an explore round's chosen findings go to the design stage), else to itself, so it
    goes on from where it stopped. The same end after that is the finding: the run fails here.
    Returns whether it was sent back."""
    assert record.project_id and record.run_id
    key, sid = stage["stage_key"], stage["stage_run_id"]
    record.handoff_missing.append(
        {"stage": key, "stage_run_id": sid, "missing": missing, "text": words, "seen_at": seen_at}
    )
    print(f"{key} ended without its hand-off ({seen_at}): {words}")
    if target is None and any(
        a["stage"] == key and a["kind"] == "send_back" for a in record.answers
    ):
        record.fail(key, NEXT_INPUT_MISSING, words)
        return False
    platform.send_back(record.project_id, record.run_id, sid, target or key, words)
    record.answers.append(
        {
            "stage": key,
            "kind": "send_back",
            "rule": f"send back: {NEXT_INPUT_MISSING}",
            "prompt": words[:300],
        }
    )
    print(f"sent {key} back to {target or key}: {NEXT_INPUT_MISSING}")
    return True


def drive(
    platform: Platform,
    record: Record,
    config: Config,
    out: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Poll the started run, answer its gates and accept its stages until the last stage is
    accepted, the run ends, a stage fails or the limit passes. Fills ``record``."""
    assert record.project_id and record.run_id
    project_id, run_id = record.project_id, record.run_id
    out.mkdir(parents=True, exist_ok=True)
    pending = out / RUN_PENDING_FILE
    pending_tmp = pending.with_suffix(".tmp")
    pending_tmp.write_text(
        json.dumps({"project_id": project_id, "run_id": run_id, "commit": record.commit}),
        encoding="utf-8",
    )
    pending_tmp.replace(pending)
    deadline = clock() + config.limit_seconds
    endorsed: set[str] = set()
    declined: set[str | None] = set()  # stages whose PI advice the Platform refused
    held: dict[str, float] = {}
    answered: set[tuple[str, str]] = set()  # a gate id is unique only within its stage
    accepted: set[str] = set()
    sent_back: set[str] = set()  # stage runs the driver sent back; their revisions are new runs
    # a resumed run does not say no a second time to a question it already refused
    refused = {a.get("rule", "") for a in record.answers}
    dissent = {
        k for k in DISSENT if config.dissent and not any(f"dissent {k}" in r for r in refused)
    }
    selections: dict[str, dict[str, Any]] = {}
    seq = 0
    bad_polls = 0
    while True:
        try:
            new = platform.events(project_id, run_id, seq)
            run = platform.run(project_id, run_id)
            record.stages = platform.stages(project_id, run_id)
            bad_polls = 0
        except PlatformError as exc:
            bad_polls += 1
            transient = exc.status == 0 or exc.status >= 500
            if not transient or bad_polls > TRANSIENT_POLLS:
                raise
            sleep(config.poll_seconds)
            continue
        record.events.extend(new)
        append_events(out, new)
        seq = new[-1]["seq"] if new else seq
        for event in new:
            payload = event.get("payload") or {}
            if event.get("type") in ("run.gate_opened", "run.published") and payload.get(
                "selection"
            ):
                selections[event.get("stage_run_id") or ""] = payload["selection"]
        rows = platform.open_consultations(project_id, run_id)
        thinking = {r.get("stage_key") for r in rows if r["status"] in PI_NOT_DONE} - declined
        for row in rows:
            if row["status"] == AWAITING_RESEARCHER and row["id"] not in endorsed:
                endorsed.add(row["id"])
                takes, rule = endorses(row, record.answers)
                advised = ((row.get("result") or {}).get("decision") or {}).get("action")
                if takes and advised == "accept":
                    # endorsing stores the PI's accept as the researcher's own decision; the
                    # scripted researcher accepts the stage on its own route instead
                    takes, rule = False, "PI accept not endorsed: the researcher decides the stage"
                if not takes:
                    # the researcher reads the advice and goes on: no wait for this stage
                    declined.add(row.get("stage_key"))
                    thinking.discard(row.get("stage_key"))
                    record.answers.append(
                        {"stage": row.get("stage_key"), "kind": row["kind"], "rule": rule}
                    )
                    print(f"did not endorse the PI's {row['kind']}: {rule}")
                    continue
                try:
                    platform.endorse(project_id, run_id, row["id"])
                except PlatformError as exc:
                    if not 400 <= exc.status < 500:
                        raise
                    # the researcher reads the refusal and decides the stage by hand: no wait
                    declined.add(row.get("stage_key"))
                    thinking.discard(row.get("stage_key"))
                    record.answers.append(
                        {
                            "stage": row.get("stage_key"),
                            "kind": row["kind"],
                            "rule": f"PI advice refused: {exc.code}",
                        }
                    )
                    print(f"the PI's {row['kind']} was refused: {exc.code}: {exc.message}")
                    continue
                record.answers.append(
                    {"stage": row.get("stage_key"), "kind": row["kind"], "rule": "endorse PI"}
                )
                print(f"endorsed the PI's {row['kind']}")
        healing = (run.get("recovery") or {}).get("state") == "healing"
        for key, stage in _latest(record.stages).items():
            if stage["status"] == "FAILED" and not healing:
                failure = stage.get("failure") or {}
                record.fail(key, str(failure.get("code")), str(failure.get("message")))
                return
        before = set(sent_back)
        for stage in record.stages:
            sid, key = stage["stage_run_id"], stage["stage_key"]
            gate = stage.get("open_gate")
            if gate and (sid, gate["gate_id"]) not in answered:
                body: dict[str, Any] | None
                if gate.get("action") == UNSEAL_ACTION:
                    body, rule = answer_unseal(platform, project_id, gate, config)
                    if body is None:
                        record.answers.append(
                            {"stage": key, "gate_id": gate["gate_id"], "kind": gate["kind"],
                             "rule": rule, "answer": None}
                        )  # fmt: skip
                        print(f"left {key} {gate['gate_id']} open: {rule}")
                        # nobody else answers it: the run waits on the researcher, so stop here
                        # with the reason recorded instead of polling to the limit
                        record.close = {
                            "status": "open",
                            "reason": "unseal awaits the researcher",
                            "report": False,
                        }
                        record.stages = platform.stages(project_id, run_id)
                        tail = platform.events(project_id, run_id, seq)
                        record.events.extend(tail)
                        append_events(out, tail)
                        return
                elif config.answerer is not None:
                    body, rule = config.answerer(gate, key)
                else:
                    body, rule = decide(gate, dissent, config.claim, config.timing, config.margins)
                if body is None:
                    # the simulated researcher has no answer and nobody else gives one: record it
                    # once and end the trial with the reason, not poll the same gate to the limit
                    record.answers.append(
                        {"stage": key, "gate_id": gate["gate_id"], "kind": gate["kind"],
                         "rule": rule, "answer": None}
                    )  # fmt: skip
                    print(f"left {key} {gate['gate_id']} open: {rule}")
                    record.close = {
                        "status": "open",
                        "reason": "the simulated researcher has no answer",
                        "report": False,
                    }
                    record.stages = platform.stages(project_id, run_id)
                    tail = platform.events(project_id, run_id, seq)
                    record.events.extend(tail)
                    append_events(out, tail)
                    return
                if body is not None:
                    if gate.get("digest"):  # the answer is bound to the gate the researcher read
                        body = {**body, "gate_digest": gate["digest"]}
                    platform.answer_gate(project_id, run_id, sid, gate["gate_id"], body)
                    answered.add((sid, gate["gate_id"]))
                    record.answers.append(
                        {
                            "stage": key,
                            "gate_id": gate["gate_id"],
                            "kind": gate["kind"],
                            "prompt": (gate.get("prompt") or "")[:300],
                            "rule": rule,
                            "answer": body,
                        }
                    )
                    print(f"answered {key} {gate['gate_id']}: {rule}")
            if sid in sent_back:
                continue
            if stage["status"] == "ACCEPTED" and sid not in accepted:  # the PI's advice accepted it
                save_objects(platform, record, stage, out)
                accepted.add(sid)
            if stage["status"] == "COMPLETED" and sid not in accepted:
                # a researcher reads the PI's advice before accepting; the wait has a limit
                if key in thinking and clock() < held.setdefault(sid, clock() + config.pi_seconds):
                    continue
                save_objects(platform, record, stage, out)
                told = told_missing(record.events, sid)
                if told is not None:
                    # the Platform said at the completion that the next stage cannot start
                    missing = [str(m) for m in told.get("missing") or []]
                    words = str(told.get("text") or "")
                    target = told.get("target_stage_key")
                    if send_back_missing(
                        platform, record, stage, missing, words, "completion", target
                    ):
                        sent_back.add(sid)
                        continue
                    return
                chosen = offered_ids(selections[sid]) if sid in selections else {}
                try:
                    platform.accept(project_id, run_id, sid, chosen)
                except PlatformError as exc:
                    if exc.code == "STAGE_STATE_CONFLICT":
                        # the PI accepted it in the same moment; the next poll reads it as accepted
                        continue
                    if exc.code != NEXT_INPUT_MISSING:
                        raise
                    # the Platform could not check at the completion (its engine was down, say)
                    if send_back_missing(platform, record, stage, [], exc.message, "accept"):
                        sent_back.add(sid)
                        continue
                    return
                accepted.add(sid)
                print(f"accepted {key}")
        last = "execution" if config.pipeline == RESEARCH_PIPELINE else LAST_STAGE
        if any(s["stage_key"] == last and s["stage_run_id"] in accepted for s in record.stages):
            if (run.get("interaction_mode") or config.mode) == "auto":
                await_close(platform, record, config, out, sleep=sleep, clock=clock)
            else:
                record.close = {"status": "not_requested", "report": False}
            record.stages = platform.stages(project_id, run_id)
            tail = platform.events(project_id, run_id, seq)
            record.events.extend(tail)
            append_events(out, tail)
            return
        # a send-back reopens a run that ended on the missing input: its status was read before
        if run["status"] in FINISHED and not sent_back - before:
            last = (record.stages or [{}])[-1]
            record.fail(
                last.get("stage_key"),
                f"RUN_{run['status'].upper()}",
                run.get("failure_message") or "",
            )
            return
        if clock() > deadline:
            current = (run.get("current_stage") or {}).get("stage_key")
            record.fail(
                current, "E2E_TIMEOUT", f"the run took more than {config.limit_seconds:.0f}s"
            )
            try:
                platform.abandon(record.project_id, record.run_id)
            except PlatformError as error:
                print(f"the run could not be abandoned: {error}", file=sys.stderr)
            return
        sleep(config.poll_seconds)


def _logged_code(container: str, email: str, label: str) -> str | None:
    """The newest code of this label mailed to this address in the container's last minutes."""
    # After a Docker restart, a bounded tail can find mail in the newly active log segment.
    newest: tuple[str, str] | None = None
    for tail in ([], ["--tail", "50"]):
        log = subprocess.run(
            ["docker", "logs", "--timestamps", "--since", "3m", *tail, container],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in (log.stdout + log.stderr).splitlines():
            if f"to {email}," not in line:
                continue
            if found := re.search(rf"{label}: (\d{{6}})", line):
                candidate = (line.partition(" ")[0], found[1])
                if newest is None or candidate > newest:
                    newest = candidate
    return newest[1] if newest else None


def read_code(container: str | None, email: str, label: str, ask: Callable[[], Any]) -> str:
    """Ask for a code (``ask``) and read the one it mailed to this address: from the container's
    log, where a developer Platform writes its mail, or typed by the person running the driver.
    A code logged before the ask is stale (an earlier sign-in, maybe of another driver), so the
    read waits for a different one."""
    if container:
        stale = _logged_code(container, email, label)
        ask()
        for _ in range(30):
            if (found := _logged_code(container, email, label)) not in (None, stale):
                return found
            time.sleep(1)
        raise PlatformError(0, "CODE_REQUIRED", f"no {label.lower()} for {email} in {container}")
    ask()
    if not sys.stdin.isatty():
        raise PlatformError(0, "CODE_REQUIRED", f"a {label.lower()} was sent: pass --log-container")
    return input(f"{label} for {email} (from the Platform log): ").strip()


def sign_in(platform: Platform, email: str, code: str | None) -> None:
    """A given code is used as it is: asking for another would replace it."""
    if code is None:
        platform.start_sign_in(email)
        if not sys.stdin.isatty():
            raise PlatformError(
                0, "CODE_REQUIRED", "a code was sent: start again with --code from the log"
            )
        code = input(f"Sign-in code for {email} (from the Platform log): ").strip()
    platform.sign_in(email, code)


def add_platform_flags(parser: argparse.ArgumentParser, log_container: str | None = None) -> None:
    """The flags that say which Platform a driver signs in to and how it reads the codes."""
    parser.add_argument("--url", default=DEFAULT_URL, help="the Platform API base URL")
    parser.add_argument("--origin", default=DEFAULT_ORIGIN, help="an Origin the Platform allows")
    parser.add_argument("--email", default=DEFAULT_EMAIL, help="the development admin's address")
    parser.add_argument("--code", help="the sign-in code from the Platform log")
    parser.add_argument(
        "--log-container",
        default=log_container,
        help="the Platform's docker container: the sign-in and confirmation codes are read from "
        "its log instead of asked for (a developer machine only)",
    )


@contextlib.contextmanager
def platform_session(
    args: argparse.Namespace,
    transport: httpx.BaseTransport | None = None,
    cheap: dict[str, Any] | None = None,
) -> Iterator[Platform]:
    """A signed-in Platform client built from the platform flags. The codes are read from the
    container log when ``--log-container`` is given. With ``cheap``, the hypothesis engine's
    overrides are changed by it for the session and put back on exit."""
    platform = Platform(args.url, args.origin, transport=transport)
    platform.confirmation_code = lambda ask: read_code(
        args.log_container, args.email, "Confirmation code", ask
    )
    code = args.code
    if code is None and args.log_container:
        code = read_code(
            args.log_container,
            args.email,
            "Sign-in code",
            lambda: platform.start_sign_in(args.email),
        )
    sign_in(platform, args.email, code)
    if cheap is None:
        yield platform
        return
    # The keys the cheap profile sets are the bench's own: a drive killed before its restore left
    # them behind, so they are never kept as the values to restore.
    stored = platform.data("GET", "/admin/engines/hypothesis/settings")["overrides"]
    before = {key: value for key, value in stored.items() if key not in cheap}
    platform.set_engine_settings("hypothesis", {**before, **cheap})
    try:
        yield platform
    finally:
        platform.set_engine_settings("hypothesis", before)


def start(
    platform: Platform,
    record: Record,
    env: RunEnv,
    csv_path: Path,
    config: Config,
    tag: str,
    validation_path: Path | None = None,
    project_id: str | None = None,
    documentation: Path | None = None,
) -> None:
    """Start a run: in a new project, or with ``project_id`` in an existing one, so the run reads
    what the earlier runs of that project recorded."""
    record.commit = git_head()
    platform.set_models(env)
    record.project_id = project_id or platform.create_project(f"E2E run {tag}", config.tags)
    version_id = platform.upload(record.project_id, f"e2e-{csv_path.stem}-{tag}", csv_path)
    validation_id = None
    if validation_path is not None:
        validation_id = platform.upload(
            record.project_id, f"e2e-{validation_path.stem}-{tag}-validation", validation_path
        )
    run = platform.start_run(
        record.project_id,
        version_id,
        config.problem,
        config.domains,
        validation_id,
        config.mode,
        config.pipeline,
        [platform.upload_file(record.project_id, documentation)] if documentation else None,
        config.intent,
    )
    if run.get("pipeline_key") != config.pipeline:
        raise PlatformError(0, "WRONG_PIPELINE", f"the run uses {run.get('pipeline_key')!r}")
    record.run_id = run["id"]
    print(f"run {record.run_id} started in project {record.project_id}")


def resume(platform: Platform, record: Record, env: RunEnv, target: str) -> None:
    """Take up an existing run, given as ``project_id:run_id``: start its failed stage again, so a
    defect in a late stage does not pay for the stages before it again, or drive it on when no
    stage failed."""
    record.commit = git_head()
    platform.set_models(env)
    record.project_id, record.run_id = target.split(":", 1)
    listed = platform.stages(record.project_id, record.run_id)  # oldest first
    latest = {s["stage_key"]: s for s in listed}
    # a stage already started again after it failed is running or waits at a gate: not failed
    failed = [s for s in listed if s["status"] == "FAILED" and latest[s["stage_key"]] is s]
    if not failed:  # a driver that stopped: the run goes on from where it stands
        print(f"run {record.run_id}: no failed stage, driving it on")
        return
    platform.rerun(record.project_id, record.run_id, failed[-1]["stage_run_id"])
    print(f"run {record.run_id}: started {failed[-1]['stage_key']} again")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.e2e", description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, required=True, help="the table to upload (CSV)")
    parser.add_argument(
        "--validation-file",
        type=Path,
        help="a second table (CSV) of the same project, the validation source: a candidate of "
        "the first file is replicated on it",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="folder for the saved run and proof"
    )
    add_platform_flags(parser)
    parser.add_argument("--problem", default=DEFAULT_PROBLEM)
    parser.add_argument("--domain", action="append", default=[], help="a research domain")
    parser.add_argument("--hours", type=float, default=3.0, help="wall-clock limit")
    parser.add_argument(
        "--resume", help="project_id:run_id of a run whose failed stage to start again"
    )
    parser.add_argument(
        "--project",
        help="the id of an existing project to start the run in, instead of a new one: the run "
        "then reads what earlier runs of the project recorded",
    )
    parser.add_argument("--poll", type=float, default=10.0, help="seconds between polls")
    parser.add_argument(
        "--mode",
        choices=("light", "auto"),
        default="light",
        help="interaction mode of the run; auto lets the Platform route signals into loops",
    )
    parser.add_argument(
        "--dissent",
        action="store_true",
        help="say no once to the lock and once to the hypothesis selection, each with a typed "
        "reason; every other question takes its usual answer",
    )
    parser.add_argument(
        "--claim",
        nargs=3,
        metavar=("OUTCOME", "EXPOSURE", "DIRECTION"),
        help="the claim of the student: two columns of the table and a direction ('> 0', "
        "'< 0', '!= 0' or '≈ 0'); without it the claim question is skipped",
    )
    parser.add_argument(
        "--timing",
        action="append",
        default=[],
        metavar="COLUMN=WORD",
        help="what the scripted researcher knows of one column in the timing question: before, "
        "changed or unknown; a column not given keeps the question's default",
    )
    parser.add_argument(
        "--margin",
        action="append",
        default=[],
        metavar="HYPOTHESIS_OR_COLUMN=VALUE",
        help="the smallest effect that matters the scripted researcher types for one hypothesis "
        "(its id, or a column its question names, such as the outcome), in the units the "
        "question names; without it the question keeps its default",
    )
    parser.add_argument(
        "--engine-setting",
        nargs=2,
        action="append",
        default=[],
        metavar=("ENGINE", "JSON"),
        help="settings of one engine the Platform sends with each run, as a JSON object, for "
        "example: experiment_design '{\"power_reps\": 100}'; they stay set on the Platform",
    )
    parser.add_argument(
        "--last-stage",
        choices=STAGES,
        default=STAGES[-1],
        help="the last stage that has to be accepted; later stages are only listed",
    )
    parser.add_argument(
        "--eval-project",
        action="store_true",
        help=f"create the project with the {EVAL_TAG} tag and let the scripted researcher approve "
        "the unseal; without it the unseal gate stays open",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.file.is_file():
        print(f"no such file: {args.file}", file=sys.stderr)
        return 2
    if args.validation_file is not None and not args.validation_file.is_file():
        print(f"no such file: {args.validation_file}", file=sys.stderr)
        return 2
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    claim = (
        dict(zip(("outcome", "exposure", "direction"), args.claim, strict=True))
        if args.claim
        else None
    )
    config = Config(
        args.problem,
        args.domain,
        args.hours * 3600,
        args.poll,
        args.email,
        dissent=args.dissent,
        claim=claim,
        timing=dict(item.split("=", 1) for item in args.timing) or None,
        margins=dict(item.split("=", 1) for item in args.margin) or None,
        mode=args.mode,
        pipeline=RESEARCH_PIPELINE if args.last_stage == "execution" else FULL_PIPELINE,
        tags=(EVAL_TAG,) if args.eval_project else (),
        unseal=UNSEAL_APPROVE if args.eval_project else None,
    )
    record = Record()
    tag = time.strftime("%Y%m%d-%H%M%S")
    try:
        with platform_session(args) as platform:
            for engine, overrides in args.engine_setting:
                platform.set_engine_settings(engine, json.loads(overrides))
            if args.resume:
                resume(platform, record, env, args.resume)
                saved = args.out / "run.json"
                if saved.exists():
                    record.answers = json.loads(saved.read_text(encoding="utf-8")).get(
                        "answers", []
                    )
            else:
                start(
                    platform,
                    record,
                    env,
                    args.file,
                    config,
                    tag,
                    args.validation_file,
                    args.project,
                )
            drive(platform, record, config, args.out)
    except PlatformError as exc:
        record.fail(None, exc.code, exc.message)
    except KeyboardInterrupt:
        record.fail(None, "INTERRUPTED", "the driver was stopped")
    finally:
        write_run_files(record, args.out)
    from logos_eval.suite import graders, outcome  # noqa: PLC0415 - the suite imports this module

    result = outcome.from_saved_run(args.out, [args.file], task_id="adhoc", branch="platform")
    (args.out / "outcome.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for check in graders.grade(result, task=None):
        print(f"{check.status:9} {check.key}: {check.detail}")
    print(f"outcome: {args.out / 'outcome.json'} ({result.kind})")
    return 0 if result.kind == outcome.SCIENCE_RESULT else 1


if __name__ == "__main__":
    raise SystemExit(main())
