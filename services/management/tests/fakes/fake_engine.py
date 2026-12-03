import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from logos_contract import (
    CONTRACT_VERSION,
    TERMINAL_PHASES,
    ArtifactMeta,
    Capabilities,
    EventBatch,
    EventClass,
    EventEnvelope,
    EventPage,
    FailureInfo,
    Gate,
    GateAnswer,
    GateOption,
    GateSelection,
    Health,
    ModelRole,
    PauseReason,
    Phase,
    ResearchProfile,
    ReviewFindings,
    RunCreateRequest,
    RunCreateResponse,
    RunFinishRequest,
    RunResumeRequest,
    RunState,
    RunUsage,
    TokenUsage,
)
from logos_contract.artifacts import DATASET_BRIEF
from logos_contract.base import REVIEW_FINDINGS


class FakeEngine:
    """In-process engine for Platform tests; credentials never leave memory."""

    def __init__(
        self,
        *,
        engine_key: str = "fake",
        stage_keys: list[str] | None = None,
        output_schema: str = "fake.output/v1",
        input_schemas: list[str] | None = None,
        service_key: str = "test-service-key",
        callback_transport: httpx.AsyncBaseTransport | None = None,
        auto_revision: bool = True,
        profiles: list[ResearchProfile] | None = None,
        reuses_prior_run: bool = False,
        revises: bool = True,
        integrations: list[str] | None = None,
        optional_integrations: list[str] | None = None,
        providers: list[str] | None = None,
        settings_schema: dict | None = None,
    ):
        self.engine_key = engine_key
        self.service_key = service_key
        self.callback_transport = callback_transport
        self.output_schema = output_schema
        self.capabilities = Capabilities(
            engine_key=engine_key,
            engine_version="test",
            contract_version=CONTRACT_VERSION,
            stage_keys=stage_keys or ["hypothesis"],
            input_schemas=input_schemas or [],
            output_schemas=[{"schema": output_schema, "primary": True}],
            steps=[{"step_key": "work", "label": "Work", "order": 1}],
            activity_types=[f"{engine_key}.work"],
            auto_revision=auto_revision,
            profiles=profiles if profiles is not None else [ResearchProfile()],
            reuses_prior_run=reuses_prior_run,
            revises=revises,
            integrations=integrations or [],
            optional_integrations=optional_integrations or [],
            providers=providers if providers is not None else ["openai_compatible"],
            settings_schema=settings_schema or {},
        )
        self.app = FastAPI()
        self.requests: list[RunCreateRequest] = []
        self.request_headers: list[dict[str, str]] = []
        self.states: dict[str, RunState] = {}
        self.events: dict[str, list[EventEnvelope]] = {}
        self.llm_calls: list[tuple[Phase, str]] = []
        self.primary_content = json.dumps({"hypotheses": [{"id": "H1"}, {"id": "H2"}]}).encode()
        self.offer_gate_selection = True
        self.final_ids: list[str] | None = (
            None  # the published set, when it differs from the gate's
        )
        # The chosen question the fake `dataset` engine writes in its brief: {"text", "source"}.
        # Unset, it repeats the case's problem (researcher_refined), or proposes a question.
        self.brief_chosen: dict | None = None
        # What the `dataset` engine does about the brief instead of choosing a question: "absent"
        # publishes none, "unchosen" publishes one with no chosen question, "broken" publishes
        # bytes that are no brief.
        self.brief_mode: str | None = None
        # Further (schema, bytes) artifacts the engine publishes with its primary one.
        self.extra_artifacts: list[tuple[str, bytes]] = []
        # The metadata the primary artifact carries (for example the stage's `signals`).
        self.primary_metadata: dict = {}
        self._briefed: set[str] = set()
        self._by_stage: dict[str, str] = {}
        self._requests: dict[str, RunCreateRequest] = {}
        self._delivered: dict[str, int] = {}
        self._closed: set[str] = set()
        self._primary: dict[str, str] = {}
        self._versions: dict[tuple[str, str], int] = {}
        self._answers: dict[tuple[str, str], GateAnswer] = {}
        self._paused: dict[str, Phase] = {}
        self.resumes: list[RunResumeRequest | None] = []
        self.pauses: list[str] = []
        self.finishes: list[tuple[str, str]] = []  # (engine run id, gap) of each finish request
        self.deleted: list[str] = []
        self._scripted = False
        #: The review a scripted run reports; None reports a clean pass.
        self.script_findings: ReviewFindings | None = None
        self._unreachable = False
        #: The engine's tools, by name: body -> answer. Each call is kept in ``tool_calls``.
        self.tools: dict = {}
        self.tool_calls: list[tuple[str, str, dict]] = []
        self._routes()

    @staticmethod
    def _error(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"code": code, "message": message})

    def _routes(self) -> None:
        @self.app.middleware("http")
        async def auth(request: Request, call_next):
            if self._unreachable:
                return self._error(503, "ENGINE_UNAVAILABLE", "Engine is unreachable")
            key = request.headers.get("X-Service-Key")
            if not (request.url.path == "/health" and key is None) and key != self.service_key:
                return self._error(401, "SERVICE_KEY_INVALID", "Invalid service key")
            return await call_next(request)

        @self.app.exception_handler(RequestValidationError)
        async def validation_error(request, exc):
            details = [
                {key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()
            ]
            return JSONResponse(
                status_code=422,
                content={
                    "code": "VALIDATION_ERROR",
                    "message": "Invalid request",
                    "details": details,
                },
            )

        @self.app.get("/health")
        async def health(x_service_key: str | None = Header(default=None)):
            model = Health(
                status="ok",
                engine_version="test",
                contract_version=CONTRACT_VERSION,
                active_runs=sum(s.phase not in TERMINAL_PHASES for s in self.states.values()),
                checks={"storage_writable": True} if x_service_key else None,
            )
            return model.model_dump(mode="json", exclude_none=True)

        @self.app.get("/capabilities")
        async def capabilities():
            return self.capabilities

        @self.app.post("/runs")
        async def create(req: RunCreateRequest, request: Request):
            if req.stage_run_id in self._by_stage:
                state = self.states[self._by_stage[req.stage_run_id]]
                return RunCreateResponse(
                    engine_run_id=state.engine_run_id, phase=state.phase, created=False
                )
            engine_id = str(uuid4())
            self.requests.append(req)
            self.request_headers.append(dict(request.headers))
            self._requests[engine_id] = req
            self._by_stage[req.stage_run_id] = engine_id
            self.states[engine_id] = RunState(
                engine_run_id=engine_id,
                stage_run_id=req.stage_run_id,
                phase=Phase.drafting,
                step_key="work",
                waiting_input=False,
                open_gate=None,
            )
            self.events[engine_id] = []
            self._delivered[engine_id] = 0
            await self._emit(engine_id, "run.phase_changed", payload={"from": None})
            if self._scripted:
                await self._script(engine_id)
            return RunCreateResponse(
                engine_run_id=engine_id, phase=self.states[engine_id].phase, created=True
            )

        @self.app.get("/runs/{engine_run_id}")
        async def state(engine_run_id: str):
            return self.states.get(engine_run_id) or self._error(
                404, "RUN_NOT_FOUND", "Run not found"
            )

        @self.app.get("/runs/{engine_run_id}/events")
        async def events(
            engine_run_id: str, after: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=500)
        ):
            if engine_run_id not in self.states:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            return EventPage(
                events=[e for e in self.events[engine_run_id] if e.source_seq > after][:limit]
            )

        @self.app.post("/runs/{engine_run_id}/gates/{gate_id}")
        async def answer(engine_run_id: str, gate_id: str, body: GateAnswer):
            if engine_run_id not in self.states:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            state = self.states[engine_run_id]
            prior = self._answers.get((engine_run_id, gate_id))
            if prior is not None:
                return (
                    state if prior == body else self._error(409, "GATE_NOT_OPEN", "Gate is closed")
                )
            gate = state.open_gate
            if gate is None or gate.gate_id != gate_id:
                return self._error(409, "GATE_NOT_OPEN", "Gate is not open")
            if gate.kind == "question":
                if body.action != "answer" or body.option_id not in [
                    o.option_id for o in gate.options
                ]:
                    return self._error(422, "GATE_OPTION_INVALID", "Invalid option")
            elif body.action == "answer":
                return self._error(422, "GATE_ACTION_INVALID", "Review requires approve or comment")
            self._answers[(engine_run_id, gate_id)] = body
            state.open_gate = None
            state.waiting_input = False
            await self._emit(
                engine_run_id,
                "run.gate_closed",
                payload={
                    "gate_id": gate_id,
                    "action": body.action,
                    "actor": body.actor,
                },
            )
            if body.action == "approve":
                await self.publish(engine_run_id)
            elif body.action == "comment":
                await self.to_phase(engine_run_id, Phase.revising)
                if self._scripted:
                    await self._script(engine_run_id)
            return state

        @self.app.post("/runs/{engine_run_id}/pause")
        async def pause(engine_run_id: str):
            state = self.states.get(engine_run_id)
            if state is None:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            if state.phase in TERMINAL_PHASES:
                return self._error(409, "RUN_CLOSED", "Run has ended")
            self.pauses.append(engine_run_id)
            if state.phase != Phase.paused:
                self._paused[engine_run_id] = state.phase
                await self.to_phase(engine_run_id, Phase.paused)
            return state

        @self.app.post("/runs/{engine_run_id}/resume")
        async def resume(engine_run_id: str, body: RunResumeRequest | None = None):
            state = self.states.get(engine_run_id)
            if state is None:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            if state.phase in TERMINAL_PHASES:  # as the real engine (manager.resume)
                return self._error(409, "RUN_CLOSED", "the run has ended")
            self.resumes.append(body)
            if state.phase == Phase.paused:
                await self.to_phase(engine_run_id, self._paused.pop(engine_run_id))
                if self._scripted and state.open_gate is None:
                    await self._script(engine_run_id)
            return state

        @self.app.post("/runs/{engine_run_id}/tools/{name}")
        async def tool(engine_run_id: str, name: str, request: Request):
            if engine_run_id not in self.states:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            answer = self.tools.get(name)
            if answer is None:
                return self._error(404, "TOOL_NOT_FOUND", f"the engine has no tool {name!r}")
            body = await request.json()
            self.tool_calls.append((engine_run_id, name, body))
            return answer(body)

        @self.app.delete("/runs/{engine_run_id}")
        async def delete(engine_run_id: str):
            state = self.states.get(engine_run_id)
            if state is None:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            if state.phase not in TERMINAL_PHASES:
                state.phase = Phase.cancelled  # the real engine cancels first; nobody is told
            self.deleted.append(engine_run_id)
            del self.states[engine_run_id]
            del self.events[engine_run_id]
            self._by_stage.pop(state.stage_run_id, None)
            return state

        @self.app.post("/runs/{engine_run_id}/finish")
        async def finish(engine_run_id: str, body: RunFinishRequest):
            state = self.states.get(engine_run_id)
            if state is None:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            if state.phase in TERMINAL_PHASES:
                return self._error(409, "RUN_CLOSED", "Run has ended")
            self.finishes.append((engine_run_id, body.gap))
            return state

        @self.app.post("/runs/{engine_run_id}/cancel")
        async def cancel(engine_run_id: str):
            state = self.states.get(engine_run_id)
            if state is None:
                return self._error(404, "RUN_NOT_FOUND", "Run not found")
            if state.phase in TERMINAL_PHASES and state.phase != Phase.cancelled:
                return self._error(409, "RUN_CLOSED", "the run has ended")  # as manager.cancel
            if state.phase not in TERMINAL_PHASES:
                state.open_gate = None
                state.waiting_input = False
                await self.to_phase(engine_run_id, Phase.cancelled)
                await self._emit(engine_run_id, "run.cancelled")
            return state

    def scripted(self) -> None:
        self._scripted = True

    def set_unreachable(self, value: bool) -> None:
        self._unreachable = value

    async def _emit(
        self,
        engine_id: str,
        event_type: str,
        *,
        payload=None,
        event_class: EventClass = EventClass.lifecycle,
        summary=None,
        actor=None,
        step_key=None,
    ) -> None:
        state = self.states[engine_id]
        event = EventEnvelope(
            source_seq=len(self.events[engine_id]) + 1,
            type=event_type,
            event_class=event_class,
            phase=state.phase,
            step_key=step_key or state.step_key,
            payload=payload or {},
            actor=actor,
            summary=summary,
            occurred_at=datetime.now(UTC),
        )
        self.events[engine_id].append(event)
        state.last_source_seq = event.source_seq
        await self._deliver(engine_id)

    async def _deliver(self, engine_id: str) -> None:
        if self.callback_transport is None or engine_id in self._closed:
            return
        req = self._requests[engine_id]
        async with httpx.AsyncClient(transport=self.callback_transport) as client:
            for _ in range(3):
                pending = self.events[engine_id][self._delivered[engine_id] :]
                if not pending:
                    return
                response = await client.post(
                    req.callback_url + "/events",
                    headers={"X-Service-Key": self.service_key},
                    json=EventBatch(events=pending).model_dump(mode="json", by_alias=True),
                )
                if response.status_code < 300:
                    self._delivered[engine_id] = pending[-1].source_seq
                    return
                if response.status_code != 409:
                    return
                code = response.json().get("code")
                if code == "STAGE_CLOSED":
                    self._closed.add(engine_id)
                    state = self.states[engine_id]
                    state.phase = Phase.cancelled
                    state.open_gate = None
                    state.waiting_input = False
                    return
                if code != "EVENT_GAP":
                    return
                self._delivered[engine_id] = response.json()["delivered_seq"]

    async def to_phase(
        self,
        engine_run_id: str,
        phase: Phase,
        *,
        step_key: str | None = None,
        reason: PauseReason | None = None,
    ) -> None:
        state = self.states[engine_run_id]
        before = state.phase
        state.phase = phase
        state.pause_reason = reason if phase == Phase.paused else None
        if step_key:
            state.step_key = step_key
        payload = {"from": before} | ({"reason": reason} if reason else {})
        await self._emit(engine_run_id, "run.phase_changed", payload=payload)

    async def interrupt(self, engine_run_id: str) -> None:
        """An engine restart that kept the run: paused with reason `interrupted`."""
        self._paused[engine_run_id] = self.states[engine_run_id].phase
        await self.to_phase(engine_run_id, Phase.paused, reason=PauseReason.interrupted)

    def forget(self, engine_run_id: str) -> None:
        """An engine restart that lost the run: it answers 404."""
        del self.states[engine_run_id]

    async def _llm(self, engine_id: str) -> None:
        state = self.states[engine_id]
        req = self._requests[engine_id]
        role = ModelRole.review if state.phase == Phase.reviewing else ModelRole.stage
        model = getattr(req.models, role)
        self.llm_calls.append((state.phase, model.model))
        await self.emit_activity(engine_id, f"{self.engine_key}.work", "Completed model task")

    async def _script(self, engine_id: str) -> None:
        await self._llm(engine_id)
        await self.to_phase(engine_id, Phase.reviewing)
        await self._llm(engine_id)
        await self.open_review_gate(engine_id, findings=self.script_findings)

    async def _upload(
        self,
        engine_id: str,
        schema: str,
        content: bytes,
        *,
        primary=False,
        review_round=None,
        metadata: dict | None = None,
    ) -> str:
        key = (engine_id, schema)
        version = self._versions.get(key, 0) + 1
        meta = ArtifactMeta(
            schema=schema,
            version=version,
            primary=primary,
            filename=f"artifact-{version}.json",
            media_type="application/json",
            sha256=hashlib.sha256(content).hexdigest(),
            review_round=review_round,
            metadata=metadata or {},
        )
        if self.callback_transport is not None:
            async with httpx.AsyncClient(transport=self.callback_transport) as client:
                response = await client.post(
                    self._requests[engine_id].callback_url + "/artifacts",
                    headers={"X-Service-Key": self.service_key},
                    data={"meta": meta.model_dump_json(by_alias=True)},
                    files={"file": (meta.filename, content, meta.media_type)},
                )
                response.raise_for_status()
                artifact_id = response.json()["artifact_id"]
        else:
            artifact_id = str(uuid4())
        self._versions[key] = version
        await self._emit(
            engine_id,
            "artifact.delivered",
            payload={
                "artifact_id": artifact_id,
                "schema": schema,
                "version": version,
                "primary": primary,
            },
        )
        return artifact_id

    @property
    def selection(self) -> GateSelection | None:
        """What the review gate offers: the hypotheses of the primary content, as the real
        hypothesis engine does; None when ``offer_gate_selection`` is off."""
        return self._selection(None) if self.offer_gate_selection else None

    def _selection(self, ids: list[str] | None) -> GateSelection | None:
        if self.engine_key != "hypothesis":
            return None
        if ids is None:
            ids = [h["id"] for h in json.loads(self.primary_content).get("hypotheses", [])]
        if not ids:
            return None
        return GateSelection(
            key="hypothesis_ids",
            noun_singular="hypothesis",
            noun_plural="hypotheses",
            valid_ids=ids,
        )

    async def open_question_gate(
        self,
        engine_run_id: str,
        *,
        step_key: str,
        options: list[str],
        default: str,
        data: dict | None = None,
        action: str | None = None,
    ) -> Gate:
        state = self.states[engine_run_id]
        gate = Gate(
            gate_id=str(uuid4()),
            kind="question",
            step_key=step_key,
            prompt="Choose an option",
            options=[GateOption(option_id=o, label=o) for o in options],
            default_option_id=default,
            opened_at=datetime.now(UTC),
            data=data,
            action=action,
        )
        if self._requests[engine_run_id].interaction_mode == "auto":
            await self.emit_activity(
                engine_run_id, f"{self.engine_key}.work", "Selected default option", actor="system"
            )
        else:
            state.open_gate = gate
            state.waiting_input = True
            await self._emit(
                engine_run_id,
                "run.gate_opened",
                payload=gate.model_dump(mode="json", by_alias=True),
            )
        return gate

    async def _upload_brief(self, engine_run_id: str) -> None:
        """The `dataset` engine leaves a brief with a chosen question when the researcher explores
        the dataset; for any other intent it publishes the data card only."""
        if (
            self.engine_key != "dataset"
            or self.brief_mode == "absent"
            or engine_run_id in self._briefed
        ):
            return
        self._briefed.add(engine_run_id)
        case = self._requests[engine_run_id].inputs.params.get("case") or {}
        if (case.get("intent") or {}).get("kind") != "explore_dataset":
            return
        # Like the real engine, only the researcher's own problem is kept; a proposed one (a
        # redo after a question was chosen) is proposed again.
        problem = case.get("problem") or {}
        problem = problem.get("text") if problem.get("source") == "researcher" else None
        chosen = self.brief_chosen or (
            {"text": problem, "source": "researcher_refined"}
            if problem
            else {"text": "Does study time raise exam scores?", "source": "proposed"}
        )
        brief = {
            "data_card_sha256": "0" * 64,
            "questions": [{"id": "Q1", "text": chosen["text"], "variables": ["hours", "score"]}],
            "chosen": {"question_id": "Q1", **chosen},
        }
        if self.brief_mode == "unchosen":
            brief.pop("chosen")
        if self.brief_mode == "broken":
            await self._upload(engine_run_id, DATASET_BRIEF, b"not a brief")
            return
        await self._upload(engine_run_id, DATASET_BRIEF, json.dumps(brief).encode())

    async def complete_review(
        self, engine_run_id: str, *, findings: ReviewFindings | None = None
    ) -> None:
        """Upload the review and the artifact under review, and report the review done."""
        findings = findings or ReviewFindings(
            round=self._versions.get((engine_run_id, self.output_schema), 0) + 1,
            reviewed_artifact_id="reviewed",
            reviewer_model=self._requests[engine_run_id].models.review.model,
            findings=[],
            passed=True,
        )
        review_id = await self._upload(
            engine_run_id,
            REVIEW_FINDINGS,
            findings.model_dump_json().encode(),
            review_round=findings.round,
        )
        primary_id = await self._upload(
            engine_run_id,
            self.output_schema,
            self.primary_content,
            primary=True,
            metadata=self.primary_metadata,
        )
        self._primary[engine_run_id] = primary_id
        await self._upload_brief(engine_run_id)
        await self._emit(
            engine_run_id,
            "review.completed",
            payload={"round": findings.round, "passed": findings.passed, "artifact_id": review_id},
        )

    async def open_review_gate(
        self, engine_run_id: str, *, findings: ReviewFindings | None = None
    ) -> Gate | None:
        """Light: open the review gate. Auto: a real engine opens none, so publish at once."""
        await self.complete_review(engine_run_id, findings=findings)
        if self._requests[engine_run_id].interaction_mode == "auto":
            await self.publish(engine_run_id)
            return None
        primary_id = self._primary[engine_run_id]
        await self.to_phase(engine_run_id, Phase.awaiting_researcher)
        gate = Gate(
            gate_id=str(uuid4()),
            kind="artifact_review",
            step_key="work",
            prompt="Review result",
            artifact_ids=[primary_id],
            selection=self.selection,
            opened_at=datetime.now(UTC),
        )
        state = self.states[engine_run_id]
        state.open_gate = gate
        state.waiting_input = True
        await self._emit(
            engine_run_id, "run.gate_opened", payload=gate.model_dump(mode="json", by_alias=True)
        )
        return gate

    async def publish(self, engine_run_id: str) -> None:
        if engine_run_id not in self._primary:
            self._primary[engine_run_id] = await self._upload(
                engine_run_id,
                self.output_schema,
                self.primary_content,
                primary=True,
                metadata=self.primary_metadata,
            )
        await self._upload_brief(engine_run_id)
        for schema, content in self.extra_artifacts:
            await self._upload(engine_run_id, schema, content)
        self.states[engine_run_id].open_gate = None
        self.states[engine_run_id].waiting_input = False
        await self.to_phase(engine_run_id, Phase.published)
        final = self._selection(self.final_ids)
        payload = {"artifact_id": self._primary[engine_run_id]}
        if final is not None:
            payload["selection"] = final.model_dump(mode="json")
        await self._emit(engine_run_id, "run.published", payload=payload)

    async def fail(self, engine_run_id: str, code: str, message: str) -> None:
        state = self.states[engine_run_id]
        state.failure = FailureInfo(code=code, message=message)
        state.open_gate = None
        state.waiting_input = False
        await self.to_phase(engine_run_id, Phase.failed)
        await self._emit(engine_run_id, "run.failed", payload=state.failure.model_dump())

    async def emit_activity(
        self, engine_run_id: str, type: str, summary: str, *, actor="agent", step_key="work"
    ) -> None:
        await self._emit(
            engine_run_id,
            type,
            event_class=EventClass.activity,
            summary=summary,
            actor=actor,
            step_key=step_key,
        )

    async def report_usage(
        self,
        engine_run_id: str,
        usage: dict[ModelRole, TokenUsage] | None = None,
        *,
        tokens: int | None = None,
    ) -> None:
        """Report the stage run's usage so far (a total, as an engine does). `tokens` is the
        short form: that many input tokens on the stage model."""
        if tokens is not None:
            usage = {"stage": TokenUsage(input_tokens=tokens)}
        await self._emit(
            engine_run_id,
            "run.cost",
            payload=RunUsage(usage=usage or {}).model_dump(mode="json"),
        )

    async def pause_for_budget(self, engine_run_id: str) -> None:
        """The engine stops itself: the run budget is used up."""
        self._paused[engine_run_id] = self.states[engine_run_id].phase
        await self.to_phase(engine_run_id, Phase.paused, reason=PauseReason.budget)
