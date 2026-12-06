from __future__ import annotations

import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from logos_eval import e2e
from logos_eval.env import ModelEnv, RunEnv
from logos_eval.suite import tasks
from logos_eval.suite.platform_branch import _trial_subject

FIXTURES = Path(__file__).parents[1] / "fixtures" / "so2025"
KEY = "sk-test-secret-key-0001"
STAGE_FILES = {
    "dataset": [("dataset.snapshot/v1", "dataset_snapshot.json")],
    "hypothesis": [("hypothesis.set/v1", "hypothesis_set.json")],
    "experiment_design": [
        ("experiment_design.plan/v1", "analysis_plan.json"),
        ("experiment_design.lock/v1", "lock.json"),
    ],
    "execution": [("execution.bundle/v1", "evidence_bundle.json")],
    "writing": [],
}
KEYS = ("dataset", "hypothesis", "experiment_design", "execution", "writing")
REPORT_FILES = {"report.json": b'{"text": "closed"}', "report.md": b"# Closed\n"}
SELECTION = {"key": "hypothesis_ids", "noun_singular": "hypothesis", "valid_ids": ["a", "b", "c"]}


class FakePlatform:
    """A Platform with five stages. Each stage opens one gate; answering it completes the stage;
    accepting it starts the next."""

    def __init__(
        self,
        fail_stage: str | None = None,
        error_on: tuple[str, str] | None = None,
        input_missing: dict[str, int] | None = None,
        told_missing: dict[str, int] | None = None,
    ):
        #: Stage key to the number of accepts the Platform refuses with NEXT_STAGE_INPUT_MISSING.
        self.input_missing = dict(input_missing or {})
        #: Stage key to the number of completions the Platform says lack the next stage's input
        #: (an attention with reason next_stage_input_missing); the accept of each refuses too.
        self.told_missing = dict(told_missing or {})
        self.told_sids: set[str] = set()
        self.revision: dict[str, int] = {}  # sends back by stage key; each makes a new stage run
        self.sent_back: list[tuple[str, dict[str, Any]]] = []
        self.accept_calls: list[str] = []
        self.calls: list[tuple[str, str]] = []
        self.bodies: dict[str, Any] = {}
        self.stage_index = 0
        self.state = "gate"  # gate -> done (answered) -> accepted
        self.fail_stage = fail_stage
        self.error_on = error_on
        self.events: list[dict[str, Any]] = []
        self.accepted: list[tuple[str, dict[str, Any]]] = []
        self.consultations: list[dict[str, Any]] = []
        #: The PI's consultations after the last stage; by default its close is done.
        self.close_rows: list[dict[str, Any]] = [
            {"id": "c-close", "kind": "close", "status": "applied", "stage_run_id": "sr-close"}
        ]
        self.thinking = 0  # polls in which the PI still works on the dataset stage's outcome
        self._open_stage()

    # -- state -----------------------------------------------------------------------------

    def sid(self, key: str) -> str:
        n = self.revision.get(key, 0)
        return f"sr-{key}" + (f"-{n + 1}" if n else "")

    def _open_stage(self) -> None:
        key = KEYS[self.stage_index]
        gate = {
            "gate_id": "ask_user-1",  # the engine numbers gates per stage, so stages share ids
            "kind": "question",
            "prompt": "Chọn các giả thuyết?" if key == "hypothesis" else "Tiếp tục?",
            **({"action": "hypothesis.select_set"} if key == "hypothesis" else {}),
            "options": [
                {"option_id": "approve", "label": "A"},
                {"option_id": "other", "label": "B"},
            ],
            "default_option_id": "other" if key != "hypothesis" else "approve",
            "selection": SELECTION if key == "hypothesis" else None,
        }
        self.events.append(
            {
                "seq": len(self.events) + 1,
                "type": "run.gate_opened",
                "stage_key": key,
                "stage_run_id": self.sid(key),
                "ts": "2026-11-01T10:00:00Z",
                "payload": gate,
            }
        )

    def stage_rows(self) -> list[dict[str, Any]]:
        rows = []
        for index in range(self.stage_index + 1):
            key = KEYS[index]
            if index < self.stage_index or self.state == "accepted":
                status = "ACCEPTED"
            elif self.fail_stage == key:
                status = "FAILED"
            else:
                status = "COMPLETED" if self.state == "done" else "RUNNING"
            gate = None
            if index == self.stage_index and self.state == "gate":
                gate = self.events[-1]["payload"]
            rows.append(
                {
                    "stage_run_id": self.sid(key),
                    "stage_key": key,
                    "status": status,
                    "open_gate": gate,
                    "failure": {"code": "ENGINE_BOOM", "message": "it broke"}
                    if status == "FAILED"
                    else None,
                    "created_at": "2026-11-01T10:00:00Z",
                    "finished_at": None,
                }
            )
        return rows

    # -- routes ----------------------------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path.removeprefix("/api/v1")
        self.calls.append((method, path))
        assert request.headers["Origin"] == "http://localhost:3000"
        if method != "GET" and path != "/auth/email/start" and path != "/auth/email/verify":
            assert request.headers["X-CSRF-Token"] == "csrf-1", path
        if self.error_on == (method, path):
            return httpx.Response(
                409, json={"success": False, "message": "no", "error": {"code": "NOPE"}}
            )
        content = request.content
        if content and request.headers["content-type"].startswith("application/json"):
            self.bodies[f"{method} {path}"] = json.loads(content)
        if path.endswith("/pi/consultations"):
            return self._ok(self.close_rows)
        if path.endswith("/pi"):
            if self.thinking:
                self.thinking -= 1
                row = {"id": "c9", "kind": "stage_outcome", "status": "sent"}
                return self._ok({"open_consultations": [{**row, "stage_key": "dataset"}]})
            rows, self.consultations = self.consultations, []
            return self._ok({"open_consultations": rows})
        if "/pi/consultations/" in path:
            return self._ok({"status": "endorsed"})
        if path == "/auth/email/start":
            return self._ok({})
        if path == "/auth/email/verify":
            return self._ok({"csrf_token": "csrf-1"})
        if path.startswith("/admin/"):
            return self._ok({})
        if path == "/projects":
            return self._ok({"id": "p1"})
        if path == "/projects/p1/datasets":
            return httpx.Response(201, json={"data": {}, "meta": {"upload": {"version_id": "v1"}}})
        if method == "POST" and path == "/projects/p1/runs":
            return self._ok({"id": "r1", "pipeline_key": "dataset_first"})
        return self._run_route(method, path, request)

    def _run_route(self, method: str, path: str, request: httpx.Request) -> httpx.Response:
        base = "/projects/p1/runs/r1"
        key = KEYS[self.stage_index]
        if path == base:
            ended = self.fail_stage is not None and key == self.fail_stage
            return self._ok(
                {
                    "status": "failed" if ended else "running",
                    "recovery": {"state": "none"},
                    "current_stage": {"stage_key": key},
                }
            )
        if path == f"{base}/stages":
            return self._ok(self.stage_rows())
        if path == f"{base}/events":
            after = int(request.url.params["after"])
            return self._ok([e for e in self.events if e["seq"] > after])
        if path.endswith("/gates/ask_user-1") and method == "POST":
            self.state = "done"
            self.events.append(
                {"seq": len(self.events) + 1, "type": "run.published", "stage_key": key,
                 "stage_run_id": f"sr-{key}", "ts": "2026-11-01T10:05:00Z", "payload": {}}
            )  # fmt: skip
            self._completed(key)
            return self._ok({})
        if path.endswith("/send-back"):
            self.sent_back.append((key, json.loads(request.content)))
            self.revision[key] = self.revision.get(key, 0) + 1
            self.state = "done"  # the revised stage is completed again
            self._completed(key)
            return self._ok({})
        if path.endswith("/accept"):
            self.accept_calls.append(key)
            if self.sid(key) in self.told_sids or self.input_missing.get(key):
                self.input_missing[key] = max(0, self.input_missing.get(key, 0) - 1)
                message = f"The next stage cannot start: {key} did not produce its input."
                return httpx.Response(
                    409,
                    json={
                        "success": False,
                        "message": message,
                        "error": {"code": "NEXT_STAGE_INPUT_MISSING"},
                    },
                )
            self.accepted.append((key, json.loads(request.content)["selection"]))
            self.state = "accepted"
            if self.stage_index < len(KEYS) - 1:
                self.stage_index += 1
                self.state = "gate"
                self._open_stage()
            return self._ok({})
        if path == f"{base}/artifacts" and request.url.params.get("stage_run_id") == "sr-close":
            return self._ok(
                [
                    {
                        "id": f"art-{name}",
                        "filename": name,
                        "schema_id": "pi.report/v1" if name.endswith(".json") else None,
                        "created_at": "2026-11-01T11:00:00Z",
                        "sha256": hashlib.sha256(body).hexdigest(),
                    }
                    for name, body in REPORT_FILES.items()
                ]
            )
        if path == f"{base}/artifacts":
            return self._ok(
                [
                    {
                        "id": "art-" + schema.replace("/", "_"),
                        "schema_id": schema,
                        "version": 1,
                        "sha256": hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest(),
                    }
                    for schema, name in STAGE_FILES[key]
                ]
                + [{"id": "art-csv", "schema_id": None, "version": None, "sha256": "0" * 64}]
            )
        if "/download" in path and path.split("/")[-2].removeprefix("art-") in REPORT_FILES:
            return httpx.Response(200, content=REPORT_FILES[path.split("/")[-2][4:]])
        if "/download" in path:
            artifact = path.split("/")[-2].removeprefix("art-")
            names = {k.replace("/", "_"): v for fs in STAGE_FILES.values() for k, v in fs}
            name = names[artifact]
            return httpx.Response(200, content=(FIXTURES / name).read_bytes())
        if method == "POST" and path == f"{base}/abandon":
            return self._ok({"status": "failed"})
        raise AssertionError(f"unexpected call {method} {path}")

    def _completed(self, key: str) -> None:
        """The stage run completed: say so when it lacks the next stage's input."""
        if not self.told_missing.get(key):
            return
        self.told_missing[key] -= 1
        self.told_sids.add(self.sid(key))
        payload = {
            "stage_run_id": self.sid(key),
            "gate_id": None,
            "kind": "stage_outcome",
            "reason": "next_stage_input_missing",
            "missing": ["hypothesis.set/v1"],
            "text": f"The next stage cannot start: {key} did not produce hypothesis.set/v1.",
        }
        self.events.append(
            {"seq": len(self.events) + 1, "type": "attention.required", "stage_key": key,
             "stage_run_id": self.sid(key), "ts": "2026-11-01T10:06:00Z", "payload": payload}
        )  # fmt: skip

    @staticmethod
    def _ok(data: Any) -> httpx.Response:
        return httpx.Response(
            200, json={"success": True, "message": "OK", "data": data, "meta": {}}
        )


def env() -> RunEnv:
    stage = ModelEnv("openai_compatible", "m-stage", "http://llm", KEY)
    review = ModelEnv("openai_compatible", "m-review", "http://llm", "sk-other-key")
    return RunEnv(stage=stage, review=review, integrations={"openalex": "oa-key"})


def signed_in(fake: FakePlatform) -> e2e.Platform:
    platform = e2e.Platform(e2e.DEFAULT_URL, transport=httpx.MockTransport(fake.handle))
    e2e.sign_in(platform, "admin@example.com", "123456")
    return platform


def run_flow(fake: FakePlatform, tmp_path: Path, **config: Any) -> tuple[e2e.Record, Path]:
    out = tmp_path / "out"
    csv_path = tmp_path / "t.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    platform = signed_in(fake)
    record = e2e.Record()
    settings = e2e.Config(poll_seconds=0, **config)
    e2e.start(platform, record, env(), csv_path, settings, "tag")
    clock = iter(range(10_000)).__next__
    e2e.drive(platform, record, settings, out, sleep=lambda _: None, clock=lambda: float(clock()))
    e2e.write_run_files(record, out)
    return record, out


def test_e2e_driver_walks_a_run_through_five_stages_and_saves_only_handoff_objects(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    record, out = run_flow(fake, tmp_path)
    assert record.failure is None
    assert [k for k, _ in fake.accepted] == list(KEYS)
    assert [s["status"] for s in record.stages] == ["ACCEPTED"] * 5
    assert {p.name for p in (out / "objects").iterdir()} == {
        "dataset.snapshot.v1.json",
        "hypothesis.set.v1.json",
        "experiment_design.plan.v1.json",
        "experiment_design.lock.v1.json",
        "execution.bundle.v1.json",
    }
    assert ("GET", "/projects/p1/runs/r1/artifacts/art-csv/download") not in fake.calls
    # The pinned selection question is approved; any other takes the recommended option.
    by_stage = {a["stage"]: a for a in record.answers}
    assert by_stage["hypothesis"]["answer"] == {"action": "answer", "option_id": "approve"}
    assert "select_set" in by_stage["hypothesis"]["rule"]
    assert by_stage["dataset"]["answer"]["option_id"] == "other"
    assert by_stage["dataset"]["rule"] == "recommended option"
    # The gate's offered ids are the selection at accept: every one.
    assert dict(fake.accepted)["hypothesis"] == {"hypothesis_ids": ["a", "b", "c"]}
    assert dict(fake.accepted)["dataset"] == {}
    assert len(record.events) >= 8


def test_e2e_driver_sends_a_stage_back_once_when_the_next_stage_lacks_its_input(
    tmp_path: Path,
) -> None:
    fake = FakePlatform(input_missing={"hypothesis": 1})
    record, _ = run_flow(fake, tmp_path)
    assert record.failure is None
    # the refused accept, the send-back to the stage itself, then the accept of the revision
    assert fake.accept_calls.count("hypothesis") == 2
    ((key, body),) = fake.sent_back
    assert key == "hypothesis" and body["target_stage_key"] == "hypothesis"
    assert "did not produce its input" in body["note"] and body["reason"] == body["note"]
    assert [k for k, _ in fake.accepted] == list(KEYS)
    sent = [a for a in record.answers if a["kind"] == "send_back"]
    assert [(a["stage"], a["rule"]) for a in sent] == [
        ("hypothesis", "send back: NEXT_STAGE_INPUT_MISSING")
    ]
    (seen,) = record.handoff_missing
    assert seen["stage"] == "hypothesis" and seen["seen_at"] == "accept"


def test_e2e_driver_sends_back_when_told_at_the_completion_without_trying_to_accept(
    tmp_path: Path,
) -> None:
    fake = FakePlatform(told_missing={"hypothesis": 1})
    record, out = run_flow(fake, tmp_path)
    assert record.failure is None
    assert fake.accept_calls.count("hypothesis") == 1  # only the revision is accepted
    ((key, body),) = fake.sent_back
    assert key == "hypothesis" and "did not produce hypothesis.set/v1" in body["note"]
    assert [k for k, _ in fake.accepted] == list(KEYS)
    saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
    (seen,) = saved["handoff_missing"]
    assert seen == {
        "stage": "hypothesis",
        "stage_run_id": "sr-hypothesis",
        "missing": ["hypothesis.set/v1"],
        "text": "The next stage cannot start: hypothesis did not produce hypothesis.set/v1.",
        "seen_at": "completion",
    }


def test_e2e_driver_records_each_end_without_a_hand_off_and_fails_on_the_second(
    tmp_path: Path,
) -> None:
    fake = FakePlatform(told_missing={"hypothesis": 2})
    record, out = run_flow(fake, tmp_path)
    assert len(fake.sent_back) == 1 and "hypothesis" not in fake.accept_calls
    assert record.failure is not None and record.failure["code"] == "NEXT_STAGE_INPUT_MISSING"
    saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert [s["stage_run_id"] for s in saved["handoff_missing"]] == [
        "sr-hypothesis",
        "sr-hypothesis-2",
    ]


def test_e2e_driver_records_the_failure_when_the_stage_is_still_refused_after_the_send_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakePlatform(input_missing={"hypothesis": 5})
    record, out = run_flow(fake, tmp_path)
    assert len(fake.sent_back) == 1 and fake.accept_calls.count("hypothesis") == 2
    assert record.failure is not None
    assert record.failure["stage"] == "hypothesis"
    assert record.failure["code"] == "NEXT_STAGE_INPUT_MISSING"
    assert "did not produce its input" in record.failure["message"]
    assert "code=NEXT_STAGE_INPUT_MISSING" in capsys.readouterr().err
    assert [k for k, _ in fake.accepted] == ["dataset"]
    saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert saved["failure"]["code"] == "NEXT_STAGE_INPUT_MISSING"


def test_e2e_driver_does_not_send_back_for_another_refusal(tmp_path: Path) -> None:
    fake = FakePlatform(error_on=("POST", "/projects/p1/runs/r1/stages/sr-dataset/accept"))
    with pytest.raises(e2e.PlatformError, match="NOPE"):
        run_flow(fake, tmp_path)
    assert fake.sent_back == []


def test_e2e_driver_waits_for_the_close_and_saves_the_report(tmp_path: Path) -> None:
    fake = FakePlatform()
    done = {"id": "c-close", "kind": "close", "status": "applied", "stage_run_id": "sr-close"}
    polls = iter([[], [{**done, "status": "sent"}], [done]])
    real = fake.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pi/consultations"):
            fake.close_rows = next(polls, [done])
        return real(request)

    fake.handle = handle  # type: ignore[method-assign]
    record, out = run_flow(fake, tmp_path, mode="auto")
    assert record.failure is None
    assert record.close == {"status": "applied", "failure": None, "report": True}
    assert (out / "report.json").read_bytes() == REPORT_FILES["report.json"]
    assert (out / "report.md").read_bytes() == REPORT_FILES["report.md"]
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["close"]["report"] is True


def test_e2e_driver_records_a_close_that_never_arrives_and_does_not_fail_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakePlatform()
    fake.close_rows = []
    record, out = run_flow(fake, tmp_path, mode="auto", pi_seconds=30)
    assert record.failure is None
    assert record.close == {"status": "not_requested", "report": False}
    assert not (out / "report.md").exists()
    assert "close report did not arrive" in capsys.readouterr().err


def test_light_run_saves_its_result_without_a_pi_close(tmp_path: Path) -> None:
    fake = FakePlatform()
    fake.close_rows = []
    real = fake.handle
    empty_close = iter([True])

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pi/consultations") and not next(empty_close, False):
            return httpx.Response(503)
        return real(request)

    fake.handle = handle  # type: ignore[method-assign]
    _, out = run_flow(fake, tmp_path)
    saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert saved["failure"] is None
    assert saved["stages"][-1]["status"] == "ACCEPTED"
    assert saved["close"] == {"status": "not_requested", "report": False}


def test_e2e_driver_sets_models_and_starts_a_dataset_first_run_without_keys_in_the_out_folder(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    _, out = run_flow(fake, tmp_path)
    assert fake.bodies["PUT /admin/models/stage"]["api_key"] == KEY
    assert fake.bodies["PUT /admin/models/review"]["model"] == "m-review"
    assert fake.bodies["PUT /admin/integrations/openalex"] == {"value": "oa-key"}
    run_body = fake.bodies["POST /projects/p1/runs"]
    assert run_body["dataset_version_id"] == "v1" and run_body["problem"] == e2e.DEFAULT_PROBLEM
    assert run_body["interaction_mode"] == "light"
    written = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.json*") if p.is_file())
    assert KEY not in written and "sk-other-key" not in written and "oa-key" not in written


@pytest.mark.parametrize("kind", ["explore_dataset", "test"])
def test_trial_sends_the_open_goal_or_the_stated_question_in_its_own_field(tmp_path, kind):
    text = "Understand how the clinic data can inform the next investigation."
    task = replace(tasks.TASKS[0], topic=text, intent_kind=kind)
    problem, intent = _trial_subject(task, None)
    fake = FakePlatform()
    run_flow(fake, tmp_path, problem=problem, intent=intent)
    body = fake.bodies["POST /projects/p1/runs"]
    assert body["intent"]["kind"] == kind
    if kind == "explore_dataset":
        assert body["intent"]["text"] == text
        assert body.get("problem") is None
    else:
        assert body["problem"] == text


def test_e2e_driver_reports_the_stage_code_and_message_of_a_failed_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record, out = run_flow(FakePlatform(fail_stage="hypothesis"), tmp_path)
    assert record.failure == {
        "stage": "hypothesis",
        "code": "ENGINE_BOOM",
        "message": "it broke",
    }
    assert "stage=hypothesis code=ENGINE_BOOM" in capsys.readouterr().err
    saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert saved["failure"]["code"] == "ENGINE_BOOM" and saved["stages"]


def test_e2e_driver_keeps_run_ids_if_polling_is_interrupted(tmp_path: Path) -> None:
    fake = FakePlatform()
    platform = signed_in(fake)
    record = e2e.Record()
    table = tmp_path / "table.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    config = e2e.Config()
    e2e.start(platform, record, env(), table, config, "tag")
    out = tmp_path / "out"

    def interrupted() -> float:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        e2e.drive(platform, record, config, out, clock=interrupted)

    pending = out / "run.pending.json"
    checkpoint = json.loads(pending.read_text(encoding="utf-8"))
    assert (checkpoint["project_id"], checkpoint["run_id"]) == ("p1", "r1")
    assert not (out / "run.json").exists()

    e2e.write_run_files(record, out)
    completed = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert completed["run_id"] == checkpoint["run_id"]
    assert not pending.exists()


def test_e2e_driver_ends_with_a_clear_failure_when_the_time_limit_passes(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    # No gate is ever answered: the stage stays open.
    fake.handle = _frozen(fake)  # type: ignore[method-assign]
    platform = e2e.Platform(e2e.DEFAULT_URL, transport=httpx.MockTransport(fake.handle))
    platform.csrf = "csrf-1"
    record = e2e.Record(run_id="r1", project_id="p1")
    ticks = iter(range(0, 1000, 100))
    config = e2e.Config(limit_seconds=250, poll_seconds=0)
    e2e.drive(
        platform, record, config, tmp_path / "out",
        sleep=lambda _: None, clock=lambda: float(next(ticks)),
    )  # fmt: skip
    assert record.failure is not None and record.failure["code"] == "E2E_TIMEOUT"
    assert record.failure["stage"] == "dataset"
    # the run is abandoned, so its open stage stops holding a place of the engine
    assert ("POST", "/projects/p1/runs/r1/abandon") in fake.calls


def test_e2e_driver_does_not_abandon_a_run_that_finishes_in_time(tmp_path: Path) -> None:
    fake = FakePlatform()
    record, _ = run_flow(fake, tmp_path)
    assert record.failure is None
    assert not [c for c in fake.calls if c[1].endswith("/abandon")]


def _frozen(fake: FakePlatform):
    real = fake.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "/gates/" in request.url.path:
            return httpx.Response(200, json={"success": True, "data": {}, "meta": {}})
        return real(request)

    return handle


def test_e2e_takes_the_advice_of_a_pi_consultation_that_waits_for_the_researcher(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    fake.consultations = [
        {"id": "c1", "kind": "charter", "status": "awaiting_researcher", "stage_key": None},
        {"id": "c2", "kind": "failure", "status": "sent", "stage_key": "dataset"},
    ]
    record, _ = run_flow(fake, tmp_path)
    assert ("POST", "/projects/p1/runs/r1/pi/consultations/c1/endorse") in fake.calls
    assert ("POST", "/projects/p1/runs/r1/pi/consultations/c2/endorse") not in fake.calls
    assert {"stage": None, "kind": "charter", "rule": "endorse PI"} in record.answers


def test_e2e_never_records_a_pi_accept_or_a_policy_unseal_as_the_researchers(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    advice = {"status": "awaiting_researcher", "stage_key": None}
    fake.consultations = [
        {**advice, "id": "c1", "kind": "charter", "result": {"decision": {"action": "accept"}}},
        {**advice, "id": "c2", "kind": "failure", "result": {"decision": {"action": "send_back"}}},
    ]
    run_flow(fake, tmp_path)
    assert ("POST", "/projects/p1/runs/r1/pi/consultations/c1/endorse") not in fake.calls
    assert ("POST", "/projects/p1/runs/r1/pi/consultations/c2/endorse") in fake.calls  # control

    class Tagged:
        def project_tags(self, project_id: str) -> list[str]:
            return [e2e.EVAL_TAG]

    gate = {"options": [{"option_id": e2e.UNSEAL_APPROVE}, {"option_id": "not_now"}]}
    held = {"action": "answer", "option_id": "not_now"}
    config = e2e.Config(unseal=e2e.UNSEAL_APPROVE, answerer=lambda g, s: (held, "channel"))
    assert e2e.answer_unseal(Tagged(), "p1", gate, config)[0] == held  # type: ignore[arg-type]


def test_e2e_an_api_error_carries_its_status_and_stable_code(tmp_path: Path) -> None:
    fake = FakePlatform(error_on=("POST", "/projects"))
    platform = signed_in(fake)
    with pytest.raises(e2e.PlatformError) as caught:
        platform.create_project("x")
    assert (caught.value.status, caught.value.code) == (409, "NOPE")


def test_e2e_a_lost_connection_is_a_platform_error_with_status_zero() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    platform = e2e.Platform(e2e.DEFAULT_URL, transport=httpx.MockTransport(refuse))
    with pytest.raises(e2e.PlatformError) as caught:
        platform.start_sign_in("admin@example.com")
    assert caught.value.status == 0 and caught.value.code == "UNREACHABLE"


def test_e2e_sign_in_without_a_code_and_without_a_terminal_asks_for_the_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    platform = e2e.Platform(e2e.DEFAULT_URL, transport=httpx.MockTransport(FakePlatform().handle))
    with pytest.raises(e2e.PlatformError) as caught:
        e2e.sign_in(platform, "admin@example.com", None)
    assert caught.value.code == "CODE_REQUIRED"


def test_e2e_review_gates_are_approved_and_other_questions_take_the_recommended_option() -> None:
    assert e2e.decide({"kind": "artifact_review"})[0] == {"action": "approve"}
    prior = {
        "kind": "question",
        "action": e2e.PRIOR_KNOWLEDGE,
        "prompt": "Trước khi khoá kế hoạch: bạn đã xem bộ dữ liệu này chưa?",
        "options": [{"option_id": "approve"}, {"option_id": "reject"}],
        "default_option_id": "reject",
    }
    assert e2e.decide(prior)[0]["option_id"] == "approve"  # the script has seen no value
    lock = {"kind": "question", "action": e2e.LOCK_PLAN, "prompt": "Khoá kế hoạch?", "options": [
        {"option_id": "approve", "label": "A"}, {"option_id": "reject", "label": "R"}],
        "default_option_id": "reject"}  # fmt: skip
    assert e2e.decide(lock)[0]["option_id"] == "approve"
    other = {**lock, "action": "x.y", "prompt": "Chọn một cột", "default_option_id": "reject"}
    assert e2e.decide(other)[0]["option_id"] == "reject"
    with pytest.raises(e2e.PlatformError):
        e2e.decide({**other, "default_option_id": "missing"})


def test_e2e_margin_question_is_answered_no_value_in_mind_not_an_empty_typed_answer() -> None:
    options = [
        {"option_id": "unknown", "label": "Tôi chưa biết"},
        {"option_id": "direction_only", "label": "Chỉ hướng quan trọng"},
        {"option_id": "other", "label": "Không mục nào: nhập câu trả lời"},
    ]
    for words in (
        "the smallest effect worth acting on",
        "the smallest change in y worth acting on",
    ):
        margin = {
            "kind": "question",
            "action": e2e.ASK_MARGIN,
            "options": options,
            "default_option_id": "other",
            "prompt": f"Quyết định: Với H1: {words} là bao nhiêu?",
        }
        assert e2e.decide(margin)[0] == {"action": "answer", "option_id": "unknown"}
    timing = {
        "kind": "question",
        "options": [{"option_id": "approve", "label": "Yes"}, {"option_id": "other", "label": "x"}],
        "default_option_id": "other",
        "prompt": "Could adherence_pct have changed recovery_score?",
    }
    assert e2e.decide(timing)[0]["option_id"] == "other"  # other sealed questions keep the default


def test_e2e_margin_given_to_the_script_is_typed_for_its_hypothesis_only() -> None:
    def question(hid: str) -> dict[str, Any]:
        return {
            "kind": "question",
            "action": e2e.ASK_MARGIN,
            "options": [
                {"option_id": "unknown", "label": "I do not know yet"},
                {"option_id": "direction_only", "label": "Only the direction matters"},
                {"option_id": "other", "label": "None of these: type the answer"},
            ],
            "default_option_id": "other",
            "prompt": f"Quyết định: Với {hid}: thay đổi nhỏ nhất của y đáng làm là bao nhiêu?",
        }

    body, rule = e2e.decide(question("H1"), margins={"H1": "0.5"})
    assert body == {"action": "answer", "option_id": "other", "text": "0.5"}
    assert "not a student" in rule
    # a hypothesis the script was given no value for keeps the question's default
    assert "text" not in e2e.decide(question("H2"), margins={"H1": "0.5"})[0]
    # a column the question names is a key too: the id of a hypothesis changes from run to run
    assert e2e.decide(question("H7"), margins={"y": "2"})[0]["text"] == "2"
    assert "text" not in e2e.decide(question("H7"), margins={"income": "2"})[0]


def _pinned(action: str) -> dict[str, Any]:
    # the words are the run's language (Vietnamese): only the action names the question
    return {
        "kind": "question",
        **({"action": action} if action else {}),
        "prompt": "Quyết định: Chọn một mục.\nVì sao: điều này quan trọng.",
        "options": [{"option_id": "approve"}, {"option_id": "reject"}, {"option_id": "other"}],
        "default_option_id": "approve",
    }


LOCK_APPROVAL = {
    "action": "answer",
    "option_id": "approve",
    "text": e2e.SCRIPTED_LOCK_TEACH_BACK,
}


def test_e2e_the_dissenting_researcher_says_no_once_to_the_lock_and_once_to_the_selection() -> None:
    lock, select = (_pinned(e2e.DISSENT[k][0]) for k in ("lock", "select"))
    still = {"lock", "select"}
    body, rule = e2e.decide(lock, still)
    assert body["option_id"] == "other" and "adjustment set" in body["text"]
    assert rule.startswith("dissent lock") and still == {"select"}
    # asked again, the lock is approved, with the teach-back the script types
    assert e2e.decide(lock, still)[0] == LOCK_APPROVAL
    body, rule = e2e.decide(select, still)
    assert body["option_id"] == "other" and "fewer hypotheses" in body["text"]
    assert still == set()
    assert e2e.decide(select, still)[0]["option_id"] == "approve"


def test_e2e_without_dissent_every_pinned_question_is_approved() -> None:
    approval = {"action": "answer", "option_id": "approve"}
    assert e2e.decide(_pinned(e2e.DISSENT["select"][0]))[0] == approval
    # the lock needs the researcher's sentence, so its approval carries the scripted teach-back
    body, rule = e2e.decide(_pinned(e2e.DISSENT["lock"][0]))
    assert body == LOCK_APPROVAL and "written by the script" in rule


def test_e2e_dissent_leaves_every_other_question_to_its_usual_answer() -> None:
    other = {**_pinned(""), "default_option_id": "reject"}
    still = {"lock", "select"}
    assert e2e.decide(other, still)[0]["option_id"] == "reject" and still == {"lock", "select"}
    assert e2e.decide({"kind": "artifact_review"}, still)[0] == {"action": "approve"}


def _claim_question() -> dict[str, Any]:
    return {
        "kind": "question",
        "action": e2e.STATE_CLAIM,
        "prompt": "Quyết định: Nêu khẳng định bạn muốn kiểm định, hoặc bỏ qua.\nDữ liệu: 12 cột.",
        "options": [{"option_id": "state"}, {"option_id": "skip"}, {"option_id": "other"}],
        "default_option_id": "skip",
    }


def test_e2e_the_claim_question_is_answered_with_the_given_claim_and_skipped_without_one() -> None:
    claim = {"outcome": "JobSat", "exposure": "RemoteWork", "direction": "> 0"}
    body, rule = e2e.decide(_claim_question(), None, claim)
    params = body["params"]
    assert body["option_id"] == "state" and {k: params[k] for k in claim} == claim
    assert all(params[part].strip() for part in e2e.QUESTION_PARTS)
    assert rule == "state the claim of the student"
    assert e2e.decide(_claim_question())[0] == {"action": "answer", "option_id": "skip"}
    # a claim does not change the answer to any other question
    other = {**_pinned(""), "default_option_id": "reject"}
    assert e2e.decide(other, None, claim)[0]["option_id"] == "reject"


def test_e2e_the_claim_flag_is_read_from_the_command_line() -> None:
    base = ["--file", "t.csv", "--out", "o"]
    assert e2e.parse_args(base).claim is None
    assert e2e.parse_args([*base, "--claim", "JobSat", "RemoteWork", "> 0"]).claim == [
        "JobSat",
        "RemoteWork",
        "> 0",
    ]


def test_e2e_the_dissent_flag_is_read_from_the_command_line() -> None:
    base = ["--file", "t.csv", "--out", "o"]
    assert e2e.parse_args(base).dissent is False
    assert e2e.parse_args([*base, "--dissent"]).dissent is True


def test_e2e_the_stage_review_question_is_accepted_by_its_recommended_option() -> None:
    from logos_engine.harness.stage_review import SEND_BACK, question_words

    stage = {
        "kind": "question",
        "prompt": question_words(["Search the literature"], ["A gap in the search."], 0, False),
        "options": [{"option_id": "approve"}, {"option_id": SEND_BACK}, {"option_id": "other"}],
        "default_option_id": "approve",
    }
    body, rule = e2e.decide(stage)
    assert body == {"action": "answer", "option_id": "approve"} and rule == "recommended option"


class _ResumePlatform:
    def __init__(self, stages: list[dict[str, Any]]) -> None:
        self.listed = stages
        self.started: list[str] = []

    def set_models(self, env: Any) -> None:
        pass

    def stages(self, project_id: str, run_id: str) -> list[dict[str, Any]]:
        return self.listed

    def rerun(self, project_id: str, run_id: str, stage_run_id: str) -> None:
        self.started.append(stage_run_id)


@pytest.mark.parametrize(
    ("listed", "started"),
    [
        (
            [
                {"stage_run_id": "a", "stage_key": "dataset", "status": "ACCEPTED"},
                {"stage_run_id": "b", "stage_key": "execution", "status": "FAILED"},
            ],
            ["b"],
        ),
        (  # the failed stage was already started again and waits at a gate
            [
                {"stage_run_id": "a", "stage_key": "dataset", "status": "ACCEPTED"},
                {"stage_run_id": "b", "stage_key": "execution", "status": "FAILED"},
                {"stage_run_id": "c", "stage_key": "execution", "status": "PAUSED"},
            ],
            [],
        ),
    ],
)
def test_resume_starts_only_the_failed_stage_of_the_named_run(
    listed: list[dict[str, Any]], started: list[str]
) -> None:
    platform = _ResumePlatform(listed)
    record = e2e.Record()
    e2e.resume(platform, record, None, "project:run")  # type: ignore[arg-type]
    assert (record.project_id, record.run_id, platform.started) == ("project", "run", started)


def test_resume_of_a_run_with_no_failed_stage_drives_it_on_and_starts_nothing_again(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    platform = signed_in(fake)
    record = e2e.Record()
    e2e.resume(platform, record, env(), "p1:r1")
    assert (record.project_id, record.run_id) == ("p1", "r1")
    assert not [c for c in fake.calls if c[0] == "POST" and "rerun" in c[1]]


def test_the_command_line_config_fills_the_email_it_was_given() -> None:
    config = e2e.Config("question", [], 1.0, 2.0, "someone@example.com")
    assert config.email == "someone@example.com" and config.pi_seconds == 600.0


def test_a_validation_file_is_uploaded_to_the_same_project_and_its_version_is_sent(
    tmp_path: Path,
) -> None:
    fake = FakePlatform()
    platform = signed_in(fake)
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    first.write_text("a,b\n1,2\n", encoding="utf-8")
    second.write_text("a,b\n3,4\n", encoding="utf-8")
    record = e2e.Record()
    e2e.start(platform, record, env(), first, e2e.Config(), "tag", second)
    uploads = [call for call in fake.calls if call == ("POST", "/projects/p1/datasets")]
    assert len(uploads) == 2
    body = fake.bodies["POST /projects/p1/runs"]
    assert body["dataset_version_id"] == "v1" and body["validation_dataset_version_id"] == "v1"


def test_a_run_without_a_validation_file_sends_no_validation_field(tmp_path: Path) -> None:
    fake = FakePlatform()
    run_flow(fake, tmp_path)
    assert "validation_dataset_version_id" not in fake.bodies["POST /projects/p1/runs"]
    assert e2e.parse_args(["--file", "a.csv", "--out", "o"]).validation_file is None
    parsed = e2e.parse_args(["--file", "a.csv", "--out", "o", "--validation-file", "b.csv"])
    assert parsed.validation_file == Path("b.csv")


def test_the_commit_of_the_checkout_is_saved_in_run_json_when_the_run_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e2e, "git_head", lambda: "a" * 40)
    record, out = run_flow(FakePlatform(), tmp_path)
    assert record.commit == "a" * 40
    assert json.loads((out / e2e.RUN_FILE).read_text(encoding="utf-8"))["commit"] == "a" * 40


@pytest.mark.parametrize(("pi_seconds", "waits"), [(1000.0, True), (0.0, False)])
def test_e2e_waits_for_the_pi_before_it_accepts_a_stage_and_the_wait_has_a_limit(
    tmp_path: Path, pi_seconds: float, waits: bool
) -> None:
    fake = FakePlatform()
    fake.thinking = 40
    record, _ = run_flow(fake, tmp_path, pi_seconds=pi_seconds)
    assert record.failure is None
    first = next(i for i, c in enumerate(fake.calls) if c[0] == "POST" and "/accept" in c[1])
    polls = sum(1 for c in fake.calls[:first] if c[1].endswith("/pi"))
    assert (polls > 40) is waits


def test_a_run_in_an_existing_project_creates_no_project_and_uploads_into_it(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    fake = FakePlatform()
    e2e.start(signed_in(fake), e2e.Record(), env(), csv_path, e2e.Config(), "tag", None, "p1")
    assert ("POST", "/projects") not in fake.calls
    assert ("POST", "/projects/p1/datasets") in fake.calls
    assert e2e.parse_args(["--file", "a.csv", "--out", "o", "--project", "p1"]).project == "p1"
    # positive control: without it a new project is made
    other = FakePlatform()
    e2e.start(signed_in(other), e2e.Record(), env(), csv_path, e2e.Config(), "tag")
    assert ("POST", "/projects") in other.calls


@pytest.mark.parametrize(
    ("tags", "answers"),
    [
        ([e2e.EVAL_TAG], True),
        ([], False),
        (["other"], False),
    ],
)
def test_the_unseal_gate_is_answered_only_in_a_project_the_platform_reports_as_eval(
    tags: list[str], answers: bool
) -> None:
    class Tagged:
        def project_tags(self, project_id: str) -> list[str]:
            return tags

    gate = {"options": [{"option_id": e2e.UNSEAL_APPROVE}, {"option_id": "not_now"}]}
    config = e2e.Config(unseal=e2e.UNSEAL_APPROVE)
    body, _ = e2e.answer_unseal(Tagged(), "p1", gate, config)  # type: ignore[arg-type]
    assert body == ({"action": "answer", "option_id": e2e.UNSEAL_APPROVE} if answers else None)


@pytest.mark.parametrize(
    ("result", "takes"),
    [
        ({"decision": {"action": "accept"}}, True),  # control: advice with no escalation is taken
        (
            {"decision": {"action": "accept"}, "escalate": {"reason_code": "out_of_scope"}},
            False,
        ),
    ],
)
def test_the_scripted_researcher_does_not_take_an_escalated_advice(
    result: dict[str, Any], takes: bool
) -> None:
    row = {"stage_key": "experiment_design", "result": result}
    assert e2e.endorses(row, [])[0] is takes


def test_the_simulated_researcher_gives_no_answer_without_a_usable_default() -> None:
    from logos_eval.suite.researcher import I_DO_NOT_KNOW, Knowledge, Researcher

    researcher = Researcher(
        question={}, columns=[], knowledge=Knowledge(), origin="", outcome_sd=1.0, exposure_sd=1.0
    )
    options = [{"option_id": "object"}, {"option_id": "approve"}]
    gate = {"kind": "question", "prompt": "Pick", "options": options, "default_option_id": "gone"}
    assert researcher.answer(gate, "dataset") is None  # never the first option
    assert researcher.log[-1]["could_not"]
    declared = researcher.answer({**gate, "default_option_id": "approve"}, "dataset")
    assert declared == {"action": "answer", "option_id": "approve"}
    # a default that asks for typed words is never sent empty
    typed = {**gate, "options": [{"option_id": "other"}, {"option_id": "skip"}]}
    assert researcher.answer({**typed, "default_option_id": "other"}, "dataset") == {
        "action": "answer",
        "option_id": "skip",
    }
    # with nothing else to take, it says in words that it does not know: a trial is not ended
    # by a question a researcher can answer with "I do not know"
    assert researcher.answer(
        {**typed, "options": [{"option_id": "other"}], "default_option_id": "other"}, "dataset"
    ) == {
        "action": "answer",
        "option_id": "other",
        "text": I_DO_NOT_KNOW,
    }


def test_e2e_a_gate_the_simulated_researcher_cannot_answer_ends_the_trial_once_with_the_reason(
    tmp_path: Path,
) -> None:
    asked: list[str] = []

    def no_answer(gate: dict[str, Any], key: str) -> tuple[None, str]:
        asked.append(key)
        return None, "no answer"

    fake = FakePlatform()
    record, _ = run_flow(fake, tmp_path, answerer=no_answer)
    assert asked == ["dataset"]  # asked once, not at every poll
    assert record.close["reason"] == "the simulated researcher has no answer"
    assert [a["answer"] for a in record.answers] == [None]
    assert not any(c[0] == "POST" and c[1].endswith("/answer") for c in fake.calls)


@pytest.mark.parametrize(
    ("gate", "option"),
    [
        # the gates of a run written in Vietnamese: the answer rests on the fields the Platform
        # sends, not on the words of the prompt
        (
            {
                "action": "execution.accept_claim",
                "prompt": "Chấp nhận kết luận cuối cùng",
                "default_option_id": "reject",
            },
            "approve",
        ),
        (
            {
                "data": {"records": [{"id": "adjustment_set:H1#1"}]},
                "prompt": "Quyết định: Khóa phép kiểm",
                "default_option_id": "reject",
            },
            "approve",
        ),
    ],
)
def test_e2e_a_gate_in_the_runs_language_is_known_by_its_fields_not_its_words(
    gate: dict[str, Any], option: str
) -> None:
    options = [{"option_id": "approve"}, {"option_id": "reject"}]
    body, rule = e2e.decide({"kind": "question", "options": options, **gate})
    assert body["option_id"] == option and body["text"] and "recommended" not in rule


def test_the_simulated_researcher_knows_the_final_claim_question_by_its_action() -> None:
    from logos_eval.suite.researcher import Knowledge, Researcher

    researcher = Researcher(
        question={"outcome": "y", "exposure": "x", "population_words": "people"},
        columns=[],
        knowledge=Knowledge(),
        origin="",
        outcome_sd=1.0,
        exposure_sd=1.0,
    )
    gate = {
        "kind": "question",
        "header": "Kết luận cuối",  # the run's language: the header is not a name
        "action": "execution.accept_claim",
        "prompt": "Chấp nhận kết luận cuối cùng",
        "options": [{"option_id": "approve"}, {"option_id": "reject"}, {"option_id": "other"}],
        "default_option_id": "reject",
    }
    body = researcher.answer(gate, "execution")
    assert body is not None and body["option_id"] == "approve" and body["text"]


def test_e2e_the_timing_question_is_known_by_its_action_in_the_runs_language() -> None:
    gate = {
        "kind": "question",
        "action": e2e.CONFIRM_TIMING,
        "prompt": "Quyết định: Cột nào đã thay đổi?\n- age: tuổi\n- dose: liều",
        "options": [{"option_id": "answer"}, {"option_id": "other"}],
        "default_option_id": "other",
    }
    body, rule = e2e.decide(gate, timing={"age": "before", "bmi": "changed"})
    assert body == {"action": "answer", "option_id": "answer", "params": {"age": "before"}}
    assert "timing" in rule
    # the same words under no action are no timing question
    assert (
        e2e.decide({**gate, "action": "x.y"}, timing={"age": "before"})[0]["option_id"] == "other"
    )


def test_the_simulated_researcher_answers_only_the_requested_timing_subjects() -> None:
    from logos_eval.suite.researcher import Knowledge, Researcher

    researcher = Researcher(
        question={"exposure": "work hours", "outcome": "quality score"},
        columns=["work hours", "quality score", "machine age", "site"],
        knowledge=Knowledge(
            orders={"machine age": "before", "quality score": "changed", "site": "before"}
        ),
        origin="",
        outcome_sd=1.0,
        exposure_sd=1.0,
    )
    gate = {
        "kind": "question",
        "action": e2e.CONFIRM_TIMING,
        "prompt": (
            "Decision: which measurements came first at the site?\n"
            "- work hours before quality score: say the order of the two measurements\n"
            "- machine age (at the site): say when this was recorded."
        ),
        "options": [{"option_id": "answer"}, {"option_id": "reject"}],
    }

    body = researcher.answer(gate, "experiment_design")

    assert body == {
        "action": "answer",
        "option_id": "answer",
        "params": {"work hours before quality score": "changed", "machine age": "before"},
    }


@pytest.mark.parametrize(
    ("gate", "meant", "expected"),
    [
        # the timing gate of a live run, its prompt cut at 800 characters: a list line cut short
        # and a column only the option names are still answered
        (
            "timing",
            None,
            {
                "option_id": "answer",
                "params": {
                    "machine_age_band": "before",
                    "operator_tenure_years": "before",
                    "baseline_flagged_for_review": "changed",
                },
            },
        ),
        # the reading of the lock objection puts the column where the researcher meant: recorded
        ("confirm_reading", "after", {"option_id": "record"}),
        # a positive control: the reading puts it on the other side, so it is not what it meant
        ("confirm_reading", "before", {"option_id": "not_meant"}),
    ],
)
def test_the_simulated_researcher_answers_the_gates_of_a_live_run_as_one_who_knows_the_task(
    gate: str, meant: str | None, expected: dict[str, Any]
) -> None:
    from logos_eval.suite.researcher import Knowledge, Researcher

    gates = json.loads((FIXTURES.parent / "researcher_gates.json").read_text(encoding="utf8"))
    columns = [
        "maintenance_hours",
        "output_quality",
        "machine_age_band",
        "baseline_flagged_for_review",
        "operator_tenure_years",
    ]
    researcher = Researcher(
        question={"exposure": "maintenance_hours", "outcome": "output_quality"},
        columns=columns,
        knowledge=Knowledge(
            orders={
                "machine_age_band": "before",
                "operator_tenure_years": "before",
                "baseline_flagged_for_review": "changed",
            }
        ),
        origin="",
        outcome_sd=1.0,
        exposure_sd=1.0,
    )
    if meant:
        researcher.objected = [
            {"text": "", "subject": "baseline_flagged_for_review", "word": meant}
        ]
    body = researcher.answer(gates[gate], "experiment_design")
    assert body == {"action": "answer", **expected}


@pytest.mark.parametrize(
    ("action", "options", "header", "expected"),
    [
        (
            "experiment_design.record_prior_knowledge",
            ["approve", "reject"],
            "Nhìn trước",
            "approve",
        ),
        ("experiment_design.record_student_forecasts", ["approve", "skip"], "Dự đoán", "skip"),
        ("dataset.define_outcome", ["approve", "reject"], "Kết cục", "approve"),
        ("experiment_design.confirm_timing", ["answer", "reject"], "Thời điểm", "reject"),
        ("experiment_design.ask_margin", ["unknown", "other"], "Biên", "unknown"),
        ("dataset.confirm_codes", ["missing", "keep", "unknown"], "Mã", "unknown"),
        ("dataset.set_provenance", ["approve", "other"], "Nguồn gốc", "other"),
        ("dataset.set_source_attributes", ["approve", "other"], "Nguồn", "other"),
    ],
)
def test_the_simulated_researcher_knows_a_question_by_its_action_in_any_language(
    action: str, options: list[str], header: str, expected: str
) -> None:
    from logos_eval.suite.researcher import Knowledge, Researcher

    researcher = Researcher(
        question={"outcome": "y", "exposure": "x", "population_words": "người"},
        columns=["x", "y"],
        knowledge=Knowledge(),
        origin="",
        outcome_sd=1.0,
        exposure_sd=1.0,
    )
    gate = {
        "kind": "question",
        "header": header,
        "action": action,
        "prompt": "Quyết định: câu hỏi bằng tiếng Việt về x và y",
        "options": [{"option_id": o} for o in options],
        "default_option_id": options[0],
    }
    body = researcher.answer(gate, "experiment_design")
    assert body is not None and body["option_id"] == expected
