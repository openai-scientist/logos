"""Kill one service at one stage of a run, bring it back, and check that nothing was lost or done twice.

    uv run python scripts/chaos.py --file data.csv --records DIR --out chaos.json [--only db:hypothesis]
    uv run python scripts/chaos.py --list

The services come from the compose files (``-f``, default ``deploy/docker-compose.dev.yml``) and the
stages from the ``dataset_first`` pipeline the Platform is configured with there. For each pair
(service, stage) the script starts a run through the Platform API, waits until the stage runs, kills
or restarts the service with ``docker compose``, waits until it is healthy, lets the run go on and
then reads the Platform API only: the run must end in a stated state, no token counter or event may
be lost or doubled, and every artifact must exist once. The result is one JSON row per pair; the
exit code is 1 when a row failed.

The model is a replay gateway (``eval/tests/fakes/gateway.py``). It serves recorded replies, so a
stage finishes only for the table and code the recording was made on; a stage that outgrows the
recording fails with the gateway's 503, and the row says so.

``kill`` is ``docker compose kill`` (SIGKILL). The engine counts a restart only after such a kill: a
``restart`` stops it cleanly first, and a clean stop is not counted. Only an engine killed
``MAX_RESTARTS`` times can end a stage with ``ENGINE_RESTARTS``: use ``--kills 3``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from logos_engine.runtime.manager import ENGINE_RESTARTS, MAX_RESTARTS
from logos_eval import e2e
from logos_eval.env import ModelEnv, RunEnv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPOSE = ROOT / "deploy" / "docker-compose.dev.yml"
GATEWAY_FILE = ROOT / "eval" / "tests" / "fakes" / "gateway.py"
PIPELINE = "dataset_first"
MODES = ("kill", "restart")
#: A service the cases need and the compose files may lack.
RUNNER = "runner"
PASS, FAIL, SKIPPED = "pass", "fail", "skipped"


# -- the compose files ----------------------------------------------------------------------------


def _environment(service: dict[str, Any]) -> dict[str, str]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env if "=" in item)
    return {str(k): str(v) for k, v in env.items()}


def load_compose(files: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """The services of the compose files, merged in order: a later file overrides an earlier
    environment value."""
    merged: dict[str, dict[str, Any]] = {}
    for file in files:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        for name, service in (data.get("services") or {}).items():
            service = service or {}
            kept = merged.setdefault(name, {"environment": {}})
            kept.update({k: v for k, v in service.items() if k != "environment"})
            kept["environment"] = {**kept["environment"], **_environment(service)}
    return merged


def _host(url: str) -> str | None:
    found = re.match(r"^[a-z+]*://(?:[^@/]*@)?([^:/]+)", url)
    return found.group(1) if found else None


def _json_env(value: str | None) -> Any:
    try:
        return json.loads(value) if value else None
    except ValueError:
        return None


@dataclass(frozen=True)
class Stack:
    """What the compose files say about the stack: who is the Platform, the database, the engines."""

    services: tuple[str, ...]
    platform: str
    database: str | None
    engines: tuple[str, ...]
    oversight: str | None
    stages: tuple[str, ...]

    def role(self, service: str) -> str:
        if service == self.platform:
            return "api"
        if service == self.database:
            return "database"
        if service in self.engines:
            return "engine"
        if service == self.oversight:
            return "oversight"
        return "runner" if service == RUNNER else "other"


def read_stack(files: Sequence[Path]) -> Stack:
    services = load_compose(files)
    platform = next((n for n, s in services.items() if "PIPELINES" in s["environment"]), None)
    if platform is None:
        raise ValueError("no compose service sets PIPELINES: the Platform is not in these files")
    env = services[platform]["environment"]
    engines = _json_env(env.get("ENGINES")) or {}
    pipelines = _json_env(env.get("PIPELINES")) or {}
    if PIPELINE not in pipelines:
        raise ValueError(f"the Platform has no {PIPELINE!r} pipeline")
    hosts = {h for e in engines.values() if (h := _host(e.get("base_url", "")))}
    pi = _json_env(env.get("PI_SERVICE"))
    return Stack(
        services=tuple(services),
        platform=platform,
        database=_host(env.get("DATABASE_URL", "")),
        engines=tuple(n for n in services if n in hosts),
        oversight=_host(pi["base_url"]) if isinstance(pi, dict) and pi.get("base_url") else None,
        stages=tuple(s["stage_key"] for s in pipelines[PIPELINE]),
    )


@dataclass(frozen=True)
class Case:
    service: str
    stage: str
    role: str

    @property
    def key(self) -> str:
        return f"{self.service}:{self.stage}"


def build_cases(stack: Stack, only: str | None = None) -> list[Case]:
    """Every (service, stage) pair; ``runner`` is listed even when no compose file has it."""
    names = list(stack.services)
    if RUNNER not in names:
        names.append(RUNNER)
    cases = [Case(n, s, stack.role(n)) for n in names for s in stack.stages]
    return [c for c in cases if only is None or c.key == only]


def can_reach_restart_limit(role: str, mode: str, kills: int) -> bool:
    """Only an engine killed hard ``MAX_RESTARTS`` times can end a stage with ``ENGINE_RESTARTS``:
    a clean stop is not counted, and no other service keeps the count."""
    return role == "engine" and mode == "kill" and kills >= MAX_RESTARTS


# -- the checks (pure) ----------------------------------------------------------------------------


@dataclass
class Snapshot:
    """What the Platform API says about one run at one moment."""

    stage_tokens: dict[str, int] = field(default_factory=dict)  # stage_run_id -> tokens_used
    engine_runs: dict[str, str | None] = field(default_factory=dict)  # stage_run_id -> id
    run_tokens: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)  # each with stage_run_id


def cost_totals(events: Sequence[dict[str, Any]]) -> dict[str, int]:
    """The engine reports running totals: a stage's tokens are the largest total it reported."""
    totals: dict[str, int] = {}
    for event in events:
        if event.get("type") != "run.cost":
            continue
        usage = (event.get("payload") or {}).get("usage") or {}
        total = sum(
            int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0)) for u in usage.values()
        )
        sid = event.get("stage_run_id") or ""
        totals[sid] = max(totals.get(sid, 0), total)
    return totals


def find_problems(before: Snapshot | None, after: Snapshot) -> list[str]:
    """Every sign that a count was lost or done twice. ``before`` is the moment of the fault."""
    problems: list[str] = []
    seqs = [e["seq"] for e in after.events]
    for seq in sorted({s for s in seqs if seqs.count(s) > 1}):
        problems.append(f"event seq {seq} appears {seqs.count(seq)} times")
    if seqs != sorted(seqs):
        problems.append("event seq numbers are not in order")
    totals = cost_totals(after.events)
    for sid, tokens in after.stage_tokens.items():
        reported = totals.get(sid)
        if reported is None:
            continue
        if tokens < reported:
            problems.append(f"stage {sid} lost tokens: {tokens} counted, {reported} reported")
        elif tokens > reported:
            problems.append(f"stage {sid} doubled tokens: {tokens} counted, {reported} reported")
    if after.run_tokens < sum(after.stage_tokens.values()):
        problems.append(
            f"run tokens {after.run_tokens} are fewer than its stages' {sum(after.stage_tokens.values())}"
        )
    started = [v for v in after.engine_runs.values() if v]
    for engine_run in sorted({v for v in started if started.count(v) > 1}):
        problems.append(f"engine run {engine_run} backs more than one stage run")
    ids = [a["id"] for a in after.artifacts]
    for artifact_id in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"artifact {artifact_id} is listed more than once")
    identities = [
        (a.get("stage_run_id"), a.get("filename"), a.get("version"), a.get("sha256"))
        for a in after.artifacts
    ]
    for identity in {i for i in identities if identities.count(i) > 1}:
        problems.append(f"artifact {identity[1]} v{identity[2]} exists {identities.count(identity)} times")
    if before is not None:
        for sid, tokens in before.stage_tokens.items():
            if sid not in after.stage_tokens:
                problems.append(f"stage run {sid} is gone")
            elif after.stage_tokens[sid] < tokens:
                problems.append(f"stage {sid} lost tokens: {tokens} before the fault, {after.stage_tokens[sid]} after")
        if after.run_tokens < before.run_tokens:
            problems.append(f"run tokens fell from {before.run_tokens} to {after.run_tokens}")
        missing = {e["seq"] for e in before.events} - set(seqs)
        if missing:
            problems.append(f"{len(missing)} events from before the fault are gone")
        gone = {a["id"] for a in before.artifacts} - set(ids)
        if gone:
            problems.append(f"{len(gone)} artifacts from before the fault are gone")
    return problems


def judge(
    *, reached: bool, kills_done: int, kills: int, end: str, allowed: set[str], problems: list[str]
) -> tuple[str, str]:
    """The row of one case: pass or fail, and the reason."""
    if not reached or kills_done < kills:
        return FAIL, f"the stage was not reached ({kills_done} of {kills} faults injected); run ended {end}"
    if end not in allowed:
        return FAIL, f"the run ended {end}; allowed: {', '.join(sorted(allowed))}"
    if problems:
        return FAIL, "; ".join(problems)
    return PASS, f"the run ended {end}; counts, events and artifacts hold"


def allowed_ends(role: str, mode: str, kills: int) -> set[str]:
    allowed = {"completed"}
    if can_reach_restart_limit(role, mode, kills):
        allowed.add(f"failed:{ENGINE_RESTARTS}")
    return allowed


# -- docker ---------------------------------------------------------------------------------------


class ChaosError(RuntimeError):
    pass


class Docker:
    def __init__(self, files: Sequence[Path]) -> None:
        self.base = ["docker", "compose", *(a for f in files for a in ("-f", str(f)))]

    def run(self, *args: str, timeout: float = 120.0) -> str:
        try:
            done = subprocess.run(
                [*self.base, *args], capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ChaosError(f"docker compose {' '.join(args)}: {type(exc).__name__}") from exc
        if done.returncode != 0:
            raise ChaosError(f"docker compose {' '.join(args)}: {done.stderr.strip()[:300]}")
        return done.stdout

    def fault(self, service: str, mode: str) -> None:
        self.run(mode, service)

    def wait_healthy(self, service: str, timeout: float, sleep: Callable[[float], None]) -> None:
        self.run("start", service)  # a killed container the restart policy did not revive
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for line in self.run("ps", "--all", "--format", "json", service).splitlines():
                row = json.loads(line)
                health = row.get("Health") or ""
                if row.get("State") == "running" and health in ("", "healthy"):
                    return
            sleep(2.0)
        raise ChaosError(f"{service} was not healthy after {timeout:.0f}s")


# -- one case -------------------------------------------------------------------------------------


def take_snapshot(platform: e2e.Platform, project_id: str, run_id: str) -> Snapshot:
    stages = platform.stages(project_id, run_id)
    snap = Snapshot(run_tokens=int(platform.run(project_id, run_id).get("tokens_used") or 0))
    for stage in stages:
        sid = stage["stage_run_id"]
        snap.stage_tokens[sid] = int(stage.get("tokens_used") or 0)
        snap.engine_runs[sid] = stage.get("engine_run_id")
        for item in platform.artifacts(project_id, run_id, sid):
            snap.artifacts.append({**item, "stage_run_id": sid})
    snap.events = platform.events(project_id, run_id, 0)
    return snap


class Injector:
    """Passed to the driver as its ``sleep``: after each poll it checks whether the stage runs and,
    once it does, injects the fault."""

    def __init__(
        self,
        platform: e2e.Platform,
        record: e2e.Record,
        docker: Docker,
        case: Case,
        mode: str,
        kills: int,
        gap: float,
        health_seconds: float,
    ) -> None:
        self.platform, self.record, self.docker = platform, record, docker
        self.case, self.mode, self.kills, self.gap = case, mode, kills, gap
        self.health_seconds = health_seconds
        self.done = 0
        self.before: Snapshot | None = None
        self.last = 0.0

    def __call__(self, seconds: float) -> None:
        time.sleep(seconds)
        running = any(
            s["stage_key"] == self.case.stage and s["status"] == "RUNNING"
            for s in self.record.stages
        )
        if not running or self.done >= self.kills or time.monotonic() - self.last < self.gap:
            return
        assert self.record.project_id and self.record.run_id
        if self.before is None:
            self.before = take_snapshot(self.platform, self.record.project_id, self.record.run_id)
        self.docker.fault(self.case.service, self.mode)
        self.docker.wait_healthy(self.case.service, self.health_seconds, time.sleep)
        self.done += 1
        self.last = time.monotonic()
        print(f"{self.mode} {self.case.service} at {self.case.stage} ({self.done}/{self.kills})")


def end_state(record: e2e.Record) -> str:
    if record.failure is None:
        return "completed"
    return f"failed:{record.failure.get('code')}"


def run_case(
    case: Case,
    *,
    platform: e2e.Platform,
    docker: Docker,
    env: RunEnv,
    csv_path: Path,
    mode: str,
    kills: int,
    gap: float,
    health_seconds: float,
    config: e2e.Config,
    out: Path,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "service": case.service,
        "stage": case.stage,
        "role": case.role,
        "mode": mode,
        "kills": kills,
    }
    record = e2e.Record()
    injector = Injector(platform, record, docker, case, mode, kills, gap, health_seconds)
    try:
        e2e.start(platform, record, env, csv_path, config, f"chaos-{case.service}-{case.stage}")
        row["run_id"] = record.run_id
        out.mkdir(parents=True, exist_ok=True)
        e2e.drive(platform, record, config, out, sleep=injector)
        assert record.project_id and record.run_id
        after = take_snapshot(platform, record.project_id, record.run_id)
    except (e2e.PlatformError, ChaosError) as exc:
        row.update(status=FAIL, reason=f"{type(exc).__name__}: {exc}")
        return row
    status, reason = judge(
        reached=injector.before is not None,
        kills_done=injector.done,
        kills=kills,
        end=end_state(record),
        allowed=allowed_ends(case.role, mode, kills),
        problems=find_problems(injector.before, after),
    )
    row.update(status=status, reason=reason)
    return row


# -- main -----------------------------------------------------------------------------------------


def start_gateway(records: Path, port: int, delay: float) -> Any:
    spec = importlib.util.spec_from_file_location("chaos_gateway", GATEWAY_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loaded = module.load_records(records)
    if not loaded:
        raise ChaosError(f"no answered record in {records}")
    server = module.make_server(module.Replay(loaded), port=port, delay=delay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="chaos", description=__doc__.splitlines()[0])
    parser.add_argument("-f", "--compose", type=Path, action="append", dest="compose")
    parser.add_argument("--list", action="store_true", help="print the cases and exit")
    parser.add_argument("--only", help="run one case, as service:stage")
    parser.add_argument("--mode", choices=MODES, default="kill")
    parser.add_argument("--kills", type=int, default=1, help="faults per case, one after another")
    parser.add_argument("--gap", type=float, default=20.0, help="seconds between two faults")
    parser.add_argument("--file", type=Path, help="the table to upload (CSV)")
    parser.add_argument("--records", type=Path, help="folder of recorded model replies to replay")
    parser.add_argument("--gateway-url", help="use this gateway instead of starting the fake one")
    parser.add_argument("--gateway-port", type=int, default=8099)
    parser.add_argument("--gateway-delay", type=float, default=2.0)
    parser.add_argument("--url", default=e2e.DEFAULT_URL, help="the Platform API base URL")
    parser.add_argument("--origin", default=e2e.DEFAULT_ORIGIN)
    parser.add_argument("--email", default=e2e.DEFAULT_EMAIL)
    parser.add_argument("--code", help="the sign-in code from the Platform log")
    parser.add_argument("--hours", type=float, default=1.0, help="wall-clock limit of one case")
    parser.add_argument("--health-seconds", type=float, default=180.0)
    parser.add_argument("--poll", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=Path("chaos.json"), help="the result rows")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    files = args.compose or [DEFAULT_COMPOSE]
    try:
        stack = read_stack(files)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"compose: {exc}", file=sys.stderr)
        return 2
    cases = build_cases(stack, args.only)
    if args.list or not cases:
        for case in cases:
            print(f"{case.key:40} {case.role}")
        if not cases:
            print(f"no case {args.only!r}", file=sys.stderr)
        return 0 if cases else 2
    if args.file is None or not args.file.is_file():
        print("--file must name the CSV to upload", file=sys.stderr)
        return 2
    if args.kills < 1:
        print("--kills must be at least 1", file=sys.stderr)
        return 2
    server = None
    if args.gateway_url:
        gateway_url = args.gateway_url
    elif args.records is None:
        print("give --records (recorded replies) or --gateway-url", file=sys.stderr)
        return 2
    else:
        try:
            server = start_gateway(args.records, args.gateway_port, args.gateway_delay)
        except (ChaosError, OSError, ValueError) as exc:
            print(f"gateway: {exc}", file=sys.stderr)
            return 2
        gateway_url = f"http://host.docker.internal:{args.gateway_port}/v1"
    model = ModelEnv("openai_compatible", "replay", gateway_url, "replay-gateway-takes-no-key")
    env = RunEnv(stage=model, review=model, integrations={})
    config = e2e.Config(
        limit_seconds=args.hours * 3600, poll_seconds=args.poll, email=args.email, pi_seconds=60.0
    )
    platform = e2e.Platform(args.url, args.origin)
    docker = Docker(files)
    rows: list[dict[str, Any]] = []
    try:
        e2e.sign_in(platform, args.email, args.code)
        for case in cases:
            if case.service not in stack.services:
                rows.append(
                    {
                        "service": case.service,
                        "stage": case.stage,
                        "role": case.role,
                        "status": SKIPPED,
                        "reason": f"{case.service} is not in the compose files",
                    }
                )
                continue
            print(f"== {case.key}")
            rows.append(
                run_case(
                    case,
                    platform=platform,
                    docker=docker,
                    env=env,
                    csv_path=args.file,
                    mode=args.mode,
                    kills=args.kills,
                    gap=args.gap,
                    health_seconds=args.health_seconds,
                    config=config,
                    out=args.out.parent / "chaos-runs" / case.service / case.stage,
                )
            )
            print(f"{rows[-1]['status']}: {rows[-1]['reason']}")
            args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    except (e2e.PlatformError, KeyboardInterrupt) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
    finally:
        if server is not None:
            server.shutdown()
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 1 if any(r["status"] == FAIL for r in rows) or len(rows) < len(cases) else 0


if __name__ == "__main__":
    raise SystemExit(main())
