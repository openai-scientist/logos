"""``task live:data -- <scenarios>``: scenarios by number or range, such as ``2..4``.

Needs a running stack and ``BENCH_PLATFORM_URL``, ``BENCH_PLATFORM_TOKEN`` (the session cookie of
a signed-in user), ``BENCH_USD_PER_MTOK_INPUT`` and ``_OUTPUT``; ``BENCH_PLATFORM_ORIGIN`` and
``BENCH_TURN_TIMEOUT`` as for S1. ``LIVE_COMPOSE_FILE`` names the stack's compose file.

``--parallel N`` runs each scenario N times at once, each in its own project. ``--fake-model``
serves a scripted model on this machine and costs nothing; the stack must have been started with
``LOGOS_AGENT_BASE_URL`` pointing at it (see ``fake_model.BASE_URL``)."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from logos_eval.live import fake_model
from logos_eval.live.monitor import Monitor
from logos_eval.live.platform import Live
from logos_eval.live.scenarios import SCENARIOS
from logos_eval.s1 import api, meter
from logos_eval.s1.key import CACHE, BenchError

ROOT = CACHE.parents[2]  # the repository: CACHE is <root>/.cache/bench/s1

#: Run in the management container: change the stored table of one published version, or put the
#: kept copy back.
TAMPER = """
import os, shutil, sys
import pandas as pd
path = os.path.join(os.environ["STORAGE_LOCAL_ROOT"], sys.argv[1])
if sys.argv[2] == "break":
    shutil.copyfile(path, path + ".kept")
    pd.read_parquet(path).iloc[:-1].to_parquet(path, index=False)
else:
    os.replace(path + ".kept", path)
"""


def wanted(words: list[str]) -> list[int]:
    """``1``, ``2..4`` and so on, as scenario numbers."""
    found: list[int] = []
    for word in words:
        low, _, high = word.partition("..")
        if not low.isdigit() or (high and not high.isdigit()):
            raise BenchError(f"not a scenario: {word}")
        found += range(int(low), int(high or low) + 1)
    unknown = [n for n in found if n not in SCENARIOS]
    if unknown or not found:
        raise BenchError(f"name scenarios from 1 to {len(SCENARIOS)}, such as `1..6`")
    return found


def compose(*words: str) -> str:
    file = os.environ.get("LIVE_COMPOSE_FILE", str(ROOT / "deploy" / "docker-compose.dev.yml"))
    done = subprocess.run(
        ["docker", "compose", "-f", file, *words],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
    )
    if done.returncode:
        raise RuntimeError(f"docker compose failed: {done.stderr.strip()[-300:]}")
    return done.stdout


async def run(
    number: int,
    folder: Path,
    url: str,
    token: str,
    transport: httpx.AsyncBaseTransport | None = None,
    label: str | None = None,
    live_class: type[Live] = Live,
    **hooks,
) -> bool:
    """One scenario to its table; True when everything it must see was seen."""
    measure = meter.Meter()
    monitor = Monitor(folder, label or number, measure, out=hooks.pop("out", None))
    since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    hooks.setdefault("logs", lambda: compose("logs", "--no-color", "--since", since, "management"))
    hooks.setdefault(
        "tamper",
        lambda key, mode: compose("exec", "-T", "management", "python", "-c", TAMPER, key, mode),
    )
    url = url.rstrip("/")
    parts = urlsplit(url)
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"
    async with httpx.AsyncClient(
        base_url=url,
        cookies={api.COOKIE: token},
        headers={"Origin": origin},
        transport=transport,
        timeout=600,
    ) as client:
        live = live_class(
            client,
            measure,
            monitor,
            turn_seconds=float(os.environ.get("BENCH_TURN_TIMEOUT", "1800")),
            **hooks,
        )
        monitor.line("kịch bản bắt đầu")
        try:
            planted = await SCENARIOS[number](live)
            await live.closing_checks(planted)
        except Exception as error:
            # an answer of the platform is shown; any other message may quote data
            text = str(error) if type(error).__name__ == "Refusal" else type(error).__name__
            monitor.check("kịch bản chạy hết", False, text[:200])
    monitor.table()
    return monitor.passed


def options(words: list[str]) -> tuple[list[str], bool, int]:
    """The scenario words, ``--fake-model`` and ``--parallel``."""
    words, fake, parallel = list(words), False, 1
    if "--fake-model" in words:
        words.remove("--fake-model")
        fake = True
    if "--parallel" in words:
        at = words.index("--parallel")
        value = words[at + 1] if at + 1 < len(words) else ""
        if not value.isdigit() or int(value) < 1:
            raise BenchError("--parallel needs a number of 1 or more")
        parallel = int(value)
        del words[at : at + 2]
    return words, fake, parallel


def require_fake_stack() -> None:
    """Refuse to start unless the stack's models are the fake ones: no run meant to be free may
    reach a model that costs money. What its agents run on is the Platform's saved profiles; the
    environment only fills them on a first start."""
    rows = compose(
        "exec", "-T", "db", "psql", "-U", "platform", "-d", "platform", "-tAF", "|",
        "-c", "select role, base_url, model from model_profiles",
    )  # fmt: skip
    seen = {tuple(line.strip().split("|")) for line in rows.splitlines() if line.strip()}
    expected = {
        ("stage", fake_model.BASE_URL, fake_model.MODEL),
        ("review", fake_model.BASE_URL, fake_model.CRITIC_MODEL),
    }
    if seen != expected:
        asked = (
            f"LOGOS_AGENT_BASE_URL={fake_model.BASE_URL} LOGOS_AGENT_MODEL={fake_model.MODEL} "
            f"LOGOS_AGENT_CRITIC_MODEL={fake_model.CRITIC_MODEL}"
        )
        raise BenchError(
            f"the stack is not on the fake model: start it on an empty database with {asked}"
        )


def server_faults(since: str) -> list[str]:
    """What the logs of the whole run say went wrong on the server: deadlocks and 500s."""
    logs = compose("logs", "--no-color", "--since", since, "db", "management")
    found = {
        "deadlock": r"deadlock detected|DeadlockDetectedError",
        "lỗi 500": r'"status(_code)?": ?5\d\d|HTTP/1\.1" 5\d\d',
    }
    return [
        f"{name}: {len(hits)}"
        for name, pattern in found.items()
        if (hits := re.findall(pattern, logs))
    ]


async def run_all(
    numbers: list[int], parallel: int, folder: Path, url: str, token: str, **how
) -> dict[str, bool]:
    results: dict[str, bool] = {}
    for number in numbers:
        labels = [str(number)] if parallel == 1 else [f"{number}.{i + 1}" for i in range(parallel)]
        passed = await asyncio.gather(
            *(run(number, folder, url, token, label=label, **how) for label in labels)
        )
        results |= dict(zip(labels, passed, strict=True))
    return results


def main(argv: list[str] | None = None) -> int:
    words = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        words, fake, parallel = options(words)
        numbers = wanted(words)
        if fake:
            if len(numbers) != 1 or numbers[0] not in fake_model.SCRIPTS:
                raise BenchError(f"--fake-model has a script for {sorted(fake_model.SCRIPTS)}")
            # the run spends nothing, whatever prices the shell holds
            os.environ.update({name: "0" for name in meter.PRICES.values()})
            require_fake_stack()
        meter.prices()
        url, token = (
            os.environ.get("BENCH_PLATFORM_URL"),
            os.environ.get("BENCH_PLATFORM_TOKEN"),
        )
        if not url or not token:
            raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    except (BenchError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    folder = ROOT / ".cache" / "live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"log: {folder / 'summary.log'}", flush=True)
    since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    how = {"live_class": fake_model.FakeLive} if fake else {}
    with fake_model.serving(numbers[0]) if fake else nullcontext():
        results = asyncio.run(run_all(numbers, parallel, folder, url, token, **how))
    failed = [n for n, ok in results.items() if not ok]
    print(f"\nĐạt {len(results) - len(failed)}/{len(results)} kịch bản; trượt: {failed or '-'}")
    try:
        faults = server_faults(since)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        faults = [f"không đọc được log: {type(error).__name__}"]
    print(f"Log máy chủ: {'; '.join(faults) or 'không deadlock, không lỗi 500'}")
    return 1 if failed or faults else 0


if __name__ == "__main__":
    raise SystemExit(main())
