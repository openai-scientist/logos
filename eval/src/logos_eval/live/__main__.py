"""``task live:data -- <scenarios>``: scenarios by number or range, such as ``2..4``.

Needs a running stack and ``BENCH_PLATFORM_URL``, ``BENCH_PLATFORM_TOKEN`` (the session cookie of
a signed-in user), ``BENCH_USD_PER_MTOK_INPUT`` and ``_OUTPUT``; ``BENCH_PLATFORM_ORIGIN`` and
``BENCH_TURN_TIMEOUT`` as for S1. ``LIVE_COMPOSE_FILE`` names the stack's compose file."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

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
    **hooks,
) -> bool:
    """One scenario to its table; True when everything it must see was seen."""
    measure = meter.Meter()
    monitor = Monitor(folder, number, measure, out=hooks.pop("out", None))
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
        live = Live(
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


def main(argv: list[str] | None = None) -> int:
    words = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        numbers = wanted(words)
        meter.prices()
        url, token = (
            os.environ.get("BENCH_PLATFORM_URL"),
            os.environ.get("BENCH_PLATFORM_TOKEN"),
        )
        if not url or not token:
            raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    except BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    folder = ROOT / ".cache" / "live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"log: {folder / 'summary.log'}", flush=True)
    results = {n: asyncio.run(run(n, folder, url, token)) for n in numbers}
    failed = [n for n, ok in results.items() if not ok]
    print(f"\nĐạt {len(results) - len(failed)}/{len(results)} kịch bản; trượt: {failed or '-'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
