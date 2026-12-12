"""The commands ``perf``, ``load``, ``grid`` and ``compare`` of ``task bench:trust``, and the
report of the software numbers of a run. Everything is read from the public API; nothing imports the
platform."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from logos_eval.live import perf_live
from logos_eval.trust import load, perf, perfstats
from logos_eval.trust import package as fmt

GROUPS = (
    "Độ trễ lượt",
    "Tốc độ model",
    "Công cụ",
    "Chờ người",
    "Đầu-cuối",
    "Chi phí",
    "Độ tin cậy",
)


def _line(name: str, values: Sequence[float], unit: str = "s") -> str:
    s = perfstats.summary(values)
    if not s["n"]:
        return f"{name}: không có số đo (0 lượt)"
    return (
        f"{name}: trung vị {s['median']:.2f}{unit}, p95 {s['p95']:.2f}{unit}, "
        f"max {s['max']:.2f}{unit} (n={s['n']})"
    )


def report(run: dict[str, Any]) -> str:
    """Every group of numbers of one run block; a rate carries its counts."""
    turns = run["turns"]
    out = [
        f"Phần mềm: {run['outcome']} · commit {run['commit']} · "
        f"model {', '.join(m['name'] for m in run['models']) or '-'}"
    ]
    m = run["machine"]
    out.append(
        f"Máy: {m['machine_class']}, {m['cores']} nhân, RAM {m['ram_gib']} GiB, "
        f"Docker {m['docker']}, khởi động {m['start']}"
    )
    if run.get("label"):
        out.append(f"NHÃN: {run['label']}")
    out.append(f"## {GROUPS[0]}")
    out.append(_line("tới sự kiện đầu", [t["t_first_event"] - t["t_request"] for t in turns]))
    out.append(
        _line(
            "tới token đầu",
            [t["t_first_token"] - t["t_request"] for t in turns if t["t_first_token"] is not None],
        )
    )
    out.append(_line("tới turn.finished", [t["t_finished"] - t["t_request"] for t in turns]))
    out.append(f"## {GROUPS[1]}")
    out.append(
        _line(
            "token ra mỗi giây",
            [t["out_tokens_per_s"] for t in turns if t["out_tokens_per_s"] is not None],
            "",
        )
    )
    by: dict[tuple[str, str], list[int]] = {}
    for t in turns:
        for c in t["calls"]:
            tally = by.setdefault((c["model"], c["role"]), [0, 0, 0])
            tally[0] += c["tokens_in"]
            tally[1] += c["tokens_out"]
            tally[2] += 1
    out += [
        f"{model} / {role}: {a} token vào, {b} token ra, {n} lời gọi"
        for (model, role), (a, b, n) in sorted(by.items())
    ] or ["token theo model và vai: không có"]
    out.append(
        f"token mỗi lượt: vào {_mean(t['tokens_in'] for t in turns)}, "
        f"ra {_mean(t['tokens_out'] for t in turns)}"
    )
    out.append(f"## {GROUPS[2]}")
    tools: dict[str, list[float]] = {}
    queued: list[float] = []
    in_tools = 0.0
    for t in turns:
        for tool in t["tools"]:
            tools.setdefault(tool["name"], []).append(tool["seconds"])
            in_tools += tool["seconds"]
            if tool.get("queue_s") is not None:
                queued.append(tool["queue_s"])
    out += [_line(name, took) for name, took in sorted(tools.items())] or [
        "không có lời gọi công cụ"
    ]
    total = sum(t["t_finished"] - t["t_request"] for t in turns)
    out.append(
        f"phần của lượt nằm trong công cụ: {in_tools / total:.1%}"
        if total
        else "phần trong công cụ: -"
    )
    out.append(
        _line("xếp hàng của run code", queued)
        if queued
        else "xếp hàng của run code: không đọc được"
    )
    out.append(f"## {GROUPS[3]} (không phải độ trễ hệ thống)")
    out.append(_line("chờ người mỗi lượt", [t["wait_human_s"] for t in turns]))
    out.append(f"## {GROUPS[4]}")
    wall = (
        datetime.fromisoformat(run["finished"]) - datetime.fromisoformat(run["started"])
    ).total_seconds()
    human = sum(t["wait_human_s"] for t in turns)
    out.append(
        f"toàn gói: {wall:.1f}s, trong đó chờ người {human:.1f}s, "
        f"thời gian hệ thống {wall - human:.1f}s"
    )
    out += [
        f"pha {p['name']}: hệ thống {p['system_s']:.1f}s, chờ người {p['wait_human_s']:.1f}s"
        for p in run["phases"]
    ] or ["không có số theo pha"]
    out.append(f"## {GROUPS[5]}")
    usd = [t["usd"] for t in turns if t["usd"] is not None]
    out.append(
        f"tiền {sum(usd):.4f} USD, token {sum(t['tokens_in'] + t['tokens_out'] for t in turns)} "
        f"({len(usd)}/{len(turns)} lượt có tiền)"
    )
    out.append(f"## {GROUPS[6]}")
    for status, word in (("failed", "hỏng"), ("timeout", "quá giờ"), ("retried", "chạy lại")):
        k = sum(1 for t in turns if t["status"] == status)
        out.append(f"lượt {word}: {perfstats.rate_text(k, len(turns))}")
    out.append(f"lỗi API (5xx, mất kết nối): {sum(e['count'] for e in run['api_errors'])}")
    out.append(
        "nhà cung cấp không phản hồi: "
        + perfstats.rate_text(run["provider_unavailable"], len(turns))
    )
    problems = fmt.run_problems(run)
    if problems:
        out.append(
            "KHỐI RUN KHÔNG HỢP LÝ: " + "; ".join(f"{p['name']} ({p['detail']})" for p in problems)
        )
    return "\n".join(out)


def _mean(values) -> str:
    values = list(values)
    return f"{sum(values) / len(values):.0f}" if values else "-"


# ---- commands -----------------------------------------------------------------------------------


def _need_env() -> tuple[str, str]:
    from logos_eval.s1.key import BenchError

    url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
    if not url or not token:
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    return url.rstrip("/"), token


def _prepare(fake: bool, scenarios: list[int]) -> None:
    from logos_eval.live import __main__ as live_main
    from logos_eval.live import fake_model
    from logos_eval.s1 import meter
    from logos_eval.s1.key import BenchError

    if fake:
        for n in scenarios:
            if n not in fake_model.SCRIPTS:
                raise BenchError(f"--fake-model has a script for {sorted(fake_model.SCRIPTS)}")
        os.environ.update({name: "0" for name in meter.PRICES.values()})
        live_main.require_fake_stack()
    meter.prices()


def _recording(sink: list[perf_live.PerfLive]) -> type[perf_live.PerfLive]:
    class Recording(perf_live.PerfLive):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            sink.append(self)

    return Recording


def cmd_perf(args: argparse.Namespace) -> int:
    from logos_eval.live import __main__ as live_main
    from logos_eval.live import fake_model
    from logos_eval.s1 import meter

    _prepare(args.fake_model, [args.scenario])
    url, token = _need_env()
    sink: list[perf_live.PerfLive] = []
    base = fake_model.FakeLive if args.fake_model else perf_live.PerfLive
    recording = type("Recording", (_recording(sink), base), {})
    folder = live_main.ROOT / ".cache" / "live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    started = datetime.now(UTC)
    from contextlib import nullcontext

    with fake_model.serving(args.scenario) if args.fake_model else nullcontext():
        passed = asyncio.run(live_main.run(args.scenario, folder, url, token, live_class=recording))
    live = sink[0]
    block = live.block(
        started,
        "package" if passed else "crashed",
        price=meter.prices(),
        diagnostic=args.fake_model,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(block, indent=2), encoding="utf-8")
    print(report(block))
    return 0 if passed else 1


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def cmd_load(args: argparse.Namespace) -> int:
    from logos_eval.live import __main__ as live_main
    from logos_eval.live import fake_model

    _prepare(args.fake_model, [args.scenario])
    url, token = _need_env()
    folder = live_main.ROOT / ".cache" / "live" / datetime.now().strftime("%Y%m%d-%H%M%S")

    async def one(level: int, i: int) -> dict[str, Any]:
        sink: list[perf_live.PerfLive] = []
        base = fake_model.FakeLive if args.fake_model else perf_live.PerfLive
        recording = type("Recording", (_recording(sink), base), {})
        passed = await live_main.run(
            args.scenario,
            folder,
            url,
            token,
            label=f"{args.scenario}.{level}.{i}",
            live_class=recording,
        )
        live = sink[0]
        turns = live.turns()
        return {
            "turn_s": [t["t_finished"] - t["t_request"] for t in turns],
            "errors": live.api_errors + sum(1 for t in turns if t["status"] != "ok"),
            "ok": passed,
        }

    async def go() -> list[dict[str, Any]]:
        return await load.levels(one, _ints(args.studies))

    from contextlib import nullcontext

    with fake_model.serving(args.scenario) if args.fake_model else nullcontext():
        results = asyncio.run(go())
    print(load.levels_report(results))
    print(
        f"commit {perf.commit()} · máy {perf.machine()['machine_class']}"
        + ("" if not args.fake_model else f" · {perf.DIAGNOSTIC}")
    )
    return 0


def cmd_grid(args: argparse.Namespace) -> int:
    from logos_eval.live import __main__ as live_main
    from logos_eval.live.monitor import Monitor
    from logos_eval.s1 import meter

    _prepare(args.fake_model, [1])
    url, token = _need_env()
    folder = live_main.ROOT / ".cache" / "live" / datetime.now().strftime("%Y%m%d-%H%M%S")
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or url

    async def go() -> list[dict[str, Any]]:
        from logos_eval.s1 import api

        async with httpx.AsyncClient(
            base_url=url, cookies={api.COOKIE: token}, headers={"Origin": origin}, timeout=1800
        ) as client:
            live = perf_live.PerfLive(
                client,
                meter.Meter(),
                Monitor(folder, "grid", meter.Meter()),
                logs=lambda: "",
                tamper=lambda *_: None,
            )
            await live.new_project()

            async def measure(rows: int, columns: int, data: bytes) -> dict[str, float]:
                began = time.monotonic()
                _, _, intake = await live.upload(f"grid {rows}x{columns}", "grid.csv", data)
                took = time.monotonic() - began
                workspace = await live.workspace(f"grid {rows}x{columns}")
                began = time.monotonic()
                await live.job(workspace, "checks", dataset_version_id=intake["id"])
                return {"intake": took, "checks": time.monotonic() - began}

            return await load.grid(
                measure,
                _ints(args.rows) or load.GRID_ROWS,
                _ints(args.columns) or load.GRID_COLUMNS,
            )

    print(load.grid_report(asyncio.run(go())))
    print(f"commit {perf.commit()} · máy {perf.machine()['machine_class']} · {perf.DIAGNOSTIC}")
    return 0


def _side(folder: Path) -> tuple[dict[str, list[float]], dict[str, list[float]], tuple[int, int]]:
    """Per package (a file): its turn latencies and its money; and failed turns over turns."""
    latency: dict[str, list[float]] = {}
    money: dict[str, list[float]] = {}
    failed = turns = 0
    for path in sorted(folder.glob("*.json")):
        block = json.loads(path.read_text(encoding="utf-8"))
        problems = fmt.run_problems(block)
        if problems:
            raise ValueError(f"{path.name}: {problems[0]['name']} ({problems[0]['detail']})")
        latency[path.stem] = [t["t_finished"] - t["t_request"] for t in block["turns"]]
        money[path.stem] = [sum(t["usd"] or 0.0 for t in block["turns"])]
        failed += sum(1 for t in block["turns"] if t["status"] in ("failed", "timeout"))
        turns += len(block["turns"])
    return latency, money, (failed, turns)


def cmd_compare(args: argparse.Namespace) -> int:
    old_t, old_m, old_r = _side(args.old)
    new_t, new_m, new_r = _side(args.new)
    for name, a, b in (("độ trễ lượt", old_t, new_t), ("chi phí mỗi gói", old_m, new_m)):
        c = perfstats.compare(a, b)
        word = "CHẬM/ĐẮT HƠN" if c["worse"] else "không khác có ý nghĩa"
        print(
            f"{name}: trung vị x{c['median']['ratio']:.2f} "
            f"[{c['median']['interval_90'][0]:.2f}, {c['median']['interval_90'][1]:.2f}] · "
            f"p95 x{c['p95']['ratio']:.2f} "
            f"[{c['p95']['interval_90'][0]:.2f}, {c['p95']['interval_90'][1]:.2f}] · {word} "
            f"({c['packages']} gói, {c['turns']} lượt{', ' + c['label'] if c['label'] else ''})"
        )
    r = perfstats.compare_rates(old_r, new_r)
    state = "kém ổn định hơn" if r["worse"] else "ổn định hơn" if r["better"] else "không khác"
    print(
        f"lượt hỏng hoặc quá giờ: cũ {perfstats.rate_text(*old_r)}, "
        f"mới {perfstats.rate_text(*new_r)}"
        f" · {state}"
    )
    return 0


def add_commands(commands: Any) -> None:
    one = commands.add_parser("perf", help="software numbers of one run; --fake-model for a trial")
    one.add_argument("--fake-model", action="store_true")
    one.add_argument("--scenario", type=int, default=1)
    one.add_argument("--out", type=Path)
    many = commands.add_parser("load", help="1, 5 and 10 studies at once")
    many.add_argument("--studies", default="1,5,10")
    many.add_argument("--fake-model", action="store_true")
    many.add_argument("--scenario", type=int, default=1)
    sizes = commands.add_parser("grid", help="table sizes through intake and checks")
    sizes.add_argument("--rows", default="")
    sizes.add_argument("--columns", default="")
    sizes.add_argument("--fake-model", action="store_true")
    both = commands.add_parser("compare", help="two folders of run blocks, one file per package")
    both.add_argument("old", type=Path)
    both.add_argument("new", type=Path)


COMMANDS = {"perf": cmd_perf, "load": cmd_load, "grid": cmd_grid, "compare": cmd_compare}


def main(argv: list[str] | None = None) -> int:
    import sys

    from logos_eval.s1.key import BenchError

    parser = argparse.ArgumentParser(prog="bench:trust", description=__doc__)
    add_commands(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        return COMMANDS[args.command](args)
    except (OSError, ValueError, RuntimeError, BenchError) as failed:
        print(f"error: {failed}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
