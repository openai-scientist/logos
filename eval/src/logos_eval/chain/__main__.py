"""``task chain -- <command>``: the chain of the four Workspaces.

    run     --stack NAME | --url URL --token T   [--fake-model] [--max-usd X]
            [--repeats 3 | --repeats data=2,question=3,design=3,execution=2]
            [--data bank | generated-0..3] [--run NAME] [--design-agent]
    report  --run NAME                           the stability summary of a run, no network
    list                                         the runs, newest first

``--stack`` names a compose project started from ``deploy/docker-compose.dev.yml``: the URL is read
from its management container, a session is signed in with the code its log prints, and its log is
read for server faults. A real model is priced by ``BENCH_USD_PER_MTOK_INPUT`` and
``_OUTPUT``; with ``--max-usd`` no new repeat starts once the run spent that much.
A run goes on when its name is given again. ``--design-agent``: the person works the design
through its assistant (proposals, the run function, the dry run), not by setting each decision."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import httpx

from logos_eval.chain import legs, relay, report

EMAIL = "chain@example.com"
#: an origin the dev stack allows (CORS_ALLOWED_ORIGINS)
ORIGIN = "http://localhost:3000"
QUESTION = {
    "topic": "Điều gì đi cùng việc khách hàng đăng ký tiền gửi có kỳ hạn sau cuộc gọi tiếp thị?",
    "say": (
        "Tôi cần một câu hỏi nghiên cứu có ít nhất một giả thuyết kiểm định được trên bảng dữ liệu "
        "đã bàn giao, để chuyển sang thiết kế thí nghiệm rồi chạy. Hãy dùng bản dữ liệu đã công bố "
        "và các ràng buộc của nó."
    ),
    "dataset": "bank",
    "documents": [],
    "items": [],
}


def _container(stack: str) -> str:
    return f"{stack}-management-1"


def stack_url(stack: str) -> str:
    done = subprocess.run(
        ["docker", "port", _container(stack), "8080"], capture_output=True, text=True, check=False
    )
    if done.returncode or not done.stdout.strip():
        raise SystemExit(f"error: no running stack {stack!r} ({_container(stack)} has no port)")
    host = done.stdout.strip().splitlines()[0].replace("0.0.0.0", "127.0.0.1")
    return f"http://{host}"


def sign_in(url: str, stack: str) -> str:
    """A session of the chain's researcher, with the code the stack's log prints."""
    origin = os.environ.setdefault("BENCH_PLATFORM_ORIGIN", ORIGIN)
    with httpx.Client(base_url=f"{url}/api/v1", headers={"Origin": origin}, timeout=30) as http:
        http.post("/auth/email/start", json={"email": EMAIL}).raise_for_status()
        logs = subprocess.run(
            ["docker", "logs", "--tail", "400", _container(stack)],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        text = logs.stdout + logs.stderr
        at = text.rfind(f"to {EMAIL}")
        found = re.search(r"\b(\d{6})\b", text[at:]) if at >= 0 else None
        if found is None:
            raise SystemExit("error: the stack's log printed no sign-in code")
        made = http.post("/auth/email/verify", json={"email": EMAIL, "code": found.group(1)})
        made.raise_for_status()
        token = http.cookies.get("platform_session") or made.cookies.get("platform_session")
    if not token:
        raise SystemExit("error: the stack gave no session")
    return token


def repeats(text: str) -> dict[str, int]:
    if text.isdigit():
        return dict.fromkeys(legs.STAGES, int(text))
    made = dict.fromkeys(legs.STAGES, 1)
    for part in text.split(","):
        name, _, value = part.partition("=")
        if name not in legs.STAGES or not value.isdigit() or int(value) < 1:
            raise SystemExit(f"error: --repeats {text!r}: say 3, or data=2,question=3,...")
        made[name] = int(value)
    return made


def data_of(name: str, run: Path, fake: bool):
    from logos_eval.bench.suites import e2e

    if name == "bank":
        scenario = {"data": {"source": "public", "topic": "bank"}}
    elif re.fullmatch(r"generated-[0-3]", name):
        scenario = {"data": {"source": "generated", "index": int(name.rsplit("-", 1)[1])}}
    else:
        raise SystemExit("error: --data bank or generated-0..3")
    return e2e.data_of(scenario, run, fake)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--stack", help="the compose project of the platform")
    one.add_argument("--url", help="the platform, without /api/v1 (else from --stack)")
    one.add_argument("--token", help="a session cookie (else signed in through --stack)")
    one.add_argument("--fake-model", action="store_true")
    one.add_argument("--max-usd", type=float)
    one.add_argument("--repeats", default="3")
    one.add_argument("--data", default="bank")
    one.add_argument("--run")
    one.add_argument("--design-agent", action="store_true")
    shown = commands.add_parser("report")
    shown.add_argument("--run", required=True)
    commands.add_parser("list")
    return parser


def _run(args: argparse.Namespace) -> int:
    from logos_eval.live import fake_model
    from logos_eval.s1 import meter

    if args.fake_model:
        os.environ.update({name: "0" for name in meter.PRICES.values()})
    meter.prices()  # refuses before anything starts when the prices are not set
    url = (args.url or (stack_url(args.stack) if args.stack else "")).rstrip("/")
    if not url:
        raise SystemExit("error: name --stack, or --url and --token")
    token = (
        args.token
        or os.environ.get("BENCH_PLATFORM_TOKEN")
        or (sign_in(url, args.stack) if args.stack else None)
    )
    if not token:
        raise SystemExit("error: no session: name --stack or give --token")
    name = args.run or datetime.now().strftime("chain-%Y%m%d-%H%M%S")
    folder = relay.RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    plan = relay.Plan(
        run=folder,
        url=url,
        token=token,
        fake=args.fake_model,
        repeats=repeats(args.repeats),
        max_usd=args.max_usd,
        container=_container(args.stack) if args.stack else None,
        ctx={
            "data": data_of(args.data, folder, args.fake_model),
            "question_case": QUESTION,
            "data_name": args.data,
            "design_agent": args.design_agent,
        },
    )
    money = f"tối đa {plan.max_usd} USD" if plan.max_usd else "không giới hạn chi phí"
    print(
        f"chuỗi {name}: {' → '.join(legs.NAMES[s] for s in plan.stages)}, "
        f"lặp {plan.repeats}, {'model giả' if plan.fake else money}"
    )
    print(f"thư mục: {folder}", flush=True)
    with fake_model.serving(1) if args.fake_model else nullcontext():
        ended = relay.run(plan, out=lambda line: print(line, flush=True))
    print(
        "chuỗi đi hết bốn Workspace"
        if ended["stopped_at"] is None
        else f"chuỗi dừng ở {ended['stopped_at']}"
    )
    print()
    print(report.show(folder))
    return 0 if ended["stopped_at"] is None else 1


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    args = _parser().parse_args(argv)
    if args.command == "run":
        return _run(args)
    if args.command == "report":
        folder = relay.RUNS / args.run
        if not (folder / "run.json").is_file():
            raise SystemExit(f"error: no run {args.run} in {relay.RUNS}")
        print(report.show(folder))
        return 0
    for folder in sorted(relay.RUNS.glob("*/run.json"), reverse=True):
        head = json.loads(folder.read_text(encoding="utf-8"))
        where = (
            "hết chuỗi"
            if head.get("ended") and not head.get("stopped_at")
            else (f"dừng ở {head['stopped_at']}" if head.get("stopped_at") else "chưa xong")
        )
        print(f"{folder.parent.name}  {head.get('model')}  {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
