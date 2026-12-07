"""``python -m logos_eval.value_bench build-dev|build-official|estimate|run|report|stages``
(``task bench:value -- ...``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from logos_eval.s1.key import BenchError
from logos_eval.value_bench import arms, run, sets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:value", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build-dev", "build-official", "estimate", "run", "report", "stages"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, default=sets.CACHE)
        if name == "estimate":
            command.add_argument("--arms", default="library,plain_agent,logos")
        if name == "run":
            command.add_argument("--arm", required=True, choices=list(arms.ARMS))
            command.add_argument("--set", default="dev", choices=["dev", "official"])
            command.add_argument("--repeats", type=int, default=run.REPEATS_OFFICIAL)
            command.add_argument("--approval", type=Path, default=run.APPROVAL)
            command.add_argument("--critic", default="on", choices=["on", "off"])
            command.add_argument("--skills", default="on", choices=["on", "off"])
        if name in ("report", "stages"):
            command.add_argument("--set", default="dev", choices=["dev", "official"])
    args = parser.parse_args(argv)
    try:
        if args.command.startswith("build-"):
            root, digest = sets.build(args.command.removeprefix("build-"), args.out)
            print(f"{root / 'sealed' / 'manifest.json'}\nsha256 {digest}")
        elif args.command == "estimate":
            chosen = {n: arms.ARMS[n] for n in args.arms.split(",")}
            print(json.dumps(run.estimate(chosen, args.out), indent=2))
        elif args.command == "run":
            arm, chosen = args.arm, None
            if args.critic == "off":
                if arm != "logos":
                    raise BenchError("--critic off is an option of the logos arm")
                arm, chosen = "logos_critic_off", arms.CRITIC_OFF
            if args.skills == "off":
                if arm != "logos":
                    raise BenchError("--skills off is an option of the logos arm alone")
                arm, chosen = "logos_skills_off", arms.SKILLS_OFF
            text, complete = run.run(args.set, arm, args.repeats, args.out, args.approval, chosen)
            print(text)
            return 0 if complete else 1
        elif args.command == "report":
            print(run.report(args.set, args.out))
        else:
            print(run.stages(args.set, args.out))
    except (BenchError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
