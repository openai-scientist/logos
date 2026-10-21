"""Compare resolved versions in the workspace uv.lock with each project's original uv.lock.

Usage: python scripts/lock_drift.py <project_dir>... (reads <project_dir>/uv.lock at tag import/<repo>)
Prints one line per package whose version differs, per project.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def versions(text: str) -> dict[str, str]:
    data = tomllib.loads(text)
    return {p["name"]: p.get("version", "?") for p in data.get("package", [])}


def main() -> int:
    new = versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
    for spec in sys.argv[1:]:
        prefix, tag = spec.split("=")
        old_text = subprocess.run(
            ["git", "show", f"{tag}:uv.lock"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        old = versions(old_text)
        diffs = [
            (name, ver, new.get(name, "absent"))
            for name, ver in sorted(old.items())
            if new.get(name, "absent") != ver and name in new
        ]
        dropped = sorted(n for n in old if n not in new)
        print(
            f"## {prefix} ({tag}): {len(diffs)} changed, {len(dropped)} not in workspace lock"
        )
        for name, a, b in diffs:
            print(f"- {name}: {a} -> {b}")
        if dropped:
            print(f"- not in workspace lock: {', '.join(dropped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
