"""Fail when the wheel of a workspace project leaves out a file its package holds.

The images install every service as a wheel (``uv sync --no-editable``). A prompt or sample file
that is missing from the wheel is missing at run time, while every test, run from the source
tree, still passes. This builds the wheel of each project whose package holds a file other than
Python code and compares the two. A wheel never carries tests or an env file.

    python scripts/check_wheels.py
"""

import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("tests/", ".github/")


def data_files() -> dict[Path, list[str]]:
    """Project directory -> the non-Python files of its package, relative to ``src``."""
    tracked = subprocess.run(
        ["git", "ls-files", "*/src/*"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    found: dict[Path, list[str]] = {}
    for name in tracked:
        project, _, inner = name.partition("/src/")
        if not name.endswith((".py", "py.typed")) and (ROOT / project / "pyproject.toml").is_file():
            found.setdefault(ROOT / project, []).append(inner)
    return found


def problems(project: Path, wanted: list[str], out: Path) -> list[str]:
    name = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "name"
    ]
    subprocess.run(
        ["uv", "build", "--package", name, "--wheel", "--out-dir", str(out / name)],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    [wheel] = (out / name).glob("*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    bad = [n for n in names if n.startswith(FORBIDDEN) or n.rsplit("/", 1)[-1].startswith(".env")]
    return [f"{name}: {n} is missing from the wheel" for n in wanted if n not in names] + [
        f"{name}: {n} must not be in the wheel" for n in bad
    ]


def main() -> int:
    found = []
    with tempfile.TemporaryDirectory() as out:
        for project, wanted in sorted(data_files().items()):
            found += problems(project, wanted, Path(out))
            print(f"{project.relative_to(ROOT).as_posix()}: {len(wanted)} data files checked")
    for line in found:
        print("problem:", line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
