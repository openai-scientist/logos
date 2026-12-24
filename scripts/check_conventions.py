"""Fail when a workflow, a Taskfile, a Dockerfile or an ignore file leaves the one shared pattern.

The patterns:

- a workflow job has a lowercase name, a matrix value in parentheses (``test (<project>)``);
  every step has a name; an action is used at its major tag (``actions/checkout@v4``);
- a Taskfile task has a lowercase name (``group:name``) and a ``desc`` that starts with a capital;
- a Dockerfile pins every base image by digest, copies uv from the one pinned uv image all
  Dockerfiles share, and its last stage runs as a user that is not root;
- ``.dockerignore`` keeps env files, ``.git`` and ``plans`` out of every image, and ``.gitignore``
  keeps env files and ``plans/`` out of git.

    uv run python scripts/check_conventions.py
"""

import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPRESSION = re.compile(r"\$\{\{.*?\}\}")
JOB_NAME = re.compile(r"[a-z][a-z-]*( \(\))?")
ACTION = re.compile(r"[\w.-]+/[\w.-]+@v\d+")
TASK_NAME = re.compile(r"[a-z][a-z0-9-]*(:[a-z0-9-]+)?")
FROM = re.compile(r"^FROM\s+(\S+)(?:\s+AS\s+(\S+))?", re.IGNORECASE | re.MULTILINE)
UV_COPY = re.compile(r"COPY --from=(ghcr\.io/astral-sh/uv\S*)")
USER = re.compile(r"^USER\s+(\S+)", re.MULTILINE)
DOCKER_IGNORED = ("**/.env", "**/.env.*", "**/*.env.local", "!**/.env.example", ".git", "plans")
GIT_IGNORED = (".env", ".env.*", "*.env.local", "!.env.example", "plans/")
# Images that may run as root, each with its reason.
ROOT_USER = {
    "deploy/backup/Dockerfile": "reads the Platform's file volume; no restore drill has run it as "
    "another user yet",
    "deploy/postgres/Dockerfile": "the official entrypoint prepares the data folder as root, then "
    "runs the server as postgres",
    "services/papers/Dockerfile": "its model volume was written by root; another user could not add "
    "a model to it",
}


def tracked(*patterns: str) -> list[Path]:
    names = subprocess.run(
        ["git", "ls-files", *patterns], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [ROOT / n for n in names]


def workflow_problems(name: str, text: str) -> list[str]:
    found = []
    for job_id, job in (yaml.safe_load(text).get("jobs") or {}).items():
        label = job.get("name")
        if not label or not JOB_NAME.fullmatch(EXPRESSION.sub("", label)):
            found.append(f"{name}: job {job_id} needs a lowercase name, a matrix value in ( )")
        for i, step in enumerate(job.get("steps") or [], 1):
            if not step.get("name"):
                found.append(f"{name}: step {i} of job {job_id} has no name")
            if "uses" in step and not ACTION.fullmatch(step["uses"]):
                found.append(f"{name}: {step['uses']} is not an action at its major tag (@vN)")
    return found


def taskfile_problems(name: str, text: str) -> list[str]:
    found = []
    for task, body in (yaml.safe_load(text).get("tasks") or {}).items():
        if not TASK_NAME.fullmatch(task):
            found.append(f"{name}: task {task} needs a lowercase name (group:name)")
        desc = body.get("desc", "") if isinstance(body, dict) else ""
        if not desc or not desc[0].isupper():
            found.append(f"{name}: task {task} needs a desc that starts with a capital")
    return found


def dockerfile_problems(name: str, text: str) -> list[str]:
    found = []
    stages: set[str] = set()
    for image, alias in FROM.findall(text):
        if image not in stages and image != "scratch" and "@sha256:" not in image:
            found.append(f"{name}: base image {image} is not pinned by digest")
        stages.add(alias)
    users = USER.findall(text.rsplit("\nFROM ", 1)[-1])
    if name not in ROOT_USER and (not users or users[-1].split(":")[0] in ("root", "0")):
        found.append(f"{name}: the last stage runs as root; add a USER that is not root")
    return found


def uv_problems(texts: dict[str, str]) -> list[str]:
    refs = {name: ref for name, text in texts.items() for ref in UV_COPY.findall(text)}
    found = [
        f"{n}: uv image {r} is not pinned by digest" for n, r in refs.items() if "@sha256:" not in r
    ]
    if len(set(refs.values())) > 1:
        found.append(
            "Dockerfiles copy uv from different images: " + ", ".join(sorted(set(refs.values())))
        )
    return found


def ignore_problems(name: str, text: str, wanted: tuple[str, ...]) -> list[str]:
    lines = {line.strip() for line in text.splitlines()}
    return [f"{name}: add the line {w}" for w in wanted if w not in lines]


def main() -> int:
    found: list[str] = []
    read = {p: p.read_text(encoding="utf-8") for p in tracked(".github/workflows/*.yml")}
    for path, text in read.items():
        found += workflow_problems(path.relative_to(ROOT).as_posix(), text)
    for path in tracked("Taskfile.yml", "*/Taskfile.yml"):
        found += taskfile_problems(
            path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
        )
    dockerfiles = {
        p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
        for p in tracked("*Dockerfile")
    }
    for name, text in dockerfiles.items():
        found += dockerfile_problems(name, text)
    found += uv_problems(dockerfiles)
    found += ignore_problems(
        ".dockerignore", (ROOT / ".dockerignore").read_text(encoding="utf-8"), DOCKER_IGNORED
    )
    found += ignore_problems(
        ".gitignore", (ROOT / ".gitignore").read_text(encoding="utf-8"), GIT_IGNORED
    )
    for line in found:
        print("problem:", line)
    print(f"{len(read)} workflows, {len(dockerfiles)} Dockerfiles; {len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
