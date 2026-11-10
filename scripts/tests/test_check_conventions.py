"""Workflows, Taskfiles, Dockerfiles and ignore files follow one shared pattern."""

import check_conventions as check

PINNED = "python:3.12-slim@sha256:" + "a" * 64
UV = "ghcr.io/astral-sh/uv:0.11.8@sha256:" + "b" * 64


def test_the_repository_follows_the_pattern():
    assert check.main() == 0


def test_a_workflow_job_or_step_out_of_pattern_is_named():
    good = """
jobs:
  test:
    name: test (${{ matrix.project }})
    steps:
      - name: Check out
        uses: actions/checkout@v4
"""
    bad = """
jobs:
  test:
    name: Tests / ${{ matrix.project }}
    steps:
      - uses: actions/checkout@0123456789abcdef
"""
    assert check.workflow_problems("ci.yml", good) == []
    assert check.workflow_problems("ci.yml", bad) == [
        "ci.yml: job test needs a lowercase name, a matrix value in ( )",
        "ci.yml: step 1 of job test has no name",
        "ci.yml: actions/checkout@0123456789abcdef is not an action at its major tag (@vN)",
    ]


def test_a_task_needs_a_lowercase_name_and_a_capitalised_desc():
    good = "tasks:\n  test:light:\n    desc: Quick tests\n    cmds: [echo]\n"
    bad = "tasks:\n  Test_All:\n    desc: every test\n  plain:\n    cmds: [echo]\n"
    assert check.taskfile_problems("Taskfile.yml", good) == []
    assert check.taskfile_problems("Taskfile.yml", bad) == [
        "Taskfile.yml: task Test_All needs a lowercase name (group:name)",
        "Taskfile.yml: task Test_All needs a desc that starts with a capital",
        "Taskfile.yml: task plain needs a desc that starts with a capital",
    ]


def test_a_dockerfile_pins_its_bases_and_ends_as_a_user_that_is_not_root():
    good = f"FROM {PINNED} AS builder\nRUN true\nFROM builder AS runtime\nUSER app\n"
    assert check.dockerfile_problems("x/Dockerfile", good) == []
    bad = "FROM python:3.12-slim AS builder\nUSER app\nFROM debian:bookworm-slim\nRUN true\n"
    assert check.dockerfile_problems("x/Dockerfile", bad) == [
        "x/Dockerfile: base image python:3.12-slim is not pinned by digest",
        "x/Dockerfile: base image debian:bookworm-slim is not pinned by digest",
        "x/Dockerfile: the last stage runs as root; add a USER that is not root",
    ]
    assert check.dockerfile_problems("y/Dockerfile", f"FROM {PINNED}\nUSER root\n")


def test_every_dockerfile_copies_uv_from_one_pinned_image():
    same = {"a": f"COPY --from={UV} /uv /bin/", "b": f"COPY --from={UV} /uv /bin/"}
    assert check.uv_problems(same) == []
    drift = {
        "a": f"COPY --from={UV} /uv /bin/",
        "b": "COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/",
    }
    found = check.uv_problems(drift)
    assert found[0] == "b: uv image ghcr.io/astral-sh/uv:0.9 is not pinned by digest"
    assert found[1].startswith("Dockerfiles copy uv from different images")


def test_an_ignore_file_without_a_required_line_is_named():
    assert check.ignore_problems(
        ".gitignore", ".env\n.env.*\n*.env.local\n!.env.example\n", check.GIT_IGNORED
    ) == [".gitignore: add the line plans/"]
