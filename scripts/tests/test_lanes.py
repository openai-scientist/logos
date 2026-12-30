"""The lane selector on a small workspace of its own: a library, and an app that uses it."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import lanes

CONFIG = """
shared = ["uv.lock", "pyproject.toml", "scripts/lanes.toml"]
ignore = ["*.md", "docs/**", "**/Dockerfile"]
[data_deps]
"docs/contract/**" = ["web:tests/unit/billing"]
[projects.core]
dir = "libs/core"
[projects.web]
dir = "apps/web"
roots = ["web.main"]
shared = ["alembic/**"]
code = ["scripts"]
http_prefix = "/api/v1"
"""

FILES = {
    "pyproject.toml": '[tool.uv.workspace]\nmembers = ["libs/*", "apps/*"]\n',
    "uv.lock": "",
    "README.md": "",
    "docs/contract/schema.json": "{}",
    "libs/core/pyproject.toml": '[project]\nname = "core"\n',
    "libs/core/src/core/__init__.py": "",
    "libs/core/src/core/money.py": "",
    "libs/core/src/core/clock.py": "",
    "libs/core/src/core/lonely.py": "",
    "libs/core/src/core/data/rates.json": "{}",
    "libs/core/tests/test_money.py": "from core.money import Money\n",
    "libs/core/tests/test_clock.py": "from core import clock\n",
    "libs/core/tests/fixtures/rows.json": "[]",
    "apps/web/pyproject.toml": '[project]\nname = "web"\ndependencies = ["core>=1"]\n',
    "apps/web/alembic/env.py": "",
    "apps/web/src/web/__init__.py": "",
    "apps/web/src/web/main.py": "from web.billing import api\nfrom web.accounts import router\n",
    "apps/web/src/web/accounts/__init__.py": "",
    "apps/web/src/web/accounts/router.py": (
        'router = APIRouter(prefix="/accounts")\n@router.get("/{uid}/name")\ndef name(uid): ...\n'
    ),
    "apps/web/scripts/export.py": "from core import clock\n",
    "apps/web/tests/support/accounts.py": 'ACCOUNTS = "/api/v1/accounts"\n',  # a base path
    "apps/web/tests/integration/reports/test_reports.py": (
        'API = "/api/v1"\nget(f"{API}/accounts/{uid}")\n'  # a constant put into the f-string
    ),
    "apps/web/tests/integration/misc/test_misc.py": 'get(f"{a}/{b}/other", "/tmp/name")\n',
    "apps/web/tests/e2e/test_flow.py": "from web.main import app\n",
    "apps/web/tests/integration/other/test_export.py": "from scripts.export import run\n",
    "libs/core/tests/core_support.py": "",
    "libs/core/tests/test_bare.py": "from core_support import thing\n",
    "apps/web/src/web/billing/__init__.py": "",
    "apps/web/src/web/billing/api.py": "from core.money import Money\nfrom . import service\n",
    "apps/web/src/web/billing/service.py": "from core import gone\n",
    "apps/web/src/web/billing/fmt.py": "",
    "apps/web/src/web/plugins.py": 'import importlib\nimportlib.import_module(f"web.billing.{name}")\n',
    "apps/web/tests/conftest.py": "",
    "apps/web/tests/unit/conftest.py": "",
    "apps/web/tests/helpers.py": "from web.billing import fmt\n",
    "apps/web/tests/unit/billing/test_service.py": "from web.billing.service import charge\n",
    "apps/web/tests/unit/billing/test_via_helper.py": "from tests.helpers import make\n",
    "apps/web/tests/unit/billing/rows.json": "[]",
    "apps/web/tests/integration/billing/test_api.py": "from web.main import app\n",
    "apps/web/tests/integration/other/test_other.py": (
        "from web.main import app\nfrom tests.support.accounts import login\n"
    ),
}

EVERY = {"core": {"all": True, "files": []}, "web": {"all": True, "files": []}}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    for name, text in {**FILES, "scripts/lanes.toml": CONFIG}.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(lanes, "ROOT", tmp_path)
    monkeypatch.setattr(lanes, "CONFIG", tmp_path / "scripts" / "lanes.toml")
    monkeypatch.setattr(lanes, "CACHE", tmp_path / ".cache" / "imports.json")
    monkeypatch.setattr(lanes, "_CONFIG", None)
    return tmp_path


def plan(*paths, tier="impact"):
    graph = lanes.Graph.build()
    return lanes.plan_for(lanes.select(list(paths), graph), tier, graph)


def picked(result):
    return {p: "all" if e["all"] else e["files"] for p, e in result["projects"].items()}


# --- selection ---------------------------------------------------------------------------------


def test_light_runs_the_tests_that_import_the_changed_module(ws):
    assert picked(plan("libs/core/src/core/money.py", tier="light")) == {
        "core": ["tests/test_money.py"]
    }


def test_impact_adds_whole_lanes_and_the_area_lanes_behind_a_root(ws):
    # web reaches core.money only through web.main (a root): its billing lanes run, `other` not.
    assert picked(plan("libs/core/src/core/money.py")) == {
        "core": "all",
        "web": [
            "tests/e2e/test_flow.py",
            "tests/integration/billing/test_api.py",
            "tests/unit/billing/test_service.py",
            "tests/unit/billing/test_via_helper.py",
        ],
    }


def test_light_falls_back_to_tests_that_reach_the_code_through_a_helper(ws):
    result = plan("apps/web/src/web/billing/fmt.py", tier="light")
    assert picked(result) == {"web": ["tests/unit/billing/test_via_helper.py"]}
    assert any("through a helper" in note for note in result["notes"])


def test_light_without_any_test_of_the_code_widens_to_impact(ws):
    result = plan("apps/web/src/web/billing/api.py", tier="light")  # reached only through a root
    assert picked(result) == {
        "web": [
            "tests/e2e/test_flow.py",
            "tests/integration/billing/test_api.py",
            "tests/unit/billing/test_service.py",
            "tests/unit/billing/test_via_helper.py",
        ]
    }
    assert any("impact runs" in note for note in result["notes"])


@pytest.mark.parametrize("tier", ["light", "impact"])
def test_a_change_no_test_reaches_runs_its_projects_even_beside_a_tested_one(ws, tier):
    result = plan("libs/core/src/core/lonely.py", "libs/core/src/core/clock.py", tier=tier)
    assert result["projects"] == EVERY  # web depends on core
    assert any("lonely.py: no test reaches it" in note for note in result["notes"])


def test_a_dynamic_import_by_name_is_an_edge(ws):
    assert "web.plugins" in lanes.Graph.build().importers["web.billing.fmt"]


@pytest.mark.parametrize("tier", list(lanes.TIERS))
def test_every_tier_runs_tests_for_a_source_change(ws, tier):
    result = plan("apps/web/src/web/billing/service.py", tier=tier)
    assert result["marks"] == lanes.TIERS[tier]
    assert (
        "tests/unit/billing/test_service.py" in result["projects"]["web"]["files"]
        or (result["projects"]["web"]["all"])
    )


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["uv.lock"], EVERY),
        (["scripts/lanes.toml"], EVERY),
        (["newdir/x.py"], EVERY),  # unmapped: silence never means skip
        (["libs/core/notes.txt"], EVERY),  # inside a project but outside src and tests
        (["README.md", "docs/guide.md", "Dockerfile", "apps/web/Dockerfile"], {}),
        (["libs/core/pyproject.toml"], EVERY),  # web depends on core
        (["apps/web/pyproject.toml"], {"web": {"all": True, "files": []}}),
        (["apps/web/alembic/env.py"], {"web": {"all": True, "files": []}}),
        (["apps/web/tests/conftest.py"], {"web": {"all": True, "files": []}}),
    ],
)
def test_wide_and_empty_selections(ws, paths, expected):
    assert plan(*paths)["projects"] == expected


def test_a_change_behind_the_root_runs_the_tests_that_call_its_routes(ws):
    # e2e is a cross-area lane; test_other uses the helper that names the accounts base path
    # (its lane neighbour test_export calls nothing);
    # test_reports names a route after an unknown prefix; test_misc names no route of it.
    assert picked(plan("apps/web/src/web/accounts/router.py")) == {
        "web": [
            "tests/e2e/test_flow.py",
            "tests/integration/other/test_other.py",
            "tests/integration/reports/test_reports.py",
        ]
    }


@pytest.mark.parametrize(
    ("path", "areas"),
    [
        ("accounts/{}/name", {"accounts"}),
        ("accounts", {"accounts"}),  # a base path: the routes below it
        ("{}/{}/name", {"accounts"}),  # after an unknown prefix, matched at any place
        ("{}/name", {"accounts"}),
        ("{}/{}", set()),  # only values
        ("{}/accounts/x/name", set()),  # words must be the route's words at that place
        ("tmp/name", set()),
    ],
)
def test_the_paths_a_route_serves(path, areas):
    routes = [("accounts", ["accounts", "{uid}", "name"]), ("billing", ["bills", "{id}"])]
    assert lanes.areas_serving(path.split("/"), routes) == areas


def test_a_bare_import_of_a_test_module_is_an_edge(ws):
    assert picked(plan("libs/core/tests/core_support.py", tier="light")) == {
        "core": ["tests/test_bare.py"]
    }


def test_a_code_folder_outside_src_is_in_the_graph(ws):
    assert picked(plan("apps/web/scripts/export.py", tier="light")) == {
        "web": ["tests/integration/other/test_export.py"]
    }


@pytest.mark.parametrize("path", ["libs/core/tests/conftest.py", "libs/core/tests/gone_helper.py"])
def test_a_deleted_test_module_nothing_imports_runs_its_project(ws, path):
    assert plan(path)["projects"] == {"core": {"all": True, "files": []}}


def test_a_conftest_selects_the_tests_below_it(ws):
    assert picked(plan("apps/web/tests/unit/conftest.py", tier="light")) == {
        "web": [
            "tests/unit/billing/test_service.py",
            "tests/unit/billing/test_via_helper.py",
        ]
    }


def test_a_file_tests_read_selects_its_declared_lane(ws):
    assert picked(plan("docs/contract/schema.json")) == {
        "web": [
            "tests/unit/billing/test_service.py",
            "tests/unit/billing/test_via_helper.py",
        ]
    }


def test_test_data_selects_the_lanes_in_and_below_its_folder(ws):
    assert picked(plan("apps/web/tests/unit/billing/rows.json"))["web"] == [
        "tests/unit/billing/test_service.py",
        "tests/unit/billing/test_via_helper.py",
    ]
    lonely = plan("libs/core/tests/fixtures/rows.json")  # no test below fixtures/
    assert picked(lonely) == {"core": "all"}


def test_data_under_src_selects_the_modules_of_its_nearest_code_folder(ws):
    assert picked(plan("libs/core/src/core/data/rates.json", tier="light")) == {
        "core": ["tests/test_clock.py", "tests/test_money.py"]
    }


def test_a_deleted_module_selects_what_still_imports_it(ws):
    assert picked(plan("libs/core/src/core/gone.py", tier="light")) == {
        "web": ["tests/unit/billing/test_service.py"]
    }
    assert plan("libs/core/src/core/never.py")["projects"] == EVERY  # nobody: core and web


def test_the_import_cache_sees_an_edited_file(ws):
    assert "core|tests.test_clock" not in lanes.Graph.build().importers.get("core.money", ())
    (ws / "libs/core/tests/test_clock.py").write_text("from core import clock, money\n")
    assert "core|tests.test_clock" in lanes.Graph.build().importers["core.money"]


def test_a_project_beside_the_product_runs_for_its_own_changes_only(ws, monkeypatch):
    monkeypatch.setitem(lanes.projects()["web"], "own_changes_only", True)
    assert set(plan("libs/core/src/core/money.py")["projects"]) == {"core"}
    assert "web" in plan("apps/web/src/web/billing/api.py")["projects"]
    assert "web" in plan("docs/guide.md", tier="critical")["projects"]


def test_critical_runs_everything_even_for_a_docs_change(ws):
    assert plan("README.md", tier="critical")["projects"] == EVERY


def test_why_prints_the_import_chain(ws, capsys):
    lanes.why(["libs/core/src/core/money.py"], lanes.Graph.build())
    out = capsys.readouterr().out
    assert "light  libs/core/src/core/money.py <- libs/core/tests/test_money.py" in out


def test_doctor_finds_unmapped_files_and_missing_lanes(ws, capsys):
    assert lanes.doctor() == 0
    (ws / "tools").mkdir()
    (ws / "tools" / "x.sh").write_text("")
    config = ws / "scripts" / "lanes.toml"
    config.write_text(CONFIG.replace("tests/unit/billing", "tests/unit/gone"), encoding="utf-8")
    lanes._CONFIG = None
    assert lanes.doctor() == 1
    out = capsys.readouterr().out
    assert "tools/x.sh selects everything" in out and "no lane web:tests/unit/gone" in out


def test_a_standalone_service_runs_whole_in_its_own_locked_environment(ws):
    config = ws / "scripts" / "lanes.toml"
    entry = '[projects.pdf]\ndir = "services/pdf"\nsrc = "."\ntests = "."\n'
    config.write_text(
        CONFIG + entry + 'shared = ["**"]\nstandalone = true\n', encoding="utf-8"
    )
    lanes._CONFIG = None
    (ws / "services/pdf").mkdir(parents=True)
    (ws / "services/pdf/app.py").write_text("")
    (ws / "services/pdf/test_app.py").write_text("import app\n")
    made = plan("services/pdf/app.py")
    assert picked(made) == {"pdf": "all"}
    ran = lanes.command("pdf", [], made, "auto", [])
    assert "--locked" in ran and "--package" not in ran and "-n" not in ran


def test_parse_imports_reads_literal_dynamic_and_plugin_imports():
    source = textwrap.dedent("""
        import a.b
        from . import c
        importlib.import_module("d.e")
        import_module(f"f.{x}")
        api = pytest.importorskip("i.j")
        pytest_plugins = ["g.h"]
    """)
    assert sorted(lanes.parse_imports(source)) == [
        ["", ["c"], 1],
        ["a.b", [], 0],
        ["d.e", [], 0],
        ["f", ["*"], 0],
        ["g.h", [], 0],
        ["i.j", [], 0],
    ]


# --- git ---------------------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_changes_come_from_git_staged_unstaged_deleted_renamed_and_untracked(ws):
    def sh(*args):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)

    sh("init", "-q", "-b", "main")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    sh("checkout", "-qb", "work")
    (ws / "README.md").write_text("committed on the branch")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "branch")
    (ws / "libs/core/src/core/money.py").write_text("x = 1\n")  # unstaged
    (ws / "libs/core/src/core/clock.py").write_text("y = 1\n")
    sh("add", "libs/core/src/core/clock.py")  # staged
    sh("rm", "-q", "apps/web/src/web/billing/fmt.py")  # deleted
    sh("mv", "apps/web/src/web/plugins.py", "apps/web/src/web/loader.py")  # renamed
    (ws / "apps/web/src/web/new.py").write_text("")  # untracked
    local = {
        "apps/web/src/web/billing/fmt.py",
        "apps/web/src/web/loader.py",
        "apps/web/src/web/new.py",
        "apps/web/src/web/plugins.py",
        "libs/core/src/core/clock.py",
        "libs/core/src/core/money.py",
    }
    assert set(lanes.changed_paths()) == local
    assert set(lanes.changed_paths("main")) == local | {"README.md"}


LOCK = """version = 1
requires-python = ">=3.12"

[[package]]
name = "core"
version = "0.1.0"
source = { editable = "libs/core" }

[[package]]
name = "web"
version = "0.1.0"
source = { editable = "apps/web" }
dependencies = [{ name = "core" }]

[[package]]
name = "httpx"
version = "0.27.0"
source = { registry = "https://pypi.org/simple" }
"""


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (  # a workspace project gains a dependency: it and its dependents
            'dependencies = [{ name = "core" }]',
            'dependencies = [{ name = "core" }, { name = "httpx" }]',
            {"web": "all"},
        ),
        (  # a library gains a dependency: the projects that depend on it run too
            'source = { editable = "libs/core" }',
            'source = { editable = "libs/core" }\ndependencies = [{ name = "httpx" }]',
            {"core": "all", "web": "all"},
        ),
        ('version = "0.27.0"', 'version = "0.28.0"', "every"),  # a third-party package
        ('requires-python = ">=3.12"', 'requires-python = ">=3.13"', "every"),  # the header
        ("[[package]]", "[[package", "every"),  # a lock that does not parse
    ],
)
def test_a_lock_change_selects_only_the_workspace_projects_it_touches(
    ws, capsys, old, new, expected
):
    def sh(*args):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)

    (ws / "uv.lock").write_text(LOCK)
    (ws / ".gitignore").write_text(".cache/\n")  # the selector's own import cache
    sh("init", "-q", "-b", "main")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    (ws / "uv.lock").write_text(LOCK.replace(old, new, 1))
    assert lanes.main(["plan", "--local"]) == 0
    result = json.loads(capsys.readouterr().out)
    if expected == "every":
        assert result["projects"] == EVERY and result["reason"].endswith(": uv.lock")
    else:
        assert picked(result) == expected


def test_without_git_everything_runs(ws, monkeypatch, capsys):
    def no_git(*args):
        raise OSError("git is not installed")

    monkeypatch.setattr(lanes, "git", no_git)
    assert lanes.main(["plan", "--local"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["projects"] == EVERY and "git diff unavailable" in result["reason"]


# --- running -----------------------------------------------------------------------------------


@pytest.fixture
def pytest_calls(monkeypatch):
    calls = []

    def fake_run(cmd, cwd, env, check):
        calls.append((Path(cwd).name, cmd))
        return subprocess.CompletedProcess(cmd, calls_code.pop(0) if calls_code else 0)

    calls_code: list[int] = []
    monkeypatch.delenv("N", raising=False)
    monkeypatch.setattr(lanes.subprocess, "run", fake_run)
    return calls, calls_code


def test_tier_markers_and_workers_reach_pytest(ws, pytest_calls):
    calls, _ = pytest_calls
    assert lanes.run(plan("libs/core/src/core/money.py", tier="light")) == 0
    assert lanes.run(plan("libs/core/src/core/money.py", tier="feature")) == 0
    light, core, web = (cmd for _, cmd in calls)
    assert light[:4] == ["uv", "run", "--package", "core"] and light[-1] == "tests/test_money.py"
    assert light[light.index("-m") + 1] == lanes.QUICK
    assert core[core.index("-m") + 1] == "not live"  # all of core
    assert core[-1] == "not live"
    # a handful of files runs in one process; a whole project on workers
    assert "no:xdist" in light and core[core.index("-n") + 1] == "4" and "-n" in web


def test_a_docs_only_plan_does_not_start_pytest(ws, pytest_calls, capsys):
    assert lanes.run(plan("README.md")) == 0
    assert pytest_calls[0] == [] and "pytest not started" in capsys.readouterr().out


def test_a_failing_project_fails_the_run(ws, pytest_calls):
    calls, codes = pytest_calls
    codes += [1, 0]
    assert lanes.run(plan("uv.lock")) == 1 and len(calls) == 2


@pytest.mark.parametrize(("tier", "code"), [("light", 0), ("impact", 0), ("feature", 1)])
def test_nothing_collected_passes_only_a_quick_tier(ws, pytest_calls, tier, code):
    pytest_calls[1].append(lanes.NO_TESTS_COLLECTED)
    assert lanes.run(plan("libs/core/src/core/clock.py", tier=tier)) == code


def test_a_saved_plan_runs_as_saved_and_its_gone_files_widen(ws, pytest_calls, tmp_path):
    calls, _ = pytest_calls
    saved = tmp_path / "plan.json"
    assert (
        lanes.main(["plan", "--paths", "libs/core/src/core/money.py", "--output", str(saved)]) == 0
    )
    assert lanes.main(["run", "--plan", str(saved), "--project", "web"]) == 0
    assert [c[0] for c in calls] == ["web"]
    os.remove(ws / "apps/web/tests/unit/billing/test_service.py")
    assert lanes.main(["run", "--plan", str(saved), "--project", "web"]) == 0
    assert calls[-1][1][-1] == lanes.TIERS["impact"]  # no file arguments: the whole project


@pytest.mark.parametrize(
    "change",
    [
        {"marks": "not live"},  # markers that are not the tier's
        {"tier": "nightly"},
        {"projects": {"unknown": {"all": True, "files": []}}},
        {"projects": {"core": {"all": "yes", "files": []}}},
    ],
)
def test_an_altered_saved_plan_is_refused(ws, pytest_calls, tmp_path, change):
    saved = tmp_path / "plan.json"
    saved.write_text(json.dumps({**plan("libs/core/src/core/money.py"), **change}))
    assert lanes.main(["run", "--plan", str(saved)]) == 1
    assert pytest_calls[0] == []


def test_a_saved_plan_refuses_a_tier(ws, pytest_calls, tmp_path):
    saved = tmp_path / "plan.json"
    saved.write_text(json.dumps(plan("libs/core/src/core/money.py")))
    assert lanes.main(["run", "--plan", str(saved), "--tier", "light"]) == 1
    assert pytest_calls[0] == []


def test_github_output_lists_the_projects_to_test(ws, tmp_path, monkeypatch, capsys):
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert lanes.main(["plan", "--paths", "README.md", "--github"]) == 0
    assert lanes.main(["plan", "--paths", "libs/core/src/core/clock.py", "--github"]) == 0
    first, second = out.read_text().split("matrix=")[1:]
    assert first.startswith("[]") and "any=false" in first
    assert json.loads(second.splitlines()[0]) == [
        {"project": "core", "dir": "libs/core"},
        {"project": "web", "dir": "apps/web"},  # scripts/export.py imports core.clock
    ]


def test_a_whole_project_with_shards_is_split_across_ci_jobs(ws):
    config = ws / "scripts" / "lanes.toml"
    config.write_text(
        CONFIG.replace('http_prefix = "/api/v1"', 'http_prefix = "/api/v1"\nshards = 2')
    )
    lanes._CONFIG = None
    graph = lanes.Graph.build()
    whole = lanes.plan_for(lanes.Selection(everything="asked"), "critical", graph)
    part = lanes.plan_for(
        lanes.select(["apps/web/src/web/accounts/router.py"], graph), "light", graph
    )
    web = {"project": "web", "dir": "apps/web"}
    assert lanes.ci_jobs(whole) == [
        {"project": "core", "dir": "libs/core"},
        web | {"shard": 1, "shards": 2},
        web | {"shard": 2, "shards": 2},
    ]
    assert web in lanes.ci_jobs(part)  # a few files need no split, and no shard runs empty


@pytest.mark.parametrize(
    ("needs", "passes"),
    [
        ({"a": {"result": "success"}, "b": {"result": "skipped"}}, True),
        ({"a": {"result": "success"}, "b": {"result": "failure"}}, False),
        ({"a": {"result": "cancelled"}}, False),
        ({}, False),
        ([], False),
    ],
)
def test_the_gate_passes_only_success_or_skipped(needs, passes):
    assert lanes.gate_passes(needs) is passes


# --- tracing ------------------------------------------------------------------------------------


def test_the_trace_plugin_records_a_file_a_test_reads_and_leaves_the_test_alone():
    # The plugin runs in a real pytest of the real repository: its `ROOT` is fixed by where it is.
    root = Path(lanes.__file__).resolve().parents[1]
    probe = root / ".cache" / "lanes" / "trace-probe"
    shutil.rmtree(probe, ignore_errors=True)
    probe.mkdir(parents=True)
    try:
        (probe / "test_probe.py").write_text(
            "from pathlib import Path\n\n"
            "def test_reads():\n"
            f"    assert Path({str(root / 'scripts' / 'lanes.toml')!r}).read_text()\n",
            encoding="utf-8",
        )
        target = probe / "opened.json"
        env = os.environ | {"PYTHONPATH": str(root / "scripts"), "LANES_TRACE": str(target)}
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "lanes",
                "-p",
                "no:cacheprovider",
                str(probe / "test_probe.py"),
            ],
            cwd=probe,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        (written,) = probe.glob("opened-*.json")
        assert json.loads(written.read_text(encoding="utf-8")) == {
            "scripts/lanes.toml": [".cache/lanes/trace-probe/test_probe.py"]
        }
    finally:
        shutil.rmtree(probe, ignore_errors=True)
