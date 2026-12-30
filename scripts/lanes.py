"""Pick the tests a change can break, from the import graph of the workspace; stdlib only.

    python scripts/lanes.py plan   [--local | --base REF | --paths P... | --full] [--tier T]
    python scripts/lanes.py run    [same selection | --plan FILE] [-n N] [--trace] [-- pytest args]
    python scripts/lanes.py why    PATH...      which tests a change selects, and through what
    python scripts/lanes.py doctor              check the lane map against the repository
    python scripts/lanes.py gate   NEEDS_JSON   CI: every job succeeded or was skipped

Tiers: light (tests of the changed code), impact (everything that imports it), feature (impact of
the branch against a base, slow tests too), critical (everything).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import subprocess
import sys
import time
import tomllib
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "scripts" / "lanes.toml"
CACHE = ROOT / ".cache" / "lanes" / "parsed-6.json"  # a new name when the parse changes
SKIP_DIRS = {"__pycache__", "node_modules", "runs"}  # and every dot directory

# light and impact leave out what is slow, the second event loop and what needs a database
# server; no tier runs live tests (they need keys, and skip themselves without them anyway).
QUICK = "not slow and not second_loop and not db and not live"
FULL = "not live"
TIERS = {"light": QUICK, "impact": QUICK, "feature": FULL, "critical": FULL}
NO_TESTS_COLLECTED = 5
SERIAL_UP_TO = 3  # test files; starting xdist workers costs more than it saves below this


# --- configuration ------------------------------------------------------------------------------

_CONFIG: dict | None = None


def config() -> dict:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    return _CONFIG


def projects() -> dict[str, dict]:
    return config()["projects"]


def match(path: str, pattern: str) -> bool:
    """fnmatch, where `*` also crosses `/` and a leading `**/` also matches at the top."""
    if fnmatch.fnmatchcase(path, pattern):
        return True
    return pattern.startswith("**/") and fnmatch.fnmatchcase(path, pattern[3:])


def walk(base: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name != ".git":  # the pointer file of a git worktree
                yield Path(dirpath) / name


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def owner(path: str) -> str | None:
    for name, spec in projects().items():
        if path.startswith(spec["dir"] + "/"):
            return name
    return None


def dependents(project: str) -> set[str]:
    """The project and every project that depends on it (pyproject dependencies, transitively)."""
    needs: dict[str, set[str]] = {}
    for name, spec in projects().items():
        pyproject = ROOT / spec["dir"] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8")) if pyproject.is_file() else {}
        meta = data.get("project", {})
        requires = [*meta.get("dependencies", [])]
        for group in meta.get("optional-dependencies", {}).values():
            requires += group
        names = {
            r.split("[")[0].split(";")[0].split(">")[0].split("=")[0].split("<")[0].strip()
            for r in requires
        }
        needs[name] = names & set(projects())
    found, queue = {project}, [project]
    while queue:
        current = queue.pop()
        for name, wanted in needs.items():
            if current in wanted and name not in found:
                found.add(name)
                queue.append(name)
    return found


# --- the module graph ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Module:
    name: str  # import name; test-side modules are "<project>|tests.unit.test_x"
    path: str  # repository-relative, posix
    project: str
    kind: str  # "src", "test" (a test_*.py file) or "support" (any other .py under tests)
    package: bool  # an __init__.py

    @property
    def lane(self) -> str:
        folder = self.path.rsplit("/", 1)[0][len(projects()[self.project]["dir"]) + 1 :]
        return f"{self.project}:{folder}"


def discover() -> dict[str, Module]:
    modules: dict[str, Module] = {}
    for project, spec in projects().items():
        base = ROOT / spec["dir"]
        src, tests = base / spec.get("src", "src"), base / spec.get("tests", "tests")
        for path in walk(src) if src.is_dir() else ():
            if path.suffix == ".py" and not path.is_relative_to(tests):
                parts = path.relative_to(src).with_suffix("").parts
                package = parts[-1] == "__init__"
                name = ".".join(parts[:-1] if package else parts)
                if name:
                    modules[name] = Module(name, rel(path), project, "src", package)
        for folder in spec.get("code", []):  # imported by package path from the project folder
            for path in walk(base / folder):
                if path.suffix == ".py":
                    parts = path.relative_to(base).with_suffix("").parts
                    package = parts[-1] == "__init__"
                    name = ".".join(parts[:-1] if package else parts)
                    modules[name] = Module(name, rel(path), project, "src", package)
        for path in walk(tests) if tests.is_dir() else ():
            if path.suffix == ".py":
                parts = path.relative_to(base).with_suffix("").parts
                package = parts[-1] == "__init__"
                name = f"{project}|" + ".".join(parts[:-1] if package else parts)
                kind = "test" if path.name.startswith("test_") else "support"
                modules[name] = Module(name, rel(path), project, kind, package)
    return modules


HTTP_METHODS = {
    "get",
    "post",
    "put",
    "patch",
    "delete",
    "head",
    "options",
    "api_route",
    "websocket",
}


def parse_http(tree: ast.AST) -> tuple[list[str], list[str]]:
    """Routes a module serves (``APIRouter(prefix=...)`` joined with ``@router.get("...")``),
    and the URL paths it names: string constants and f-strings that start with ``/``, with
    ``{}`` for each value put in."""
    prefixes, paths, named = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("APIRouter"):
            prefixes += [
                k.value.value
                for k in node.keywords
                if k.arg == "prefix"
                and isinstance(k.value, ast.Constant)
                and isinstance(k.value.value, str)
            ]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for d in node.decorator_list:
                if (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr in HTTP_METHODS
                    and d.args
                    and isinstance(d.args[0], ast.Constant)
                    and isinstance(d.args[0].value, str)
                ):
                    paths.append(d.args[0].value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            named.append(
                "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
            )
    routes = [p + r for p in prefixes or [""] for r in paths]
    # a path after a value (`f"{API}/projects/{id}"`) keeps the leading `{}`
    return routes, sorted({n for n in named if n.startswith(("/", "{}/")) and len(n) < 300})


def parse_imports(source: str | ast.AST) -> list[list]:
    """[module, names, level] per import, plus imports by literal name: importlib or
    importorskip with a constant or an f-string prefix (``["*"]``: every module below it) and
    ``pytest_plugins``."""
    found: list[list] = []
    for node in ast.walk(ast.parse(source) if isinstance(source, str) else source):
        if isinstance(node, ast.Import):
            found += [[alias.name, [], 0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append([node.module or "", [a.name for a in node.names], node.level])
        elif (
            isinstance(node, ast.Call)
            and node.args
            and (
                ast.unparse(node.func).endswith(("import_module", "importorskip"))
                or ast.unparse(node.func) == "__import__"
            )
        ):
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                found.append([arg.value, [], 0])
            elif isinstance(arg, ast.JoinedStr) and isinstance(arg.values[0], ast.Constant):
                head = str(arg.values[0].value)
                if head.endswith("."):
                    found.append([head[:-1], ["*"], 0])
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytest_plugins" for t in node.targets
        ):
            items = (
                node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            )
            found += [[v.value, [], 0] for v in items if isinstance(v, ast.Constant)]
    return found


def parsed(modules: dict[str, Module]) -> dict[str, list]:
    """[imports, routes, paths] per module, cached by file size and mtime: parsing everything
    takes seconds."""
    try:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    fresh: dict[str, list] = {}
    out: dict[str, list] = {}
    for module in modules.values():
        stat = (ROOT / module.path).stat()
        key = [stat.st_size, stat.st_mtime_ns]
        hit = cache.get(module.path)
        if hit and hit[0] == key:
            found = hit[1]
        else:
            try:
                tree = ast.parse((ROOT / module.path).read_text(encoding="utf-8"))
                found = [parse_imports(tree), *parse_http(tree)]
            except (SyntaxError, UnicodeDecodeError):
                found = [[], [], []]  # a broken file fails its own tests
        fresh[module.path] = [key, found]
        out[module.name] = found
    if fresh != cache:
        try:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(fresh), encoding="utf-8")
        except OSError:
            pass  # the cache only saves time
    return out


@dataclass
class Graph:
    modules: dict[str, Module]
    by_path: dict[str, Module] = field(default_factory=dict)
    importers: dict[str, set[str]] = field(default_factory=dict)  # module -> who imports it
    names: dict[str, set[str]] = field(default_factory=dict)  # module -> absolute names imported
    # (project, area) -> test-side modules that name a URL path the area serves
    callers: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    @classmethod
    def build(cls) -> Graph:
        modules = discover()
        graph = cls(modules, by_path={m.path: m for m in modules.values()})
        everything = parsed(modules)
        for name, (found, _, _) in everything.items():
            pairs = graph.absolute(modules[name], found)
            graph.names[name] = {f"{m}.{n}" for m, ns in pairs for n in ns} | {m for m, _ in pairs}
            for target in graph.resolve(pairs) - {name}:
                graph.importers.setdefault(target, set()).add(name)
        for module in modules.values():  # pytest loads every conftest.py above a test file
            folder = module.name.rpartition(".")[0]
            while "|" in folder:
                conftest = f"{folder}.conftest"
                if conftest in modules and conftest != module.name:
                    graph.importers.setdefault(conftest, set()).add(module.name)
                folder = folder.rpartition(".")[0]
        graph.link_http(everything)
        return graph

    def link_http(self, everything: dict[str, list]) -> None:
        """Tests that call a project with roots over HTTP, by the URL paths they name."""
        routes: dict[str, list[tuple[str, list[str]]]] = {}  # first segment -> (area, segments)
        for name, (_, served, _) in everything.items():
            module = self.modules[name]
            if module.kind == "src" and projects()[module.project].get("roots") and "." in name:
                for route in served:
                    segments = route.strip("/").split("/")
                    routes.setdefault(segments[0], []).append((name.split(".")[1], segments))
        everyone = [route for group in routes.values() for route in group]
        for name, (_, _, named) in everything.items():
            module = self.modules[name]
            spec = projects()[module.project]
            if module.kind == "src" or not spec.get("roots"):
                continue
            for path in named:
                path = path.removeprefix(spec.get("http_prefix", ""))
                path = path.split("?")[0]
                segments = path.strip("/").split("/")
                near = routes.get(segments[0]) or (everyone if segments[0] == "{}" else [])
                for area in areas_serving(segments, near):
                    self.callers.setdefault((module.project, area), set()).add(name)

    def absolute(self, importer: Module, found: list[list]) -> list[tuple[str, list[str]]]:
        side, _, own = importer.name.rpartition("|")
        side = f"{side}|" if side else ""
        out = []
        for module, names, level in found:
            if level:
                parts = own.split(".")[: None if importer.package else -1]
                parts = parts[: len(parts) - level + 1]
                module = side + ".".join([*parts, module] if module else parts)
            elif side and (module == "tests" or module.startswith("tests.")):
                module = side + module  # each project has its own `tests` package
            elif side:  # pytest puts a test's folder on sys.path: `import agent_support`
                folder = own if importer.package else own.rpartition(".")[0]
                if f"{side}{folder}.{module.split('.')[0]}" in self.modules:
                    module = f"{side}{folder}.{module}"
            out.append((module, names))
        return out

    def lookup(self, name: str) -> str | None:
        """The module `import name` loads: the name itself, or the module that defines it."""
        while name not in self.modules:
            head, dot, _ = name.rpartition(".")
            if not dot or head.endswith("|"):
                return None
            name = head
        return name

    def resolve(self, pairs: list[tuple[str, list[str]]]) -> set[str]:
        targets: set[str] = set()
        for module, names in pairs:
            if names == ["*"]:
                targets |= {m for m in self.modules if m.startswith(module + ".")}
            for candidate in [module, *(f"{module}.{n}" for n in names if n != "*")]:
                hit = self.lookup(candidate)
                while hit:  # importing a.b.c also runs a/__init__.py and a/b/__init__.py
                    targets.add(hit)
                    head, dot, _ = hit.rpartition(".")
                    hit = head if dot and head in self.modules else None
        return targets

    def importers_by_name(self, name: str) -> set[str]:
        """Modules that still import ``name`` or something below it: a deleted module's users."""
        return {
            m
            for m, ns in self.names.items()
            if any(n == name or n.startswith(name + ".") for n in ns)
        }

    def reach(self, seeds: set[str], through: Callable[[Module], bool]) -> dict[str, str | None]:
        """Every module that imports a seed, directly or through modules ``through`` accepts;
        each mapped to the module it imports on the way (for ``why``)."""
        came: dict[str, str | None] = dict.fromkeys(seeds)
        queue = deque(sorted(seeds))
        while queue:
            current = queue.popleft()
            if current not in seeds and not through(self.modules[current]):
                continue
            for importer in sorted(self.importers.get(current, ())):
                if importer not in came:
                    came[importer] = current
                    queue.append(importer)
        return came


def roots() -> set[str]:
    return {r for spec in projects().values() for r in spec.get("roots", [])}


def not_a_root(module: Module) -> bool:
    return module.name not in roots()


def by_hand(module: Module) -> bool:
    """Light walks through re-exporting packages only: tests that import the code themselves."""
    return module.package


def by_helper(module: Module) -> bool:
    return module.kind != "src" or module.package


# --- selection ----------------------------------------------------------------------------------


def lanes_of(project: str) -> dict[str, list[str]]:
    """lane ("project:folder") -> its test files, relative to the project directory."""
    spec = projects()[project]
    base = ROOT / spec["dir"]
    tests = base / spec.get("tests", "tests")
    lanes: dict[str, list[str]] = {}
    for path in walk(tests) if tests.is_dir() else ():
        if path.suffix == ".py" and path.name.startswith("test_"):
            folder = path.parent.relative_to(base).as_posix()
            lanes.setdefault(f"{project}:{folder}", []).append(path.relative_to(base).as_posix())
    return lanes


def all_lanes() -> dict[str, list[str]]:
    return {lane: files for project in projects() for lane, files in lanes_of(project).items()}


@dataclass
class Selection:
    """What changed paths reach, before a tier narrows or widens it."""

    everything: str | None = None  # why every project runs
    projects: set[str] = field(default_factory=set)  # every test of these runs
    lanes: set[str] = field(default_factory=set)
    # changed modules, in groups that find their tests together: one module, the readers of a
    # changed data file, the importers of a deleted module
    seeds: set[frozenset[str]] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    touched: set[str] = field(default_factory=set)  # projects with a changed file of their own


def module_name(path: str, project: str) -> str:
    spec = projects()[project]
    inner = path[len(spec["dir"]) + 1 :].removesuffix(".py").removesuffix("/__init__")
    src = spec.get("src", "src")
    if src == "." and "/" not in inner:
        return inner
    if inner.startswith(src + "/"):
        return inner[len(src) + 1 :].replace("/", ".")
    return f"{project}|" + inner.replace("/", ".")


def loaders(graph: Graph, path: str) -> set[str]:
    """For a data file under src: the modules of the nearest folder that has any (its reader)."""
    folder = path.rsplit("/", 1)[0]
    while "/" in folder:
        near = {m.name for m in graph.modules.values() if m.path.rsplit("/", 1)[0] == folder}
        if near:
            return near
        folder = folder.rsplit("/", 1)[0]
    return set()


def select_owned(path: str, project: str, graph: Graph, sel: Selection) -> bool:
    """A path inside a project. False when the project does not account for it."""
    spec = projects()[project]
    inner = path[len(spec["dir"]) + 1 :]
    if any(match(inner, g) for g in ["pyproject.toml", *spec.get("shared", [])]):
        users = dependents(project)
        sel.projects |= users
        sel.notes.append(f"{path} is shared by {', '.join(sorted(users))}")
        return True
    src, tests = spec.get("src", "src"), spec.get("tests", "tests")
    in_tests = inner.startswith(tests + "/")
    in_code = any(inner.startswith(f"{folder}/") for folder in [src, *spec.get("code", [])])
    if not (in_tests or in_code or (src == "." and "/" not in inner)):
        return False
    if path in graph.by_path:
        sel.seeds.add(frozenset({graph.by_path[path].name}))
    elif path.endswith(".py"):  # deleted: what still imports it by name
        users = graph.importers_by_name(module_name(path, project))
        if users:
            sel.seeds.add(frozenset(users))
        if not users:  # a deleted conftest or helper is used without an import by name
            sel.projects |= {project} if in_tests else dependents(project)
            sel.notes.append(f"{path} was deleted and nothing imports it by name")
    elif in_tests:  # test data: the lanes in and below its folder
        folder = path.rsplit("/", 1)[0] + "/"
        below = {
            lane
            for lane, files in lanes_of(project).items()
            if any(f"{spec['dir']}/{f}".startswith(folder) for f in files)
        }
        sel.lanes |= below
        if not below:
            sel.projects.add(project)
            sel.notes.append(f"{path}: no test sits in or below its folder, so {project} runs")
    else:
        found = loaders(graph, path)
        if found:
            sel.seeds.add(frozenset(found))
        if not found:
            sel.projects |= dependents(project)
    return True


def lock_members(old: str, new: str) -> set[str] | None:
    """The workspace projects whose entries differ between two uv.lock texts. None when anything
    else differs (a third-party package, the lock's header) or a text is not a lock."""
    try:
        before, after = tomllib.loads(old), tomllib.loads(new)
        header = [{k: v for k, v in lock.items() if k != "package"} for lock in (before, after)]
        if header[0] != header[1]:
            return None
        entries: list[dict[str, list]] = [{}, {}]
        for lock, found in zip((before, after), entries, strict=True):
            for package in lock.get("package", []):
                found.setdefault(package["name"], []).append(package)
    except (tomllib.TOMLDecodeError, TypeError, KeyError, AttributeError):
        return None
    changed = {
        n for n in entries[0].keys() | entries[1].keys() if entries[0].get(n) != entries[1].get(n)
    }
    return None if changed - set(projects()) else changed


def lock_change(rev: str) -> set[str] | None:
    """``lock_members`` of uv.lock at ``rev`` and in the working tree; None when git cannot say."""
    try:
        old = git("show", f"{rev}:./uv.lock")
        new = (ROOT / "uv.lock").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, subprocess.CalledProcessError):
        return None
    return lock_members(old, new)


def select(paths: list[str], graph: Graph, lock_rev: str | None = None) -> Selection:
    """What ``paths`` reach. With ``lock_rev`` (the revision the paths changed from) a uv.lock
    change that touches only workspace projects selects those projects and their dependents;
    otherwise it selects everything."""
    cfg = config()
    sel = Selection()
    for raw in sorted(set(paths)):
        path = raw.replace("\\", "/").removeprefix("./")
        members = lock_change(lock_rev) if path == "uv.lock" and lock_rev else None
        if members is not None:
            users = set().union(*(dependents(m) for m in members))
            sel.projects |= users
            sel.notes.append(
                f"uv.lock changes only workspace projects: {', '.join(sorted(users)) or 'none'} run"
            )
            continue
        if any(match(path, g) for g in cfg["shared"]):
            sel.everything = f"shared by the workspace: {path}"
            return sel
        project = owner(path)
        sel.touched |= {project} if project else set()
        readers = [lanes for glob, lanes in cfg.get("data_deps", {}).items() if match(path, glob)]
        if readers:
            sel.lanes |= {lane for group in readers for lane in group}
            continue
        if project is not None and select_owned(path, project, graph, sel):
            continue
        if any(match(path, g) for g in cfg["ignore"]):
            continue
        sel.everything = f"unmapped path: {path}"
        return sel
    return sel


def behind_root(
    graph: Graph, reached: set[str], lanes: dict[str, list[str]]
) -> tuple[set[str], set[str]]:
    """Tests that call reached code over HTTP, through a root the graph does not walk, in a
    project with roots: lane tests/<kind>/<area> for src/<package>/<area> and the cross-area
    lanes (tests/unit, tests/e2e), and the test files that name a path the area serves
    (themselves or through a helper). Returns (lanes, test files)."""
    areas: dict[str, set[str]] = {}
    for name in reached:
        module = graph.modules[name]
        if module.kind == "src" and projects()[module.project].get("roots") and "." in name:
            areas.setdefault(module.project, set()).add(name.split(".")[1])
    out: set[str] = set()
    callers: set[str] = set()
    for project, found in areas.items():
        for lane in lanes:
            owner_, _, folder = lane.partition(":")
            parts = folder.split("/")
            if owner_ == project and (len(parts) < 3 or parts[2] in found):
                out.add(lane)
        for area in found:
            callers |= graph.callers.get((project, area), set())
    return out, test_files(graph, graph.reach(callers, by_helper))


def areas_serving(segments: list[str], routes: list[tuple[str, list[str]]]) -> set[str]:
    """Areas with a route that is this path, else with routes below it (a base path constant).
    A path that starts with an unknown value (`{}`, a prefix from elsewhere) may match at any
    place in a route, and then each of its words must be the route's word at that place."""
    unknown = segments[0] == "{}"
    words = segments[1:] if unknown else segments
    if all("{" in w or not w for w in words):
        return set()  # only values: any route would do

    def same(word: str, part: str) -> bool:
        if "{" in word:
            return True
        return word == part or ("{" in part and not unknown)

    exact, below = set(), set()
    for area, route in routes:
        for start in range(len(route) - len(words) + 1) if unknown else [0]:
            if len(words) <= len(route) - start and all(map(same, words, route[start:])):
                (exact if start + len(words) == len(route) else below).add(area)
    return exact or below


def test_files(graph: Graph, names) -> set[str]:
    return {graph.modules[m].path for m in names if graph.modules[m].kind == "test"}


def seed_tests(
    graph: Graph, group: set[str], tier: str, lanes: dict[str, list[str]], notes: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """Test files, lanes and whole projects that one group of changed modules selects."""
    first = graph.modules[min(group)]
    path = first.path + (f" (and {len(group) - 1} more)" if len(group) > 1 else "")
    if tier == "light":
        files = test_files(graph, graph.reach(group, by_hand))
        if files:
            return files, set(), set()
        files = test_files(graph, graph.reach(group, by_helper))
        if files:
            notes.append(
                f"{path}: no test imports it itself; tests that reach it through a helper run"
            )
            return files, set(), set()
        notes.append(f"{path}: no test imports it; its impact runs")
    impact = graph.reach(group, not_a_root)
    files = test_files(graph, impact)
    chosen, callers = behind_root(graph, set(impact), lanes)
    files |= callers
    if tier != "light":
        chosen |= {graph.modules[m].lane for m in impact if graph.modules[m].kind == "test"}
    if files or chosen:
        return files, chosen, set()
    project = first.project
    notes.append(f"{path}: no test reaches it; all of {project} and its dependents run")
    return set(), set(), dependents(project)


def plan_for(sel: Selection, tier: str, graph: Graph) -> dict:
    plan = {
        "tier": tier,
        "marks": TIERS[tier],
        "reason": "",
        "notes": list(sel.notes),
        "projects": {},
    }
    if tier == "critical" or sel.everything:
        plan["reason"] = sel.everything or "the critical tier runs everything"
        plan["projects"] = {p: {"all": True, "files": []} for p in projects()}
        return plan
    lanes = all_lanes()
    files: set[str] = set()
    chosen = set(sel.lanes)
    whole = set(sel.projects)
    for group in sorted(sel.seeds, key=sorted):  # each finds its own tests, or widens alone
        found, lanes_found, projects_found = seed_tests(
            graph, set(group), tier, lanes, plan["notes"]
        )
        files |= found
        chosen |= lanes_found
        whole |= projects_found
    picked: dict[str, set[str]] = {}
    for lane in chosen:
        picked.setdefault(lane.partition(":")[0], set()).update(lanes.get(lane, []))
    for path in files:
        project = owner(path)
        picked.setdefault(project, set()).add(path[len(projects()[project]["dir"]) + 1 :])
    for project in sorted(whole | set(picked)):
        if projects()[project].get("own_changes_only") and project not in sel.touched:
            plan["notes"].append(f"{project} waits for a change of its own or the critical tier")
            continue
        every = {f for lane, fs in lanes.items() if lane.startswith(project + ":") for f in fs}
        some = picked.get(project, set())
        full = project in whole or some >= every
        plan["projects"][project] = {"all": full, "files": [] if full else sorted(some)}
    count = sum(len(e["files"]) for e in plan["projects"].values())
    alls = [p for p, e in plan["projects"].items() if e["all"]]
    plan["reason"] = f"{len(set().union(*sel.seeds))} changed module(s): {count} test file(s)" + (
        f", all of {', '.join(alls)}" if alls else ""
    )
    return plan


# --- git ----------------------------------------------------------------------------------------


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotepath=off", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
    ).stdout


def merge_base(base: str) -> str:
    found = git("merge-base", "--end-of-options", base, "HEAD").strip()
    if not found:
        raise ValueError("git returned no merge base")
    return found


def changed_paths(base: str | None = None) -> list[str]:
    """Staged, unstaged and untracked changes (renames as delete plus add), and with ``base`` the
    whole branch since its merge base; relative to ROOT, whatever the current directory."""
    commands = [
        ("diff", "--name-only", "--no-renames", "-z", "HEAD", "--"),
        ("ls-files", "--full-name", "--others", "--exclude-standard", "-z", "--", ":/"),
    ]
    if base is not None:
        commands.append(
            ("diff", "--name-only", "--no-renames", "-z", merge_base(base), "HEAD", "--")
        )
    top = Path(git("rev-parse", "--show-toplevel").strip()).resolve()
    prefix = "" if top == ROOT else ROOT.relative_to(top).as_posix() + "/"
    found = {p for command in commands for p in git(*command).split("\0") if p}
    return sorted(p[len(prefix) :] for p in found if p.startswith(prefix))


# --- running ------------------------------------------------------------------------------------


def validate(plan: object) -> dict:
    if not isinstance(plan, dict) or plan.get("tier") not in TIERS:
        raise ValueError("invalid plan: unknown tier")
    if plan.get("marks") != TIERS[plan["tier"]]:
        raise ValueError("invalid plan: its markers are not its tier's")
    entries = plan.get("projects")
    if not isinstance(entries, dict) or set(entries) - set(projects()):
        raise ValueError("invalid plan: unknown project")
    for entry in entries.values():
        if type(entry.get("all")) is not bool or not isinstance(entry.get("files"), list):
            raise ValueError("invalid plan: bad project entry")
    return plan


def command(
    project: str, files: list[str], plan: dict, workers: str, extra: list[str]
) -> list[str]:
    spec = projects()[project]
    package = ["--package", project] if spec.get("package", True) else []
    parallel = ["-p", "no:xdist"] if workers == "0" else ["-n", workers]
    if spec.get("standalone"):  # its own environment holds no pytest, and starts slowly: one worker
        package, parallel = ["--locked", "--with", "pytest>=8,<9"], ["-p", "no:xdist"]
    return [
        "uv",
        "run",
        *package,
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        *parallel,
        "-m",
        plan["marks"],
        *extra,
        # Test files, never options: a saved plan's names reach pytest as paths only.
        *(["--", *files] if files else []),
    ]


def ci_jobs(plan: dict) -> list[dict]:
    """One CI job per project; a whole project with `shards` is split across that many jobs."""
    out = []
    for project, entry in plan["projects"].items():
        spec = projects()[project]
        job = {"project": project, "dir": spec["dir"]}
        shards = spec.get("shards", 1) if entry["all"] else 1
        if shards == 1:
            out.append(job)
            continue
        out += [job | {"shard": n, "shards": shards} for n in range(1, shards + 1)]
    return out


def jobs(files: list[str], workers: str | None) -> str:
    """xdist workers: as asked, else none for a handful of files, else $N (default 4)."""
    if workers is not None:
        return workers
    return "0" if 0 < len(files) <= SERIAL_UP_TO else os.environ.get("N", "4")


def run(
    plan: dict,
    workers: str | None = None,
    extra: list[str] = (),
    only: str | None = None,
    trace: Path | None = None,
) -> int:
    plan = validate(plan)
    chosen = {p: e for p, e in plan["projects"].items() if only in (None, p)}
    if not chosen:
        print("No test can be affected by these changes; pytest not started.")
        return 0
    env = dict(os.environ)
    if trace:  # this file is the pytest plugin that records the files tests open
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(ROOT / "scripts"), env.get("PYTHONPATH")])
        )
        env["LANES_TRACE"] = str(trace)
        extra = ["-p", "lanes", *extra]
    results = []
    for project, entry in chosen.items():
        base = ROOT / projects()[project]["dir"]
        files = entry["files"]
        if any(not (base / f).exists() for f in files):  # a saved plan outlived a file
            print(f"{project}: a selected file is gone; running all of its tests")
            files = []
        what = "all tests" if not files else f"{len(files)} file(s)"
        print(f"\n=== {project}: {what}, -m '{plan['marks']}'", flush=True)
        started = time.monotonic()
        code = subprocess.run(
            command(project, files, plan, jobs(files, workers), list(extra)),
            cwd=base,
            env=env,
            check=False,
        ).returncode
        if code == NO_TESTS_COLLECTED and plan["marks"] == QUICK:
            print(
                f"{project}: every selected test is left out by the markers; a wider tier runs them"
            )
            code = 0
        results.append((project, what, code, time.monotonic() - started))
    print()
    for project, what, code, seconds in results:
        print(f"{'ok  ' if code == 0 else 'FAIL'} {project:26} {what:14} {seconds:6.1f}s")
    if trace:
        code = check_trace(trace)
        results.append(("trace", "", code, 0.0))
    return 0 if all(r[2] == 0 for r in results) else 1


def gate_passes(needs: object) -> bool:
    return (
        isinstance(needs, dict)
        and bool(needs)
        and all(
            isinstance(job, dict) and job.get("result") in {"success", "skipped"}
            for job in needs.values()
        )
    )


# --- tracing: the files tests read at run time --------------------------------------------------
# Loaded by pytest as a plugin (`-p lanes` with scripts/ on the path, LANES_TRACE set): records,
# per test file, the files of the repository it opens that the import graph does not cover.


_current: list[str] = []
_opened: dict[str, set[str]] = {}


def _covered(path: str) -> bool:
    project = owner(path)
    if project is None:
        return False
    spec = projects()[project]
    inner = path[len(spec["dir"]) + 1 :]
    return inner.endswith(".py") or inner.startswith(
        (spec.get("src", "src") + "/", spec.get("tests", "tests") + "/")
    )


def _audit(event: str, args: tuple) -> None:
    if event != "open" or not _current or not isinstance(args[0], str | Path):
        return
    try:
        path = Path(args[0]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            return
        name = rel(path)
        if not any(part.startswith(".") for part in name.split("/")) and not _covered(name):
            _opened.setdefault(name, set()).add(_current[-1])
    except Exception:  # noqa: BLE001 - raised here, it would fail the test's own `open`
        return


def pytest_configure(config) -> None:
    if os.environ.get("LANES_TRACE"):
        projects()  # read lanes.toml now, not from inside the hook, where its `open` re-enters it
        sys.addaudithook(_audit)


def pytest_runtest_setup(item) -> None:
    _current[:] = [rel(Path(str(item.path)).resolve())]


def pytest_runtest_teardown(item) -> None:
    _current.clear()


def pytest_unconfigure(config) -> None:
    target = os.environ.get("LANES_TRACE")
    if not target or not _opened:
        return
    path = Path(target).with_name(f"{Path(target).stem}-{os.getpid()}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: sorted(v) for k, v in _opened.items()}), encoding="utf-8")


def check_trace(trace: Path) -> int:
    """Every file a test opened must select that test when it changes."""
    opened: dict[str, set[str]] = {}
    for part in trace.parent.glob(f"{trace.stem}-*.json"):
        for path, readers in json.loads(part.read_text(encoding="utf-8")).items():
            opened.setdefault(path, set()).update(readers)
    graph = Graph.build()
    problems = []
    for path, readers in sorted(opened.items()):
        plan = plan_for(select([path], graph), "impact", graph)
        for reader in sorted(readers):
            project = owner(reader)
            entry = plan["projects"].get(project)
            inner = reader[len(projects()[project]["dir"]) + 1 :]
            if not entry or not (entry["all"] or inner in entry["files"]):
                problems.append(
                    f"{reader} reads {path}, but a change to it does not select the "
                    "test: add it to [data_deps] in scripts/lanes.toml"
                )
    for line in problems:
        print("problem:", line)
    print(
        f"trace: {len(opened)} file(s) read by tests outside the import graph; "
        f"{len(problems)} problem(s)"
    )
    return 1 if problems else 0


# --- explaining and checking --------------------------------------------------------------------


def why(paths: list[str], graph: Graph) -> None:
    for raw in paths:
        path = raw.replace("\\", "/")
        sel = select([path], graph)
        plan = plan_for(sel, "impact", graph)
        if sel.everything or not sel.seeds:
            print(f"{path}: {plan['reason']}" + "".join(f"\n  note: {n}" for n in plan["notes"]))
            continue
        seeds = set().union(*sel.seeds)
        came = graph.reach(seeds, not_a_root)
        light = graph.reach(seeds, by_hand)
        tests = sorted(m for m in came if graph.modules[m].kind == "test")
        print(
            f"{path}: {len(tests)} test file(s) import it, {sum(t in light for t in tests)} "
            f"themselves; impact: {plan['reason']}"
        )
        for name in tests:
            chain, current = [], name
            while current is not None:
                chain.append(graph.modules[current].path)
                current = came[current]
            print(f"  {'light ' if name in light else 'impact'} " + " <- ".join(reversed(chain)))


def doctor() -> int:
    problems = []
    workspace = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"][
        "workspace"
    ]
    dirs = {
        p.parent.relative_to(ROOT).as_posix()
        for m in workspace["members"]
        for p in ROOT.glob(f"{m}/pyproject.toml")
    } - set(workspace.get("exclude", []))
    known = {spec["dir"] for spec in projects().values()}
    problems += [f"workspace member {d} has no [projects] entry" for d in sorted(dirs - known)]
    lanes = all_lanes()
    files = [rel(p) for p in walk(ROOT)]
    for glob, wanted in config().get("data_deps", {}).items():
        if not any(match(f, glob) for f in files):
            problems.append(f"data_deps {glob!r} matches no file")
        problems += [f"data_deps {glob!r}: no lane {lane}" for lane in wanted if lane not in lanes]
    graph = Graph.build()
    problems += [f"root {r} is not a module" for r in sorted(roots()) if r not in graph.modules]
    unmapped = [
        f for f in files if (s := select([f], graph)).everything and "unmapped" in s.everything
    ]
    problems += [
        f"{f} selects everything: map it (a project, data_deps or ignore)" for f in unmapped
    ]
    for line in problems:
        print("problem:", line)
    print(
        f"{len(projects())} projects, {len(lanes)} lanes, {len(graph.modules)} modules; "
        f"{len(problems)} problem(s)"
    )
    return 1 if problems else 0


# --- command line -------------------------------------------------------------------------------


def selection(args: argparse.Namespace, graph: Graph) -> Selection:
    if args.full:
        return Selection(everything="asked for everything")
    if args.paths is not None:
        return select(args.paths, graph)
    try:
        paths = changed_paths(args.base)
        return select(paths, graph, merge_base(args.base) if args.base else "HEAD")
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        return Selection(everything=f"git diff unavailable ({type(error).__name__})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        how = p.add_mutually_exclusive_group()
        how.add_argument("--local", action="store_true", help="uncommitted work (the default)")
        how.add_argument(
            "--base",
            help="the branch since its merge base with BASE, plus uncommitted work",
        )
        how.add_argument(
            "--paths", nargs="*", help="these changed paths, relative to the repository"
        )
        how.add_argument("--full", action="store_true", help="everything")
        p.add_argument("--tier", choices=TIERS, help="light, impact (default), feature or critical")
        p.add_argument("--output", type=Path, help="also save the plan as JSON")
        p.add_argument("--github", action="store_true", help="write matrix=... to $GITHUB_OUTPUT")
        if name == "run":
            how.add_argument("--plan", type=Path, help="run a saved plan (it keeps its tier)")
            p.add_argument("--project", help="only this project of the plan (one CI job each)")
            p.add_argument(
                "-n",
                dest="workers",
                help="xdist workers (default: 0 for up to 3 files, else $N or 4)",
            )
            p.add_argument("--trace", action="store_true", help="check the files tests read")
    sub.add_parser("why").add_argument("paths", nargs="+")
    sub.add_parser("doctor")
    sub.add_parser("gate").add_argument("needs")
    args, extra = parser.parse_known_args(argv)
    extra = extra[1:] if extra[:1] == ["--"] else extra
    if extra and args.cmd != "run":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if args.cmd == "gate":
            return 0 if gate_passes(json.loads(args.needs)) else 1
        if args.cmd == "doctor":
            return doctor()
        if getattr(args, "plan", None) and args.tier:
            raise ValueError("a saved plan keeps its own tier; drop --tier")
        graph = Graph.build()
        if args.cmd == "why":
            why(args.paths, graph)
            return 0
        if getattr(args, "plan", None):
            plan = validate(json.loads(args.plan.read_text(encoding="utf-8")))
        else:
            plan = plan_for(selection(args, graph), args.tier or "impact", graph)
        if args.output:
            args.output.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
        if args.github:
            matrix = ci_jobs(plan)
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
                out.write(f"matrix={json.dumps(matrix)}\nany={str(bool(matrix)).lower()}\n")
        if args.cmd == "plan":
            print(json.dumps(plan, indent=1))
            return 0
        summary = {p: "all" if e["all"] else len(e["files"]) for p, e in plan["projects"].items()}
        print(f"[{plan['tier']}] {plan['reason']} {summary}")
        for note in plan["notes"]:
            print("  note:", note)
        trace = ROOT / ".cache" / "lanes" / "trace" / "opened.json" if args.trace else None
        if trace:
            for old in trace.parent.glob("opened-*.json"):
                old.unlink()
        return run(plan, args.workers, extra, args.project, trace)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"lanes: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
