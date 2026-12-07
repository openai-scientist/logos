"""No unisolated path: without docker or the image every command is ``sandbox_unavailable``; only
the test-only local kernel runs outside a container, and only under pytest; only ``KernelHost``
calls docker in new code; ``logos_analysis.sandbox`` only re-exports ``logos_exec.sandbox``."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from kernels import parquet, people

from logos_exec import DockerKernel, KernelHost

ROOT = Path(__file__).resolve().parents[3]
#: Where code may call docker: the host's launcher and the bundle sandbox moved here.
DOCKER_CALLERS = {
    "packages/exec/src/logos_exec/host.py",
    "packages/exec/src/logos_exec/sandbox.py",
}


def _every_command(client) -> list[dict]:
    return [
        client.load("s1", "w1", "df", parquet(people())),
        client.exec("s1", "w1", "emit('n', 1)"),
        client.step("s1", "w1", "df", "df = df"),
        client.digest("s1", "w1", "df"),
        client.reset("s1", "w1"),
        client.replay("s1", [{"op": "reset", "workspace": "w1"}]),
    ]


def test_without_the_image_every_command_is_sandbox_unavailable(make_host):
    client, host = make_host(DockerKernel(image="logos-kernel:no-such-image-zz"))
    for found in _every_command(client):
        assert found["status"] == "sandbox_unavailable", found
    assert host._running == 0
    assert client.log("s1") == []


def test_without_docker_every_command_is_sandbox_unavailable(make_host, monkeypatch):
    monkeypatch.setenv("PATH", "")
    client, _ = make_host(DockerKernel())
    for found in _every_command(client):
        assert found["status"] == "sandbox_unavailable", found
        assert "docker" in found["detail"]


def test_an_unreachable_host_is_sandbox_unavailable():
    from logos_exec import KernelClient

    client = KernelClient("http://127.0.0.1:9", "key")
    assert client.exec("s1", "w1", "pass")["status"] == "sandbox_unavailable"


def test_a_wrong_service_key_is_refused(make_host):
    from kernels import UnsafeLocalKernel

    from logos_exec import KernelClient

    good, _ = make_host(UnsafeLocalKernel())
    bad = KernelClient(good.url, "not-the-key")
    found = bad.exec("s1", "w1", "pass")
    assert found["status"] == "sandbox_unavailable" and "401" in found["detail"]


def test_the_host_runs_only_isolated_kernels_and_the_local_one_only_under_pytest():
    class Local:
        def start(self, name):
            raise AssertionError("never started")

    with pytest.raises(TypeError):
        KernelHost(Local())
    script = (
        "from logos_exec import KernelHost\n"
        "class UnsafeLocalKernel:\n"
        "    def start(self, name): raise AssertionError\n"
        "try:\n"
        "    KernelHost(UnsafeLocalKernel())\n"
        "except TypeError:\n"
        "    print('refused')\n"
    )
    found = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120
    )
    assert found.stdout.strip() == "refused"
    source = ROOT / "packages/exec/src/logos_exec"
    for path in source.rglob("*.py"):
        assert "class UnsafeLocalKernel" not in path.read_text(encoding="utf-8")


def _calls_docker(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(isinstance(n, ast.Constant) and n.value == "docker" for n in ast.walk(tree))


def test_only_the_kernel_host_calls_docker_in_new_code():
    found = set()
    for top in ("packages", "stages", "services", "eval"):
        for path in (ROOT / top).rglob("*.py"):
            relative = path.relative_to(ROOT).as_posix()
            if (
                "/tests/" in relative
                or relative.startswith("services/runner/")
                or relative.startswith("services/explorer/")
                or "/.venv/" in relative
            ):
                continue
            if _calls_docker(path):
                found.add(relative)
    assert found == DOCKER_CALLERS
    host = ast.parse((ROOT / "packages/exec/src/logos_exec/host.py").read_text(encoding="utf-8"))
    callers = {
        node.name
        for node in ast.walk(host)
        if isinstance(node, ast.ClassDef)
        and any(isinstance(n, ast.Constant) and n.value == "docker" for n in ast.walk(node))
    }
    assert callers == {"DockerKernel"}  # the launcher only KernelHost holds


def test_the_analysis_sandbox_only_re_exports_the_exec_one():
    path = ROOT / "packages/analysis/src/logos_analysis/sandbox.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # the docstring
        if isinstance(node, ast.ImportFrom):
            assert node.module == "logos_exec.sandbox"
            continue
        assert isinstance(node, ast.Assign) and node.targets[0].id == "__all__"
