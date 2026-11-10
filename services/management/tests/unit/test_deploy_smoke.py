import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
FAKE_CURL = "services/management/tests/fakes/fake_curl.sh"


def _bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.fail("bash is needed to run deploy/smoke.sh")
    probe = subprocess.run(
        [bash, "-c", "test -f deploy/smoke.sh && echo found"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.stdout.strip() == "found", f"{bash} cannot see the repository: {probe.stderr}"
    return bash


def _smoke(**env: str) -> subprocess.CompletedProcess[str]:
    values = {
        **os.environ,
        "PUBLIC_URL": "https://api.example.com/",
        "PREVIOUS_IMAGE_TAG": "1111111111111111111111111111111111111111",
        "IMAGE_TAG": "2222222222222222222222222222222222222222",
        "DOKPLOY_API_KEY": "dokploy-secret-key-123",
        "SMOKE_DRY_RUN": "1",
        "SMOKE_CURL": f"bash {FAKE_CURL}",
        "SMOKE_SETTLE": "0",
        "SMOKE_INTERVAL": "1",
        "SMOKE_TIMEOUT": "1",
        **env,
    }
    return subprocess.run(
        [_bash(), "deploy/smoke.sh"],
        cwd=ROOT,
        env=values,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_a_failing_smoke_prints_the_rollback_to_the_previous_sha_and_exits_non_zero() -> None:
    result = _smoke(FAKE_READY="503")
    assert result.returncode == 1
    assert "ROLLBACK to previous SHA 1111111111111111111111111111111111111111" in result.stdout
    assert "dokploy-secret-key-123" not in result.stdout + result.stderr


def test_a_features_route_that_does_not_answer_fails_the_smoke() -> None:
    result = _smoke(FAKE_FEATURES="502")
    assert result.returncode == 1
    assert "ROLLBACK" in result.stdout


def test_a_passing_smoke_does_not_roll_back_and_exits_zero(tmp_path: Path) -> None:
    log = tmp_path / "urls.txt"
    result = _smoke(FAKE_LOG=log.as_posix())
    assert result.returncode == 0
    assert "ROLLBACK" not in result.stdout
    assert log.read_text().split() == [
        "https://api.example.com/api/v1/health/ready",
        "https://api.example.com/api/v1/system/features",
    ]


def test_a_failing_smoke_with_no_saved_tag_says_it_cannot_roll_back() -> None:
    result = _smoke(FAKE_READY="000", PREVIOUS_IMAGE_TAG="")
    assert result.returncode == 1
    assert "no rollback is possible" in result.stdout
    assert "ROLLBACK to" not in result.stdout


def test_the_script_has_lf_line_endings_and_valid_syntax() -> None:
    script = ROOT / "deploy" / "smoke.sh"
    assert b"\r" not in script.read_bytes()
    assert subprocess.run([_bash(), "-n", "deploy/smoke.sh"], cwd=ROOT, check=False).returncode == 0
