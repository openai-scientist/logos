"""sandboxd at its real ASGI boundary, and the runner's ``HttpSandbox`` against a server.

``POST /run`` runs nothing without the service key, beyond the body cap, or with a body that is
not the input tar. The last row is the positive control: a keyed tar within the cap reaches the
sandbox and gets its result back. A sandboxd that stays busy is ``sandbox_unavailable`` for the
runner, never an analysis failure."""

from __future__ import annotations

import io
import json
import tarfile

import httpx
import pytest
from logos_analysis.sandbox import Limits, SandboxError, inputs
from logos_contract.paths import SERVICE_KEY_HEADER

from logos_runner.sandboxd import BUSY_TRIES, HttpSandbox, SandboxdApp, SandboxdSettings

KEY = "test-sandboxd-key"
CAP = 16 * 1024
RESULT = {"estimate": None, "negative_control": None, "error": None}
PARAMS = json.dumps({"seconds": 10, "control": None}).encode()


class Recorder:
    """A sandbox that returns a fixed result and keeps the tars it ran to their end."""

    def __init__(self) -> None:
        self.runs: list[tuple[list[str], int]] = []

    def run_tar(self, chunks, seconds: float) -> dict:
        try:
            data = b"".join(chunks)
        except Exception:  # sandboxd gave up on the body: nothing ran
            return RESULT
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            names = tar.getnames()
            parquet = tar.extractfile("input.parquet").read()
        self.runs.append((names, len(parquet)))
        return RESULT


def body(parquet_bytes: int) -> bytes:
    return inputs("", b"x" * parquet_bytes, Limits(10))


def tar(members: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as out:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


async def chunks(data: bytes):
    """The body sent in pieces with no content-length, so only the streamed count can stop it."""
    for start in range(0, len(data), 512):
        yield data[start : start + 512]


def linked() -> bytes:
    """A tar whose params and frame are plain files and whose ``bundle.py`` is a symlink, as a tar
    that points out of the input folder would be."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as out:
        for name, data in (("params.json", PARAMS), ("bundle.py", b""), ("input.parquet", b"x")):
            info = tarfile.TarInfo(name)
            if name == "bundle.py":
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                out.addfile(info)
            else:
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


KEYED = {SERVICE_KEY_HEADER: KEY}
FOURTH = tar([("params.json", PARAMS), ("bundle.py", b""), ("input.parquet", b"x"), ("x", b"")])
BAD_PARAMS = tar(
    [("params.json", b'{"seconds": 1e9, "control": null}'), ("bundle.py", b""),
     ("input.parquet", b"x")]
)
ROWS = [
    pytest.param({}, body(100), 401, id="no_key"),
    pytest.param({SERVICE_KEY_HEADER: "wrong"}, body(100), 401, id="wrong_key"),
    pytest.param(KEYED, body(CAP), 413, id="beyond_the_cap"),
    pytest.param(KEYED, "stream", 413, id="beyond_the_cap_streamed"),
    pytest.param(KEYED, FOURTH, 422, id="a_fourth_member"),
    pytest.param(KEYED, linked(), 422, id="a_symlink_member"),
    pytest.param(
        KEYED,
        tar([("bundle.py", b""), ("params.json", PARAMS), ("input.parquet", b"x")]),
        422,
        id="members_out_of_order",
    ),
    pytest.param(KEYED, BAD_PARAMS, 422, id="params_beyond_max_seconds"),
    pytest.param(KEYED, body(100), 200, id="keyed_tar_within_the_cap"),
]


@pytest.mark.parametrize(("headers", "content", "status"), ROWS)
async def test_sandboxd_runs_only_a_keyed_input_tar_within_the_body_cap(headers, content, status):
    sandbox = Recorder()
    app = SandboxdApp(SandboxdSettings(key=KEY, max_body_bytes=CAP), sandbox)
    if content == "stream":
        content = chunks(body(CAP))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://sandboxd") as client:
        response = await client.post("/run", headers=headers, content=content)
    assert response.status_code == status
    if status == 200:
        assert response.json() == {"result": RESULT}
        assert sandbox.runs == [(["params.json", "bundle.py", "input.parquet"], 100)]
    else:
        assert sandbox.runs == []


ESTIMATE = {
    "estimate": {"value": 1.0, "ci_low": 0.5, "ci_high": 1.5, "ci90_low": 0.6, "ci90_high": 1.4,
                 "p_value": 0.01, "n_used": 10},
    "negative_control": None,
    "error": None,
}
SERVER = [
    # sandboxd stays busy past every try: the runner reports the sandbox, not a failed analysis
    pytest.param(429, None, SandboxError("sandbox_unavailable", "sandboxd stayed busy"),
                 BUSY_TRIES, id="busy_past_every_try"),
    pytest.param(200, {"result": ESTIMATE}, ESTIMATE, 1, id="answered"),
]


@pytest.mark.parametrize(("status", "reply", "expected", "calls"), SERVER)
def test_the_runner_reads_a_busy_sandboxd_as_unavailable(status, reply, expected, calls):
    asked = []

    def server(request: httpx.Request) -> httpx.Response:
        asked.append(request.headers.get(SERVICE_KEY_HEADER))
        return httpx.Response(status, json=reply)

    sandbox = HttpSandbox("http://sandboxd", KEY, backoff=0, transport=httpx.MockTransport(server))
    assert sandbox.run("", b"x", Limits(10)) == expected
    assert asked == [KEY] * calls
