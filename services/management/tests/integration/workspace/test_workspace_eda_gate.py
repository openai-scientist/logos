"""The gate of the outcome holds on every route: nothing names or moves with a relation to the
outcome before a prediction, and each outcome has its own gate."""

import difflib
import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
from logos_dataset.handoff import BEHIND_THE_GATE, CHECKS_BEHIND_THE_GATE, OF_THE_OUTCOME_ALONE

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    read_names,
    records,
    study,
    workspace,
)

ROUTES = ("findings", "handoff/questions", "handoff", "progress")


def table(n: int = 1200, seed: int = 7) -> bytes:
    """A Bank-shaped table: codes for missing, an end code, columns that drift along the row
    order, a call length that follows the outcome, one row's own value."""
    rng = np.random.default_rng(seed)
    order = np.linspace(0, 1, n)
    job = rng.choice(["admin.", "blue-collar", "technician", "services"], n).astype(object)
    job[rng.choice(n, 24, replace=False)] = "unknown"
    job[7] = RAW_VALUE
    contacted = rng.random(n) < 0.1
    y = rng.random(n) < 0.05 + 0.25 * order + 0.3 * contacted
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": job,
            "marital": rng.choice(["married", "single", "divorced"], n),
            "duration": (rng.gamma(2.0, 120.0, n) + 400 * y).round(0).astype(int),
            "campaign": rng.integers(1, 8, n),
            "pdays": np.where(contacted, rng.integers(0, 27, n), 999),
            "emp_var_rate": (1.4 - 3.0 * order + rng.normal(0, 0.2, n)).round(1),
            "euribor3m": (4.9 - 4.0 * order + rng.normal(0, 0.1, n)).round(3),
            "y": np.where(y, "yes", "no"),
        }
    )
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def _job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    state = await client.get(f"{base}/jobs/{answer.json()['data']['id']}")
    job = state.json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


async def _bodies(client, base: str) -> dict[str, str]:
    out = {}
    for route in ROUTES:
        answer = await client.get(f"{base}/{route}")
        assert answer.status_code == 200, (route, answer.text)
        out[route] = answer.text
    return out


async def _checked_and_sealed(harness, client):
    s = await study(harness, client)

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        await read_names(client, s, uploaded.json()["data"]["id"])
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
            ),
        )
        return ws, base

    ws, base = await harness.remembered(client, ("checked_and_sealed",), build)
    return s, ws, base


async def test_no_route_names_a_relation_to_the_outcome_before_a_prediction(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        found = [(r.payload or {}).get("data") for r in await records(harness, ws["id"])]
        related = [
            f for f in found if isinstance(f, dict) and f.get("kind") == "outcome_association"
        ]
        assert "duration" in {f["columns"][0] for f in related}

        before = await _bodies(client, base)
        for route, body in before.items():
            for f in related:
                assert f["id"] not in body, route
                assert json.dumps(f["statistics"]["p_value"]) not in body, route
            assert "timing:duration" not in body and "Is duration known" not in body, route
        data = {route: json.loads(body)["data"] for route, body in before.items()}
        assert not [f for f in data["findings"] if f["kind"] == "outcome_association"]
        waiting = data["handoff/questions"]
        assert waiting and all(q["withheld"] and q["column"] is None for q in waiting)
        assert data["handoff"]["open_questions"] == []

        # the whole of the results keeps the gate too: no finding or check that reads the outcome
        # beside another column, by its id, kind or check, not even one that found nothing. Its
        # files and the zip are compared whole in the test of the moved outcome
        hidden = [f for f in found if _behind(f)]
        assert {f["kind"] for f in hidden} >= {"outcome_association", "leakage_reference"}
        results = await client.get(f"{s.base}/{ws['id']}/results")
        assert results.status_code == 200, results.text
        _kept_shut(results.text, hidden, "results")
        overview = results.json()["data"]["overview"]
        closed = [x for x in overview["analyses"] if x.get("outcome")]
        assert [x["rows"] for x in closed] == [[]] and "closed" in closed[0]["empty"]
        assert all(c.get("strength") is None for c in overview["columns"])

        opened = await client.post(
            f"{base}/eda/outcome", json={"expected": ["duration"]}, headers=s.headers
        )
        assert opened.status_code == 200, opened.text
        bodies = await _bodies(client, base)
        after = {route: json.loads(body)["data"] for route, body in bodies.items()}
        assert "duration" in [
            f["columns"][0] for f in after["findings"] if f["kind"] == "outcome_association"
        ]
        assert "duration" in [q["column"] for q in after["handoff/questions"]]
        assert "duration" in [q["column"] for q in after["handoff"]["open_questions"]]
        overview = (await client.get(f"{s.base}/{ws['id']}/results")).json()["data"]["overview"]
        rows = next(x for x in overview["analyses"] if x["key"] == "outcome_relations")["rows"]
        assert "duration" in [r["column"] for r in rows]


def _behind(f) -> bool:
    if not isinstance(f, dict) or not str(f.get("id", "")).startswith("finding-"):
        return False
    if f.get("kind") in OF_THE_OUTCOME_ALONE:
        return False
    columns = set(f.get("columns") or [])
    return (
        f.get("kind") in BEHIND_THE_GATE
        or f["check"] in CHECKS_BEHIND_THE_GATE
        or ("y" in columns and len(columns) > 1)
    )


_NAMES = re.compile(
    r"\b(" + "|".join([*BEHIND_THE_GATE, "sorted_by_outcome", "outcome_relation"]) + r")\b"
)


def _kept_shut(text: str, hidden: list[dict], where: str) -> None:
    for f in hidden:
        assert f["id"] not in text, (where, f["kind"], f["check"])
    found = [text[max(0, m.start() - 160) : m.end() + 40] for m in _NAMES.finditer(text)]
    assert not found, (where, found[:6])
    assert '"check": "leakage"' not in text and '"check":"leakage"' not in text, where


def _texts(name: str, content: bytes) -> list[tuple[str, str]]:
    """Every text of a file: a zip (and an xlsx) by its members."""
    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            out = []
            for member in z.namelist():
                out += _texts(f"{name}/{member}", z.read(member))
            return out
    return [(name, content.decode("utf-8", errors="replace"))]


def _shuffled_y(content: bytes, seed: int = 11) -> bytes:
    """The same table with the outcome moved among the rows: the columns, the class shares and
    the shares in the rows the seal keeps aside stay; only the outcome's relation to the rest
    changes."""
    frame = pd.read_csv(io.BytesIO(content))
    rng = np.random.default_rng(seed)
    sealed = round(0.2 * len(frame))
    read = len(frame) - sealed
    y = frame["y"].to_numpy().copy()
    y[:read] = rng.permutation(y[:read])
    y[read:] = rng.permutation(y[read:])
    frame["y"] = y
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


_VARYING = re.compile(
    r"\b(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32,64}"
    r"|[0-9a-f]{12}|[a-z][a-z_]*-[0-9a-z]{6,}(?:-[0-9a-z]+)*)\b"
)
_CLOCK = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?")
#: what moves with the file's bytes, not with the outcome's relation to the rest: times, and the
#: seal's seed, which is taken from the file's hash
_TIMES = re.compile(r'"(?:duration_ms|elapsed_ms|ms|seconds|took_ms|ran_ms|seed)":\s*[\d.]+')
#: the files that hold the rows themselves, the outcome with them: the person's own data
_ROWS = ("clean.csv", "clean.parquet")


def _same_but_names(text: str) -> str:
    """A text with its ids, hashes and times numbered in order of appearance: two Workspaces made
    alike then read alike."""
    seen: dict[str, str] = {}
    text = _CLOCK.sub("<time>", _TIMES.sub('"t": 0', text))
    return _VARYING.sub(lambda m: seen.setdefault(m.group(0), f"<{len(seen)}>"), text)


async def _everything(harness, client, content: bytes, email: str) -> dict[str, str]:
    s = await study(harness, client, email=email)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=content, filename="bank.csv"
    )
    version_id = uploaded.json()["data"]["latest_version"]["id"]
    for path, body in (
        ("checks", {"dataset_version_id": version_id, "outcome": "y", "positive": "yes"}),
        ("seal", {"method": "tail_by_order", "fraction": 0.2}),
    ):
        await _job(harness, client, base, await client.post(f"{base}/{path}", json=body,
                                                            headers=s.headers))  # fmt: skip
    results = await client.get(f"{s.base}/{ws['id']}/results")
    assert results.status_code == 200, results.text
    data = results.json()["data"]
    assert data["overview"]["failed"] == [], data["overview"]["failed"]
    out = {"results": json.dumps(data, indent=1, ensure_ascii=False)}
    for file in [x["name"] for x in data["overview"]["take_away"]]:
        got = await client.get(f"{s.base}/{ws['id']}/results/files/{file}")
        if got.status_code == 404 or file in _ROWS:
            continue
        assert got.status_code == 200, (file, got.text)
        for inner, text in _texts(file, got.content):
            out[inner] = text
    return {k: _same_but_names(v) for k, v in out.items()}


async def test_nothing_given_before_the_gate_moves_with_the_outcome(harness: Harness):
    """Moving the outcome among the rows, its shares kept, changes only its relation to the rest:
    while the gate is closed no part of the results, no file and no member of the zip may change
    with it, or that part shows the relation."""
    async with harness.client() as client:
        first = await _everything(harness, client, table(), "first@example.com")
        moved = await _everything(harness, client, _shuffled_y(table()), "moved@example.com")
    assert first.keys() == moved.keys()
    differ = {}
    for name in first:
        if first[name] != moved[name]:
            a, b = first[name].splitlines(), moved[name].splitlines()
            differ[name] = list(difflib.unified_diff(a, b, lineterm="", n=1))[:40]
    assert not differ, json.dumps(differ, indent=1, ensure_ascii=False)[:20000]


def _two_outcomes() -> bytes:
    """The Bank-shaped table with a second outcome, a number that follows the call length."""
    frame = pd.read_csv(io.BytesIO(table()))
    rng = np.random.default_rng(5)
    frame["score"] = (frame["duration"] / 100 + rng.normal(0, 1, len(frame))).round(3)
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def test_each_outcome_is_read_on_its_own_and_only_once_the_gate_is_open(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client, email="two@example.com")
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        one = f"{s.base}/{ws['id']}/results/analyses"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=_two_outcomes(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        body = {"dataset_version_id": version_id, "outcome": "y", "positive": "yes"}
        await _job(harness, client, base,
                   await client.post(f"{base}/checks", json=body, headers=s.headers))  # fmt: skip
        # the researcher declares score a second outcome: protected like the first
        named = await client.post(f"{base}/outcome", json={"outcome": "score"}, headers=s.headers)
        assert named.status_code == 200, named.text
        seal = {"method": "tail_by_order", "fraction": 0.2}
        await _job(harness, client, base,
                   await client.post(f"{base}/seal", json=seal, headers=s.headers))  # fmt: skip

        # closed: neither outcome gives a relation, whichever is asked for
        for outcome in ("y", "score"):
            got = await client.get(f"{one}/outcome_by_group", params={"outcome": outcome})
            assert got.status_code == 404, got.text
            got = await client.get(f"{one}/outcome_pair:job:marital", params={"outcome": outcome})
            assert got.status_code == 404, got.text
        closed = await client.get(f"{one}/outcome_relations", params={"outcome": "score"})
        assert closed.status_code == 200 and closed.json()["data"]["rows"] == []

        opened = await client.post(
            f"{base}/eda/outcome", json={"expected": ["duration"]}, headers=s.headers
        )
        assert opened.status_code == 200, opened.text
        main = (await client.get(f"{one}/outcome_by_group")).json()["data"]
        second = await client.get(f"{one}/outcome_by_group", params={"outcome": "score"})
        assert second.status_code == 200, second.text
        assert main["outcome"] == "y" and second.json()["data"]["outcome"] == "score"
        assert second.json()["data"]["rows"]
        pair = await client.get(f"{one}/outcome_pair:job:marital", params={"outcome": "score"})
        assert pair.status_code == 200 and pair.json()["data"]["outcome"] == "score", pair.text
        plain = (await client.get(f"{one}/outcome_pair:job:marital")).json()["data"]
        assert plain["outcome"] == "y"
        together = (await client.get(f"{one}/outcomes_together")).json()["data"]
        assert {(r["a"], r["b"]) for r in together["rows"]} == {("y", "score")}
