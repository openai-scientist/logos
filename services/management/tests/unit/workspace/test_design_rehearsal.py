"""The rehearsal of a confirmation: only the noise of a comparison leaves the sandbox."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from management.workspace.design import run


def _protocol(method: str, rows: int) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(sealed=SimpleNamespace(method=method, rows=rows)))


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    monkeypatch.setattr(run.check, "columns", lambda p: ["x", "y"])
    monkeypatch.setattr(run, "standard_of", lambda p: SimpleNamespace(execution={"twin_seed": 7}))


def _rows(body: bytes) -> list[int]:
    import io

    return pd.read_parquet(io.BytesIO(body))["x"].tolist()


def test_the_latest_rows_are_held_out_when_the_seal_keeps_the_latest():
    table = pd.DataFrame({"x": range(100), "y": [0, 1] * 50, "other": 1})
    body, before, facts = run.rehearsal_table(table, _protocol("tail_by_order", 20))
    assert _rows(body) == list(range(100)) and before == 80
    assert facts == {"rows": 20, "sealed_rows": 20, "ordered": True}


def test_a_random_seal_holds_out_random_rows_and_at_most_a_quarter():
    table = pd.DataFrame({"x": range(100), "y": [0, 1] * 50})
    body, before, facts = run.rehearsal_table(table, _protocol("random", 400))
    assert sorted(_rows(body)) == list(range(100)) and _rows(body) != list(range(100))
    assert before == 75 and facts["rows"] == 25 and not facts["ordered"]


def test_only_the_noise_is_kept_scaled_to_the_sealed_rows():
    pair = {"compared": "C2", "reference": "C1", "estimate": 0.4242, "draws": [0.1, 0.3]}
    noise = run.noise_of({"paired": [pair, None]}, {"rows": 25, "sealed_rows": 100})
    assert noise["se"] == {"C2-C1": pytest.approx(0.1414 * 0.5, abs=1e-3)}
    assert "0.4242" not in str(noise) and "draws" not in str(noise)


def test_a_widened_interval_keeps_the_noise_at_least_a_random_ordering():
    # only the tails moved: the draws stay tight, the sealed test meets the guess spread
    pair = {"compared": "C2", "reference": "C1", "draws": [0.10, 0.11, 0.12], "guess_spread": 0.04}
    noise = run.noise_of({"paired": [pair]}, {"rows": 25, "sealed_rows": 100})
    assert noise["se"] == {"C2-C1": pytest.approx(0.04 * 0.5)}


def test_a_way_is_rehearsed_again_only_when_what_it_reads_changed():
    from management.workspace.design.run import rehearsal_keys

    way = {"id": "a", "code": "def f(): ..."}
    plan = {"kind": "binary", "beside": [way]}
    key = rehearsal_keys(plan, b"rows", b"h")["own:a"]
    beside = {**plan, "beside": [way, {"id": "b", "code": "other"}]}
    assert rehearsal_keys(beside, b"rows", b"h")["own:a"] == key
    # made the main one, it is the same way on the same rows
    assert rehearsal_keys({"kind": "binary", "own_estimator": way}, b"rows", b"h")["own"] == key
    for changed in (
        rehearsal_keys({**plan, "kind": "continuous"}, b"rows", b"h"),
        rehearsal_keys(plan, b"corrected", b"h"),
        rehearsal_keys({**plan, "beside": [{**way, "code": "new"}]}, b"rows", b"h"),
    ):
        assert changed["own:a"] != key
