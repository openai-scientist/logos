"""The rehearsal of a confirmation: only the noise of a comparison leaves the sandbox."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from management.workspace.design import run


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    monkeypatch.setattr(run.check, "columns", lambda p: ["x", "y"])
    monkeypatch.setattr(run, "standard_of", lambda p: SimpleNamespace(execution={"twin_seed": 7}))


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
