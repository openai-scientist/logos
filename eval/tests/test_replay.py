"""The faults planted in a study's number bring its claim down, and a clean study keeps its own."""

from logos_eval import replay


def test_the_claims_of_wrong_numbers_come_down_and_what_is_not_caught_is_said(monkeypatch):
    monkeypatch.setattr(replay, "SEEDS", range(1))
    found = replay.measure()
    assert not any(r["caught"] for r in found["clean"])
    # known and open: what is wrong in the table is wrong in both computations
    assert {(r["in"], r["caught"]) for r in found["faults"]} == {("main", True), ("table", False)}
