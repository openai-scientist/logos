"""Rules between columns that the table suggests: each is a check with its basis, a finding while
nobody confirmed it, and only the researcher makes it effective."""

import pytest

from logos_dataset import derived
from logos_dataset.workspace import put
from tests.fixtures import pair
from tests.support import as_researcher, call, mapped, prepared

SKIP_ID = "cross:not_asked:Employment+RemoteWork"
def _with_two_answers_of_the_unemployed() -> bytes:
    """The unemployed (every fifth row) skip RemoteWork; one of them answered it anyway (the rule
    is searched on the exploration rows, where one in 69 stays under the limit and two do not)."""
    frame = pair.primary_frame()
    unemployed = frame.index[frame["Employment"] == "Not employed"][:1]
    frame.loc[unemployed, "RemoteWork"] = "Remote"
    return frame.to_csv(index=False).encode("utf-8")


@pytest.fixture
def planted(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_with_two_answers_of_the_unemployed())
    mapped(ctx, ws)
    return ctx, ws


@pytest.fixture
def clean(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    return ctx, ws


def _rules(ws) -> dict[str, dict]:
    return {r["id"]: r for r in (ws.get("cross_rules") or {}).get("rules", [])}


def _entry(ws, check_id):
    return next(c for c in ws.get("data_checks")["checks"] if c["id"] == check_id)


def test_only_the_researcher_makes_a_found_rule_effective(planted):
    ctx, ws = planted
    assert call(ctx, ws, "confirm_rule", check_id=SKIP_ID)["confirmed"] is False
    assert _entry(ws, SKIP_ID)["source_mark"] == "data"
    with as_researcher():
        assert call(ctx, ws, "confirm_rule", check_id=SKIP_ID)["confirmed"] is True
    assert _entry(ws, SKIP_ID)["source_mark"] == "researcher"
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == f"check:{SKIP_ID}")
    assert anomaly["kind"] == "consistency"
    assert "researcher confirmed" in anomaly["text"]
    # a new search keeps what the researcher said
    put(ws, "cross_rules", {**ws.get("cross_rules"), "inputs": None})
    derived.refresh_cross_rules(ctx, ws)
    assert _rules(ws)[SKIP_ID]["confirmed"] is True
