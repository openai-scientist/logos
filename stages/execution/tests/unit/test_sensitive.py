"""A subgroup candidate on a sensitive column carries a fixed wording and the package flags it."""

import pytest
from logos_contract.artifacts import check_result_package
from logos_contract.handoff import ConfirmationTier, LaneCandidate

from logos_execution import handoff
from logos_execution.report.result_package import result_package
from logos_execution.sensitive import FRAMING
from logos_execution.workspace import lock_of, mapping, plan_of, put, snapshot_of
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("sensitive"))


def _candidate(ctx, ws, sensitive: bool):
    if sensitive:
        snapshot = snapshot_of(ws).model_copy(update={"sensitive_columns": {"site": "income"}})
        put(ws, "snapshot", snapshot.model_dump(mode="json"))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    return mapping(ws, "candidates")["cards"][0]


def test_a_candidate_on_a_marked_column_uses_the_template(w):
    ctx, ws = world.prepared(w)
    card = _candidate(ctx, ws, sensitive=True)
    assert card["framing"] == FRAMING and card["sensitive"] == "income"
    assert FRAMING.startswith("an observed difference between groups, not a property")


def test_a_candidate_on_an_unmarked_column_does_not(w):
    ctx, ws = world.prepared(w)
    card = _candidate(ctx, ws, sensitive=False)
    assert "framing" not in card and "sensitive" not in card


def test_the_package_flags_only_the_marked_candidate(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    bundle = handoff.build_bundle(ws)

    def made(framing: dict):
        card = {"kind": "interaction", "modifier": "site", "level": "s", **framing}
        found = LaneCandidate(
            claim_key="a|y|>0",
            confirmation_tier=ConfirmationTier.reserve,
            details={"hypothesis_id": "H1", "adjustment": "bonferroni", "card": card},
        )
        package = result_package(
            plan_of(ws),
            lock_of(ws),
            snapshot_of(ws),
            bundle.model_copy(update={"candidates": [found]}),
            mapping(ws, "run_record"),
        )
        assert package is not None and check_result_package(package) == []
        return package

    marked = made({"framing": FRAMING, "sensitive": "income"})
    flags = [f for f in marked.results.flags if f.flag_id.endswith("sensitive_group")]
    assert [f.rationale for f in flags] == [FRAMING]
    assert FRAMING in marked.results.added_analyses[0].reason
    plain = made({})
    assert not [f for f in plain.results.flags if f.flag_id.endswith("sensitive_group")]
    assert FRAMING not in plain.results.added_analyses[0].reason
