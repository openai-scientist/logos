"""The signal ledger: append, read back open, dedupe, refuse an unknown kind."""

import pytest
from logos_contract.artifacts import (
    SIGNALS_FILE,
    InfoTier,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
    SignalStatus,
)
from pydantic import ValidationError

from logos_engine.harness import add_signal, open_signals, signals_of, withdraw_signals


def _signal(**changes) -> Signal:
    fields = {
        "kind": SignalKind.dataset_fitness,
        "layer": "L2",
        "severity": SignalSeverity.blocking,
        "stage": "toy",
        "refs": SignalRefs(object="fitness", columns=["JobSat"]),
        "info_tier": InfoTier.i0,
    }
    return Signal(**{**fields, **changes})


def test_a_signal_is_appended_and_read_back_open(ws, ctx):
    assert add_signal(ws, _signal()) is True
    (found,) = open_signals(ws)
    assert found.kind is SignalKind.dataset_fitness and found.refs.columns == ["JobSat"]
    assert found.id.startswith("sig-") and found.status is SignalStatus.open
    assert ctx.writes[SIGNALS_FILE][0]["kind"] == "dataset_fitness"


def test_the_same_kind_stage_and_refs_is_kept_once(ws):
    assert add_signal(ws, _signal()) is True
    assert add_signal(ws, _signal(detail="again")) is False
    assert len(signals_of(ws)) == 1
    other = _signal(refs=SignalRefs(object="fitness", columns=["Pay"]))
    assert add_signal(ws, other) is True
    assert len(signals_of(ws)) == 2


def test_a_signal_withdrawn_is_gone_from_the_ledger_and_its_file_and_others_stay(ws, ctx):
    add_signal(ws, _signal())
    add_signal(ws, _signal(stage="other"))
    withdraw_signals(ws, SignalKind.dataset_fitness, "toy")
    assert [s.stage for s in signals_of(ws)] == ["other"]
    assert [s["stage"] for s in ctx.writes[SIGNALS_FILE]] == ["other"]
    assert add_signal(ws, _signal()) is True  # a withdrawn signal can be raised again


def test_only_open_signals_are_listed_as_open(ws):
    add_signal(ws, _signal())
    add_signal(
        ws,
        _signal(refs=SignalRefs(object="split"), status=SignalStatus.accepted, reason="known"),
    )
    assert [s.refs.object for s in open_signals(ws)] == ["fitness"]


def test_an_unknown_kind_is_refused_and_a_known_one_accepted():
    with pytest.raises(ValidationError):
        _signal(kind="made_up_kind")
    assert _signal(kind="split_lost").kind is SignalKind.split_lost


def test_an_accepted_signal_needs_the_researchers_reason():
    with pytest.raises(ValidationError):
        _signal(status=SignalStatus.accepted)
