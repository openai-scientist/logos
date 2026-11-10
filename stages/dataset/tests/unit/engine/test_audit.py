"""The audit section of the data card: who decided what, with the hashes and the software."""

from __future__ import annotations

from collections import Counter

from logos_contract import CONTRACT_VERSION

from logos_dataset import audit, handoff
from logos_dataset.workspace import dictionary_of
from tests.support import as_researcher, call, mapped, prepared


def _run(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        source="model",
    )
    return ctx, ws


def _lines(ws, accepted_by=None):
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    marks = Counter(
        (row.get("source_marks") or {}).get("meaning", "code") for row in dictionary_of(ws)
    )
    attributes = handoff._attributes_of(snapshot)
    return audit.lines(card, snapshot, accepted_by, attributes, dict(marks))


def test_the_audit_names_the_hashes_and_the_software(tmp_path):
    _, ws = _run(tmp_path)
    text = "\n".join(_lines(ws))
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    assert card.source.sha256 in text
    assert snapshot.cleaning_recipe["hash"] in text
    assert snapshot.split["mask_digest"] in text
    assert f"contract {CONTRACT_VERSION}" in text and "logos-dataset" in text


def test_the_audit_says_who_decided_each_thing(tmp_path):
    _, ws = _run(tmp_path)
    cells = [[c.strip() for c in line.strip("| ").split("|")] for line in _lines(ws)]
    decided = {row[0]: row[1] for row in cells if len(row) == 2 and row[0] != "Decision"}
    assert decided["Pair verdicts and claim ceiling"] == "code"
    assert decided["Split of the rows"] == "code"
    assert "agent" in decided["How the sample was drawn"]
    assert "not confirmed" in decided["How the sample was drawn"]
    assert decided["Verdict"] == "not accepted by anyone"
    assert "model" in decided["Meaning of each column"]


def test_the_audit_follows_the_researcher(tmp_path):
    ctx, ws = _run(tmp_path)
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    text = "\n".join(_lines(ws, accepted_by="researcher"))
    assert "accepted by the researcher" in text and "not accepted by anyone" not in text
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    stated = {**handoff._attributes_of(snapshot), "confirmed": True}
    confirmed = "\n".join(audit.lines(card, snapshot, "researcher", stated, {"model": 1}))
    assert "the researcher (confirmed)" in confirmed
    assert "the researcher (confirmed)" not in text  # the control: the agent's reading is not


def test_the_audit_lists_what_was_read_before_the_plan(tmp_path):
    _, ws = _run(tmp_path)
    card = handoff._card(ws)
    text = "\n".join(_lines(ws))
    assert card.access and all(f"{a.actor} saw" in text for a in card.access)
