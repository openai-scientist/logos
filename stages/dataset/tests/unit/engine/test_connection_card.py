"""A dataset read through a connection: the card says where it came from and what that means for
the sample."""

from __future__ import annotations

from logos_dataset import handoff
from tests.support import call, mapped, prepared

READ = {
    "connection_kind": "postgres",
    "fetched_at": "2026-11-09T10:00:00Z",
    "selection": "query",
}


def _card_text(tmp_path, dataset=None) -> tuple[str, dict]:
    ctx, ws = prepared(tmp_path, dataset=dataset)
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
    return handoff.build_data_card_markdown(ws), handoff.build_data_card(ws)


def test_the_card_says_which_connection_the_rows_came_through_and_when(tmp_path):
    text, card = _card_text(tmp_path, READ)
    assert card["source"]["connection_kind"] == "postgres"
    assert card["source"]["fetched_at"] == "2026-11-09T10:00:00Z"
    assert "Read through a postgres connection on 2026-11-09T10:00:00Z" in text


def test_a_query_is_a_limit_on_who_is_in_the_file_for_the_researcher_to_confirm(tmp_path):
    text, card = _card_text(tmp_path, READ)
    caveats = text.split("## Caveats")[1].split("\n## ")[0]
    assert "a query the researcher wrote" in caveats and "confirm" in caveats
    assert any("a query the researcher wrote" in c for c in card["caveats"])


def test_a_table_read_through_a_connection_is_not_a_query_limit(tmp_path):
    text, card = _card_text(tmp_path, {**READ, "selection": "table"})
    assert "Read through a postgres connection" in text  # the control
    assert "a query the researcher wrote" not in text
    assert card["source"]["selection"] == "table"


def test_a_file_the_researcher_uploaded_has_no_connection_line(tmp_path):
    text, card = _card_text(tmp_path)
    assert "connection" not in text.lower().replace("connections", "")
    assert card["source"].get("connection_kind") is None
