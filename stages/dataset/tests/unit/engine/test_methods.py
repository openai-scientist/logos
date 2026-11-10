"""The Methods paragraph of the data card: written by code from the numbers of the run."""

from __future__ import annotations

import re

from logos_contract.handoff import Fitness
from logos_contract.handoff_dataset import PairDimension

from logos_dataset import handoff, methods, record
from tests.support import call, mapped, prepared

_NUMERAL = re.compile(r"\d[\d,.]*")


def _run(tmp_path, sampling="self_selected"):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling=sampling,
        larger_set="all users of one site in 2025" if sampling != "census" else "",
        represents="unknown",
        source="model",
    )
    return ctx, ws


def _paragraph(ws, attributes=None, pairs=None, accepted_by=None):
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    if pairs is not None:
        snapshot = snapshot.model_copy(update={"pair_fitness": pairs})
    fitness = (Fitness.fit_with_limits, ["a limit"], [])
    stated = attributes if attributes is not None else handoff._attributes_of(snapshot)
    return methods.paragraph(card, snapshot, fitness, accepted_by, stated)


def _numbers(text: str) -> set[str]:
    return {m.group().rstrip(".,") for m in _NUMERAL.finditer(text)}


def test_every_number_of_the_paragraph_is_a_number_of_the_run(tmp_path):
    ctx, ws = _run(tmp_path)
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    split = snapshot.split
    allowed = {
        str(x)
        for x in (
            card.n_rows,
            card.n_columns,
            split["n_complete"],
            snapshot.cleaning_recipe.get("rows"),
            *split["parts"].values(),
            card.split.seed,
            len(snapshot.cleaning_recipe.get("steps") or []),
            len(snapshot.pair_fitness),
        )
    }
    sha = card.source.sha256[:12]
    text = _paragraph(ws)
    found = _numbers(text.replace(sha, "").replace("SHA-256", ""))
    assert str(card.n_rows) in found and str(split["n_complete"]) in found  # the control
    assert found <= allowed | {"2025"}, found - allowed


def test_a_self_selected_sample_is_never_a_random_draw(tmp_path):
    _, ws = _run(tmp_path, sampling="self_selected")
    text = _paragraph(ws)
    assert "chose to take part" in text and "random" not in text
    assert "not confirmed" in text  # the researcher has confirmed nothing


def test_a_probability_sample_the_researcher_confirmed_is_a_random_draw(tmp_path):
    _, ws = _run(tmp_path, sampling="probability")
    confirmed = {**handoff._attributes_of(handoff.build_snapshot(ws)), "confirmed": True}
    confirmed["represents"] = "yes"
    text = _paragraph(ws, attributes=confirmed)
    assert "random draw" in text and "not confirmed" not in text
    unconfirmed = {**confirmed, "confirmed": False}
    assert "not confirmed" in _paragraph(ws, attributes=unconfirmed)


def test_an_unknown_sampling_says_it_is_not_known(tmp_path):
    _, ws = _run(tmp_path, sampling="unknown")
    text = _paragraph(ws)
    assert "not known" in text and "random" not in text and "chose to take part" not in text


def test_no_sentence_claims_more_than_the_ceiling(tmp_path):
    _, ws = _run(tmp_path)
    pairs = handoff.build_snapshot(ws).pair_fitness
    ok = {a: PairDimension(status="ok") for a in record.AXIS_LABELS}
    descriptive = [p.model_copy(update={**ok, "claim_ceiling": "descriptive"}) for p in pairs]
    association = [p.model_copy(update={**ok, "claim_ceiling": "association"}) for p in pairs]
    assert "report an association" in _paragraph(ws, pairs=association)  # the control
    low = _paragraph(ws, pairs=descriptive)
    assert "report an association" not in low and "describe what the data shows" in low


def test_the_paragraph_says_who_accepted_the_verdict(tmp_path):
    _, ws = _run(tmp_path)
    assert "has not been accepted" in _paragraph(ws)
    assert "accepted by the researcher" in _paragraph(ws, accepted_by="researcher")


def test_a_design_the_researcher_named_is_used_and_none_is_not_invented(tmp_path):
    _, ws = _run(tmp_path)
    assert "weight" not in _paragraph(ws)
    card = handoff._card(ws)
    assert card.design is None
