"""The Methods paragraph of the data card: written by code from the numbers of the run."""

from __future__ import annotations

import re

from logos_contract.handoff import Fitness
from logos_contract.handoff_dataset import PairDimension
from logos_contract.words import AXIS_LABELS

from logos_dataset import handoff, methods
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


def _paragraph(ws, attributes=None, pairs=None, accepted_by=None, recipe=None, exploration=None):
    card, snapshot = handoff._card(ws), handoff.build_snapshot(ws)
    if pairs is not None:
        snapshot = snapshot.model_copy(update={"pair_fitness": pairs})
    if recipe is not None:
        snapshot = snapshot.model_copy(update={"cleaning_recipe": recipe})
    if exploration is not None:
        split = card.split.model_copy(update={"n_exploration": exploration})
        card = card.model_copy(update={"split": split})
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


def test_no_sentence_claims_more_than_the_ceiling(tmp_path):
    _, ws = _run(tmp_path)
    pairs = handoff.build_snapshot(ws).pair_fitness
    ok = {a: PairDimension(status="ok") for a in AXIS_LABELS}
    descriptive = [p.model_copy(update={**ok, "claim_ceiling": "descriptive"}) for p in pairs]
    association = [p.model_copy(update={**ok, "claim_ceiling": "association"}) for p in pairs]
    assert "report an association" in _paragraph(ws, pairs=association)  # the control
    low = _paragraph(ws, pairs=descriptive)
    assert "report an association" not in low and "describe what the data shows" in low
