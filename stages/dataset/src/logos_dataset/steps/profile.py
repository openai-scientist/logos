"""``profile``: profile every column with code and write the data card."""

from io import BytesIO

import pandas as pd
from logos_contract.artifacts import DataCard, Split, Variable
from logos_engine import RunContext, StepResult
from logos_tables.profiling import profile, repeat_gaps
from logos_tables.reading import Loaded

from logos_dataset.card import build_card, render_markdown
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.local import is_local
from logos_dataset.steps.ingest import INGEST, LOCAL_PROFILE, TABLE

PROFILE = "profile.json"
CARD = "data_card.json"
CARD_MD = "data_card.md"


def _local_card(ctx: RunContext) -> DataCard:
    """The card of a local dataset, from the runner's profile; no row is read here."""
    done = ctx.read_json("ingest", LOCAL_PROFILE)
    loaded = Loaded.from_report(pd.DataFrame(), ctx.read_json("ingest", INGEST))
    variables = [Variable.model_validate(v) for v in done["variables"]]
    gaps = [*loaded.gaps, *repeat_gaps(variables)]
    return build_card(
        loaded,
        variables,
        ctx.settings,
        ctx.params,
        gaps,
        done["n_rows"],
        Split.model_validate(done["split"]),
        done["disclosure"],
    )


def _card(ctx: RunContext) -> DataCard:
    if is_local(ctx):
        return _local_card(ctx)
    frame = pd.read_parquet(BytesIO(ctx.read_bytes("ingest", TABLE)))
    loaded = Loaded.from_report(frame, ctx.read_json("ingest", INGEST))
    variables = profile(frame, loaded, ctx.settings)
    gaps = [*loaded.gaps, *repeat_gaps(variables)]
    return build_card(loaded, variables, ctx.settings, ctx.params, gaps, len(frame))


def run(ctx: RunContext) -> StepResult:
    card = _card(ctx)
    variables = card.variables
    return StepResult(
        outputs={
            PROFILE: to_jsonable(
                {"n_rows": card.n_rows, "variables": [v.model_dump(mode="json") for v in variables]}
            ),
            CARD: to_jsonable(card.model_dump(mode="json")),
            CARD_MD: render_markdown(card),
        }
    )
