"""``profile``: profile every column with code and write the data card."""

from io import BytesIO

import pandas as pd
from logos_engine import RunContext, StepResult
from logos_tables.profiling import profile, repeat_gaps
from logos_tables.reading import Loaded

from logos_dataset.card import build_card, render_markdown
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.steps.ingest import INGEST, TABLE

PROFILE = "profile.json"
CARD = "data_card.json"
CARD_MD = "data_card.md"


def run(ctx: RunContext) -> StepResult:
    frame = pd.read_parquet(BytesIO(ctx.read_bytes("ingest", TABLE)))
    loaded = Loaded.from_report(frame, ctx.read_json("ingest", INGEST))
    variables = profile(frame, loaded, ctx.settings)
    gaps = [*loaded.gaps, *repeat_gaps(variables)]
    card = build_card(loaded, variables, ctx.settings, ctx.params, gaps, len(frame))
    return StepResult(
        outputs={
            PROFILE: to_jsonable(
                {"n_rows": card.n_rows, "variables": [v.model_dump(mode="json") for v in variables]}
            ),
            CARD: to_jsonable(card.model_dump(mode="json")),
            CARD_MD: render_markdown(card),
        }
    )
