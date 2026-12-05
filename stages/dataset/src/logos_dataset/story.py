"""The story of the stage: the row flow, the missing shares, the labels and where each label was
confirmed, built from the data card and the workspace. No model is called and no row is read. A
count between 1 and ``min_cell - 1`` is withheld, as in the card and the snapshot. A limit comes
only from a column of the question; the other columns stay in the facts and the missing map."""

from __future__ import annotations

from logos_contract.artifacts import DataCard, StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace
from logos_tables.quality import suppress_counts

from logos_dataset.handoff import build_data_card
from logos_dataset.ledger import EARLIER_RUN_MARK
from logos_dataset.names import ENGINE_KEY
from logos_dataset.workspace import dictionary_of, question_columns

CARD = "data_card"
#: Where a label came from, in the order of how much a reader can trust it.
CONFIRMING = ("file", "codebook", "researcher", EARLIER_RUN_MARK)


def build_story(ws: Workspace) -> StageStory:
    card = DataCard.model_validate(build_data_card(ws))
    b = StoryBuilder(ENGINE_KEY, ws)
    cell = card.min_cell

    # -- row flow: (step, words, fact key, rows)
    flow: list[tuple[str, str, str, int | None]] = [("read", "the file", "rows.read", card.n_rows)]
    if (cleaned := (ws.get("cleaning_recipe") or {}).get("rows")) is not None:
        flow.append(("cleaned", "cleaning", "rows.cleaned", cleaned))
    for name, n in ((ws.get("split") or {}).get("parts") or {}).items():
        if isinstance(n, int):
            shown = suppress_counts({"rows": n}, cell)["rows"]
            flow.append((name, f"part {name}", f"rows.part.{name}", shown))
    for _, _, key, n in flow:
        b.fact(key, n, CARD, unit="rows")
    b.fact("columns.read", card.n_columns, CARD, unit="columns")
    b.figure(
        "row_flow",
        {"steps": [{"step": step, "rows": n} for step, _, _, n in flow]},
        "Rows from the file to the parts the analysis uses: "
        + ", ".join(f"{words} {{{{{key}}}}}" for _, words, key, _ in flow),
    )

    # -- missing shares: every column is in the map, only a column of the question is a limit
    asked = set(question_columns(ws))
    missing_map = []
    for v in card.variables:
        valid, missing = v.summary.n_valid, v.summary.n_missing
        withheld = suppress_counts({"n": missing}, cell)["n"] is None or valid is None
        share = None if withheld or not valid + missing else missing / (valid + missing)
        tag = f"v{v.position}"
        source = f"variable:{v.name}"
        name_mark = b.fact(f"name.{tag}", v.name, source)
        share_mark = b.fact(f"missing.{tag}", share, source, unit="share", precision=3)
        missing_map.append({"column": v.name, "share": share})
        if "high_missing" in v.flags and v.name in asked:
            b.limitation(
                Validity.statistical_conclusion,
                f"{name_mark} is missing in {share_mark} of its rows, so a result that uses it "
                "rests on the rows that have it.",
                source,
            )
    b.figure(
        "missing_map",
        {"columns": missing_map},
        "Share of missing values in each of {{columns.read}} columns",
    )

    # -- row use: a small table is explored, and what the confirmation share detects is stated
    use = (ws.get("split") or {}).get("row_use") or {}
    if use.get("recommendation") == "explore_only":
        weak = b.fact(
            "row_use.mde_confirmation", use["mde_confirmation"], "split", unit="sd", precision=2
        )
        b.limitation(
            Validity.statistical_conclusion,
            f"The table is small, so the rows kept for confirmation detect a standardised "
            f"difference of {weak} or more; explore, and a confirmation here is weak.",
            "split",
        )

    # -- labels and where each was confirmed
    rows = dictionary_of(ws)
    unconfirmed = 0
    label_provenance = []
    for i, row in enumerate(rows):
        if not row.get("meaning"):
            continue
        source = (row.get("source_marks") or {}).get("meaning")
        mark = source or "code"
        b.fact(f"label_source.d{i}", mark, f"dictionary:{row['column']}")
        unconfirmed += mark not in CONFIRMING
        label_provenance.append(
            {"column": row["column"], "source": source, "confirmed": source in CONFIRMING}
        )
    if label_provenance:
        b.figure(
            "label_provenance",
            {"columns": label_provenance},
            "Recorded sources and confirmation status of column meanings",
        )
    if unconfirmed:
        count = b.fact("labels.unconfirmed", unconfirmed, "dictionary", unit="columns")
        b.limitation(
            Validity.construct,
            f"{count} column meanings come from code or a model, and no codebook, file or "
            "researcher confirmed them.",
            "dictionary",
        )

    attributes = ws.get("source_attributes")
    if attributes and not attributes.get("confirmed"):
        b.limitation(
            Validity.external,
            "How the sample was drawn and whether it represents the larger set are the agent's "
            "reading; the researcher has not confirmed them.",
            "source_attributes",
        )
    return b.build()
