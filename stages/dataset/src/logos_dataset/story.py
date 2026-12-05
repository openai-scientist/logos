"""The story of the stage, step by step: the sources, the column profile, the row split, the
variable dictionary and its label sources, the data checks, the repairs with their code, and the
question's columns with their timing, pair fitness and research leads. It is built from the data
card, the snapshot and the workspace. No model is called and no row is read. A count between 1 and
``min_cell - 1`` is withheld, as in the card and the snapshot. A limit comes only from a column of
the question; the other columns stay in the facts and the missing map."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from logos_contract.artifacts import DataCard, StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace
from logos_tables.quality import suppress_counts

from logos_dataset.handoff import build_data_card, build_snapshot
from logos_dataset.ledger import EARLIER_RUN_MARK
from logos_dataset.names import ENGINE_KEY
from logos_dataset.workspace import dictionary_of, question_columns

logger = logging.getLogger(__name__)

CARD = "data_card"
#: Where a label came from, in the order of how much a reader can trust it.
CONFIRMING = ("file", "codebook", "researcher", EARLIER_RUN_MARK)

STEPS = (
    ("sources", "Sources"),
    ("profile", "Column profile"),
    ("split", "Row split"),
    ("card", "Variable dictionary"),
    ("labels", "Sources of the labels"),
    ("screening", "Data checks"),
    ("repairs", "Repairs"),
    ("roles", "Question, timing and pairs"),
    ("review", "Review"),
)
#: Where a line of the decision log stands, by a part of its action name.
_DECISION_STEPS = {
    "source": "sources",
    "provenance": "sources",
    "split": "split",
    "dictionary": "card",
    "meaning": "card",
    "label": "labels",
    "order": "labels",
    "check": "screening",
    "anomal": "screening",
    "clean": "repairs",
    "repair": "repairs",
    "timing": "roles",
    "question": "roles",
    "role": "roles",
    "lead": "roles",
}
_DIMENSIONS = (
    "timing",
    "measurement",
    "sample_strength",
    "missing",
    "positivity",
    "cluster",
    "generalisation",
)
_PREPARE = '''"""The cleaning steps of this run, applied to your copy of the file.

Run: python prepare.py your_table.csv prepared.csv
Needs pandas and logos-tables."""

import json
import sys

import pandas as pd
from logos_tables.checks import DataCheck
from logos_tables.recipe import RecipeStep, apply_recipe

STEPS = json.loads(r"""{steps}""")
CHECKS = json.loads(r"""{checks}""")

frame = pd.read_csv(sys.argv[1])
cleaned = apply_recipe(
    frame,
    [RecipeStep.model_validate(s) for s in STEPS],
    {{c["id"]: DataCheck.model_validate(c) for c in CHECKS}},
)
cleaned.to_csv(sys.argv[2], index=False)
'''


def _words(value: Any) -> str:
    return "" if value is None else str(value).replace("_", " ")


def _snapshot(ws: Workspace) -> dict[str, Any]:
    """The snapshot as it would be published, or nothing while the run cannot make one yet."""
    try:
        return build_snapshot(ws).model_dump(mode="json")
    except Exception:  # noqa: BLE001  # the story of an early step does not wait for the snapshot
        logger.info("the story is built without a snapshot", exc_info=True)
        return {}


def _sources(b: StoryBuilder, snapshot: Mapping[str, Any]) -> None:
    b.at("sources")
    b.table(
        "sources",
        "The files of the study and what is known of where they came from",
        ["file", "role", "rows", "columns", "licence", "address"],
        [
            [
                s.get("filename"),
                _words(s.get("role")),
                s.get("rows"),
                s.get("columns"),
                s.get("licence") or "not stated by the researcher",
                s.get("source_url") or "not stated by the researcher",
            ]
            for s in snapshot.get("sources") or []
        ],
        sources=["snapshot.sources"],
    )


def _profile(b: StoryBuilder, ws: Workspace, card: DataCard) -> None:
    """The missing map and the table of the columns; every column is in both."""
    b.at("profile")
    cell = card.min_cell
    asked = set(question_columns(ws))
    missing_map, table = [], []
    for v in card.variables:
        valid, missing = v.summary.n_valid, v.summary.n_missing
        withheld = suppress_counts({"n": missing}, cell)["n"] is None or valid is None
        share = None if withheld or not valid + missing else missing / (valid + missing)
        tag = f"v{v.position}"
        source = f"variable:{v.name}"
        name_mark = b.fact(f"name.{tag}", v.name, source)
        share_mark = b.fact(f"missing.{tag}", share, source, unit="share", precision=3)
        missing_map.append({"column": v.name, "share": share})
        table.append(
            [v.name, v.type, _words(v.measure), valid, None if withheld else missing,
             _words(", ".join(v.flags))]
        )  # fmt: skip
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
        chart="bar",
        rows=[{"label": m["column"], "value": m["share"]} for m in missing_map],
        unit="share of rows",
        sources=[CARD],
    )
    b.table(
        "columns",
        "Each column as the file holds it",
        ["column", "type", "measure", "rows with a value", "rows missing", "notes of the code"],
        table,
        sources=[CARD],
    )


def _labels(b: StoryBuilder, ws: Workspace) -> None:
    rows = dictionary_of(ws)
    b.at("card")
    b.table(
        "dictionary",
        "What each column means, with the source of each meaning",
        ["column", "meaning", "measure", "unit", "role", "meaning from"],
        [
            [
                r.get("column"),
                r.get("meaning") or "not stated by the researcher",
                _words(r.get("measure")),
                r.get("unit"),
                _words(r.get("role")),
                _words((r.get("source_marks") or {}).get("meaning") or "code"),
            ]
            for r in rows
        ],
        sources=["dictionary"],
    )
    b.at("labels")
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
            chart="table",
            rows=[
                {
                    "column": p["column"],
                    "meaning from": _words(p["source"] or "code"),
                    "confirmed": "yes" if p["confirmed"] else "no",
                }
                for p in label_provenance
            ],
            sources=["dictionary"],
        )
    if unconfirmed:
        count = b.fact("labels.unconfirmed", unconfirmed, "dictionary", unit="columns")
        b.limitation(
            Validity.construct,
            f"{count} column meanings come from code or a model, and no codebook, file or "
            "researcher confirmed them.",
            "dictionary",
        )


def _checks_and_repairs(b: StoryBuilder, snapshot: Mapping[str, Any]) -> None:
    checks = snapshot.get("data_checks") or []
    b.at("screening")
    b.table(
        "data_checks",
        "The checks code ran on the exploration rows",
        ["columns", "check", "rows checked", "rows failing", "result", "check from"],
        [
            [
                c.get("columns"),
                _words(c.get("kind")),
                (c.get("run") or {}).get("rows_checked"),
                (c.get("run") or {}).get("failing"),
                _words((c.get("run") or {}).get("status") or "not run"),
                _words(c.get("source_mark")),
            ]
            for c in checks
        ],
        rows_label="exploration",
        sources=["snapshot.data_checks"],
    )
    b.at("repairs")
    recipe = snapshot.get("cleaning_recipe") or {}
    steps = recipe.get("steps") or []
    b.table(
        "repairs",
        "The repairs of the table, in the order they are applied",
        ["column", "repair", "values or type", "answers the problem"],
        [
            [
                s.get("column"),
                _words(s.get("kind")),
                s.get("codes") or s.get("type"),
                s.get("cites"),
            ]
            for s in steps
        ],
        sources=["snapshot.cleaning_recipe"],
    )
    if steps:
        kept = [{k: c[k] for k in ("id", "kind", "columns", "params") if k in c} for c in checks]
        b.code(
            "preparation",
            "The code that repairs the table as this run did",
            "prepare.py",
            _PREPARE.format(steps=json.dumps(steps), checks=json.dumps(kept)),
            "the repairs of this run applied to your copy of the file; reading the file may type "
            "a cell differently than the run did",
        )


def _roles(b: StoryBuilder, snapshot: Mapping[str, Any]) -> None:
    b.at("roles")
    b.table(
        "question_map",
        "The columns that stand for each part of the question",
        ["part of the question", "column", "words"],
        [
            [_words(r.get("kind")), r.get("column"), r.get("phrase") or r.get("words")]
            for r in snapshot.get("question_map") or []
        ],
        sources=["snapshot.question_map"],
    )
    timeline = snapshot.get("timeline") or {}
    orders = [
        [
            column,
            entry.get("reference"),
            _words(claim.get("value") or "unknown"),
            _words(claim.get("source")),
            _words(claim.get("status")),
        ]
        for entry in timeline.get("measurement_timing") or []
        for column, claim in (entry.get("columns") or {}).items()
    ]
    b.table(
        "timeline",
        "When each column was recorded relative to another, and who says so",
        ["column", "relative to", "recorded", "said by", "state"],
        orders,
        sources=["snapshot.timeline"],
    )
    pairs = snapshot.get("pair_fitness") or []
    cells = [
        {
            "row": f"{p.get('exposure')} and {p.get('outcome')}",
            "column": _words(d),
            "value": _words((p.get(d) or {}).get("status")),
        }
        for p in pairs
        for d in _DIMENSIONS
    ]
    if cells:
        b.figure(
            "pair_fitness",
            {"pairs": len(pairs)},
            "How far each pair of exposure and outcome can carry a claim",
            chart="heatmap",
            rows=cells,
            sources=["snapshot.pair_fitness"],
        )
        facts = [(p, d, p.get(d) or {}) for p in pairs for d in _DIMENSIONS]
        b.table(
            "pair_reasons",
            "Why each pair reads as it does",
            ["exposure", "outcome", "aspect", "state", "reason"],
            [
                [p.get("exposure"), p.get("outcome"), _words(d), _words(f.get("status")),
                 f.get("reason")]
                for p, d, f in facts
            ],
            sources=["snapshot.pair_fitness"],
        )  # fmt: skip
    leads = snapshot.get("leads") or []
    b.table(
        "research_leads",
        "Relations worth a closer look, computed on the exploration rows",
        ["column", "with", "given", "rows", "share explained given the others", "why"],
        [
            [
                x.get("column"),
                x.get("target"),
                x.get("given"),
                x.get("n"),
                x.get("given_partial_r2"),
                x.get("why"),
            ]
            for x in leads
        ],
        rows_label="exploration",
        sources=["snapshot.leads"],
    )
    explained = [x for x in leads if isinstance(x.get("given_partial_r2"), int | float)]
    if explained:
        b.figure(
            "research_leads",
            {"leads": len(explained)},
            "Share of the spread each lead explains once the other columns are taken into account",
            id="research_leads_plot",
            chart="bar",
            rows=[
                {
                    "label": f"{x.get('column')} and {x.get('target')}",
                    "value": x["given_partial_r2"],
                }
                for x in explained
            ],
            unit="share of spread explained",
            rows_label="exploration",
            sources=[str(x.get("id")) for x in explained],
        )


def build_story(ws: Workspace) -> StageStory:
    card = DataCard.model_validate(build_data_card(ws))
    snapshot = _snapshot(ws)
    b = StoryBuilder(ENGINE_KEY, ws, STEPS, _DECISION_STEPS)
    cell = card.min_cell

    _sources(b, snapshot)

    # -- row flow: (step, words, fact key, rows)
    b.at("split")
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
        chart="flow",
        # the parts of the split stand side by side: the rows divide into them
        rows=[
            {"step": words, "rows": n, **({"branch": True} if key.startswith("rows.part.") else {})}
            for _, words, key, n in flow
        ],
        unit="rows",
        sources=[CARD],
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

    _profile(b, ws, card)
    _labels(b, ws)
    _checks_and_repairs(b, snapshot)
    _roles(b, snapshot)

    b.at("review")
    attributes = ws.get("source_attributes")
    if attributes and not attributes.get("confirmed"):
        b.limitation(
            Validity.external,
            "How the sample was drawn and whether it represents the larger set are the agent's "
            "reading; the researcher has not confirmed them.",
            "source_attributes",
        )
    verdict = snapshot.get("fitness_verdict") or {}
    b.table(
        "verdict",
        "What the review says the table can carry",
        ["aspect", "reading"],
        [[_words(k), v] for k, v in verdict.items() if isinstance(v, str | int | float)],
        sources=["snapshot.fitness_verdict"],
    )
    return b.build()
