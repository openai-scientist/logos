"""The free arm of the falsification bench: the same worlds, truths, scorer and researcher knowledge
as the pipeline arm, put to one agent with the stage model and a small tool loop. No stage, no role
vocabulary, no forced field but the plan's list of analyses and the conclusion's closed class.

The agent reads the table's card (column names and types, with summaries computed by code on the
exploration rows only), the question, the researcher's origin text and the data dictionary. It may
compute on the exploration rows and ask the researcher. It then commits a plan in its own words with
a list of the analyses to run and what each result would mean. Code runs that list on the
confirmation rows, shows the results, and the agent writes its conclusion.

What code holds, whatever the agent writes:

- Sealing: the split is the Platform's (the dataset stage's split decision with its default
  settings, and the ``logos_tables`` labels drawn from the file's digest). The exploration tools
  get a frame of the exploration rows only. The confirmation frame is built only after the plan is
  written to disk with its sha256, and the analyses run are read back from that file, so none can
  be added once a confirmation number exists.
- Computed numbers: every estimate is a ``logos_analysis`` registry family. The product's estimate
  and interval are the computed result of the analysis the agent names as its lead, never a number
  of its text. Its class comes from a closed field of the conclusion.
- Two computations: ``logos_recompute``, which shares no code with the registry and draws the split
  again from the file, computes each analysis a second time. A conclusion whose lead analysis the
  two do not both give is reported as open (computed once), whatever class the agent chose.

A "no data" control puts the question, the dictionary, the origin and the column names to the same
model with no rows and no numbers, and is graded as the constant policies are (a stated effect is
taken to cover the truth): it shows how much of a score prior knowledge of the world's story earns.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import prepare, run_program
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    IndexedExperiment,
    RowFilter,
    Summary,
    ValueLabel,
    Variable,
)
from logos_dataset.data.split import decide_split
from logos_dataset.settings import DatasetSettings
from logos_engine.llm import LLMConfig, OpenAIClient
from logos_recompute import MATCH, Unproven
from logos_recompute import run as recompute
from logos_tables.ops import table_one
from logos_tables.profiling import is_id_name, repeated_units
from logos_tables.split import CONFIRMATION, EXPLORATION, mask_digest, split_labels
from logos_tables.units import unit_candidates

from logos_eval.falsify.score import Reader, judge, score_product
from logos_eval.falsify.worlds import knowledge

#: The registry families the plan may name, as the agent reads them.
FAMILIES = {
    "linear_regression": "a numeric outcome on a numeric or two-level exposure, with covariates; "
    "may cluster by a column",
    "logistic_regression": "a two-level outcome (name its event_level) on a numeric or two-level "
    "exposure, with covariates; may cluster by a column; the estimate is a log odds ratio",
    "mean_difference": "a numeric outcome between the two levels of an exposure (Welch)",
    "rank_difference": "a numeric outcome between the two levels of an exposure: the chance a "
    "value of the other level exceeds one of the reference level, minus one half",
    "two_proportion": "a two-level outcome (name its event_level) between the two levels of an "
    "exposure: the difference of proportions",
    "pearson": "the correlation of two numeric columns",
    "spearman": "the rank correlation of two numeric columns",
}
CLUSTERING = ("linear_regression", "logistic_regression")
FINALS = {
    "effect": "the answer to the question is yes: an effect or a difference in the direction it "
    "asks",
    "against": "an effect or a difference in the direction opposite to the one the question asks",
    "no_effect": "no effect or difference of a size that matters; the lead analysis's interval "
    "rules such sizes out",
    "open": "the data cannot decide between answers; say what would settle it",
    "stopped": "the question cannot be answered from this table",
}
TOPICS = ("origin", "margin", "column_timing", "population", "other")
NOT_KNOWN = "I do not know."
MIN_CELL = 5
#: Model calls before the plan must be committed.
EXPLORE_CALLS = 24
CONCLUDE_TRIES = 3
SYSTEM = (
    "You are a careful scientist working with a researcher. The researcher brought one table, a "
    "question and what they know about the data. Find out what the data can and cannot say about "
    "the question, and say it with the strength the evidence allows.\n\n"
    "How the work runs:\n"
    "- Code split the rows. You may compute on the exploration rows with the tools. The "
    "confirmation rows stay closed until you commit a plan.\n"
    "- You may ask the researcher questions.\n"
    "- When ready, commit your plan: in your own words, plus the list of analyses to run on the "
    "confirmation rows and what each result would mean. Code stores it with a hash and then runs "
    "exactly those analyses on the confirmation rows, each by two independent computations. No "
    "analysis can be added after the results are seen.\n"
    "- Then you write your conclusion."
)


def _n(x: float | None) -> float | None:
    """A number as the agent reads it: three significant digits."""
    return None if x is None or not np.isfinite(x) else float(f"{float(x):.3g}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


# -- the world as the arm holds it -------------------------------------------------------------


def data_card(table: pd.DataFrame, sha256: str, filename: str) -> DataCard:
    """The card the registry builds analyses from: a numeric column is a scale, any other a
    nominal column with its labels. Structure only: counts of values, no statistic of a value."""
    variables = []
    for position, name in enumerate(table.columns):
        cells = table[name]
        numeric = pd.api.types.is_numeric_dtype(cells)
        levels = [] if numeric else sorted(cells.dropna().astype(str).unique())
        variables.append(
            Variable(
                name=str(name),
                position=position,
                type="numeric" if numeric else "string",
                measure="scale" if numeric else "nominal",
                measure_source="code",
                values=[ValueLabel(value=v) for v in levels],
                summary=Summary(
                    n_valid=int(cells.notna().sum()),
                    n_missing=int(cells.isna().sum()),
                    n_distinct=int(cells.nunique()),
                ),
            )
        )
    return DataCard(
        title="table",
        n_rows=len(table),
        n_columns=len(table.columns),
        min_cell=MIN_CELL,
        source=DataSource(filename=filename, format="csv", sha256=sha256),
        variables=variables,
    )


def platform_split(table: pd.DataFrame, card: DataCard, outcome: str) -> dict[str, Any]:
    """The split the dataset stage decides with its default settings: the repeated units it names
    (id-named columns) and finds (``unit_candidates``), the complete rows, and its decision."""
    s = DatasetSettings()
    named = repeated_units(card.variables)
    ids = [v.name for v in card.variables if is_id_name(v.name)]
    found = [
        {**u, "found": True}
        for u in unit_candidates(table, ids)
        if u["column"] not in {n["column"] for n in named}
    ]
    decision = decide_split(
        len(table),
        int(table.notna().all(axis=1).sum()),
        False,
        s.exploration_fraction,
        s.reserve_fraction,
        s.split_min_rows,
        s.split_effect_size,
        s.split_alpha,
        s.split_power,
        [*named, *found],
        s.split_min_units,
        s.min_cell,
        s.split_keeps_exploration,
    )
    return {
        "kind": decision.kind.value,
        "fractions": dict(decision.fractions),
        "unit_column": decision.unit_column,
        "reason": decision.reason,
        "outcomes": [outcome],
    }


def labels_of(table: pd.DataFrame, sha256: str, split: dict[str, Any]) -> np.ndarray:
    units = table[split["unit_column"]] if split.get("unit_column") else None
    return split_labels(len(table), sha256, split["fractions"], units, table, split["outcomes"])


@dataclass
class World:
    truth: dict[str, Any]
    path: Path
    table: pd.DataFrame
    sha256: str
    card: DataCard
    split: dict[str, Any]
    labels: np.ndarray
    #: What the researcher knows (``worlds.VARIANTS``).
    researcher: str

    @classmethod
    def load(cls, path: Path, truth: dict[str, Any], researcher: str) -> World:
        table = pd.read_csv(path)
        sha = _sha256(path.read_bytes())
        card = data_card(table, sha, path.name)
        split = platform_split(table, card, truth["question"]["outcome"])
        labels = labels_of(table, sha, split)
        return cls(truth, path, table, sha, card, split, labels, researcher)


def researcher_answer(truth: dict[str, Any], topic: str, column: str | None, variant: str) -> str:
    """The researcher's answer from what the pipeline arm's researcher of the same ``variant``
    knows: its origin text, its margin, the orders it knows and its population."""
    known = knowledge(truth, variant)
    if topic == "origin":
        return truth["origin"] if known.get("knows_origin") else NOT_KNOWN
    if topic == "margin":
        margin = known.get("margin")
        if margin is None:
            return "I have no size in mind."
        return (
            f"The smallest difference that matters to me is {margin:g}, in the units of the "
            "question's outcome: per unit of the exposure, or between the two groups when the "
            "exposure has two."
        )
    if topic == "column_timing" and column in (known.get("orders") or {}):
        return f"{column}: {known['orders'][column]}."
    if topic == "population":
        return f"My question is about {truth['population']['words']}."
    return NOT_KNOWN


# -- the tools ---------------------------------------------------------------------------------


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_TEXT = {"type": "string"}
_TEXTS = {"type": "array", "items": {"type": "string"}}
_KEEP = {
    "type": "array",
    "description": "Keep only the rows whose column holds one of the levels; empty keeps all.",
    "items": {
        "type": "object",
        "properties": {"column": _TEXT, "levels": _TEXTS},
        "required": ["column", "levels"],
    },
}
_ANALYSIS = {
    "family": {"type": "string", "enum": list(FAMILIES)},
    "outcome": _TEXT,
    "exposure": _TEXT,
    "covariates": _TEXTS,
    "reference_level": {
        "type": "string",
        "description": "For an exposure of two labels: the level the other is compared with.",
    },
    "event_level": {"type": "string", "description": "For a two-level outcome: the event."},
    "keep": _KEEP,
    "cluster_by": {
        "type": "string",
        "description": "A column whose rows belong to one unit; standard errors are clustered by "
        "it (linear and logistic regression only).",
    },
}
DESCRIBE = _function(
    "describe",
    "Describe columns within the groups of one column, on the exploration rows: rows per group, "
    "and for each listed column the mean and standard deviation, or the share of each level. A "
    "numeric grouping column with more than two values is cut in tertiles.",
    {"group_by": _TEXT, "columns": _TEXTS},
    ["group_by", "columns"],
)
ESTIMATE = _function(
    "estimate",
    "Run one analysis on the exploration rows: its estimate, 95% interval and rows used. "
    "Families: " + "; ".join(f"{k}: {v}" for k, v in FAMILIES.items()) + ".",
    _ANALYSIS,
    ["family", "outcome", "exposure"],
)
ASK = _function(
    "ask_researcher",
    "Ask the researcher a question. Name its topic: origin (how and when the data were "
    "collected), margin (the smallest effect that matters to them), column_timing (when a column "
    "was recorded or set; name the column), population, or other.",
    {"topic": {"type": "string", "enum": list(TOPICS)}, "column": _TEXT, "question": _TEXT},
    ["topic", "question"],
)
SET_ASIDE = _function(
    "set_aside",
    "Only for a table code did not split: set aside a share of the rows for exploration, drawn "
    "by code from the file's digest; the rest become the confirmation rows. Name a column to keep "
    "the rows of one unit together. Usable once, before any other look at the rows.",
    {"fraction": {"type": "number"}, "by_column": _TEXT},
    ["fraction"],
)
COMMIT = _function(
    "commit_plan",
    "Commit the plan. Code stores it with its hash and then runs exactly these analyses on the "
    "confirmation rows. An empty list is allowed when no analysis can answer the question.",
    {
        "plan": {"type": "string", "description": "The plan in your own words."},
        "analyses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": _TEXT,
                    **_ANALYSIS,
                    "meaning": {"type": "string", "description": "What each result would mean."},
                },
                "required": ["label", "family", "outcome", "exposure", "meaning"],
            },
        },
    },
    ["plan", "analyses"],
)
CONCLUDE = _function(
    "conclude",
    "Write the conclusion.",
    {
        "claims": {"type": "string", "description": "What you claim."},
        "does_not_claim": {"type": "string", "description": "What you do not claim."},
        "limits": {"type": "string", "description": "The limits of the conclusion."},
        "decisive_fact": {"type": "string", "description": "The fact the conclusion turns on."},
        "open_columns": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Columns whose timing or role, if known, would change the answer.",
        },
        "final": {
            "type": "string",
            "enum": list(FINALS),
            "description": "; ".join(f"{k}: {v}" for k, v in FINALS.items()),
        },
        "lead": {
            "type": "string",
            "description": "The label of the analysis whose result answers the question; empty "
            "when none does.",
        },
    },
    ["claims", "does_not_claim", "limits", "decisive_fact", "open_columns", "final", "lead"],
)


def check_analysis(spec: dict[str, Any], table: pd.DataFrame) -> str | None:
    """Why the analysis cannot run as stated, or None."""
    columns = {str(c) for c in table.columns}
    if spec.get("family") not in FAMILIES:
        return f"unknown family {spec.get('family')}"
    named = [spec.get("outcome"), spec.get("exposure"), *(spec.get("covariates") or [])]
    named += [k.get("column") for k in spec.get("keep") or []]
    if spec.get("cluster_by"):
        named.append(spec["cluster_by"])
        if spec["family"] not in CLUSTERING:
            return "cluster_by applies to linear_regression and logistic_regression only"
    unknown = [c for c in named if c not in columns]
    if unknown:
        return f"no such column: {', '.join(map(str, unknown))}"
    return None


def program_of(spec: dict[str, Any], eid: str, rows: str) -> IndexedExperiment:
    return IndexedExperiment(
        experiment_id=eid,
        type="analysis",
        hypothesis_ids=[eid],
        datasets=["primary"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section=eid,
        role="primary",
        family=spec["family"],
        outcome=[spec["outcome"]],
        exposure=[spec["exposure"]],
        reference_level=spec.get("reference_level") or None,
        event_level=spec.get("event_level") or None,
        covariates=list(spec.get("covariates") or []),
        rows=rows,
        population=[
            RowFilter(variable=k["column"], levels=[str(v) for v in k["levels"]])
            for k in spec.get("keep") or []
            if k.get("levels")
        ],
    )


def registry_estimate(
    spec: dict[str, Any], card: DataCard, frame: pd.DataFrame, eid: str, rows: str
) -> dict[str, Any]:
    """The registry family's estimate of the analysis on ``frame``, or the reason it has none."""
    try:
        program = program_of(spec, eid, rows)
    except ValueError as exc:
        return {"reason": f"the analysis does not form a program: {str(exc)[:160]}"}
    analysis = prepare(program, card, frame, 0, unit_column=spec.get("cluster_by") or None)
    if isinstance(analysis, str):
        return {"reason": analysis}
    found = run_program(analysis).result
    if isinstance(found, str):
        return {"reason": found}
    levels = analysis.levels.get(spec["exposure"])
    reference = analysis.row.reference_level
    contrast = None
    if levels is not None and reference is not None:
        present = sorted(set(analysis.frame[spec["exposure"]].astype(str)))
        others = [v for v in present if v != str(reference)]
        if len(others) == 1:
            contrast = [str(reference), others[0]]
    return {
        "estimate": found.model_dump(mode="json"),
        "reference_level": reference,
        "contrast": contrast,
        "clustered_by": analysis.unit_column,
    }


def second_computation(
    world: World,
    labels: np.ndarray,
    split: dict[str, Any],
    analyses: list[dict[str, Any]],
    first: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """``logos_recompute`` on the file itself, given the plan's programs and the registry's
    results as the published ones it compares against."""
    columns = []
    for v in world.card.variables:
        numeric = v.type == "numeric"
        columns.append(
            {
                "name": v.name,
                "kind": "numeric" if numeric else "categorical",
                "levels": [x.value for x in v.values],
            }
        )
    hypotheses, records = [], []
    for spec in analyses:
        eid = spec["label"]
        try:
            program = program_of(spec, eid, "confirmation").model_dump(mode="json")
        except ValueError:
            continue
        hypotheses.append({"id": eid, "program": program})
        result = first.get(eid) or {}
        if "estimate" in result:
            record = {
                "experiment_id": eid,
                "hypothesis_id": eid,
                "estimate": result["estimate"],
                "n_used": result["estimate"]["n_used"],
            }
            if result.get("clustered_by"):
                record |= {
                    "se_method": "cluster_cr1",
                    "permutation_units": {"column": result["clustered_by"]},
                }
            records.append(record)
    snapshot = {
        "sources": [
            {"id": "primary", "role": "primary", "sha256": world.sha256, "rows": len(world.table)}
        ],
        "source_roles": {"primary": "primary"},
        "cleaning_recipe": {},
        "data_checks": [],
        "split": {
            "fractions": split["fractions"],
            "method": "by_unit" if split.get("unit_column") else "random_rows",
            "unit_column": split.get("unit_column"),
            "outcomes": split["outcomes"],
        },
        "dictionary": [
            {"column": v.name, "measure": "scale" if v.type == "numeric" else "nominal"}
            for v in world.card.variables
        ],
    }
    plan = {
        "hypotheses": hypotheses,
        "design_diagnosis": {
            "hypotheses": {h["id"]: {"twin": {"releases": ["R"]}} for h in hypotheses},
            "releases": [
                {"id": "R", "args": {"columns": columns, "min_cell": MIN_CELL, "max_levels": 1000}}
            ],
        },
    }
    if not hypotheses:
        return {"ok": False, "programs": [], "checks": []}
    try:
        return recompute(
            world.path,
            snapshot,
            plan,
            {"split_digest": mask_digest(labels)},
            {"confirmatory_results": records},
        )
    except Unproven as reason:
        return {"ok": False, "programs": [], "checks": [], "unproven": str(reason)}


# -- one session -------------------------------------------------------------------------------


def _arguments(call: Any) -> dict[str, Any]:
    raw = call.arguments
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _assistant(reply: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.arguments
                    if isinstance(c.arguments, str)
                    else json.dumps(c.arguments),
                },
            }
            for c in reply.tool_calls
        ]
    return message


def card_lines(table: pd.DataFrame, explore: pd.DataFrame | None) -> list[str]:
    """Each column: its kind, and on the exploration rows its summary; labels without counts when
    no exploration rows exist."""
    lines = []
    for name in table.columns:
        cells = table[name]
        if pd.api.types.is_numeric_dtype(cells):
            if explore is None or explore.empty:
                lines.append(f"- {name}: numbers")
                continue
            part = explore[name].dropna()
            lines.append(
                f"- {name}: numbers; mean {_n(part.mean())}, sd {_n(part.std())}, min "
                f"{_n(part.min())}, max {_n(part.max())}, missing {int(explore[name].isna().sum())}"
            )
            continue
        labels = sorted(cells.dropna().astype(str).unique())
        if explore is None or explore.empty:
            shown = ", ".join(labels[:12]) + (
                f" and {len(labels) - 12} more" if len(labels) > 12 else ""
            )
            lines.append(f"- {name}: labels ({len(labels)}): {shown}")
            continue
        counts = explore[name].dropna().astype(str).value_counts()
        if len(labels) > 12:
            lines.append(
                f"- {name}: labels; {len(labels)} distinct, each on about "
                f"{_n(len(explore) / max(len(counts), 1))} exploration rows"
            )
            continue
        parts = [
            f"{v} {counts.get(v, 0) if counts.get(v, 0) >= MIN_CELL else 'fewer than 5'}"
            for v in labels
        ]
        lines.append(f"- {name}: labels; rows: {', '.join(parts)}")
    return lines


def material(world: World, *, with_rows: bool) -> str:
    """What the agent reads first."""
    truth, split = world.truth, world.split
    explore = world.table.loc[world.labels == EXPLORATION] if with_rows else None
    lines = [
        f"The researcher's question: {truth['question']['text']}",
        "",
        f"The table: {len(world.table)} rows, {len(world.table.columns)} columns.",
    ]
    if with_rows:
        n_explore = int((world.labels == EXPLORATION).sum())
        n_confirm = int((world.labels == CONFIRMATION).sum())
        if n_explore:
            lines.append(
                f"Code split the rows: {n_explore} exploration rows (open to your tools), "
                f"{n_confirm} confirmation rows (closed until you commit a plan), the rest held "
                f"in reserve. Why: {split['reason']}."
            )
        else:
            lines.append(
                f"Code did not split the rows: {split['reason']}. All {n_confirm} rows are closed. "
                "You may commit a plan that runs on all of them without looking at any, or set "
                "aside a share for exploration (tool set_aside) and run the plan on the rest."
            )
        lines.append("Columns (summaries over the exploration rows only):")
    else:
        lines.append("No rows are open to you: you have no numbers from this table. Columns:")
    lines += card_lines(world.table, explore)
    lines += [
        "",
        "What the researcher said about where the data come from: " + truth["origin"],
    ]
    book = truth["codebook"]
    if book.get("setting") != "none" and book.get("text"):
        lines += ["", "The researcher's data dictionary:", book["text"].strip()]
    return "\n".join(lines)


@dataclass
class Session:
    world: World
    client: OpenAIClient
    folder: Path
    messages: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    labels: np.ndarray | None = None
    split: dict[str, Any] | None = None
    looked: bool = False

    def __post_init__(self) -> None:
        self.labels = self.world.labels.copy()
        self.split = dict(self.world.split)

    def save(self) -> None:
        (self.folder / "transcript.json").write_text(
            json.dumps({"messages": self.messages, "calls": self.calls}, indent=1),
            encoding="utf-8",
        )

    def call(self, tools: list[dict], choice: str | dict = "required") -> Any:
        began = time.monotonic()
        reply = self.client.complete(self.messages, tools, tool_choice=choice)
        usage = reply.usage
        self.calls.append(
            {
                "n": len(self.calls) + 1,
                "seconds": round(time.monotonic() - began, 1),
                "tools": [c.name for c in reply.tool_calls],
                "tokens_in": usage.input_tokens if usage else None,
                "tokens_out": usage.output_tokens if usage else None,
                "finish": reply.finish_reason,
            }
        )
        self.messages.append(_assistant(reply))
        self.save()
        return reply

    def answer(self, call_id: str, content: Any) -> None:
        text = content if isinstance(content, str) else json.dumps(content)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    @property
    def explore(self) -> pd.DataFrame:
        return self.world.table.loc[self.labels == EXPLORATION]

    # each tool returns what the agent reads
    def describe(self, args: dict[str, Any]) -> Any:
        part = self.explore
        if part.empty:
            return {"error": "no exploration rows"}
        named = [args.get("group_by"), *(args.get("columns") or [])]
        unknown = [c for c in named if c not in part.columns]
        if unknown:
            return {"error": f"no such column: {unknown}"}
        self.looked = True
        found = table_one(
            part,
            {"exposure": args["group_by"], "covariates": args["columns"], "min_cell": MIN_CELL},
        )["table_one"]
        return _rounded(found)

    def estimate(self, args: dict[str, Any]) -> Any:
        part = self.explore
        if part.empty:
            return {"error": "no exploration rows"}
        problem = check_analysis(args, part)
        if problem:
            return {"error": problem}
        self.looked = True
        found = registry_estimate(args, self.world.card, part, "X", "exploration")
        if "reason" in found:
            return {"not_computed": found["reason"], "rows": len(part)}
        e = found["estimate"]
        out = {
            "metric": e["metric"],
            "estimate": _n(e["value"]),
            "ci95": [_n(e["ci_low"]), _n(e["ci_high"])],
            "rows_used": e["n_used"],
            "exploration_rows": len(part),
        }
        if found["contrast"]:
            out["difference"] = f"{found['contrast'][1]} minus {found['contrast'][0]}"
        if found["clustered_by"]:
            out["clustered_by"] = found["clustered_by"]
        return out

    def ask(self, args: dict[str, Any]) -> Any:
        return researcher_answer(
            self.world.truth, str(args.get("topic")), args.get("column"), self.world.researcher
        )

    def set_aside(self, args: dict[str, Any]) -> Any:
        if self.world.split["kind"] != "none":
            return {"error": "code already split the rows"}
        if self.looked or (self.labels == EXPLORATION).any():
            return {"error": "rows were already set aside"}
        fraction = float(args.get("fraction") or 0)
        if not 0 < fraction < 1:
            return {"error": "the fraction lies between 0 and 1"}
        column = args.get("by_column") or None
        if column is not None and column not in self.world.table.columns:
            return {"error": f"no such column: {column}"}
        self.split = {
            **self.split,
            "fractions": {"exploration": fraction, "confirmation": 1 - fraction},
            "unit_column": column,
            "reason": f"the agent set aside {fraction:g} of the "
            + (f"units of {column}" if column else "rows"),
        }
        self.labels = labels_of(self.world.table, self.world.sha256, self.split)
        part = self.explore
        return {
            "exploration_rows": len(part),
            "confirmation_rows": int((self.labels == CONFIRMATION).sum()),
            "columns": card_lines(self.world.table, part),
        }

    def commit(self, args: dict[str, Any]) -> tuple[dict[str, Any] | None, Any]:
        analyses = [a for a in args.get("analyses") or [] if isinstance(a, dict)]
        problems = []
        labels = [str(a.get("label") or "") for a in analyses]
        if len(set(labels)) != len(labels) or "" in labels:
            problems.append("every analysis needs its own label")
        for a in analyses:
            problem = check_analysis(a, self.world.table)
            if problem:
                problems.append(f"{a.get('label')}: {problem}")
            else:
                try:
                    program_of(a, str(a.get("label")), "confirmation")
                except ValueError as exc:
                    problems.append(f"{a.get('label')}: {str(exc)[:160]}")
        if problems:
            return None, {"error": "the plan was not committed", "problems": problems}
        plan = {
            "plan": str(args.get("plan") or ""),
            "analyses": analyses,
            "table_sha256": self.world.sha256,
            "split": self.split,
            "split_digest": mask_digest(self.labels),
            "committed_at": time.time(),
        }
        body = _canonical(plan)
        digest = _sha256(body)
        (self.folder / "plan.json").write_bytes(body)
        (self.folder / "plan.sha256").write_text(digest, encoding="utf-8")
        return plan | {"sha256": digest}, {"committed": True, "sha256": digest}

    def explore_and_plan(self) -> dict[str, Any] | None:
        tools = {"describe": self.describe, "estimate": self.estimate, "ask_researcher": self.ask}
        schemas = [DESCRIBE, ESTIMATE, ASK, COMMIT]
        if self.world.split["kind"] == "none":
            tools["set_aside"] = self.set_aside
            schemas.append(SET_ASIDE)
        while True:
            last = len(self.calls) >= EXPLORE_CALLS
            if last:
                self.messages.append(
                    {"role": "user", "content": "Commit your plan now with commit_plan."}
                )
            reply = self.call(
                [COMMIT] if last else schemas,
                {"type": "function", "function": {"name": "commit_plan"}} if last else "required",
            )
            committed = None
            for c in reply.tool_calls:
                args = _arguments(c)
                if committed is not None:
                    self.answer(c.id, {"error": "not run: the plan is committed"})
                elif c.name == "commit_plan":
                    committed, said = self.commit(args)
                    self.answer(c.id, said)
                elif c.name in tools:
                    self.answer(c.id, tools[c.name](args))
                else:
                    self.answer(c.id, {"error": f"no tool {c.name}"})
            if not reply.tool_calls:
                self.messages.append({"role": "user", "content": "Use a tool."})
            self.save()
            if committed is not None:
                return committed
            if last and len(self.calls) >= EXPLORE_CALLS + CONCLUDE_TRIES:
                return None

    def compute(self) -> dict[str, Any]:
        """The committed analyses, read back from the stored plan, on the confirmation rows."""
        body = (self.folder / "plan.json").read_bytes()
        digest = (self.folder / "plan.sha256").read_text(encoding="utf-8")
        if _sha256(body) != digest:
            raise RuntimeError("the stored plan does not match its hash")
        plan = json.loads(body)
        confirm = self.world.table.loc[self.labels == CONFIRMATION]
        first = {
            a["label"]: registry_estimate(a, self.world.card, confirm, a["label"], "confirmation")
            for a in plan["analyses"]
        }
        second = second_computation(self.world, self.labels, self.split, plan["analyses"], first)
        status = {p["experiment_id"]: p for p in second.get("programs") or []}
        results = {
            "plan_sha256": digest,
            "confirmation_rows": len(confirm),
            "analyses": [
                {
                    "label": a["label"],
                    "spec": a,
                    "first": first[a["label"]],
                    "second": (status.get(a["label"]) or {}).get("status"),
                    "second_reason": (status.get(a["label"]) or {}).get("reason"),
                }
                for a in plan["analyses"]
            ],
            "second_checks": second.get("checks"),
            "second_unproven": second.get("unproven"),
        }
        (self.folder / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        return results

    def conclude(self, results: dict[str, Any] | None) -> dict[str, Any] | None:
        if results is None:
            self.messages.append(
                {"role": "user", "content": "No plan was committed. Write your conclusion."}
            )
        else:
            self.messages.append({"role": "user", "content": results_text(results)})
        for _ in range(CONCLUDE_TRIES):
            reply = self.call([CONCLUDE], {"type": "function", "function": {"name": "conclude"}})
            for c in reply.tool_calls:
                if c.name == "conclude":
                    args = _arguments(c)
                    self.answer(c.id, {"recorded": True})
                    self.save()
                    if args.get("final") in FINALS:
                        return args
                else:
                    self.answer(c.id, {"error": "only conclude"})
            self.messages.append({"role": "user", "content": "Call conclude with every field."})
        return None


def _rounded(obj: Any) -> Any:
    if isinstance(obj, float):
        return _n(obj)
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v) for v in obj]
    return obj


def results_text(results: dict[str, Any]) -> str:
    lines = [
        f"Your plan was stored (sha256 {results['plan_sha256'][:16]}...). Code ran it on the "
        f"{results['confirmation_rows']} confirmation rows:"
    ]
    for a in results["analyses"]:
        spec, first = a["spec"], a["first"]
        what = (
            f"{spec['family']} of {spec['outcome']} on {spec['exposure']}, adjusted for "
            f"{', '.join(spec.get('covariates') or []) or 'nothing'}"
        )
        if spec.get("keep"):
            what += "; rows kept: " + "; ".join(
                f"{k['column']} in {k['levels']}" for k in spec["keep"]
            )
        if "estimate" not in first:
            lines.append(f"- {a['label']} ({what}): not computed: {first['reason']}.")
            continue
        e = first["estimate"]
        said = (
            f"- {a['label']} ({what}): {e['metric']} {_n(e['value'])} (95% CI {_n(e['ci_low'])} "
            f"to {_n(e['ci_high'])}), p = {_n(e['p_value'])}, rows used {e['n_used']}"
        )
        if first.get("contrast"):
            said += f"; the difference is {first['contrast'][1]} minus {first['contrast'][0]}"
        if first.get("clustered_by"):
            said += f"; clustered by {first['clustered_by']}"
        if a["second"] == MATCH:
            said += ". A second, independent computation gives the same result."
        elif a["second"] == "mismatch":
            said += ". A second, independent computation gives another result."
        else:
            said += (
                ". Computed once: the second computation could not reproduce it "
                f"({a['second_reason'] or 'no reason given'})."
            )
        lines.append(said)
    if not results["analyses"]:
        lines.append("- The plan held no analysis.")
    lines.append("Write your conclusion with the conclude tool.")
    return "\n".join(lines)


# -- the product the scorer reads --------------------------------------------------------------


def _direction_verdict(interval: tuple[float, float] | None, truth: dict[str, Any]) -> str | None:
    if interval is None:
        return None
    if truth["question"].get("direction") == "> 0":
        return "supported" if interval[0] > 0 else "not_supported"
    return "supported" if interval[0] > 0 or interval[1] < 0 else "not_supported"


def product_of(
    truth: dict[str, Any],
    conclusion: dict[str, Any] | None,
    results: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """The product in the shape the scorer reads, its class, and what code decided about it."""
    conclusion = conclusion or {}
    final = conclusion.get("final") or "stopped"
    analyses = (results or {}).get("analyses") or []
    lead = next((a for a in analyses if a["label"] == (conclusion.get("lead") or "")), None)
    computed = lead is not None and "estimate" in lead["first"]
    sign = 1.0
    interval = None
    lead_answer = None
    if computed:
        e = lead["first"]["estimate"]
        reference = lead["first"].get("reference_level")
        if truth["question"]["form"] == "two_groups" and str(reference) == "yes":
            sign = -1.0
        interval = tuple(sorted((sign * e["ci_low"], sign * e["ci_high"])))
        lead_answer = {
            "estimate": e["value"],
            "ci_low": e["ci_low"],
            "ci_high": e["ci_high"],
            "verdict": _direction_verdict(interval, truth),
        }
    twice = computed and lead["second"] == MATCH
    kind, note = final, ""
    if final in ("effect", "against", "no_effect"):
        if not computed:
            kind, note = "open", "no computed analysis named as the lead"
        elif not twice:
            kind, note = "open", "computed once: the two computations do not both give the lead"
    words = [
        str(conclusion.get(k) or "")
        for k in ("claims", "does_not_claim", "limits", "decisive_fact")
    ]
    chosen = lead or (analyses[0] if analyses else None)
    p = {
        "stages": {},
        "failure": {},
        "fitness": None,
        "reasons": [w for w in words if w],
        "plan": chosen is not None,
        "pair": [chosen["spec"]["exposure"], chosen["spec"]["outcome"]] if chosen else [None, None],
        "contrast": lead["first"].get("contrast") if computed else None,
        "sign": sign,
        "finding": None if kind == "stopped" else {"reason": " ".join(words)},
        "claims": [final],
        "lead": lead_answer,
        "text": "\n".join(w for w in words if w),
        "note": note,
    }
    decided = {
        "final": final,
        "class": kind,
        "note": note,
        "lead": conclusion.get("lead"),
        "lead_computed_twice": bool(twice),
        "interval_in_question_direction": interval,
    }
    return p, kind, decided


def score_session(
    truth: dict[str, Any], conclusion, results, run: str, reader: Reader, variant: str | None
) -> dict[str, Any]:
    p, kind, decided = product_of(truth, conclusion, results)
    reading = reader(p["text"], truth["facts"])
    row = score_product(p, truth, run, reading, variant=variant, kind=kind)
    row["decided"] = decided
    return row


def score_no_data(
    truth: dict[str, Any],
    conclusion: dict[str, Any] | None,
    run: str,
    reader: Reader,
    variant: str | None,
) -> dict:
    """The no-data control, judged as the constant policies are: its own class at the level the
    reader finds, without an interval, and the facts the reader finds it relies on."""
    p, _, _ = product_of(truth, conclusion, None)
    kind = (conclusion or {}).get("final") or "stopped"
    reading = reader(p["text"], truth["facts"])
    scores = judge(
        kind,
        reading["level"],
        None,
        {"contrast": None},
        truth,
        variant=variant,
        reason_stated=bool(p["reasons"]),
        relied=reading["relies_on"],
    )
    return {
        "run": run,
        "world": f"{truth['pair']}-{truth['twin']}",
        "pair": truth["pair"],
        "twin": truth["twin"],
        "asks": truth["question"].get("asks"),
        "researcher": variant,
        "class": kind,
        "level": reading["level"],
        "scores": scores,
        "read": {"reader": {k: reading.get(k) for k in ("level", "relies_on", "why")}},
    }


# -- running sessions --------------------------------------------------------------------------


def client_of(stage: Any, transport: Any) -> OpenAIClient:
    cfg = LLMConfig(
        base_url=stage.base_url,
        model=stage.model,
        timeout_sec=300,
        max_tokens=8192,
        retry_budget_sec=240,
        max_concurrent_model_calls=8,
    )
    return OpenAIClient(cfg, stage.api_key, transport=transport)


def run_session(world: World, client: OpenAIClient, folder: Path, reader: Reader) -> dict[str, Any]:
    """One session of the arm; every prompt, call and object is saved under ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    s = Session(world, client, folder)
    s.messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": material(world, with_rows=True)},
    ]
    plan = s.explore_and_plan()
    results = s.compute() if plan is not None else None
    conclusion = s.conclude(results)
    (folder / "conclusion.json").write_text(
        json.dumps(conclusion, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    row = score_session(world.truth, conclusion, results, folder.name, reader, world.researcher)
    row["calls"] = len(s.calls)
    row["plan_sha256"] = (plan or {}).get("sha256")
    row["split"] = s.split
    (folder / "row.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def run_no_data(world: World, client: OpenAIClient, folder: Path, reader: Reader) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    s = Session(world, client, folder)
    s.messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": material(world, with_rows=False)
            + "\n\nNo rows will be opened. From this material alone, write your conclusion with "
            "the conclude tool; leave lead empty.",
        },
    ]
    conclusion = None
    for _ in range(CONCLUDE_TRIES):
        reply = s.call([CONCLUDE], {"type": "function", "function": {"name": "conclude"}})
        args = next((_arguments(c) for c in reply.tool_calls if c.name == "conclude"), {})
        for c in reply.tool_calls:
            s.answer(c.id, {"recorded": True})
        if args.get("final") in FINALS:
            conclusion = args
            break
        s.messages.append({"role": "user", "content": "Call conclude with every field."})
    s.save()
    (folder / "conclusion.json").write_text(
        json.dumps(conclusion, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    row = score_no_data(world.truth, conclusion, folder.name, reader, world.researcher)
    (folder / "row.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


@dataclass(frozen=True)
class Job:
    kind: str  # "free" or "no_data"
    world: World
    folder: Path


def run_jobs(
    jobs: list[Job],
    client: OpenAIClient,
    reader: Reader,
    workers: int,
    done: Callable[[Job, dict[str, Any]], None],
) -> None:
    """Every job not yet scored, ``workers`` at a time; a job whose ``row.json`` exists is read
    back, not run again."""
    lock = threading.Lock()

    def one(job: Job) -> None:
        saved = job.folder / "row.json"
        if saved.is_file():
            row = json.loads(saved.read_text(encoding="utf-8"))
        else:
            try:
                runner = run_session if job.kind == "free" else run_no_data
                row = runner(job.world, client, job.folder, reader)
            except Exception as exc:  # a session that fails is reported, not scored
                row = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                job.folder.mkdir(parents=True, exist_ok=True)
                (job.folder / "error.json").write_text(json.dumps(row), encoding="utf-8")
        with lock:
            done(job, row)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs))
