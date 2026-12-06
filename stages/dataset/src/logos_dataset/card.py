"""The data card: build it from the profile, split the rows once, and write it as Markdown."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from logos_contract.artifacts import AccessRecord, DataCard, Disclosure, Split, Variable
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_tables.harmonise import normalise_text
from logos_tables.profiling import is_merged, merged_value, repeated_units
from logos_tables.recipe import DROP_DUPLICATES, kept_words
from logos_tables.split import coarsest_unit, make_split

from logos_dataset import audit, impact, methods, record

if TYPE_CHECKING:
    from logos_tables.reading import Loaded

    from logos_dataset.settings import DatasetSettings

SOURCE_MARKS = {"file": "ᶠ", "codebook": "ᶜᵇ", "code": "ᶜ", "llm": "ᵐ", "researcher": "ʳ"}
LEGEND = "Source of an attribute: ᶠ data file, ᶜᵇ codebook, ᶜ rule in code, ᵐ model, ʳ researcher."
_VALUES_SHOWN = 6
_CARD_STATISTICS = ("mean", "sd", "min", "p25", "median", "p75", "max")
IMPORTED_AWAY_CAVEAT = (
    "this public dataset was imported while the researcher was away: the researcher did not "
    "confirm the import"
)
#: What the Platform tells the stage of the connection a dataset was read through. The text of a
#: query is not among them: a model never sees a statement the researcher wrote.
CONNECTION_FACTS = ("connection_kind", "fetched_at", "selection")
QUERY_SELECTION_CAVEAT = (
    "the rows are the result of a query the researcher wrote, which chose who is in the file: "
    "the researcher confirms that the query keeps the people the question is about"
)
SCALE_EXTREMES_CAVEAT = (
    "the lowest and highest value shown for a scale column each belong to one row: unlike the "
    "listed values, they are shown even when fewer than the smallest reported group share them"
)
_COLUMNS = "# | Name | Label | Type | Measure | Role | Values | Missing | Valid | Flags"


def split_of(
    loaded: Loaded, variables: list[Variable], settings: DatasetSettings, n_rows: int
) -> Split:
    """The split of the table of ``loaded``: by the unit column when a column of the table repeats
    a unit, and with the copies of a row kept together. It reads the table and the file's hash only,
    so it can be drawn while the answers the rest of the card waits for are computed."""
    unit = coarsest_unit(repeated_units(variables))
    units = loaded.frame[unit] if unit is not None and unit in loaded.frame.columns else None
    rows = loaded.frame if len(loaded.frame) == n_rows else None  # a table not read has no copies
    return make_split(loaded.source.sha256, n_rows, settings, units, rows)


def build_card(
    loaded: Loaded,
    variables: list[Variable],
    settings: DatasetSettings,
    params: dict[str, Any],
    gaps: list[str],
    n_rows: int,
    split: Split | None = None,
    disclosure: Disclosure | None = None,
    imported_away: bool = False,
    draw_split: bool = True,
) -> DataCard:
    """Validate the card with the contract model; raises ``ValidationError`` when it is wrong.

    ``split`` is the ready split of the table; without it the card splits ``n_rows`` rows, by the
    unit column when a column of the table repeats a unit, unless ``draw_split`` is false: the
    card is then built with no split, which a later job puts into it.
    ``disclosure`` is the level a local runner applied; a Platform file has none."""
    dataset = params.get("dataset") or {}
    source = loaded.source
    if dataset.get("dataset_version_id"):
        source = source.model_copy(update={"dataset_version_id": dataset["dataset_version_id"]})
    read = {k: dataset[k] for k in CONNECTION_FACTS if dataset.get(k)}
    if read:
        source = source.model_copy(update=read)
    return DataCard(
        title=dataset.get("name") or PurePosixPath(source.filename).stem,
        description=dataset.get("description") or None,
        n_rows=n_rows,
        n_columns=len(variables),
        min_cell=settings.min_cell,
        source=source,
        variables=variables,
        access=[AccessRecord(actor="code", what="univariate profile of every column", rows="all")],
        split=split or (split_of(loaded, variables, settings, n_rows) if draw_split else None),
        caveats=[
            SCALE_EXTREMES_CAVEAT,
            *([IMPORTED_AWAY_CAVEAT] if imported_away else []),
            *([QUERY_SELECTION_CAVEAT] if source.selection == "query" else []),
        ],
        gaps=gaps,
        disclosure=disclosure,
    )


# -- the card of the cleaned table -------------------------------------------------------


def _ranks_before(entry: Mapping[str, Any], count: int | None) -> bool:
    """Whether a level of ``count`` rows goes before ``entry``: the card lists levels most frequent
    first, then the merged entry, then the missing codes."""
    held = entry.get("count")
    return bool(entry.get("missing")) or held is None or (count is not None and held < count)


def _with_kept_word(variable: dict[str, Any], word: str) -> dict[str, Any]:
    """``variable`` with ``word`` as a level instead of a missing code. A card that lists no other
    level of the column lists none: a level listed alone makes every other value unlisted."""
    values = variable["values"]
    entry = next((x for x in values if x["value"] == word and x.get("missing")), None)
    rest = [x for x in values if x is not entry]
    if entry is not None and any(not x.get("missing") for x in rest):
        at = next(
            (i for i, x in enumerate(rest) if _ranks_before(x, entry.get("count"))), len(rest)
        )
        rest = [*rest[:at], {**entry, "missing": False}, *rest[at:]]
    codes = [c for c in variable["missing_values"] if c != word]
    source = variable.get("missing_source") if codes else None
    return {**variable, "values": rest, "missing_values": codes, "missing_source": source}


def _with_tidied_text(variable: dict[str, Any]) -> dict[str, Any]:
    """``variable`` spelled as a ``normalise_text`` step leaves its cells: levels that now read
    alike are one level, whose count is withheld when one of theirs is."""
    entries: dict[tuple[str, bool], dict[str, Any]] = {}
    for entry in variable["values"]:
        value = entry["value"] if is_merged(entry["value"]) else normalise_text(entry["value"])
        key = (value, bool(entry.get("missing")))
        if key not in entries:
            entries[key] = {**entry, "value": value}
            continue
        held = entries[key]
        counts = (held.get("count"), entry.get("count"))
        held["count"] = None if None in counts else sum(counts)
        held["label"] = held.get("label") or entry.get("label")
    codes = list(dict.fromkeys(normalise_text(c) for c in variable["missing_values"]))
    return {**variable, "values": list(entries.values()), "missing_values": codes}


def columns_recounted(steps: Sequence[Mapping[str, Any]], counted: Sequence[str]) -> list[str]:
    """The columns of ``counted`` whose values the recipe changes: those a step names, and all of
    them when a step drops rows."""
    if any(step["kind"] == DROP_DUPLICATES for step in steps):
        return list(counted)
    stepped = {step["column"] for step in steps}
    return [column for column in counted if column in stepped]


def listed_levels(variable: Mapping[str, Any]) -> list[str]:
    """The levels a card entry lists by name; the merged entry of rare levels is not a level."""
    values = variable["values"]
    return [x["value"] for x in values if not x.get("missing") and not is_merged(x["value"])]


def rare_levels(variable: Mapping[str, Any] | None) -> int:
    """How many levels of a card entry are too rare to list by name (each below ``min_cell``); a
    model never sees their names, so code alone decides what happens to them."""
    if variable is None:
        return 0
    merged = next((x["value"] for x in variable["values"] if is_merged(x["value"])), None)
    found = None if merged is None else re.search(r"\d+", merged)
    return int(found.group()) if found else 0


def _signed_number(number: Mapping[str, Any] | None) -> float | None:
    """A number a table answer gives as a size and a sign."""
    if number is None:
        return None
    return -number["abs"] if number["negative"] else number["abs"]


def _with_level_rows(
    values: Sequence[Mapping[str, Any]], rows: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """``values`` with the rows of the cleaned table: a level no cell holds goes, the merged entry
    says how many levels are not listed, and the missing codes stay as they are."""
    counts = rows["counts"]
    levels = [
        {**x, "count": counts.get(x["value"], x.get("count"))}
        for x in values
        if not x.get("missing") and not is_merged(x["value"]) and counts.get(x["value"]) != 0
    ]
    unlisted = rows["unlisted"]
    merged = (
        [{"value": merged_value(unlisted), "label": None, "count": None, "missing": False}]
        if unlisted
        else []
    )
    return [*levels, *merged, *(dict(x) for x in values if x.get("missing"))]


def _recounted_row(
    variable: dict[str, Any], counted: Mapping[str, Any], changed: bool
) -> dict[str, Any]:
    """``variable`` with what ``counted`` recomputed for it on the cleaned table: its statistics
    and the rows of its levels. The tokens of a multi-response column are not counted there, so
    a count the recipe may have changed is withheld."""
    name = variable["name"]
    statistics = counted.get("statistics") or {}
    if name in statistics:
        found = statistics[name] or {}
        numbers = {key: _signed_number(found.get(key)) for key in _CARD_STATISTICS}
        variable = {**variable, "summary": {**variable["summary"], **numbers}}
    rows = (counted.get("level_rows") or {}).get(name)
    if rows is not None:
        return {**variable, "values": _with_level_rows(variable["values"], rows)}
    if changed and variable.get("kind") == "multi_response":
        return {**variable, "values": [{**x, "count": None} for x in variable["values"]]}
    return variable


def _with_counts(
    variable: dict[str, Any], counted: Mapping[str, Any], high_missing: float
) -> dict[str, Any]:
    """``variable`` with the filled cells and the levels ``counted`` holds for it on the cleaned
    table, and the flags those counts decide."""
    name, rows = variable["name"], counted["rows"]
    filled = counted["columns"][name]
    summary = {**variable["summary"], "n_valid": filled, "n_missing": rows - filled}
    flags = [f for f in variable["flags"] if f != "high_missing"]
    if rows and (rows - filled) / rows > high_missing:
        flags.append("high_missing")
    distinct = (counted.get("distinct") or {}).get(name)
    if distinct is not None and variable["type"] != "date" and variable["kind"] != "multi_response":
        summary["n_distinct"] = distinct
        flags = [f for f in flags if f != "constant"] + (["constant"] if distinct <= 1 else [])
    return {**variable, "summary": summary, "flags": flags}


def after_recipe(
    card: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    counted: Mapping[str, Any] | None = None,
    high_missing: float = 1.0,
) -> dict[str, Any]:
    """``card`` as the table the recipe leaves reads: the card an analysis of that table needs.
    ``counted`` holds the rows, and per column the filled cells and the levels, of that table for
    the columns the question map or a recipe step names, and the statistics and the rows of each
    level of the columns the recipe changes, so one row of the card describes one table; the
    others keep the counts of the file."""
    kept = kept_words(steps)
    tidied = {s["column"] for s in steps if s["kind"] == "normalise_text"}
    columns = (counted or {}).get("columns") or {}
    changed = set(columns_recounted(steps, list(columns)))
    # a step may recode a 0, and a step that drops rows changes every column: no count of the
    # file's zeros is left for a column the recipe changes, whether or not it is recounted
    unzeroed = set(columns_recounted(steps, [v["name"] for v in card.get("variables", [])]))
    variables = []
    for variable in card.get("variables", []):
        name = variable["name"]
        if name in unzeroed:
            variable = {**variable, "summary": {**variable["summary"], "n_zero": None}}  # noqa: PLW2901
        for word in kept.get(name, []):
            variable = _with_kept_word(variable, word)  # noqa: PLW2901
        if name in tidied:
            variable = _with_tidied_text(variable)  # noqa: PLW2901
        if counted and name in columns:
            variable = _with_counts(variable, counted, high_missing)  # noqa: PLW2901
            variable = _recounted_row(variable, counted, name in changed)  # noqa: PLW2901
        variables.append(variable)
    return {**card, "variables": variables}


def _few_apart(before: float | None, after: float | None, min_cell: int) -> bool:
    return before is not None and after is not None and 0 < abs(before - after) < min_cell


def _changed_by_few(stored: Mapping[str, Any], after: Mapping[str, Any], min_cell: int) -> bool:
    """Whether the filled cells, or the rows of one level, differ between two cards of a column by
    fewer than ``min_cell``."""
    filled = stored["summary"].get("n_valid"), after["summary"].get("n_valid")
    if _few_apart(*filled, min_cell):
        return True
    counts = {x["value"]: x.get("count") for x in stored.get("values") or []}
    return any(
        _few_apart(counts.get(x["value"]), x.get("count"), min_cell)
        for x in after.get("values") or []
    )


def _without_numbers(variable: dict[str, Any]) -> dict[str, Any]:
    summary = {
        k: None if k in ("n_valid", "n_missing", "n_zero", *_CARD_STATISTICS) else v
        for k, v in variable["summary"].items()
    }
    values = [{**x, "count": None} for x in variable.get("values") or []]
    return {**variable, "summary": summary, "values": values}


def without_small_changes(
    card: Mapping[str, Any], file_card: Mapping[str, Any], min_cell: int
) -> dict[str, Any]:
    """``card`` with no count and no statistic of a column the recipe changed by fewer than
    ``min_cell`` cells. A model reads the card of the file and a rerun of the stage publishes a
    second card, so the difference between two cards would give those cells and their count back,
    whatever each card withholds alone."""
    stored = {v["name"]: v for v in file_card.get("variables", [])}
    return {
        **card,
        "variables": [
            _without_numbers(v)
            if v["name"] in stored and _changed_by_few(stored[v["name"]], v, min_cell)
            else v
            for v in card.get("variables", [])
        ],
    }


# -- Markdown ----------------------------------------------------------------------------


def _cell(text: object) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _mark(source: str | None) -> str:
    return SOURCE_MARKS.get(source or "", "")


def _values_cell(v: Variable) -> str:
    shown = [x for x in v.values if not x.missing]
    parts = []
    for x in shown[:_VALUES_SHOWN]:
        if is_merged(x.value):  # the merged entry has no count to show
            parts.append(x.value)
            continue
        label = f" ({x.label})" if x.label else ""
        # a count can be withheld because it would give a small one back, whatever its own size
        parts.append(f"{x.value}{label} {_count(x.count)}")
    if len(shown) > _VALUES_SHOWN:
        parts.append(f"+{len(shown) - _VALUES_SHOWN} more")
    return ("; ".join(parts) + _mark(v.values_source)) if parts else ""


def _count(n: int | None) -> int | str:
    """A count of the summary, or the word for one withheld as small or as the complement of a
    small one."""
    return "withheld" if n is None else n


def _missing_cell(v: Variable) -> str:
    codes = ", ".join(v.missing_values)
    missing = _count(v.summary.n_missing)
    return f"{missing}" + (f" ({codes}){_mark(v.missing_source)}" if codes else "")


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def _design_line(card: DataCard, attributes: Mapping[str, Any] | None) -> str:
    """The survey design of the card. Only a source stated to be a probability sample may be said
    to be analysed as a simple random sample: of any other, no such promise holds."""
    design = card.design
    if design is None or not (design.weight or design.cluster or design.strata):
        if (attributes or {}).get("sampling") == "probability":
            return "Survey design: none recorded; analyses assume a simple random sample."
        return (
            "Survey design: none recorded, and the source is not stated to be a probability "
            "sample: no weights apply and results describe the rows of this table."
        )
    slots = [(k, getattr(design, k)) for k in ("weight", "cluster", "strata")]
    return "Survey design: " + ", ".join(f"{k} {name}" for k, name in slots if name)


_ATTRIBUTES = (
    ("measurement", "Measurement"),
    ("design", "Design"),
    ("sampling", "Sampling"),
    ("larger_set", "Larger set"),
    ("represents", "Sample represents the larger set"),
)


def _attribute_lines(attributes: Mapping[str, Any]) -> list[str]:
    """One line per source attribute. An unconfirmed one is the agent's guess, never a fact."""
    confirmed = bool(attributes.get("confirmed"))
    lines = [
        f"- {label}: {record.attribute_words(attributes[key])} (confirmed by the researcher)"
        if confirmed
        else f"- {label}: not confirmed by the researcher; the agent read it as "
        f"{record.attribute_words(attributes[key])}"
        for key, label in _ATTRIBUTES
        if attributes.get(key)
    ]
    return lines or ["- not stated yet"]


def _split_line(card: DataCard) -> str | None:
    if not card.split:
        return None
    by_unit = f"; by unit of {card.split.unit_column}" if card.split.unit_column else ""
    explored = f"{card.split.n_exploration} exploration rows, " if card.split.n_exploration else ""
    kept = f", {card.split.n_reserve} reserve rows" if card.split.n_reserve else ""
    return (
        f"Split: seed {card.split.seed}; {explored}{card.split.n_confirmation} "
        f"confirmation rows{kept}{by_unit}"
    )


def _question_of(snapshot: DatasetSnapshot | None) -> str | None:
    rows = snapshot.question_map if snapshot is not None else []
    return next((r["question"] for r in rows if r.get("question")), None)


def _first_page(
    card: DataCard,
    fitness: tuple[Fitness, list[str], list[str]] | None,
    accepted_by: str | None,
    attributes: Mapping[str, Any] | None,
    snapshot: DatasetSnapshot | None,
) -> list[str]:
    """The verdict, the pairs, the rows, the cleaning and the limits: what a reader needs first."""
    pairs = snapshot.pair_fitness if snapshot is not None else []
    lines: list[str] = []
    if attributes is not None:
        question = _question_of(snapshot)
        lines += ["", "## The question and the verdict", ""]
        lines += [f"- Question: {_cell(question)}" if question else "- Question: not mapped yet"]
        lines += record.verdict_lines(fitness, accepted_by, pairs)
        lines += [f"- Counts below {card.min_cell} are never shown"]
    if pairs:
        lines += ["", "## What the data can carry, pair by pair", "", *record.pair_table(pairs)]
    if snapshot is not None and (computed := record.computed_lines(snapshot)):
        lines += ["", "## What was computed for the next stages", "", *computed]
    if snapshot is not None:
        steps = record.row_flow(card, snapshot)
        lines += ["", "## Rows from the file to the analysis", "", *record.flow_lines(steps)]
        missing = record.missing_by_question(card, snapshot)
        if missing:
            lines += ["", "## Missing answers by variable of the question", ""]
            lines += record.missing_lines(missing)
        lines += ["", "## Cleaning", "", *record.recipe_lines(snapshot.cleaning_recipe)]
    limits = snapshot.table_limits if snapshot is not None else fitness[1] if fitness else []
    if limits:
        lines += [
            "",
            "## Limits of the table",
            "",
            *[f"- {record.plain(_cell(r))}" for r in limits],
        ]
    return lines


def render_markdown(
    card: DataCard,
    fitness: tuple[Fitness, list[str], list[str]] | None = None,
    accepted_by: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    snapshot: DatasetSnapshot | None = None,
    meaning_sources: Mapping[str, int] | None = None,
    provenance: Mapping[str, Any] | None = None,
    key_points: Sequence[Mapping[str, Any]] = (),
    method_lines: Sequence[str] = (),
    group_lines: Sequence[str] = (),
    variant_lines: Sequence[str] = (),
    fix_lines: Sequence[str] = (),
    order_lines: Sequence[str] = (),
    confirm_lines: Sequence[str] = (),
    provided_by_author: bool = False,
    origin: Mapping[str, Any] | None = None,
    asked_lines: Sequence[str] = (),
) -> str:
    """The card as text a researcher reads. Aggregates only; never a data row.

    The first page comes first: with ``attributes`` the question and the verdict (``fitness``, none
    until it is computed, and who accepted it: ``accepted_by``, ``researcher``, None when it is not
    accepted), and with ``snapshot`` the pairs, the rows and the cleaning. The source and how to
    cite it follow, and the variables are an appendix. An attribute reads as a fact only when the
    researcher confirmed it."""
    lines = [f"# {_cell(card.title)}"]
    if card.description:
        lines += ["", card.description.strip()]
    if key_points:
        lines += ["", "## What to know first", "", *impact.lines(key_points)]
    lines += _first_page(card, fitness, accepted_by, attributes, snapshot)
    if asked_lines:
        lines += ["", "## What you asked the card to state", "", *asked_lines]
    if fix_lines:
        lines += ["", "## Values code changed by itself", "", *fix_lines]
    if attributes is not None:
        lines += ["", "## Source attributes", "", *_attribute_lines(attributes)]
    if snapshot is not None and attributes is not None:
        lines += ["", "## Methods (copy into the paper)", ""]
        lines += [methods.paragraph(card, snapshot, fitness, accepted_by, attributes)]
    if variant_lines:
        lines += ["", "## Variants of your question", "", *variant_lines]
    if group_lines:
        lines += ["", "## Proposed groups of labels", "", *group_lines]
    if order_lines:
        lines += ["", "## Ordered labels coded as numbers", "", *order_lines]
    if confirm_lines:
        lines += ["", "## Readings you confirmed", "", *confirm_lines]
    if method_lines:
        lines += ["", "## What the documentation says of the method", "", *method_lines]
    if attributes is not None:
        came = record.provenance_lines(provenance, origin)
        lines += ["", "## Where the data came from", "", *came]
    lines += ["", "## Open items", "", *(record.open_items(card) or ["- none"])]
    lines += ["", "## Source and how to cite it", ""]
    cited = record.source_lines(card)
    if provided_by_author and not card.source.citation:
        cited[-1] = "- How to cite: none; the data were provided by the author"
    lines += [*cited, f"- Rows: {card.n_rows}; columns: {card.n_columns}"]
    lines += [f"- {_design_line(card, attributes)}"]
    if snapshot is not None and attributes is not None:
        found = audit.lines(card, snapshot, accepted_by, attributes, meaning_sources or {})
    else:
        found = audit.reads(card) or ["- none"]
    if split := _split_line(card):
        found.append(f"- {split}")
    lines += ["", "## Audit: who decided what, and what was read", "", *found]
    if card.decisions:
        lines += ["", "## Decisions", ""]
        lines += [
            f"- {_cell(d.question)} → {_cell(d.label)}"
            + (f" ({_cell(d.note)})" if d.note else "")
            + f", {d.by}"
            for d in card.decisions
        ]
    if card.caveats:
        lines += ["", "## Caveats", "", *[f"- {c}" for c in card.caveats]]
    lines += ["", "## Appendix: variables", "", LEGEND, ""]
    lines += [f"| {_COLUMNS} |", "|" + " --- |" * 10]
    for v in card.variables:
        label = f"{v.label}{_mark(v.label_source)}" if v.label else ""
        row = [
            v.position + 1,
            v.name,
            label,
            v.type,
            f"{v.measure}{_mark(v.measure_source)}",
            v.role,
            _values_cell(v),
            _missing_cell(v),
            _count(v.summary.n_valid),
            ", ".join(v.flags),
        ]
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    scale = [
        v for v in card.variables if v.measure in NUMERIC_MEASURES and v.summary.mean is not None
    ]
    if scale:
        counted = any(v.measure == "count" for v in scale)
        lines += ["", f"## {'Scale and count' if counted else 'Scale'} variables", ""]
        scopes = sorted({v.summary.statistics_scope or "all rows" for v in scale})
        lines += [f"Statistics are read in: {', '.join(scopes)}.", ""]
        lines += ["| Name | Valid (rows read) | Mean | SD | Min | P25 | Median | P75 | Max |"]
        lines += ["|" + " --- |" * 9]
        for v in scale:
            s = v.summary
            read = s.n_zero_of if s.statistics_scope else s.n_valid
            cells = [v.name, _count(read), *(_number(x) for x in (s.mean, s.sd, s.min, s.p25))]
            cells += [_number(s.median), _number(s.p75), _number(s.max)]
            lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"
