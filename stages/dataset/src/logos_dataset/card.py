"""The data card: build it from the profile, split the rows once, and write it as Markdown."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from logos_contract.artifacts import AccessRecord, DataCard, Disclosure, Split, Variable
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import Fitness
from logos_tables.harmonise import normalise_text
from logos_tables.profiling import is_merged, repeated_units
from logos_tables.recipe import kept_words
from logos_tables.split import coarsest_unit, make_split

if TYPE_CHECKING:
    from logos_tables.reading import Loaded

    from logos_dataset.settings import DatasetSettings

SOURCE_MARKS = {"file": "ᶠ", "codebook": "ᶜᵇ", "code": "ᶜ", "llm": "ᵐ", "researcher": "ʳ"}
LEGEND = "Source of an attribute: ᶠ data file, ᶜᵇ codebook, ᶜ rule in code, ᵐ model, ʳ researcher."
_VALUES_SHOWN = 6
IMPORTED_AWAY_CAVEAT = (
    "this public dataset was imported while the researcher was away: the researcher did not "
    "confirm the import"
)
SCALE_EXTREMES_CAVEAT = "min and max of scale variables are single values of one row each"
_COLUMNS = "# | Name | Label | Type | Measure | Role | Values | Missing | Valid | Flags"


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
) -> DataCard:
    """Validate the card with the contract model; raises ``ValidationError`` when it is wrong.

    ``split`` is the ready split of the table; without it the card splits ``n_rows`` rows, by the
    unit column when a column of the table repeats a unit.
    ``disclosure`` is the level a local runner applied; a Platform file has none."""
    dataset = params.get("dataset") or {}
    source = loaded.source
    if dataset.get("dataset_version_id"):
        source = source.model_copy(update={"dataset_version_id": dataset["dataset_version_id"]})
    unit = coarsest_unit(repeated_units(variables))
    units = loaded.frame[unit] if unit is not None and unit in loaded.frame.columns else None
    rows = loaded.frame if len(loaded.frame) == n_rows else None  # a table not read has no copies
    return DataCard(
        title=dataset.get("name") or PurePosixPath(source.filename).stem,
        description=dataset.get("description") or None,
        n_rows=n_rows,
        n_columns=len(variables),
        min_cell=settings.min_cell,
        source=source,
        variables=variables,
        access=[AccessRecord(actor="code", what="univariate profile of every column", rows="all")],
        split=split or make_split(source.sha256, n_rows, settings, units, rows),
        caveats=[SCALE_EXTREMES_CAVEAT, *([IMPORTED_AWAY_CAVEAT] if imported_away else [])],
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
    the columns the question map or a recipe step names; the others keep the counts of the file."""
    kept = kept_words(steps)
    tidied = {s["column"] for s in steps if s["kind"] == "normalise_text"}
    columns = (counted or {}).get("columns") or {}
    variables = []
    for variable in card.get("variables", []):
        for word in kept.get(variable["name"], []):
            variable = _with_kept_word(variable, word)  # noqa: PLW2901
        if variable["name"] in tidied:
            variable = _with_tidied_text(variable)  # noqa: PLW2901
        if counted and variable["name"] in columns:
            variable = _with_counts(variable, counted, high_missing)  # noqa: PLW2901
        variables.append(variable)
    return {**card, "variables": variables}


# -- Markdown ----------------------------------------------------------------------------


def _cell(text: object) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _mark(source: str | None) -> str:
    return SOURCE_MARKS.get(source or "", "")


def _values_cell(v: Variable, min_cell: int) -> str:
    shown = [x for x in v.values if not x.missing]
    parts = []
    for x in shown[:_VALUES_SHOWN]:
        if is_merged(x.value):  # the merged entry has no count to show
            parts.append(x.value)
            continue
        label = f" ({x.label})" if x.label else ""
        count = f" {x.count}" if x.count is not None else f" <{min_cell}"
        parts.append(f"{x.value}{label}{count}")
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


def _design_line(card: DataCard) -> str:
    design = card.design
    if design is None or not (design.weight or design.cluster or design.strata):
        return "Survey design: none recorded; analyses assume a simple random sample."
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
        f"- {label}: {attributes[key]} (confirmed by the researcher)"
        if confirmed
        else f"- {label}: not confirmed by the researcher; the agent read it as {attributes[key]}"
        for key, label in _ATTRIBUTES
        if attributes.get(key)
    ]
    return lines or ["- not stated yet"]


def _fitness_lines(
    fitness: tuple[Fitness, list[str], list[str]] | None, accepted_by: str | None
) -> list[str]:
    if fitness is None:
        return ["- Verdict: not computed yet; the question map, split or source attributes wait"]
    kind, reasons, rules = fitness
    accepted = f"accepted by the {accepted_by}" if accepted_by else "not accepted"
    return [
        f"- Verdict: {kind.value} ({accepted})",
        *[f"- Reason: {_cell(r)}" for r in reasons],
        *([f"- Rules: {', '.join(rules)}"] if rules else []),
    ]


def render_markdown(
    card: DataCard,
    fitness: tuple[Fitness, list[str], list[str]] | None = None,
    accepted_by: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> str:
    """The card as text a researcher reads. Aggregates only; never a data row.

    With ``attributes`` the card adds the source attributes and the verdict section: the code
    verdict with its reasons and rules (``fitness``, none until it is computed) and who accepted
    it (``accepted_by``, ``researcher`` or ``agent``; None when it is not accepted). An attribute
    reads as a fact only when the researcher confirmed it."""
    source = card.source
    facts = [
        f"File: {source.filename} ({source.format}, {source.size_bytes or 0} bytes)",
        *([f"Member: {source.member}"] if source.member else []),
        *([f"Sheet: {source.sheet}"] if source.sheet else []),
        f"Rows: {card.n_rows}; columns: {card.n_columns}",
        f"Codebook: {source.codebook or 'none'}",
    ]
    if card.split:
        by_unit = f"; by unit of {card.split.unit_column}" if card.split.unit_column else ""
        facts.append(
            f"Split: seed {card.split.seed}; {card.split.n_exploration} exploration rows, "
            f"{card.split.n_confirmation} confirmation rows{by_unit}"
        )
    lines = [f"# {_cell(card.title)}", ""]
    if card.description:
        lines += [card.description.strip(), ""]
    lines += [f"- {fact}" for fact in facts]
    lines += [f"- {_design_line(card)}"]
    lines += ["", "## Access before the plan", ""]
    lines += [
        f"- {a.actor} saw {'no' if a.rows == 'none' else a.rows} rows: {a.what}"
        for a in card.access
    ] or ["- none"]
    if attributes is not None:
        lines += ["", "## Source attributes", "", *_attribute_lines(attributes)]
        lines += ["", "## Fitness for the question", "", *_fitness_lines(fitness, accepted_by)]
        lines += [f"- Counts below {card.min_cell} are never shown"]
    lines += ["", "## Gaps", ""]
    lines += [f"- {gap}" for gap in card.gaps] or ["- none"]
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
    lines += ["", "## Variable View", "", LEGEND, ""]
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
            _values_cell(v, card.min_cell),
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
        lines += ["| Name | Valid | Mean | SD | Min | P25 | Median | P75 | Max |"]
        lines += ["|" + " --- |" * 9]
        for v in scale:
            s = v.summary
            cells = [v.name, _count(s.n_valid), *(_number(x) for x in (s.mean, s.sd, s.min, s.p25))]
            cells += [_number(s.median), _number(s.p75), _number(s.max)]
            lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"
