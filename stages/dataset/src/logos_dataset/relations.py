"""Infer possible stack and lookup relationships without exposing data values."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import pandas as pd
from pandas.api import types as ptypes

from logos_dataset.combine import SOURCE_COLUMN, _family, _keys, _numeric_key


@dataclass(frozen=True)
class _Edge:
    source: str
    target: str
    key: str
    source_unique: bool
    target_unique: bool
    coverage: float

    @property
    def cardinality(self) -> str:
        source = "one" if self.source_unique else "many"
        target = "one" if self.target_unique else "many"
        return f"{source}-to-{target}"


def _is_key(series: pd.Series) -> bool:
    values = series.dropna()
    if not len(values) or len(values) / len(series) < 0.5:
        return False
    if ptypes.is_datetime64_any_dtype(values) or ptypes.is_bool_dtype(values):
        return False
    if ptypes.is_numeric_dtype(values):
        return bool((values % 1 == 0).all())
    text = values.astype(str).str.strip()
    # Long strings, prose and ISO dates are not useful join keys.
    if text.str.len().gt(100).any() or text.str.contains(r"\s").mean() > 0.1:
        return False
    if text.str.match(r"^\d{4}-\d{2}-\d{2}(?:\b|T)").mean() > 0.5:
        return False
    numeric = pd.to_numeric(text, errors="coerce")
    return not (numeric.notna().all() and (numeric % 1 != 0).any())


def _priority(key: str) -> bool:
    name = key.lower()
    return name == "id" or name.endswith(("_id", "_code", "_key"))


def _compatible(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return set(a.columns) == set(b.columns) and all(
        not a[c].notna().any() or not b[c].notna().any() or _family(a[c]) == _family(b[c])
        for c in a.columns
    )


def _edges(tables: dict[str, pd.DataFrame], heads: list[str]) -> list[_Edge]:
    edges = []
    for left, right in combinations(heads, 2):
        a, b = tables[left], tables[right]
        for key in a.columns.intersection(b.columns):
            if not _is_key(a[key]) or not _is_key(b[key]):
                continue
            numeric = _numeric_key(a[key], b[key])
            av, bv = _keys(a[key], numeric).dropna(), _keys(b[key], numeric).dropna()
            au, bu = not av.duplicated().any(), not bv.duplicated().any()
            for source, target, values, target_values, su, tu in (
                (left, right, av, bv, au, bu),
                (right, left, bv, av, bu, au),
            ):
                if su and not tu:
                    coverage = float(target_values.isin(set(values)).mean())
                else:
                    coverage = float(values.isin(set(target_values)).mean())
                if coverage >= 0.8:
                    edges.append(_Edge(source, target, str(key), su, tu, coverage))
    return edges


def _score(root: str, edges: list[_Edge]) -> int:
    seen = {root}
    frontier = [root]
    count = 0
    while frontier:
        source = frontier.pop(0)
        for edge in edges:
            if (
                edge.source == source
                and edge.target not in seen
                and edge.target_unique
                and edge.coverage >= 0.95
            ):
                seen.add(edge.target)
                frontier.append(edge.target)
                count += not edge.source_unique
    return count


def detect_relations(
    tables: dict[str, pd.DataFrame],
    *,
    sampled: bool = False,
    row_counts: dict[str, int] | None = None,
) -> dict:
    """Suggest a primary, stacks and ordered lookups from named frames.

    ``sampled`` records that the caller supplied sampled rows. The detector does not read files.
    A sampled suggestion is check-level because uniqueness cannot be proved from a sample.
    """
    if not tables:
        return {"primary": None, "resources": [], "stacks": [], "sampled": sampled}
    names = list(tables)
    counts = row_counts or {name: len(table) for name, table in tables.items()}
    heads = list(names)
    stacks = []
    for head in sorted(names, key=lambda n: -counts[n]):
        if head not in heads or SOURCE_COLUMN in tables[head]:
            continue
        group = [head]
        for name in names:
            if name != head and name in heads and _compatible(tables[head], tables[name]):
                group.append(name)
                heads.remove(name)
        if len(group) > 1:
            stacks.append({"head": head, "resources": group})

    edges = _edges(tables, heads)
    primary = max(heads, key=lambda n: (_score(n, edges), counts[n]))
    result = {
        n: {
            "name": n,
            "role": "aside",
            "key": None,
            "via": None,
            "cardinality": None,
            "coverage": None,
            "unique_on_lookup": None,
            "confidence": "none",
            "reason": None,
        }
        for n in names
    }
    result[primary]["role"] = "primary"
    for group in stacks:
        if group["head"] == primary:
            for name in group["resources"][1:]:
                result[name]["role"] = "stack"
    joined = {primary}
    join_order = []
    columns = set(tables[primary].columns)
    if any(r["role"] == "stack" for r in result.values()):
        columns.add(SOURCE_COLUMN)
    while True:
        candidates = [e for e in edges if e.source in joined and e.target not in joined]
        candidates.sort(
            key=lambda e: (e.target_unique, e.coverage >= 0.95, _priority(e.key), e.coverage),
            reverse=True,
        )
        chosen = None
        for edge in candidates:
            clash = (set(tables[edge.target].columns) - {edge.key}) & columns
            reason = "one_to_many" if not edge.target_unique else "column_clash" if clash else None
            confidence = "check" if sampled or edge.coverage < 0.95 else "high"
            entry = result[edge.target]
            if entry["confidence"] == "none":
                entry.update(
                    key=edge.key,
                    via=edge.source,
                    cardinality=edge.cardinality,
                    coverage=edge.coverage,
                    unique_on_lookup=edge.target_unique,
                    confidence=confidence if not reason else "none",
                    reason=reason,
                )
            if not reason and confidence == "high":
                chosen = edge
                break
        if chosen is None:
            break
        entry = result[chosen.target]
        entry.update(
            role="lookup",
            key=chosen.key,
            via=chosen.source,
            cardinality=chosen.cardinality,
            coverage=chosen.coverage,
            unique_on_lookup=True,
            confidence="high",
            reason=None,
        )
        joined.add(chosen.target)
        join_order.append(chosen.target)
        columns.update(tables[chosen.target].columns)
    ordered = (
        [result[primary]]
        + [r for r in result.values() if r["role"] == "stack"]
        + [result[n] for n in join_order]
        + [r for r in result.values() if r["role"] == "aside"]
    )
    return {"primary": primary, "resources": ordered, "stacks": stacks, "sampled": sampled}
