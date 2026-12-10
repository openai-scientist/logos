"""Infer possible stack and lookup relationships without exposing data values."""

from __future__ import annotations

from collections.abc import Callable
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
    if pd.to_numeric(text.iloc[:1], errors="coerce").isna().any():
        return True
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


def _edges(tables: dict[str, pd.DataFrame], heads: list[str], key_stats=None) -> list[_Edge]:
    edges = []
    key_cache: dict[tuple[str, str], bool] = {}

    def is_key_col(name: str, col: str) -> bool:
        pair = (name, col)
        cached = key_cache.get(pair)
        if cached is None:
            cached = _is_key(tables[name][col])
            key_cache[pair] = cached
        return cached

    for left, right in combinations(heads, 2):
        a, b = tables[left], tables[right]
        for key in a.columns.intersection(b.columns):
            if not is_key_col(left, key) or not is_key_col(right, key):
                continue
            numeric = _numeric_key(a[key], b[key])
            av, bv = _keys(a[key], numeric).dropna(), _keys(b[key], numeric).dropna()
            au, bu = not av.duplicated().any(), not bv.duplicated().any()
            if key_stats:
                au, bv_in_a = key_stats(left, key, numeric, bv)
                bu, av_in_b = key_stats(right, key, numeric, av)
            else:
                av_in_b = bv_in_a = None
            for source, target, values, target_values, su, tu, forward, reverse in (
                (left, right, av, bv, au, bu, av_in_b, bv_in_a),
                (right, left, bv, av, bu, au, bv_in_a, av_in_b),
            ):
                if su and not tu:
                    coverage = (
                        reverse if key_stats else float(target_values.isin(set(values)).mean())
                    )
                else:
                    coverage = (
                        forward if key_stats else float(values.isin(set(target_values)).mean())
                    )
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
    key_stats: Callable | None = None,
) -> dict:
    """Suggest a primary, stacks and ordered lookups from named frames.

    ``sampled`` records that the caller supplied sampled rows. The detector does not read files.
    ``key_stats``, when supplied, checks full-column uniqueness and sample coverage.
    Otherwise sampled suggestions are check-level because uniqueness cannot be proved.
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

    edges = _edges(tables, heads, key_stats)
    stack_heads = {group["head"] for group in stacks}
    eligible = [name for name in heads if name in stack_heads] if stack_heads else heads
    primary = max(eligible, key=lambda n: (_score(n, edges), counts[n]))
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
            "reason": "No sufficiently matching shared key with the combined table was found.",
        }
        for n in names
    }
    result[primary]["role"] = "primary"
    result[primary]["reason"] = None
    for group in stacks:
        if group["head"] == primary:
            for name in group["resources"][1:]:
                result[name]["role"] = "stack"
                result[name]["reason"] = None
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
            reason = (
                f"The key {edge.key} repeats in {edge.target}; joining would copy rows."
                if not edge.target_unique
                else "This lookup has columns already in the combined table."
                if clash
                else None
            )
            confidence = (
                "check" if (sampled and key_stats is None) or edge.coverage < 0.95 else "high"
            )
            entry = result[edge.target]
            if entry["confidence"] == "none":
                entry.update(
                    key=edge.key,
                    via=edge.source,
                    cardinality=edge.cardinality,
                    coverage=edge.coverage,
                    unique_on_lookup=edge.target_unique,
                    confidence=confidence if not reason else "none",
                    reason=reason
                    or (
                        "This relationship needs checking before joining."
                        if confidence == "check"
                        else None
                    ),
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
    for entry in result.values():
        if entry["role"] == "aside" and not entry["reason"]:
            entry["reason"] = "This relationship could not be added to the combined table."
    ordered = (
        [result[primary]]
        + [r for r in result.values() if r["role"] == "stack"]
        + [result[n] for n in join_order]
        + [r for r in result.values() if r["role"] == "aside"]
    )
    return {"primary": primary, "resources": ordered, "stacks": stacks, "sampled": sampled}
