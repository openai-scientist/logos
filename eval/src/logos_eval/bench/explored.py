"""The key's counts that read the outcome, counted again on the rows the agent could read.

Once a Workspace holds rows aside, its checks count the outcome's classes, and the rows copied
with their outcome, on the exploration rows only. The key counts them on the whole file, so a run
that kept its seal could never state them. Here the exploration rows are found again from the seal the run recorded, without the system's
code, and are used only when their positions give the digest the seal wrote; the classes are then
counted on the file that was uploaded. Nothing found again: the key stays as it is."""

from __future__ import annotations

import hashlib
import io
import re
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.s1 import mapping

Json = dict[str, Any]


def _digest(positions: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(positions, dtype=np.int64)).tobytes()).hexdigest()


def _order(values: pd.Series) -> np.ndarray | None:
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().all():
        return numbers.to_numpy()
    times = pd.to_datetime(values, errors="coerce", format="mixed")
    return times.to_numpy() if times.notna().all() else None


def kept_aside(frame: pd.DataFrame, seal: Json) -> np.ndarray | None:
    """True for each row the seal kept aside; None for a method not followed here. A random seal
    by the classes of ``strata`` draws within each class, the classes in sorted order."""
    strata = seal.get("strata")
    if strata and seal.get("method") == "random" and strata in frame:
        cells = frame[strata].str.strip()
        classes = cells.where(cells != "", "\x00missing").to_numpy(dtype=object)
        mask = np.zeros(len(frame), dtype=bool)
        for i, level in enumerate(sorted(set(classes))):
            rows = np.flatnonzero(classes == level)
            part = kept_aside(frame.iloc[rows], {**seal, "strata": None,
                                                 "seed": int(seal["seed"]) + i})  # fmt: skip
            if part is None:
                return None
            mask[rows] = part
        return mask
    n, method, columns = len(frame), seal.get("method"), seal.get("columns") or []
    k = int(round(n * float(seal.get("fraction") or 0)))
    mask = np.zeros(n, dtype=bool)
    if strata or not 0 < k < n:
        return None
    if method == "random":
        mask[np.random.default_rng(int(seal["seed"])).permutation(n)[:k]] = True
    elif method == "tail_by_order" and not columns:
        mask[n - k :] = True
    elif method in ("tail_by_order", "by_time") and len(columns) == 1 and columns[0] in frame:
        order = _order(frame[columns[0]])
        if order is None:
            return None
        if method == "tail_by_order":
            mask[np.argsort(order, kind="stable")[n - k :]] = True
        else:
            mask = order >= np.sort(order, kind="stable")[n - k]
    else:
        return None
    return mask


def _seal(raw: Json) -> Json | None:
    held = None
    for body in raw.get("records") or []:
        data = (body.get("payload") or {}).get("data") or {}
        if "exploration_digest" in data and data.get("method"):
            held = data
    return held if held and held["method"] != "none" else None


def _decimals(number: float) -> int:
    text = repr(number)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def items(items: list[Json], dataset: str, raw: Json, data: bytes) -> list[Json]:
    """``items`` with the truth of each description of the outcome counted on the exploration
    rows, when the run's description was counted there and the seal is found again."""
    read = [f for f in raw.get("findings") or [] if f.get("kind") in mapping.CLASSES]
    seal = _seal(raw)
    if seal is None or not read or any(f.get("part") != "exploration" for f in read):
        return items
    frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    aside = kept_aside(frame, seal)
    if aside is None or _digest(np.flatnonzero(~aside)) != seal["exploration_digest"]:
        return items
    explored = frame[~aside]
    out = []
    for item in items:
        rules = [r for r in mapping.ALL_RULES if r.dataset == dataset and r.item == item["id"]]
        rule = next((r for r in rules if set(r.kinds) <= set(mapping.CLASSES) and r.states), None)
        if rule is None:
            out.append(item)
        elif (mapping.COPIES,) in rule.take.values():
            out.append(_copied(item, rule, explored))
        else:
            out.append(_counted(item, rule, explored))
    return out


def _copied(item: Json, rule: mapping.Rule, frame: pd.DataFrame) -> Json:
    """The rows that repeat an earlier one on every column, the outcome included."""
    copies = int(frame.apply(lambda c: c.str.strip()).duplicated().sum())
    truth = {key: copies for key, path in rule.take.items() if path == (mapping.COPIES,)}
    return {**item, "truth": truth, "counted_on": "exploration rows"}


def _counted(item: Json, rule: mapping.Rule, frame: pd.DataFrame) -> Json:
    names = [c for c in frame.columns if re.fullmatch(rule.column or "", c, re.IGNORECASE)]
    if len(names) != 1 or not isinstance(item.get("truth"), dict):
        return item
    cells = frame[names[0]].str.strip()
    counts = {str(k): int(v) for k, v in cells.value_counts().items()}
    numbers = {"levels": counts, "shares": {k: v / len(cells) for k, v in counts.items()},
               "n_rows": len(cells)}  # fmt: skip
    truth: Json = {}
    for key, path in rule.take.items():
        value: Any = numbers
        for step in path:
            value = value.get(step) if isinstance(value, dict) else None
        if value is None:
            return item
        if key == "*":
            truth.update(value)
        elif key == "@column":
            truth[names[0]] = value
        else:
            old = item["truth"].get(key)
            truth[key] = round(value, _decimals(old)) if isinstance(old, float) else value
    return {**item, "truth": truth, "counted_on": "exploration rows"}
