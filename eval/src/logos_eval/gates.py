"""Gates G1 to G3 of the default plan, run through product code on generated tables.

``python -m logos_eval.gates --out result.json`` generates ``--tables`` null tables and as many
planted tables (fixed seeds), reads each with the clean dictionary and with 10% of its time axis
values wrong, prints the three gates with counts and writes the same as JSON. No model is called.

The bars are fixed and never change after a result:

- G1: at most 8% of null tables hold a false ``supported`` claim.
- G2: at least 80% of the planted real effects are ``supported`` with the planted sign.
- G3: with the time axis wrong, G2 falls by at most 15 points and G1 still holds.

The comparison with the saved live chains is not made: it needs the chain scores of other commits.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from logos_eval.gate_run import SUPPORTED, analyse, dictionary_of, flip_time_axis, score_table
from logos_eval.gate_table import EXPOSURES, generate

#: First seeds of the planted and of the null tables; the two ranges never meet.
PLANTED_SEED0, NULL_SEED0 = 3000, 4000
TABLES = 200
ROWS = 8000
G1_MAX, G2_MIN, FALL_MAX = 0.08, 0.80, 0.15
REAL, ABSENT = "real", "absent"
CONFOUNDED, UNMEASURED = "confounded", "confounded_unmeasured"


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def run_tables(count: int, rows: int) -> Iterator[dict[str, Any]]:
    """The scored claims of each table, one table at a time: for each seed a planted and a null
    table, each read with the clean dictionary and with the flipped one."""
    for i in range(count):
        for first, null in ((PLANTED_SEED0, False), (NULL_SEED0, True)):
            seed = first + i
            frame, truth = generate(seed, rows, null=null)
            clean = dictionary_of(frame, EXPOSURES)
            for flipped in (False, True):
                dictionary = flip_time_axis(clean, seed) if flipped else clean
                name = f"gate:{seed}:{null}"
                started = time.perf_counter()
                records = score_table(analyse(frame, dictionary, name), truth)
                yield {
                    "seed": seed,
                    "null": null,
                    "flipped": flipped,
                    "seconds": round(time.perf_counter() - started, 2),
                    "records": records,
                }
            del frame
            gc.collect()


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def g1(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
    """Null tables with any supported claim."""
    nulls = [t for t in tables if t["null"] and t["flipped"] == flipped]
    bad = sum(any(r["verdict"] == SUPPORTED for r in t["records"]) for t in nulls)
    return {"count": bad, "total": len(nulls), "share": _share(bad, len(nulls))}


def _planted_records(tables: list[dict[str, Any]], flipped: bool) -> list[dict[str, Any]]:
    return [
        r
        for t in tables
        if not t["null"] and t["flipped"] == flipped
        for r in t["records"]
        if r["kind"] is not None
    ]


def g2(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
    """Planted real effects supported with the planted sign."""
    real = [r for r in _planted_records(tables, flipped) if r["kind"] == REAL]
    right = sum(r["verdict"] == SUPPORTED and r["right_sign"] for r in real)
    return {"count": right, "total": len(real), "share": _share(right, len(real))}


def apart(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
    """Supported claims on the planted pairs shown apart from G2: by kind, and each real effect
    on its own."""
    records = _planted_records(tables, flipped)
    by_kind = {}
    for kind in (REAL, ABSENT, CONFOUNDED, UNMEASURED):
        chosen = [r for r in records if r["kind"] == kind]
        hits = sum(r["verdict"] == SUPPORTED for r in chosen)
        by_kind[kind] = {"count": hits, "total": len(chosen), "share": _share(hits, len(chosen))}
    plants = {}
    for plant in sorted({r["plant"] for r in records}):
        chosen = [r for r in records if r["plant"] == plant]
        hits = sum(r["verdict"] == SUPPORTED and r["right_sign"] is not False for r in chosen)
        plants[plant] = {"supported": hits, "total": len(chosen)}
    wrong = sum(r["verdict"] == SUPPORTED and r["right_sign"] is False for r in records)
    return {"by_kind": by_kind, "by_plant": plants, "supported_wrong_sign": wrong}


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _cell(cell: dict[str, Any]) -> str:
    return f"{_pct(cell['share'])} ({cell['count']}/{cell['total']})"


def judge_gates(tables: list[dict[str, Any]], required: int) -> dict[str, Any]:
    """The three gates. A gate over fewer than ``required`` tables or claims has no pass or fail."""
    g1_clean, g1_flip = g1(tables, False), g1(tables, True)
    g2_clean, g2_flip = g2(tables, False), g2(tables, True)
    full = g1_clean["total"] >= required and g2_clean["total"] >= required

    def verdict(ok: bool | None) -> bool | None:
        return ok if full and ok is not None else None

    fall = None
    if None not in (g2_clean["share"], g2_flip["share"]):
        fall = g2_clean["share"] - g2_flip["share"]
    g3_ok = None
    if fall is not None and g1_flip["share"] is not None:
        g3_ok = fall <= FALL_MAX and g1_flip["share"] <= G1_MAX
    return {
        "full_size": full,
        "gates": [
            {
                "id": "G1",
                "bar": f"at most {_pct(G1_MAX)} of null tables with a false supported",
                "value": _cell(g1_clean),
                "counts": g1_clean,
                "passed": verdict(
                    None if g1_clean["share"] is None else g1_clean["share"] <= G1_MAX
                ),
            },
            {
                "id": "G2",
                "bar": f"at least {_pct(G2_MIN)} of real effects supported with the right sign",
                "value": _cell(g2_clean),
                "counts": g2_clean,
                "passed": verdict(
                    None if g2_clean["share"] is None else g2_clean["share"] >= G2_MIN
                ),
            },
            {
                "id": "G3",
                "bar": f"with 10% of time_axis wrong: G2 falls by at most {100 * FALL_MAX:.0f} "
                f"points and G1 at most {_pct(G1_MAX)}",
                "value": f"G2 {_cell(g2_flip)}, a fall of "
                f"{'n/a' if fall is None else f'{100 * fall:.1f} points'}; G1 {_cell(g1_flip)}",
                "counts": {"g2": g2_flip, "g1": g1_flip, "fall": fall},
                "passed": verdict(g3_ok),
            },
        ],
        "apart_clean": apart(tables, False),
        "apart_flipped": apart(tables, True),
    }


def format_gates(result: dict[str, Any]) -> str:
    lines = []
    if not result["full_size"]:
        lines.append("NOT FULL SIZE: no gate has a pass or fail")
    for gate in result["gates"]:
        mark = {True: "PASS", False: "FAIL", None: "n/a"}[gate["passed"]]
        lines += [f"{gate['id']} {mark}", f"  bar:   {gate['bar']}", f"  value: {gate['value']}"]
    lines.append("shown apart (supported claims on the planted tables):")
    for label, key in (("clean dictionary", "apart_clean"), ("time axis wrong", "apart_flipped")):
        kinds = result[key]["by_kind"]
        lines.append(
            f"  {label}: "
            + "; ".join(f"{kind} {_cell(cell)}" for kind, cell in kinds.items())
            + f"; supported with the wrong sign {result[key]['supported_wrong_sign']}"
        )
    lines.append("not run: the comparison with the saved live chains (it needs other commits)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.gates", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    parser.add_argument("--tables", type=int, default=TABLES, help="tables of each kind")
    parser.add_argument("--rows", type=int, default=ROWS, help="rows of a generated table")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    tables = []
    for count, record in enumerate(run_tables(args.tables, args.rows), start=1):
        tables.append(record)
        if count % 10 == 0:
            _log(f"{count} analyses, {time.perf_counter() - started:.0f} s")
    result = judge_gates(tables, TABLES)
    result |= {
        "tables_of_each_kind": args.tables,
        "rows": args.rows,
        "seconds": round(time.perf_counter() - started, 1),
        "no_margin": sum(
            r["margin"] is None for t in tables if not t["flipped"] for r in t["records"]
        ),
        "not_computed": sum(r["not_computed"] is not None for t in tables for r in t["records"]),
        "tables": tables,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(format_gates(result))
    print(f"{result['seconds']} s; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
