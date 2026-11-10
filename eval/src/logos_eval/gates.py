"""The three gates of the default plan, run through product code on generated tables.

``python -m logos_eval.gates --out result.json`` generates ``--tables`` null tables and as many
planted tables (fixed seeds), reads each with the clean dictionary and with 10% of its time axis
values wrong, prints the three gates with counts and writes the same as JSON. No model is called.

The bars are fixed and never change after a result:

- false claims: at most 8% of null tables hold a false ``supported`` claim.
- real effects: at least 80% of the planted real effects are ``supported`` with the planted sign.
- wrong time: with the time axis wrong, the real effects fall by at most 15 points and the false
  claims still hold.

The comparison with the saved live chains is not made: it needs the chain scores of other commits.

``--scenarios`` runs the named dictionaries instead (``clean``, ``wrong_10``, ``mostly_unlabelled``)
and prints the false claims and real effects of each against the same bars, with how often the
mediator enters the default covariates and what happens to the effect it carries.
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

from logos_eval.gate_run import (
    SUPPORTED,
    analyse,
    dictionary_of,
    flip_tiers,
    mostly_unlabelled,
    score_table,
)
from logos_eval.gate_table import EXPOSURES, MEDIATOR, generate

#: First seeds of the planted and of the null tables; the two ranges never meet.
PLANTED_SEED0, NULL_SEED0 = 3000, 4000
TABLES = 200
ROWS = 8000
FALSE_CLAIM_MAX, REAL_EFFECT_MIN, FALL_MAX = 0.08, 0.80, 0.15
REAL, ABSENT = "real", "absent"
CONFOUNDED, UNMEASURED = "confounded", "confounded_unmeasured"
CLEAN, WRONG_10, MOSTLY_UNLABELLED = "clean", "wrong_10", "mostly_unlabelled"
#: The effect the mediator carries.
MEDIATED_PLANT = "real_physio"


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


#: Each scenario's dictionary, from the clean one and the seed.
_READ_AS = {
    CLEAN: lambda clean, seed: clean,
    WRONG_10: flip_tiers,
    MOSTLY_UNLABELLED: mostly_unlabelled,
}


def run_tables(
    count: int,
    rows: int,
    scenarios: tuple[str, ...] = (CLEAN, WRONG_10),
    done: frozenset[tuple[int, bool, str]] = frozenset(),
) -> Iterator[dict[str, Any]]:
    """The scored claims of each table, one table at a time: for each seed a planted and a null
    table, each read with the dictionary of every scenario. An analysis in ``done`` (seed, null,
    scenario) is not run again."""
    for i in range(count):
        for first, null in ((PLANTED_SEED0, False), (NULL_SEED0, True)):
            seed = first + i
            left = [s for s in scenarios if (seed, null, s) not in done]
            if not left:
                continue
            frame, truth = generate(seed, rows, null=null)
            clean = dictionary_of(frame, EXPOSURES)
            for scenario in left:
                dictionary = _READ_AS[scenario](clean, seed)
                name = f"gate:{seed}:{null}"
                started = time.perf_counter()
                records = score_table(analyse(frame, dictionary, name), truth)
                yield {
                    "seed": seed,
                    "null": null,
                    "scenario": scenario,
                    "flipped": scenario == WRONG_10,
                    "seconds": round(time.perf_counter() - started, 2),
                    "records": records,
                }
            del frame
            gc.collect()


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def false_claims(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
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


def real_effects(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
    """Planted real effects supported with the planted sign."""
    real = [r for r in _planted_records(tables, flipped) if r["kind"] == REAL]
    right = sum(r["verdict"] == SUPPORTED and r["right_sign"] for r in real)
    return {"count": right, "total": len(real), "share": _share(right, len(real))}


def apart(tables: list[dict[str, Any]], flipped: bool) -> dict[str, Any]:
    """Supported claims on the planted pairs shown apart from the real effects: by kind, and each
    real effect on its own."""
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
    false_clean, false_flip = false_claims(tables, False), false_claims(tables, True)
    real_clean, real_flip = real_effects(tables, False), real_effects(tables, True)
    full = false_clean["total"] >= required and real_clean["total"] >= required

    def verdict(ok: bool | None) -> bool | None:
        return ok if full and ok is not None else None

    fall = None
    if None not in (real_clean["share"], real_flip["share"]):
        fall = real_clean["share"] - real_flip["share"]
    holds_wrong_time = None
    if fall is not None and false_flip["share"] is not None:
        holds_wrong_time = fall <= FALL_MAX and false_flip["share"] <= FALSE_CLAIM_MAX
    return {
        "full_size": full,
        "gates": [
            {
                "id": "false_claims",
                "bar": f"at most {_pct(FALSE_CLAIM_MAX)} of null tables with a false supported",
                "value": _cell(false_clean),
                "counts": false_clean,
                "passed": verdict(
                    None
                    if false_clean["share"] is None
                    else false_clean["share"] <= FALSE_CLAIM_MAX
                ),
            },
            {
                "id": "real_effects",
                "bar": f"at least {_pct(REAL_EFFECT_MIN)} of real effects supported with the "
                "right sign",
                "value": _cell(real_clean),
                "counts": real_clean,
                "passed": verdict(
                    None if real_clean["share"] is None else real_clean["share"] >= REAL_EFFECT_MIN
                ),
            },
            {
                "id": "wrong_time",
                "bar": f"with 10% of the tiers wrong: real effects fall by at most "
                f"{100 * FALL_MAX:.0f} points and false claims at most {_pct(FALSE_CLAIM_MAX)}",
                "value": f"real effects {_cell(real_flip)}, a fall of "
                f"{'n/a' if fall is None else f'{100 * fall:.1f} points'}; "
                f"false claims {_cell(false_flip)}",
                "counts": {"real_effects": real_flip, "false_claims": false_flip, "fall": fall},
                "passed": verdict(holds_wrong_time),
            },
        ],
        "apart_clean": apart(tables, False),
        "apart_flipped": apart(tables, True),
    }


def mediator_counts(tables: list[dict[str, Any]]) -> dict[str, Any]:
    """How often the mediator enters the default covariates, and the effect it carries with it in
    the set and without it: on the planted tables, the claim of that effect."""
    planted = [r for t in tables if not t["null"] for r in t["records"]]
    null = [r for t in tables if t["null"] for r in t["records"]]
    effect: dict[str, Any] = {}
    claims = [r for r in planted if r["plant"] == MEDIATED_PLANT]
    for key, in_set in (("with_mediator", True), ("without_mediator", False)):
        chosen = [r for r in claims if (MEDIATOR in r["covariates"]) is in_set]
        values = [r["estimate"] for r in chosen if r["estimate"] is not None]
        effect[key] = {
            "claims": len(chosen),
            "supported": sum(r["verdict"] == SUPPORTED and r["right_sign"] for r in chosen),
            "mean_estimate": sum(values) / len(values) if values else None,
        }
    return {
        "planted_claims_with_mediator": sum(MEDIATOR in r["covariates"] for r in planted),
        "planted_claims": len(planted),
        "null_claims_with_mediator": sum(MEDIATOR in r["covariates"] for r in null),
        "null_claims": len(null),
        "mediated_effect": effect,
    }


def scenario_result(tables: list[dict[str, Any]], scenario: str, required: int) -> dict[str, Any]:
    """False claims and real effects of one scenario against the same bars, with the counts shown
    apart."""
    chosen = [t for t in tables if t["scenario"] == scenario]
    flipped = scenario == WRONG_10
    first, second = false_claims(chosen, flipped), real_effects(chosen, flipped)
    full = first["total"] >= required and second["total"] >= required
    records = [r for t in chosen for r in t["records"]]
    return {
        "scenario": scenario,
        "false_claims": first | {"passed": first["share"] <= FALSE_CLAIM_MAX if full else None},
        "real_effects": second | {"passed": second["share"] >= REAL_EFFECT_MIN if full else None},
        "apart": apart(chosen, flipped),
        "mediator": mediator_counts(chosen),
        "mean_covariates": sum(len(r["covariates"]) for r in records) / len(records),
        "not_computed": sum(r["not_computed"] is not None for r in records),
    }


def format_scenario(result: dict[str, Any]) -> str:
    kinds = result["apart"]["by_kind"]
    mediator = result["mediator"]
    return "\n".join(
        [
            f"{result['scenario']}: false claims {_cell(result['false_claims'])} "
            f"passed={result['false_claims']['passed']}; "
            f"real effects {_cell(result['real_effects'])} "
            f"passed={result['real_effects']['passed']}",
            "  supported: "
            + "; ".join(f"{kind} {_cell(cell)}" for kind, cell in kinds.items())
            + f"; wrong sign {result['apart']['supported_wrong_sign']}",
            f"  {MEDIATOR} in the set: {mediator['planted_claims_with_mediator']}/"
            f"{mediator['planted_claims']} planted claims, {mediator['null_claims_with_mediator']}/"
            f"{mediator['null_claims']} null claims; {MEDIATED_PLANT}: "
            f"{mediator['mediated_effect']}",
            f"  mean covariates {result['mean_covariates']:.2f}; "
            f"not computed {result['not_computed']}",
        ]
    )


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


def load_partial(path: Path) -> list[dict[str, Any]]:
    """The analyses a stopped run saved, one JSON line each. A last line cut by the stop is removed
    from the file, so the run goes on from the line before it."""
    if not path.exists():
        return []
    tables, kept = [], []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        try:
            tables.append(json.loads(line))
        except ValueError:
            break
        if not line.endswith("\n"):
            tables.pop()
            break
        kept.append(line)
    path.write_text("".join(kept), encoding="utf-8")
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.gates", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    parser.add_argument("--tables", type=int, default=TABLES, help="tables of each kind")
    parser.add_argument("--rows", type=int, default=ROWS, help="rows of a generated table")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=(CLEAN, WRONG_10, MOSTLY_UNLABELLED),
        help="report these dictionaries one by one in place of the three gates",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    chosen = tuple(args.scenarios or (CLEAN, WRONG_10))
    partial = args.out.with_suffix(".partial.jsonl")
    tables = load_partial(partial)
    done = frozenset((t["seed"], t["null"], t["scenario"]) for t in tables)
    if tables:
        _log(f"going on after {len(tables)} saved analyses")
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("a", encoding="utf-8") as saved:
        for record in run_tables(args.tables, args.rows, chosen, done):
            tables.append(record)
            saved.write(json.dumps(record, default=str) + "\n")
            saved.flush()
            if len(tables) % 10 == 0:
                _log(f"{len(tables)} analyses, {time.perf_counter() - started:.0f} s")
    if args.scenarios:
        found = [scenario_result(tables, s, TABLES) for s in chosen]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        seconds = round(time.perf_counter() - started, 1)
        args.out.write_text(
            json.dumps(
                {"scenarios": found, "rows": args.rows, "seconds": seconds, "tables": tables},
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
        print("\n".join(format_scenario(item) for item in found))
        print(f"{seconds} s; wrote {args.out}")
        return 0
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
