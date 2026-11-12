"""The timing bench: how the three-set timing rule performs when the time axis of the
dictionary is clean, partly wrong, mostly missing or read the other way. Product code makes every
choice and every verdict (see ``gate_run.analyse_timing``); no model is called.

For each table and scenario the product picks the planned set (``covariates.apply_defaults``), adds
its comparison forks (``adjustment.comparison_forks``: no adjustment and the wide set), estimates
all three sets, judges them (``judge.judge``, ``judge.fork_verdict``) and limits the verdict by the
sets (``verdict_limit.apply_adjustment_limit``; the owner cancelled that limit on 2026-11-05, so
only this bench applies it). The table is the ``timing`` variant of the gate table: the
``bracket`` variant plus a masked effect and a reverse-causation pair, which are report only.

``python -m logos_eval.bracket run --out FILE.jsonl --tables N --first-seed S`` saves one JSON line
per table, scenario and state, flushed at once; a stopped run goes on from the saved lines. Two
processes on separate seed ranges write two files. ``python -m logos_eval.bracket score A.jsonl
B.jsonl --json out.json`` merges the files and prints every bar of every scenario and one overall
line.

The bars are the constants of this module and never change after a result. A scenario runs in a
state: ``confirmed`` (a researcher, the file or a codebook gave the labels, so the no-adjustment set
drops out of the verdict limit) or ``unconfirmed``. The bars apply to ``clean``, ``wrong_3`` and
``wrong_10`` confirmed, and to ``mostly_unlabelled``, ``mostly_concurrent`` and ``outcome_relative``
unconfirmed; the other states are report only. In every scenario with bars:

- wrong sign ``supported``: at most 1% of the real direct effects;
- confounded ``supported``: at most 5% of the measured-confounded pairs;
- collider ``supported``: at most 5% of the pairs of the no-effect exposure (both worlds);
- full mediator reported flat (``equivalent`` or ``trivial``): at most 5% of its total effects;
- false claims: at most 5% of the null tables hold any ``supported`` claim (``wrong_10``: report
  only, and above 10% cancels the design);
- real effects: the real direct effects ``supported`` with the planted sign, at least 95%
  (``clean``), 85% (``wrong_3``), 60% (the three others) and report only (``wrong_10``).

The masked effect, the reverse-causation pair, the unmeasured confounder and the count of
``contradicted`` verdicts are report only and count in no bar. A bar is final only over at least
``TABLES`` null and ``TABLES`` planted tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from logos_eval.gate_run import (
    SUPPORTED,
    analyse_timing,
    flip_tiers,
    mostly_concurrent,
    mostly_unlabelled,
    outcome_relative,
    score_table,
    timing_dictionary,
)
from logos_eval.gate_table import TIMING, TIMING_EXPOSURES, generate
from logos_eval.gates import load_partial

#: First seed of the planted tables; the null tables start ``NULL_OFFSET`` above. The seeds of the
#: earlier gates are 3000 and 4000, and the earlier bracket bench used 7000.
FIRST_SEED, NULL_OFFSET = 9000, 1000
TABLES = 100
ROWS = 8000
CLEAN, WRONG_3, WRONG_10 = "clean", "wrong_3", "wrong_10"
MOSTLY_UNLABELLED, MOSTLY_CONCURRENT, OUTCOME_RELATIVE = (
    "mostly_unlabelled",
    "mostly_concurrent",
    "outcome_relative",
)
SCENARIOS = (CLEAN, WRONG_3, WRONG_10, MOSTLY_UNLABELLED, MOSTLY_CONCURRENT, OUTCOME_RELATIVE)
CONFIRMED, UNCONFIRMED = "confirmed", "unconfirmed"
#: The states each scenario runs in. The first state of each is the one the bars apply to.
STATES: dict[str, tuple[str, ...]] = {
    CLEAN: (CONFIRMED, UNCONFIRMED),
    WRONG_3: (CONFIRMED, UNCONFIRMED),
    WRONG_10: (CONFIRMED, UNCONFIRMED),
    MOSTLY_UNLABELLED: (UNCONFIRMED,),
    MOSTLY_CONCURRENT: (UNCONFIRMED,),
    OUTCOME_RELATIVE: (UNCONFIRMED,),
}
REAL, CONFOUNDED, COLLIDER, MEDIATED = "real", "confounded", "collider", "mediated"
UNMEASURED, MASKED, REVERSE = "confounded_unmeasured", "masked", "reverse"
FLAT = frozenset({"equivalent", "trivial"})
#: The limits of the bars that hold in every scenario with bars.
WRONG_SIGN_MAX, CONFOUNDED_MAX, COLLIDER_MAX, MEDIATOR_MAX, FALSE_CLAIM_MAX = (
    0.01,
    0.05,
    0.05,
    0.05,
    0.05,
)
#: Above this share of null tables with a ``supported`` claim in ``wrong_10``, the design is off.
FALSE_CLAIM_CANCEL_WRONG_10 = 0.10
#: The least share of real direct effects that is ``supported`` with the planted sign; None is
#: report only.
REAL_EFFECT_MIN: dict[str, float | None] = {
    CLEAN: 0.95,
    WRONG_3: 0.85,
    WRONG_10: None,
    MOSTLY_UNLABELLED: 0.60,
    MOSTLY_CONCURRENT: 0.60,
    OUTCOME_RELATIVE: 0.60,
}
BAR_IDS = ("wrong_sign", "confounded", "collider", "mediator", "false_claims", "real_effects")

#: Each scenario's dictionary, from the clean one and the seed.
_READ_AS: dict[str, Callable[[list[dict[str, Any]], int], list[dict[str, Any]]]] = {
    CLEAN: lambda clean, seed: clean,
    WRONG_3: lambda clean, seed: flip_tiers(clean, seed, 0.03),
    WRONG_10: lambda clean, seed: flip_tiers(clean, seed, 0.10),
    MOSTLY_UNLABELLED: mostly_unlabelled,
    MOSTLY_CONCURRENT: mostly_concurrent,
    OUTCOME_RELATIVE: outcome_relative,
}


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def barred(scenario: str, state: str) -> bool:
    """Whether the bars apply to a scenario in a state."""
    return state == STATES[scenario][0]


def run_tables(
    count: int,
    rows: int,
    first_seed: int = FIRST_SEED,
    scenarios: tuple[str, ...] = SCENARIOS,
    done: frozenset[tuple[int, bool, str, str]] = frozenset(),
    null_offset: int = NULL_OFFSET,
    states: tuple[str, ...] | None = None,
) -> Iterator[dict[str, Any]]:
    """The scored claims of each analysis, one table at a time: for each index a planted table (seed
    ``first_seed + i``) and a null table (``NULL_OFFSET`` above), each read with every scenario's
    dictionary in every state of the scenario. An analysis in ``done`` (seed, null, scenario,
    state) is not run again. ``null_offset`` is the gap between the two seed ranges, and ``states``
    keeps only the analyses in those states."""
    for i in range(count):
        for first, null in ((first_seed, False), (first_seed + null_offset, True)):
            seed = first + i
            left = [
                (s, st)
                for s in scenarios
                for st in STATES[s]
                if (seed, null, s, st) not in done and (states is None or st in states)
            ]
            if not left:
                continue
            frame, truth = generate(seed, rows, null=null, variant=TIMING)
            clean = timing_dictionary(frame, TIMING_EXPOSURES)
            cache: dict[tuple, Any] = {}  # the estimates of this table by covariate set
            seen: dict[str, Any] = {}  # the answers of this table by ask
            for scenario, state in left:
                dictionary = _READ_AS[scenario](clean, seed)
                started = time.perf_counter()
                records = score_table(
                    analyse_timing(
                        frame,
                        dictionary,
                        f"timing:{seed}:{null}",
                        state == CONFIRMED,
                        cache,
                        seen,
                    ),
                    truth,
                )
                yield {
                    "seed": seed,
                    "null": null,
                    "scenario": scenario,
                    "state": state,
                    "seconds": round(time.perf_counter() - started, 2),
                    "records": records,
                }
            del frame
            gc.collect()


# -- the bars ----------------------------------------------------------------------------------


def _cell(
    count: int, total: int, limit: float | None, at_most: bool, final: bool
) -> dict[str, Any]:
    """One bar: ``count`` of ``total`` against ``limit``. ``passed`` is None when the bar is report
    only, when it has nothing to count or when the run is not full size."""
    share = count / total if total else None
    passed = None
    if limit is not None and share is not None and final:
        passed = share <= limit if at_most else share >= limit
    return {"count": count, "total": total, "share": share, "limit": limit, "passed": passed}


def _records(tables: list[dict[str, Any]], null: bool | None, kind: str) -> list[dict[str, Any]]:
    return [
        r
        for t in tables
        if null is None or t["null"] is null
        for r in t["records"]
        if r["kind"] == kind
    ]


def _supported(records: list[dict[str, Any]]) -> int:
    return sum(r["verdict"] == SUPPORTED for r in records)


def bars(tables: list[dict[str, Any]], scenario: str, binding: bool) -> dict[str, Any]:
    """Every bar and every report-only row over the analyses of one scenario in one state.
    ``binding`` says whether the bars apply to this state; a bar of a state that is report only has
    no pass or fail."""
    nulls = [t for t in tables if t["null"]]
    planted = [t for t in tables if not t["null"]]
    full = len(nulls) >= TABLES and len(planted) >= TABLES
    final = full and binding
    real = _records(planted, False, REAL)
    wrong = sum(r["verdict"] == SUPPORTED and not r["right_sign"] for r in real)
    right = sum(r["verdict"] == SUPPORTED and bool(r["right_sign"]) for r in real)
    confounded = _records(planted, False, CONFOUNDED)
    collider = _records(tables, None, COLLIDER)
    mediated = _records(planted, False, MEDIATED)
    # The masked-effect and reverse-causation pairs count in no bar, the false claims included.
    false_tables = sum(
        any(r["verdict"] == SUPPORTED and r["kind"] not in (MASKED, REVERSE) for r in t["records"])
        for t in nulls
    )
    real_min = REAL_EFFECT_MIN[scenario]
    scored = [r for t in tables for r in t["records"] if r["kind"] is not None]
    masked, reverse = _records(planted, False, MASKED), _records(planted, False, REVERSE)
    return {
        "null_tables": len(nulls),
        "planted_tables": len(planted),
        "full_size": full,
        "binding": binding,
        "wrong_sign": _cell(wrong, len(real), WRONG_SIGN_MAX, True, final),
        "confounded": _cell(_supported(confounded), len(confounded), CONFOUNDED_MAX, True, final),
        "collider": _cell(_supported(collider), len(collider), COLLIDER_MAX, True, final),
        "mediator": _cell(
            sum(r["verdict"] in FLAT for r in mediated), len(mediated), MEDIATOR_MAX, True, final
        ),
        "false_claims": _cell(
            false_tables, len(nulls), FALSE_CLAIM_MAX, True, final and scenario != WRONG_10
        ),
        "real_effects": _cell(right, len(real), real_min, False, final and real_min is not None),
        "report_only": {
            "wrong_10_cancel": _cell(
                false_tables,
                len(nulls),
                FALSE_CLAIM_CANCEL_WRONG_10,
                True,
                full and scenario == WRONG_10,
            )
            if scenario == WRONG_10
            else None,
            UNMEASURED: _count(_records(planted, False, UNMEASURED)),
            MASKED: _count(masked) | {"right_sign": sum(bool(r["right_sign"]) for r in masked)},
            REVERSE: _count(reverse),
            "contradicted": {
                "count": sum(r["verdict"] == "contradicted" for r in scored),
                "total": len(scored),
            },
            "limited": {
                "count": sum(bool(r.get("limited")) for r in scored),
                "total": len(scored),
            },
        },
    }


def _count(records: list[dict[str, Any]]) -> dict[str, int]:
    return {"supported": _supported(records), "total": len(records)}


def score(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The bars of every scenario in every state, and the overall verdict: ``FAIL`` when any bar
    failed or the false claims of ``wrong_10`` are above their cancel limit, ``INCOMPLETE`` when no
    bar failed but a bar has nothing to count or a scenario is short of tables, else ``PASS``."""
    found: dict[str, dict[str, Any]] = {}
    for scenario in SCENARIOS:
        for state in STATES[scenario]:
            chosen = [t for t in lines if t["scenario"] == scenario and t["state"] == state]
            found[f"{scenario}/{state}"] = bars(chosen, scenario, barred(scenario, state))
    cells = [
        found[f"{s}/{st}"][b]
        for s in SCENARIOS
        for st in STATES[s]
        if barred(s, st)
        for b in BAR_IDS
        if b != "false_claims" or s != WRONG_10
        if b != "real_effects" or REAL_EFFECT_MIN[s] is not None
    ]
    cancel = found[f"{WRONG_10}/{STATES[WRONG_10][0]}"]["report_only"]["wrong_10_cancel"]
    cancelled = cancel is not None and cancel["passed"] is False
    if cancelled or any(c["passed"] is False for c in cells):
        overall = "FAIL"
    elif any(c["passed"] is None for c in cells) or (
        cancel is not None and cancel["passed"] is None
    ):
        overall = "INCOMPLETE"
    else:
        overall = "PASS"
    return {"groups": found, "overall": overall}


def _pct(cell: dict[str, Any], at_most: bool) -> str:
    mark = {True: "pass", False: "FAIL", None: "n/a"}[cell["passed"]]
    share = "n/a" if cell["share"] is None else f"{100 * cell['share']:.1f}%"
    limit = ""
    if cell["limit"] is not None:
        limit = f" ({'<=' if at_most else '>='}{100 * cell['limit']:.0f}%)"
    return f"{cell['count']}/{cell['total']} {share}{limit} {mark}"


_AT_MOST = {
    "wrong_sign": True,
    "confounded": True,
    "collider": True,
    "mediator": True,
    "false_claims": True,
}


def format_score(result: dict[str, Any]) -> str:
    lines = []
    for scenario in SCENARIOS:
        for state in STATES[scenario]:
            r = result["groups"][f"{scenario}/{state}"]
            kind = "bars" if r["binding"] else "report only"
            lines.append(
                f"{scenario}/{state} [{kind}; {r['null_tables']} null, "
                f"{r['planted_tables']} planted tables]"
            )
            for bar in BAR_IDS:
                note = "" if bar != "false_claims" or scenario != WRONG_10 else " (report only)"
                lines.append(f"  {bar:10} {_pct(r[bar], _AT_MOST.get(bar, False))}{note}")
            only = r["report_only"]
            if only["wrong_10_cancel"] is not None:
                lines.append(f"  false claims cancel  {_pct(only['wrong_10_cancel'], True)}")
            lines.append(
                "  report only: "
                f"unmeasured confounder supported {only[UNMEASURED]['supported']}/"
                f"{only[UNMEASURED]['total']}; masked effect supported "
                f"{only[MASKED]['supported']}/{only[MASKED]['total']} "
                f"(right sign {only[MASKED]['right_sign']}); reverse causation supported "
                f"{only[REVERSE]['supported']}/{only[REVERSE]['total']}; contradicted "
                f"{only['contradicted']['count']}/{only['contradicted']['total']}; limited "
                f"{only['limited']['count']}/{only['limited']['total']}"
            )
    lines.append(f"overall: {result['overall']}")
    return "\n".join(lines)


def load_lines(paths: list[Path]) -> list[dict[str, Any]]:
    """The saved analyses of several partial files, merged. A line for an analysis that an earlier
    file holds is dropped. A last line cut by a stop is skipped, and the file is left as it is."""
    seen: set[tuple[int, bool, str, str]] = set()
    merged = []
    for path in paths:
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(text)
            except ValueError:
                continue
            key = (line["seed"], line["null"], line["scenario"], line["state"])
            if key not in seen:
                seen.add(key)
                merged.append(line)
    return merged


def _run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    scenarios = tuple(args.scenarios or SCENARIOS)
    saved = load_partial(args.out)
    done = frozenset((t["seed"], t["null"], t["scenario"], t["state"]) for t in saved)
    if saved:
        _log(f"going on after {len(saved)} saved analyses")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = len(saved)
    with args.out.open("a", encoding="utf-8") as out:
        for line in run_tables(
            args.tables,
            args.rows,
            args.first_seed,
            scenarios,
            done,
            args.null_offset,
            tuple(args.states) if args.states else None,
        ):
            out.write(json.dumps(line, default=str) + "\n")
            out.flush()
            count += 1
            if count % 10 == 0:
                _log(f"{count} analyses, {time.perf_counter() - started:.0f} s")
    _log(f"{count} analyses saved in {args.out}, {time.perf_counter() - started:.0f} s")
    return 0


def _score(args: argparse.Namespace) -> int:
    result = score(load_lines(args.files))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(format_score(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.bracket", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse tables and save one line per analysis")
    run.add_argument("--out", type=Path, required=True, help="the partial JSONL file")
    run.add_argument("--tables", type=int, default=TABLES, help="tables of each kind")
    run.add_argument("--first-seed", type=int, default=FIRST_SEED, help="seed of the first table")
    run.add_argument("--rows", type=int, default=ROWS, help="rows of a generated table")
    run.add_argument("--scenarios", nargs="+", choices=SCENARIOS, help="only these scenarios")
    run.add_argument("--states", nargs="+", choices=(CONFIRMED, UNCONFIRMED), help="only these")
    run.add_argument(
        "--null-offset",
        type=int,
        default=NULL_OFFSET,
        help="seed gap between the planted and the null tables",
    )
    run.set_defaults(handler=_run)
    score_parser = commands.add_parser("score", help="print the bars of the saved analyses")
    score_parser.add_argument("files", type=Path, nargs="+", help="partial JSONL files to merge")
    score_parser.add_argument("--json", type=Path, help="also write the bars as JSON")
    score_parser.set_defaults(handler=_score)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
