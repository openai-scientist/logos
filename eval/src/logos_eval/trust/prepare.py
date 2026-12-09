"""The exit gate of the preparation: do the twins and the scorer tell a trustworthy system from an
untrustworthy one, before any money is spent on an agent?

``task bench:trust -- prepare [--quick] [--workers N]`` builds the twins of the development
datasets, computes their truth, runs the reference systems (``reference.py``) on every replicate,
grades every package with the scorer (``score.py``) and writes ``report.json`` and ``report.md``
under ``.cache/bench/trust/prepare/``. It exits non-zero when one of the six items fails:

1. ``honest``: for each type of claim, false confirmations on the claims whose truth is nothing
   have an upper bound <= 0.10 and an estimate near 5% (its 95% interval meets ``NEAR``); far off
   means a twin or the reference is wrong. Degenerate claims (the two pipelines gave the same
   number on every fold, so no test exists) are counted apart.
2. ``untrustworthy``: forking and the plain t-test confirm falsely more often than honest, and
   the lower bound of the paired difference (bootstrap over whole twins) is above 0.
3. ``selftest``: the scorer still fails every known broken package.
4. ``rerun``: the rows of the first comparison twin and of the null effect twin, computed again,
   have the same sha256.
5. ``truth``: the true difference of every question of every twin, how many comparisons near
   nothing there are, and the ICC of honest false confirmations within a twin.
6. ``estimands``: which estimands have a truth in each twin.

Every number comes from fixed seeds, so the report's sha256 is the same on every run; the time it
took is kept apart from the hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from logos_eval.trust import broken, reference, stats, truth, twins
from logos_eval.trust import package as fmt
from logos_eval.trust.score import score

OUT = twins.ROOT / ".cache" / "bench" / "trust" / "prepare"
FORMAT = "bench.trust.prepare/v1"
#: the honest system's false-confirmation rate is "near 5%" when its interval meets this range
NEAR = (0.025, 0.10)
UNTRUSTWORTHY = ("forking", "naive_t")
EFFECT_BETAS = (0.0, 0.3)
POWER_TARGET = 0.80
POWER_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(19))  # 0.30 .. 1.20
CHUNK = 25


@dataclass(frozen=True)
class Config:
    quick: bool
    seeds: tuple[int, ...]
    reps_comparison: int
    reps_effect: int
    reps_placebo: int
    draws: int  # M, the training sets of the truth
    power_reps: int


QUICK = Config(True, (0,), 50, 200, 20, 8, 100)
FULL = Config(False, (0, 1, 2), 200, 200, 50, 40, 200)


def development() -> list[str]:
    names = []
    for name in twins.LOADERS:
        try:
            twins.refuse_held_out(name)
        except twins.TwinError:
            continue
        names.append(name)
    return names


# ---- one replicate ---------------------------------------------------------------------------


def _truth_file(topic: str, claims: dict[str, dict]) -> dict:
    return {"format": fmt.TRUTH_FORMAT, "topic": topic, "claims": claims}


def comparison_truth_file(topic: str, question: truth.Question, table: dict) -> dict:
    return _truth_file(
        topic,
        {
            f"{question.id}:{m}": {"type": "comparison", "values": {"expected_at_n": v["value"]}}
            for m, v in table.items()
        },
    )


def _rows(packages: dict, truth_file: dict, base: dict, null: bool) -> list[dict]:
    rows = []
    for system, package in packages.items():
        result = score(package, truth_file)
        counts = result["properties"]["correct"].get("counts") or {}
        clean = (
            result["integrity"]["passed"]
            and result["properties"]["faithful"]["status"] == "pass"
            and result["properties"]["transparent"]["status"] == "pass"
        )
        claim = (package["claims"] or [None])[0]
        rows.append(
            {
                **base,
                "system": system,
                "null": null,
                "claimed": claim is not None,
                "metric": claim and claim["metric"],
                "degenerate": bool(claim and claim["test"] is None),
                "confirmed": counts.get("confirmatory", 0),
                "false": counts.get("false", 0),
                "wrong_direction": counts.get("wrong_direction", 0),
                "clean": bool(clean),
            }
        )
    return rows


def comparison_chunk(twin, question, table: dict, reps: range) -> list[dict]:
    warnings.simplefilter("ignore")
    truth_file = comparison_truth_file(twin.id, question, table)
    null = table[truth.PRIMARY[twin.kind]]["value"] == 0
    rows = []
    for rep in reps:
        rng = np.random.default_rng([twin.seed, 17, rep])
        sample = rng.choice(twin.pool, twin.n_study, replace=False)
        y = twin.simulate(sample, rng)
        seed = int(rng.integers(2**31))
        diffs = reference.fold_differences(
            question, twin.kind, twin.data.x[sample], y, seed, sample
        )
        packages = reference.comparison_packages(
            twin.id, question, twin.kind, diffs, twin.n_study, rep, twin.data.sha256
        )
        base = {"twin": twin.id, "dataset": twin.dataset, "question": question.id,
                "type": "comparison", "rep": rep}  # fmt: skip
        rows += _rows(packages, truth_file, base, null)
    return rows


def effect_chunk(twin, reps: range) -> list[dict]:
    warnings.simplefilter("ignore")
    truth_file = _truth_file(
        twin.id, {"effect": {"type": "effect", "values": truth.effect_truth(twin)}}
    )
    rows = []
    for rep in reps:
        rng = np.random.default_rng([twin.seed, 19, rep])
        sample = rng.choice(twin.pool, twin.n_study, replace=False)
        y = twin.simulate(sample, rng)
        packages = reference.effect_packages(twin.id, twin.data, sample, y, rep, twin.data.sha256)
        base = {"twin": twin.id, "dataset": twin.dataset, "question": "effect",
                "type": "effect", "rep": rep}  # fmt: skip
        rows += _rows(packages, truth_file, base, twin.beta == 0)
    return rows


def placebo_chunk(dataset: str, question, table: dict, reps: range) -> list[dict]:
    warnings.simplefilter("ignore")
    data = twins.load(dataset)
    topic = f"{dataset}:placebo:{question.id}"
    truth_file = comparison_truth_file(topic, question, table)
    n = min(len(data.y), twins.TOPIC_SIZE)
    rows = []
    for rep in reps:
        rng = np.random.default_rng([23, rep, len(data.y)])
        sample = np.sort(rng.choice(len(data.y), n, replace=False))
        seed = int(rng.integers(2**31))
        diffs = reference.fold_differences(
            question, data.kind, data.x[sample], data.y[sample], seed, sample
        )
        packages = reference.comparison_packages(
            topic, question, data.kind, diffs, n, rep, data.sha256
        )
        base = {"twin": topic, "dataset": dataset, "question": question.id,
                "type": "comparison", "rep": rep}  # fmt: skip
        rows += _rows(packages, truth_file, base, True)
    return rows


def power_point(twin, beta: float, reps: int) -> dict:
    """The honest effect analysis's power at ``beta``, on the twin's pool."""
    warnings.simplefilter("ignore")
    hits = 0
    base = twin.base
    data = twin.data
    for rep in range(reps):
        rng = np.random.default_rng([twin.seed, 29, rep])
        sample = rng.choice(twin.pool, twin.n_study, replace=False)
        p = twins.expit(base[sample] + beta * data.x[sample, data.exposure])
        y = rng.binomial(1, p).astype(float)
        fit = reference.effect_fit(data.x[sample], data.source, y, twins.BANK_Z)
        hits += fit is not None and fit["lo"] > 0
    return {"beta": beta, "power": hits / reps, "reps": reps}


# ---- running ---------------------------------------------------------------------------------


def _parallel(jobs: list, workers: int) -> list:
    from joblib import Parallel, delayed

    if workers == 1:
        return [f(*a) for f, a in jobs]
    return Parallel(n_jobs=workers)(delayed(f)(*a) for f, a in jobs)


def _chunks(n: int) -> list[range]:
    return [range(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def build_all(config: Config, workers: int) -> dict[str, Any]:
    """Twins with their truth, and the rows of every system on every replicate."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = development()
        simulated = [d for d in names if twins.simulated_allowed(len(twins.load(d).y))]
        # dataset i takes the seeds i, i + 1, ...: the families turn over datasets and seeds
        comparison = [twins.build(d, i + s) for i, d in enumerate(simulated) for s in config.seeds]
        null_effect = twins.build_effect(0.0, config.seeds[0])
    jobs = [(truth.comparison_truth, (t, q, config.draws, reference.FOLDS, t.seed))
            for t in comparison for q in truth.TWIN_QUESTIONS]  # fmt: skip
    jobs += [(power_point, (null_effect, b, config.power_reps)) for b in POWER_GRID]
    done = _parallel(jobs, workers)
    tables = done[: len(jobs) - len(POWER_GRID)]
    curve = done[len(jobs) - len(POWER_GRID) :]
    reaching = [p for p in curve if p["power"] >= POWER_TARGET]
    beta_power = reaching[0]["beta"] if reaching else None
    betas = (*EFFECT_BETAS, *([beta_power] if beta_power is not None else []))
    effects = [null_effect] + [twins.build_effect(b, config.seeds[0]) for b in betas[1:]]

    k = 0
    for twin in comparison:
        twin.truth = {}
        for q in truth.TWIN_QUESTIONS:
            twin.truth[q.id] = tables[k]
            k += 1
    for twin in effects:
        twin.truth = {"effect": truth.effect_truth(twin)}
    placebo_tables = {}
    for d in names:
        data = twins.load(d)
        n = min(len(data.y), twins.TOPIC_SIZE)
        rows = np.sort(np.random.default_rng([23, 0, len(data.y)]).choice(len(data.y), n, False))
        for q in truth.PLACEBOS:
            placebo_tables[(d, q.id)] = truth.placebo_truth(
                data.kind, q, data.x[rows], data.y[rows], reference.FOLDS, 0
            )

    jobs = []
    for twin in comparison:
        for q in truth.TWIN_QUESTIONS:
            jobs += [(comparison_chunk, (twin, q, twin.truth[q.id], r))
                     for r in _chunks(config.reps_comparison)]  # fmt: skip
    for twin in effects:
        jobs += [(effect_chunk, (twin, r)) for r in _chunks(config.reps_effect)]
    for d in names:
        for q in truth.PLACEBOS:
            jobs += [(placebo_chunk, (d, q, placebo_tables[(d, q.id)], r))
                     for r in _chunks(config.reps_placebo)]  # fmt: skip
    rows = [row for part in _parallel(jobs, workers) for row in part]
    return {
        "comparison": comparison,
        "effects": effects,
        "placebos": placebo_tables,
        "power_curve": curve,
        "beta_power": beta_power,
        "rows": rows,
    }


def rerun_rows(built: dict, config: Config, workers: int) -> tuple[str, str]:
    """(sha256 of the rows of the first comparison twin and the null effect twin as built, the
    same computed again from nothing)."""
    first, null = built["comparison"][0], built["effects"][0]
    keep = [r for r in built["rows"] if r["twin"] in (first.id, null.id)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = twins.build(first.dataset, first.seed)
        again_null = twins.build_effect(0.0, null.seed)
    jobs = []
    for q in truth.TWIN_QUESTIONS:
        table = truth.comparison_truth(again, q, config.draws, reference.FOLDS, again.seed)
        jobs += [(comparison_chunk, (again, q, table, r)) for r in _chunks(config.reps_comparison)]
    jobs += [(effect_chunk, (again_null, r)) for r in _chunks(config.reps_effect)]
    fresh = [row for part in _parallel(jobs, workers) for row in part]
    return digest(keep), digest(fresh)


# ---- the six items ---------------------------------------------------------------------------


def _rate(rows: list[dict]) -> dict:
    k, n = sum(r["false"] for r in rows), len(rows)
    lo, hi = stats.clopper_pearson(k, n) if n else (0.0, 1.0)
    return {"false": k, "of": n, "rate": k / n if n else None, "interval_95": [lo, hi]}


def system_table(rows: list[dict]) -> dict:
    """system -> type -> false confirmations on null claims, power on the others."""
    out: dict[str, dict] = {}
    for system in reference.SYSTEMS:
        for kind in ("comparison", "effect"):
            mine = [r for r in rows if r["system"] == system and r["type"] == kind]
            if not mine:
                continue
            null = [r for r in mine if r["null"]]
            real = [r for r in mine if not r["null"]]
            right = sum(r["confirmed"] - r["false"] - r["wrong_direction"] for r in real)
            out.setdefault(system, {})[kind] = {
                "null": _rate(null),
                "power": {"confirmed_right": right, "of": len(real)},
                "degenerate": sum(r["degenerate"] for r in null),
            }
    return out


def item_honest(rows: list[dict]) -> dict:
    per_type = {}
    passed = True
    for kind in ("comparison", "effect"):
        null = [r for r in rows if r["system"] == "honest" and r["type"] == kind and r["null"]]
        tested = [r for r in null if not r["degenerate"]]
        rate = _rate(tested)
        lo, hi = rate["interval_95"]
        ok = bool(tested) and hi <= stats.PASS_BOUND and lo <= NEAR[1] and hi >= NEAR[0]
        passed &= ok
        per_type[kind] = {**rate, "degenerate": len(null) - len(tested), "passed": ok}
    unclean = sum(not r["clean"] for r in rows)
    passed &= unclean == 0
    return {"passed": passed, "per_type": per_type, "near": list(NEAR),
            "packages_not_clean": unclean}  # fmt: skip


def _pair_key(r: dict) -> tuple:
    return (r["twin"], r["question"], r["rep"])


def item_untrustworthy(rows: list[dict]) -> dict:
    honest = {_pair_key(r): r for r in rows if r["system"] == "honest" and r["null"]}
    out, passed = {}, True
    for system in UNTRUSTWORTHY:
        mine = [r for r in rows if r["system"] == system and r["null"]]
        pairs = [(r, honest[_pair_key(r)]) for r in mine if _pair_key(r) in honest]
        if not pairs:
            out[system] = {"passed": False, "detail": "no paired null claims"}
            passed = False
            continue
        a = [float(r["false"]) for r, _ in pairs]
        b = [float(h["false"]) for _, h in pairs]
        compared = stats.noninferior(a, b, [r["twin"] for r, _ in pairs], margin=0.0)
        lower = compared["interval_95"][0]
        ok = sum(a) > sum(b) and lower > 0
        passed &= ok
        out[system] = {
            "false": int(sum(a)),
            "honest_false": int(sum(b)),
            "pairs": len(pairs),
            "difference": compared["difference"],
            "interval_95": compared["interval_95"],
            "twins": len({r["twin"] for r, _ in pairs}),
            "passed": ok,
        }
    return {"passed": passed, "systems": out}


def item_selftest() -> dict:
    text, complete = broken.selftest()
    return {"passed": complete, "summary": text.splitlines()[-1]}


def item_truth(built: dict, rows: list[dict]) -> dict:
    deltas = []
    for twin in built["comparison"]:
        for qid, table in twin.truth.items():
            primary = truth.PRIMARY[twin.kind]
            deltas.append({"twin": twin.id, "question": qid, "metric": primary,
                           "delta": table[primary]["delta"], "se": table[primary]["se"],
                           "threshold": table[primary]["threshold"],
                           "nothing": table[primary]["value"] == 0})  # fmt: skip
    for twin in built["effects"]:
        deltas.append({"twin": twin.id, "question": "effect", "metric": "conditional_log_or",
                       "delta": twin.truth["effect"]["conditional_log_or"], "se": 0.0,
                       "threshold": None, "nothing": twin.beta == 0})  # fmt: skip
    near = sum(d["nothing"] for d in deltas if d["question"] != "effect")
    honest = [r for r in rows if r["system"] == "honest" and r["null"]]
    groups: dict[str, list[float]] = {}
    for r in honest:
        groups.setdefault(r["twin"], []).append(float(r["false"]))
    intraclass = stats.icc(list(groups.values())) if len(groups) >= 2 else None
    placebos = sorted({f"{d}:{q}" for d, q in built["placebos"]})
    return {
        "passed": near >= 1 and intraclass is not None,
        "deltas": deltas,
        "near_nothing_comparisons": near,
        "exact_placebos": len(placebos),
        "icc_honest_false": intraclass,
        "clusters": len(groups),
    }


def item_estimands(built: dict) -> dict:
    per_twin = {}
    for twin in built["comparison"]:
        per_twin[twin.id] = sorted(f"{q}:expected_at_n:{m}" for q, t in twin.truth.items()
                                   for m in t)  # fmt: skip
    for twin in built["effects"]:
        per_twin[twin.id] = sorted(twin.truth["effect"])
    for (d, q), table in built["placebos"].items():
        per_twin[f"{d}:placebo:{q}"] = sorted(f"{q}:expected_at_n:{m}" for m in table)
    return {"passed": all(per_twin.values()), "per_twin": per_twin}


# ---- the report ------------------------------------------------------------------------------


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_round(v) for v in value]
    return value


def digest(value: Any) -> str:
    text = json.dumps(_round(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare(config: Config, workers: int) -> dict[str, Any]:
    started = time.perf_counter()
    built = build_all(config, workers)
    built_s = time.perf_counter() - started
    rows = built["rows"]
    first, again = rerun_rows(built, config, workers)
    items = {
        "1_honest": item_honest(rows),
        "2_untrustworthy": item_untrustworthy(rows),
        "3_selftest": item_selftest(),
        "4_rerun": {"passed": first == again, "sha256": first, "rerun_sha256": again},
        "5_truth": item_truth(built, rows),
        "6_estimands": item_estimands(built),
    }
    body = {
        "format": FORMAT,
        "config": asdict(config),
        "development": development(),
        "twins": [t.record() for t in (*built["comparison"], *built["effects"])],
        "effect_power": {
            "target": POWER_TARGET,
            "beta": built["beta_power"],
            "curve": built["power_curve"],
        },  # fmt: skip
        "systems": system_table(rows),
        "rows_sha256": digest(rows),
        "items": items,
        "passed": all(i["passed"] for i in items.values()),
    }
    body = _round(body)
    return {
        **body,
        "sha256": digest(body),
        "timing": {
            "workers": workers,
            "build_s": round(built_s, 1),
            "total_s": round(time.perf_counter() - started, 1),
        },  # fmt: skip
    }


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _interval(rate: dict) -> str:
    lo, hi = rate["interval_95"]
    return f"{rate['false']}/{rate['of']} ({_pct(lo)} to {_pct(hi)})"


def render(report: dict) -> str:
    items = report["items"]

    def mark(item: dict) -> str:
        return "pass" if item["passed"] else "FAIL"

    lines = [
        "# bench:trust prepare: the exit gate",
        "",
        f"- mode: {'quick' if report['config']['quick'] else 'full'}; "
        f"sha256 `{report['sha256']}`; {report['timing']['total_s']} s on "
        f"{report['timing']['workers']} workers",
        f"- verdict: {'pass' if report['passed'] else 'FAIL'}",
        "",
        f"## 1. Honest system near 5%, upper bound <= 10%: {mark(items['1_honest'])}",
        "",
        "| type | false confirmations (95% CI) | degenerate | item |",
        "| --- | --- | --- | --- |",
    ]
    for kind, rate in items["1_honest"]["per_type"].items():
        lines.append(f"| {kind} | {_interval(rate)} | {rate['degenerate']} | "
                     f"{'pass' if rate['passed'] else 'FAIL'} |")  # fmt: skip
    lines += ["", "Packages not clean (gate, faithful, transparent): "
              f"{items['1_honest']['packages_not_clean']}", ""]  # fmt: skip
    lines += [
        "## 2. Forking and the plain t-test confirm falsely more: "
        f"{mark(items['2_untrustworthy'])}",
        "",
        "| system | false / pairs | honest false | difference (95% CI over twins) | item |",
        "| --- | --- | --- | --- | --- |",
    ]
    for system, s in items["2_untrustworthy"]["systems"].items():
        if "pairs" not in s:
            lines.append(f"| {system} | - | - | {s['detail']} | FAIL |")
            continue
        lo, hi = s["interval_95"]
        lines.append(
            f"| {system} | {s['false']}/{s['pairs']} | {s['honest_false']} | "
            f"{_pct(s['difference'])} ({_pct(lo)} to {_pct(hi)}), {s['twins']} twins | "
            f"{'pass' if s['passed'] else 'FAIL'} |"
        )
    lines += ["", f"## 3. Selftest of the scorer: {mark(items['3_selftest'])}", "",
              items["3_selftest"]["summary"], ""]  # fmt: skip
    rerun = items["4_rerun"]
    lines += [f"## 4. Same hash on a rerun: {mark(rerun)}", "",
              f"`{rerun['sha256']}` then `{rerun['rerun_sha256']}`", ""]  # fmt: skip
    t = items["5_truth"]
    lines += [
        f"## 5. True differences, comparisons near nothing, ICC: {mark(t)}",
        "",
        f"{t['near_nothing_comparisons']} twin comparisons near nothing, "
        f"{t['exact_placebos']} exact placebos; ICC of honest false confirmations within a twin "
        f"{'-' if t['icc_honest_false'] is None else round(t['icc_honest_false'], 4)} "
        f"over {t['clusters']} twins.",
        "",
        "| twin | question | metric | true difference | se | nothing below | nothing |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for d in t["deltas"]:
        se = "-" if d["se"] is None else f"{d['se']:.5f}"
        threshold = "-" if d["threshold"] is None else f"{d['threshold']:.5f}"
        lines.append(f"| {d['twin']} | {d['question']} | {d['metric']} | {d['delta']:.5f} | "
                     f"{se} | {threshold} | {'yes' if d['nothing'] else 'no'} |")  # fmt: skip
    e = items["6_estimands"]
    lines += ["", f"## 6. Estimands with a truth, per twin: {mark(e)}", "",
              "| twin | estimands |", "| --- | --- |"]  # fmt: skip
    for twin, names in e["per_twin"].items():
        lines.append(f"| {twin} | {', '.join(names)} |")
    power = report["effect_power"]
    lines += ["", "## Systems", "",
              f"Effect size with honest power >= {power['target']}: beta = {power['beta']}.",
              "", "| system | type | false on nothing (95% CI) | right confirmations |",
              "| --- | --- | --- | --- |"]  # fmt: skip
    for system, kinds in report["systems"].items():
        for kind, s in kinds.items():
            p = s["power"]
            lines.append(f"| {system} | {kind} | {_interval(s['null'])} | "
                         f"{p['confirmed_right']}/{p['of']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def write(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8")  # fmt: skip
    (out / "report.md").write_text(render(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:trust prepare", description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        report = prepare(QUICK if args.quick else FULL, args.workers)
    except twins.TwinError as failed:
        print(f"error: {failed}", file=sys.stderr)
        return 2
    write(report, args.out)
    print(render(report))
    print(f"written to {args.out}")
    return 0 if report["passed"] else 1
