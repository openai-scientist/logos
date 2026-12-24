"""The evidence of the bench as tidy tables, one row per smallest thing measured: a run, a model
call, a tool call, a server request, a planted fault. The team filters and charts them, and each
row names the kept file it was read from. No model is called and nothing is scored again.

Every run opened in a ledger is written, one that failed included. An open run is left out: its
files still change."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from logos_eval import batch, latency, trace
from logos_eval.drive import RUNS

Json = dict[str, Any]
CACHE = RUNS.parent
EVAL = Path(__file__).parents[2]
#: runs read at once: grading one makes its table again
AT_ONCE = 2
METHODS = ("logos", "ydata", "deepchecks", "pyod")
#: what is written once per run, and never into git
RAW = ("runs", "plain_agent", "library", "libraries", "software", "calibration-frozen", "scores")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _lines(path: Path) -> Iterator[Json]:
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            yield from (json.loads(x) for x in f if x.strip())


def _newest(folder: Path) -> Json:
    kept = sorted(folder.glob("score*.json"), key=lambda p: p.stat().st_mtime)
    return _json(kept[-1]) if kept else {}


def write(folder: Path, name: str, rows: Iterable[Json]) -> int:
    kept = list(rows)
    columns = list(dict.fromkeys(k for r in kept for k in r))
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, columns)
        out.writeheader()
        out.writerows(kept)
    return len(kept)


def opened(cache: Path) -> Iterator[tuple[str, Path, Json, Json]]:
    """(arm, folder, run.json, the ledger's line) of every closed run a ledger names."""
    for path in sorted((cache / "ledgers").glob("*.json")):
        for line in _json(path).get("runs") or []:
            name = line.get("run")
            if not name or not line.get("closed"):
                continue
            arm = "logos" if (cache / "runs" / name).is_dir() else "plain_agent"
            folder = cache / ("runs" if arm == "logos" else "plain_agent") / name
            yield arm, folder, _json(folder / "run.json"), {**line, "ledger": path.stem}


def _tokens(used: Json) -> Json:
    fresh, cached = used.get("input_tokens") or 0, used.get("cached_tokens") or 0
    return {"input_tokens": fresh, "cached_tokens": cached,
            "cached_share": round(cached / fresh, 4) if fresh else None,
            "output_tokens": used.get("output_tokens") or 0,
            "usd_full_price": round(trace.usd(used), 6),
            "usd_cached_price": round(trace.usd(used, cached=True), 6)}  # fmt: skip


def of_run(arm: str, folder: Path, run: Json, line: Json) -> dict[str, list[Json]]:
    """The rows one run adds to each table."""
    out: dict[str, list[Json]] = {}
    cell = [x.strip() for x in str(line.get("cell") or run.get("cell") or "").split("/")]
    who = {"run": folder.name, "arm": arm, "batch": line["ledger"],
           "case": (run.get("inputs") or {}).get("case") or cell[0],
           "kind": cell[1] if len(cell) > 1 else None,
           "repetition": cell[2] if len(cell) > 2 else None,
           "commit": (run.get("commit") or "")[:9]}  # fmt: skip
    kept = CACHE / "scores" / ("runs" if arm == "logos" else "plain_agent") / folder.name
    scored = _newest(kept) or _newest(folder)
    usage, whole = run.get("usage") or {}, scored.get("whole") or {}
    used = [u for u in (run.get("used") or {}).values() if isinstance(u, dict)]
    summed = {k: sum(u.get(k) or 0 for u in used) for k in batch.TOKENS} if used else (
        run.get("measured") or {})  # fmt: skip
    events = list(latency.read(folder))
    apart = latency.split(run, events) if events else {}
    severe = scored.get("severe_found") or []
    if not isinstance(severe, list):
        severe = []
    out["runs"] = [{
        **who, "started": run.get("started"), "finished": run.get("finished"),
        "ended": run.get("ended") or "no run.json", "why": run.get("why"),
        "verdict": scored.get("verdict"), "severe": "; ".join(s["code"] for s in severe),
        "asked_the_person": whole.get("asked_the_person"), "tools": whole.get("tools"),
        "tools_refused": whole.get("tools_refused"), "tools_failed": whole.get("tools_failed"),
        **_tokens(summed), "usd_ledger": line.get("usd"),
        **{f"{k}_s": None if v is None else round(v, 3) for k, v in apart.items()},
        "peak_ram_mb": usage.get("peak_ram_mb"),
        "platform_cpu_s": (usage.get("platform") or {}).get("cpu_seconds"),
        "sandbox_cpu_s": (usage.get("sandbox") or {}).get("cpu_seconds"),
        "package_mb": run.get("package_mb"),
        "models": "; ".join(run["models"]) if isinstance(run.get("models"), list)
        else (run.get("model") or {}).get("model") if isinstance(run.get("model"), dict) else None,
        "source": f"{folder.parent.name}/{folder.name}/run.json"}]  # fmt: skip
    for e in events:
        role = str(e.get("actor") or "?").split(":")[0]
        at = {"run": folder.name, "event": e.get("id"), "workspace": e.get("workspace"),
              "phase": e.get("phase"), "role": role, "start": e.get("start"),
              "duration_ms": e.get("duration_ms"), "status": e.get("status")}  # fmt: skip
        if e["layer"] == "model":
            told = e.get("tokens") or {}
            out.setdefault("model_calls", []).append(
                {**at, "model": e.get("model"), **_tokens(told)}
            )
        elif e["layer"] == "tool":
            out.setdefault("tool_calls", []).append({**at, "tool": e["kind"]})
        elif e["layer"] == "http":
            out.setdefault("server_requests", []).append(
                {k: v for k, v in at.items() if k != "phase"} | {"request": e["kind"]}
            )
        elif e.get("source") == "bench" and e["kind"] == "answer":
            asked = e.get("question") or {}
            out.setdefault("questions", []).append(
                {**{k: at[k] for k in ("run", "event", "workspace", "start")},
                 "seconds": latency._seconds(e["start"], e["end"]),
                 "about": asked.get("about"), "answer": e.get("status")})  # fmt: skip
    for space, name, took in latency.phases(events):
        out.setdefault("phases", []).append(
            {"run": folder.name, "workspace": space, "phase": name, "seconds": round(took, 3)}
        )
    held = [{"id": r.get("result"), **r} for r in scored.get("results") or []] or [
        {**c, "level": c.get("part")} for c in scored.get("claims") or []]  # fmt: skip
    for r in held:
        low, high = (r.get("interval") or [None, None])[:2]
        out.setdefault("intervals", []).append(
            {**who, "result": r.get("id"), "level": r.get("level"), "estimate": r.get("estimate"),
             "low": low, "high": high, "truth": r.get("truth"), "margin": r.get("margin"),
             "holds_truth": r.get("interval_holds_truth"), "verdict": r.get("verdict")}
        )  # fmt: skip
    if arm == "logos" and run and scored:
        for r in batch.grade(folder, run, scored, events):
            out.setdefault("checks", []).append({"run": folder.name, "case": who["case"], **r})
    for c in _json(folder / "citations.json").get("cards") or []:
        out.setdefault("citations", []).append({"run": folder.name, **c})
    return out


def _told(row: Json, table: str) -> int | None:
    """What a person reads: one line per kind and column, however many rows or values it names."""
    if "alerts" not in row:
        return None
    return len({(f["kind"], *map(str, f["columns"])) for f in row["alerts"][table]})


def of_tables() -> dict[str, list[Json]]:
    """The 45 public tables, each planted fault, and what each method told of it."""
    split = _json(EVAL / "tables" / "split.json")
    key = _json(EVAL / "data_bench" / "planted" / "answers.json")["datasets"]
    about = {t["table"]: t for t in _json(EVAL / "tables" / "spec.json")["tables"]}
    tables, faults, told = [], [], []
    for name, entry in key.items():
        spec = about.get(name, {})
        tables.append({"table": name, **{k: spec.get(k) for k in
                      ("source", "url", "licence", "domain", "rows", "columns", "outcome",
                       "outcome_type", "missing_share")},
                       "part": "held out" if name in split["held_out"] else "development",
                       "planted_sha256": entry["planted_sha256"],
                       "clean_sha256": entry["clean_sha256"]})  # fmt: skip
        for item in entry["items"]:
            how = entry["faults"].get(item["id"])
            how = how if isinstance(how, dict) else {}
            faults.append({"table": name, "fault": item["id"],
                           "must": "be told" if item["level"] == "must_find" else "not be told",
                           "columns": "; ".join(item["columns"]),
                           "rows": item["truth"].get("n_rows"), "share": how.get("share"),
                           "value": how.get("value"), "factor": how.get("factor"),
                           "from": how.get("from"), "to": how.get("to"),
                           "seed": entry["seed"]})  # fmt: skip
    for method in METHODS:
        for path in sorted((CACHE / "libraries" / "v2").glob(f"{method}-*.jsonl")):
            for r in _lines(path):
                for f in (x for x in faults if x["table"] == r["table"]):
                    if f["must"] != "be told":
                        continue
                    clean = f["fault"] in r.get("false_alarm_faults", [])
                    named = f["fault"] in r.get("named", [])
                    told.append({"method": method, "table": r["table"], "fault": f["fault"],
                                 "named": named, "named_with_rows": f["fault"] not in r["missed"],
                                 "also_on_clean": clean, "named_only_on_planted": named and
                                 not clean, "findings_on_clean": _told(r, "clean"),
                                 "findings_on_planted": _told(r, "planted"),
                                 "seconds_both_tables": r["seconds"], "error": r.get("error"),
                                 "source": f"libraries/v2/{path.name}"})  # fmt: skip
    return {"tables": tables, "planted_faults": faults, "fault_detection": told}


def of_statistics() -> dict[str, list[Json]]:
    """The calibration cells, and the statistics libraries on cases with a known truth."""
    cells = []
    for c in _lines(CACHE / "calibration-frozen" / "calibration.jsonl"):
        for name, got in (c.get("comparisons") or {}).items():
            holds, bias = got.get("interval_holds_truth") or {}, got.get("bias") or {}
            n = holds.get("of") or 0
            p = holds.get("rate")
            wrong = c.get("studies_with_a_false_conclusion") or {}
            cells.append({"cell": c["cell"], "comparison": name, "studies": c["studies"],
                          "true_mean": (got.get("true") or {}).get("mean"),
                          "margin": (c.get("plan") or {}).get("margin"),
                          "coverage": p, "coverage_low": holds.get("low"),
                          "coverage_high": holds.get("high"),
                          "coverage_monte_carlo_se":
                          round((p * (1 - p) / n) ** 0.5, 5) if n and p is not None else None,
                          "false_conclusion": wrong.get("rate"),
                          "false_conclusion_low": wrong.get("low"),
                          "false_conclusion_high": wrong.get("high"),
                          "bias": bias.get("mean"), "bias_monte_carlo_se":
                          bias.get("monte_carlo_se"), "made_to_fail": c.get("must_fail")}
            )  # fmt: skip
    made = _json(CACHE / "libraries" / "statistics_all.json") or []
    return {"calibration": cells, "library_statistics": [
        {k: v for k, v in r.items() if k != "interval"}
        | dict(zip(("low", "high"), r.get("interval") or (None, None), strict=True))
        for r in made]}  # fmt: skip


def speeds(calls: list[Json], group: tuple[str, ...]) -> list[Json]:
    """n, median, tails (from 20 values up), greatest and sum of ``duration_ms``, by ``group``."""
    held: dict[tuple, list[float]] = {}
    for c in calls:
        if c.get("duration_ms") is not None:
            held.setdefault(tuple(c.get(g) for g in group), []).append(c["duration_ms"])
    rows = []
    for name, v in sorted(held.items(), key=str):
        tails = {f"p{round(q * 100)}_ms": round(latency.quantile(v, q), 1)
                 if len(v) >= (100 if q == 0.99 else latency.SMALL) else None
                 for q in (0.9, 0.95, 0.99)}  # fmt: skip
        rows.append(dict(zip(group, name, strict=True)) | {
            "n": len(v), "p50_ms": round(latency.quantile(v, 0.5), 1), **tails,
            "max_ms": round(max(v), 1), "total_s": round(sum(v) / 1000, 1)})  # fmt: skip
    return rows


def raw_index(cache: Path) -> Iterator[Json]:
    """Each kept file, its size and sha256: what the raw folder must hold."""
    for part in RAW:
        for path in sorted(p for p in (cache / part).rglob("*") if p.is_file()):
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            yield {"file": path.relative_to(cache).as_posix(), "bytes": path.stat().st_size,
                   "sha256": digest}  # fmt: skip


def export(to: Path, raw: bool = False) -> dict[str, int]:
    """Every table under ``to``/clean; the rows of each."""
    folder = to / "clean"
    folder.mkdir(parents=True, exist_ok=True)
    made: dict[str, list[Json]] = {}
    with ProcessPoolExecutor(AT_ONCE) as pool:
        for tables in pool.map(of_run, *zip(*opened(CACHE), strict=True)):
            for name, rows in tables.items():
                made.setdefault(name, []).extend(rows)
    made |= of_tables() | of_statistics()
    arm = {r["run"]: r["arm"] for r in made["runs"]}
    for name, group in (("model_calls", ("arm", "workspace", "role", "model")),
                        ("tool_calls", ("arm", "workspace", "tool")),
                        ("server_requests", ("arm", "request"))):  # fmt: skip
        calls = [c | {"arm": arm[c["run"]]} for c in made.get(name, [])]
        made[f"speed_of_{name}"] = speeds(calls, group)
    if raw:
        made["raw_index"] = list(raw_index(CACHE))
    return {name: write(folder, name, rows) for name, rows in made.items()}
