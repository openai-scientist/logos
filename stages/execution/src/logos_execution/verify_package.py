"""Check a LOGOS research package without LOGOS: ``python verify.py [folder]``.

Every package carries this file as ``verify.py``. It imports the standard library and SciPy
only, shares no code with the platform, and checks from the package's own files:

1. every file listed in ``SHA256SUMS`` has its hash, and every file of the package is listed;
2. each tested reading in ``readings.json`` has the p-values its frozen evidence gives
   (``results/``), under the rule its locked plan wrote (``protocols/``): the tests behind a
   comparison rule (Lakens, Scheel & Isager 2018) on the two-sided scale;
3. the p-values adjusted within each set the reading names (Holm 1979, Benjamini & Hochberg
   1995 or Bonferroni) and the conclusion they give, the first condition of the rule whose
   test passes, and its estimate, interval and level are the ones of the evidence and the plan;
4. every result in ``results/`` is named by a reading: one left out of ``readings.json`` is
   found, whether or not the results were adjusted together;
5. each locked plan and each result has the hash ``products.json`` names it by, taken when it
   was locked or frozen;
6. the estimate, range and level of each result in ``contents.json`` are the ones of its reading;
7. each cleaning step written as code (``contents.json``, ``data.cleaning``) carries the text its
   ``code_sha256`` names, so the listed cleaning runs again from the package alone.

It prints one line per check and exits 0 only when every one holds. What it cannot recheck (a
reading with no test, such as a description read from its interval; a locked plan with no result
in the package) is listed as such, never counted as a match.

It cannot prove that nobody rewrote the whole package: every hash it reads lies in the same
folder. Only a hash kept elsewhere can (``CANNOT``)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from scipy import stats

#: the conditions of a comparison rule, in the order the rule reads them
ORDER = (
    ("beyond_margin", "better_meaningful"),
    ("within_margin", "equivalent"),
    ("better", "better_size_unclear"),
    ("worse", "worse"),
)
CANNOT = (
    "What this cannot show: the sentences of report.md are held by its hash alone, so read a "
    "number in readings.json before you rely on it. And every hash above is read from this same "
    "folder, so someone who rewrites the files and all their hashes together passes. To rule "
    "that out, compare this value with the one BeyondAI shows for the package, or one you "
    "were sent apart from it:"
)
#: two computations of one p-value agree to the rounding of floating point
TOLERANCE = 1e-9


def _p_above(ev: dict, c: float) -> float:
    if ev["method"] == "paired_bootstrap":
        draws = ev["draws"]
        return (sum(1 for d in draws if d <= c) + 1) / (len(draws) + 1)
    se = ev["se"]
    middle = ev["estimate"] if ev.get("centre") is None else ev["centre"]
    if se <= 0:
        return 0.0 if middle > c else 1.0
    t = (middle - c) / se
    if ev.get("df") is not None:
        return float(stats.t.sf(t, ev["df"]))
    return float(stats.norm.sf(t))


def _flip(ev: dict) -> dict:
    turned = {k: -ev[k] for k in ("estimate", "centre") if ev.get(k) is not None}
    return {**ev, **turned, "draws": [-d for d in ev.get("draws") or []]}


def tests_of(rule: dict, ev: dict) -> dict[str, float]:
    """The two-sided p-value of each test behind a comparison rule."""
    if not rule.get("higher_is_better", True):
        ev = _flip(ev)

    def two(p: float) -> float:
        return min(1.0, 2 * p)

    found = {"better": two(_p_above(ev, 0.0)), "worse": two(_p_above(_flip(ev), 0.0))}
    if rule["template"] == "comparison_min_effect_equivalence":
        s = rule["sesoi"]
        found["beyond_margin"] = two(_p_above(ev, s))
        found["beyond_margin_worse"] = two(_p_above(_flip(ev), s))
        found["within_margin"] = max(two(_p_above(ev, -s)), two(_p_above(_flip(ev), -s)))
    return found


def adjusted(p: dict[str, float], method: str) -> dict[str, float]:
    keys = sorted(p, key=lambda k: p[k])
    m = len(keys)
    if method == "none" or m <= 1:
        return dict(p)
    if method == "bonferroni":
        return {k: min(1.0, p[k] * m) for k in p}
    out: dict[str, float] = {}
    if method == "holm":
        running = 0.0
        for i, k in enumerate(keys):
            running = max(running, min(1.0, (m - i) * p[k]))
            out[k] = running
        return out
    if method != "benjamini_hochberg":
        raise ValueError(f"unknown adjustment {method!r}")
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, p[keys[i]] * m / (i + 1))
        out[keys[i]] = min(1.0, running)
    return out


def conclusion_of(p: dict[str, float], alpha: float) -> str:
    for test, conclusion in ORDER:
        if test in p and p[test] < alpha:
            return conclusion
    return "inconclusive"


def _close(a: dict[str, float], b: dict[str, float]) -> bool:
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= TOLERANCE for k in a)


def interval_of(ev: dict, level: float) -> tuple[float, float]:
    """The interval the evidence gives at ``level``."""
    if ev["method"] == "spread":
        return min(ev["values"]), max(ev["values"])
    tail = (1 - level) / 2
    if ev["method"] == "paired_bootstrap":
        draws = sorted(ev["draws"])
        last = min(len(draws) - 1, math.ceil((1 - tail) * len(draws)) - 1)
        return draws[max(0, math.floor(tail * len(draws)))], draws[last]
    middle = ev["estimate"] if ev.get("centre") is None else ev["centre"]
    df = ev.get("df")
    q = stats.norm.ppf(1 - tail) if df is None else stats.t.ppf(1 - tail, df)
    return middle - q * ev["se"], middle + q * ev["se"]


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def _canonical(body: object) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _may_confirm(protocol: dict, part: str) -> bool:
    """Whether the locked plan lets a result on these rows be a confirmation."""
    basis = (protocol.get("ceiling") or {}).get("basis")
    if protocol.get("level") == "exploration" or basis is None:
        return False
    return not (basis == "sealed_part" and part == "development")


def _item(reading: dict) -> str:
    """The result a reading is about, by its key in the results file of its design and part."""
    return reading["key"][len(reading["design"]) + len(reading["part"]) + 2 :]


def check(root: Path) -> tuple[list[str], bool]:
    lines: list[str] = []
    ok = True

    def say(good: bool | None, text: str) -> None:
        nonlocal ok
        mark = {True: "match", False: "MISMATCH", None: "not rechecked"}[good]
        lines.append(f"{mark:13} {text}")
        if good is False:
            ok = False

    sums = root / "SHA256SUMS"
    for line in sums.read_text("utf-8").splitlines():
        digest, _, name = line.partition("  ")
        found = hashlib.sha256((root / name).read_bytes()).hexdigest()
        say(found == digest, f"sha256 {name}")

    listed = {line.partition("  ")[2] for line in sums.read_text("utf-8").splitlines()}
    crate = root / "ro-crate-metadata.json"
    parts = json.loads(crate.read_text("utf-8"))["@graph"] if crate.exists() else []
    named = {x["@id"] for x in parts if x.get("@type") == "File"} | {crate.name}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        name = path.relative_to(root).as_posix()
        if name in listed or name == "SHA256SUMS":
            continue
        ours = name in named or not parts
        say(False if ours else None, f"{name}: in the folder, and not listed in SHA256SUMS")

    products = root / "products.json"
    known: dict[str, set[str]] = {}
    for p in json.loads(products.read_text("utf-8")) if products.exists() else []:
        known.setdefault(p["kind"], set()).add(p["sha256"])
    for folder, kind, said in (("protocols", "design.protocol", "locked"),
                               ("results", "execution.result", "frozen")):  # fmt: skip
        for path in sorted((root / folder).glob("*.json")):
            if kind not in known:
                say(None, f"{folder}/{path.name}: products.json names no hash to hold it against")
                continue
            good = _canonical(json.loads(path.read_text("utf-8"))) in known[kind]
            say(good, f"{folder}/{path.name}: the one {said}, by its hash in products.json")

    readings = json.loads((root / "readings.json").read_text("utf-8"))
    recorded = {r["key"]: r for r in readings}
    raw: dict[str, dict[str, float]] = {}
    for r in readings:
        decision = r.get("decision")
        if not decision:
            say(None, f"{r['key']}: no test to recompute ({r['level']})")
            continue
        protocol = json.loads((root / "protocols" / f"{r['design']}.json").read_text("utf-8"))
        result = json.loads(
            (root / "results" / f"{r['design']}-{r['part']}.json").read_text("utf-8")
        )
        item = next(i for i in result["items"] if i["key"] == _item(r))
        ends = interval_of(item["evidence"], 1 - decision["alpha"])
        same = all(map(_near, (decision["estimate"], *decision["interval"]),
                       (item["evidence"]["estimate"], *ends)))  # fmt: skip
        say(same, f"{r['key']}: estimate and interval from the evidence")
        if r["level"] == "confirmation":
            say(_may_confirm(protocol, r["part"]), f"{r['key']}: its plan and its rows confirm")
        if not decision.get("p"):
            say(None, f"{r['key']}: no test to recompute ({r['level']})")
            continue
        raw[r["key"]] = tests_of(protocol["analysis"]["rule"], item["evidence"])
        if "beyond_margin_worse" not in decision["p"]:  # read before this test was kept
            raw[r["key"]].pop("beyond_margin_worse", None)
        say(_close(raw[r["key"]], decision["p"]), f"{r['key']}: p-values from the evidence")

    # every analysis run is read: a result nobody reads was left out of the denominator
    read = {f"{r['design']}-{r['part']}/{_item(r)}" for r in readings}
    results = sorted((root / "results").glob("*.json"))
    for path in results:
        for item in json.loads(path.read_text("utf-8"))["items"]:
            name = f"{path.stem}/{item['key']}"
            say(name in read, f"results/{name}: named by a reading")
    for path in sorted((root / "protocols").glob("*.json")):
        if not any(x.stem.rpartition("-")[0] == path.stem for x in results):
            say(None, f"protocols/{path.name}: a locked plan with no result in the package")

    for key, p in raw.items():
        decision = recorded[key]["decision"]
        group = [key, *decision.get("read_with", [])]
        # one of the locked family with no usable result counts as not passed
        lost = [k for k in group if k not in raw]
        if gone := [k for k in lost if (recorded[k]["decision"] if k in recorded else "/" in k)]:
            say(False, f"{key}: read with {', '.join(gone)}, which has no test")
            continue
        mine: dict[str, float] = {}
        for name in p:
            values = {k: raw[k][name] for k in group if name in raw.get(k, {})}
            done = adjusted(values | dict.fromkeys(lost, 1.0), decision["adjusted_by"])
            mine[name] = done[key]
        method = decision["adjusted_by"]
        say(_close(mine, decision["p_adjusted"]),
            f"{key}: adjusted by {method} with {len(group) - 1} other(s)")  # fmt: skip
        found = conclusion_of(mine, decision["alpha"])
        say(found == decision["conclusion"], f"{key}: conclusion {found}")

    path = root / "contents.json"
    body = json.loads(path.read_text("utf-8")) if path.exists() else {}
    for x in body.get("results") or []:
        decision = (recorded.get(x.get("key")) or {}).get("decision") or {}
        if x.get("estimate") is None or not decision:
            continue
        ends = (decision["estimate"], *decision["interval"])
        same = all(map(_near, (x["estimate"], x["low"], x["high"]), ends))
        same = same and x["level"] == recorded[x["key"]]["level"]
        say(same, f"contents.json, {x['key']}: the numbers and the level of its reading")
    data = body.get("data") or {}
    for step in data.get("cleaning") or []:
        params = step.get("params") or {}
        if "code_sha256" not in params:
            continue
        name = f"cleaning step {step.get('step')} (code)"
        if params.get("code") is None:
            say(None, f"{name}: its text is not in the package; the clean table cannot be rebuilt")
            continue
        found = hashlib.sha256(str(params["code"]).encode("utf-8")).hexdigest()
        say(found == params["code_sha256"], f"{name}: the text has its code_sha256")
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else Path(__file__).resolve().parent
    lines, ok = check(root)
    print("\n".join(lines))
    print("every check holds" if ok else "a check does not hold")
    print(CANNOT)
    print(hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
