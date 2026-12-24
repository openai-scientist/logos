"""Check a LOGOS research package without LOGOS: ``python verify.py [folder]``.

Every package carries this file as ``verify.py``. It imports the standard library and SciPy
only, shares no code with the platform, and checks five things from the package's own files:

1. every file listed in ``SHA256SUMS`` has its hash;
2. each tested reading in ``readings.json`` has the p-values its frozen evidence gives
   (``results/``), under the rule its locked plan wrote (``protocols/``): the tests behind a
   comparison rule (Lakens, Scheel & Isager 2018) on the two-sided scale;
3. the p-values adjusted within each set the reading names (Holm 1979, Benjamini & Hochberg
   1995 or Bonferroni) and the conclusion they give, the first condition of the rule whose
   test passes;
4. every result in ``results/`` is named by a reading: one left out of ``readings.json`` is
   found, whether or not the results were adjusted together;
5. each cleaning step written as code (``contents.json``, ``data.cleaning``) carries the text its
   ``code_sha256`` names, so the listed cleaning runs again from the package alone.

It prints one line per check and exits 0 only when every one holds. What it cannot recheck (a
reading with no test, such as a description read from its interval; a locked plan with no result
in the package) is listed as such, never counted as a match."""

from __future__ import annotations

import hashlib
import json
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
#: two computations of one p-value agree to the rounding of floating point
TOLERANCE = 1e-9


def _p_above(ev: dict, c: float) -> float:
    if ev["method"] == "paired_bootstrap":
        draws = ev["draws"]
        return (sum(1 for d in draws if d <= c) + 1) / (len(draws) + 1)
    se = ev["se"]
    if se <= 0:
        return 0.0 if ev["estimate"] > c else 1.0
    t = (ev["estimate"] - c) / se
    if ev.get("df") is not None:
        return float(stats.t.sf(t, ev["df"]))
    return float(stats.norm.sf(t))


def _flip(ev: dict) -> dict:
    return {**ev, "estimate": -ev["estimate"], "draws": [-d for d in ev.get("draws") or []]}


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

    readings = json.loads((root / "readings.json").read_text("utf-8"))
    recorded = {r["key"]: r for r in readings}
    raw: dict[str, dict[str, float]] = {}
    for r in readings:
        decision = r.get("decision")
        if not decision or not decision.get("p"):
            say(None, f"{r['key']}: no test to recompute ({r['level']})")
            continue
        protocol = json.loads((root / "protocols" / f"{r['design']}.json").read_text("utf-8"))
        result = json.loads(
            (root / "results" / f"{r['design']}-{r['part']}.json").read_text("utf-8")
        )
        item = next(i for i in result["items"] if i["key"] == _item(r))
        raw[r["key"]] = tests_of(protocol["analysis"]["rule"], item["evidence"])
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
        missing = [k for k in group if k not in raw]
        if missing:
            say(False, f"{key}: read with {', '.join(missing)}, which has no test")
            continue
        mine: dict[str, float] = {}
        for name in p:
            values = {k: raw[k][name] for k in group if name in raw[k]}
            done = adjusted(values, decision["adjusted_by"])
            mine[name] = done[key]
        method = decision["adjusted_by"]
        say(_close(mine, decision["p_adjusted"]),
            f"{key}: adjusted by {method} with {len(group) - 1} other(s)")  # fmt: skip
        found = conclusion_of(mine, decision["alpha"])
        say(found == decision["conclusion"], f"{key}: conclusion {found}")

    listed = root / "contents.json"
    data = (json.loads(listed.read_text("utf-8")).get("data") or {}) if listed.exists() else {}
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
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
