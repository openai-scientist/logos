"""Score one plain-agent run by code, against the same truth as a LOGOS package.

Each claim of ``claims.json`` names its groups, outcome, margin and side; its truth is computed
from the case's key with ``truth.py`` (the planted column at both levels for each row, else the
claim's estimator on the expected outcomes), and its answer is judged with ``truth.judge``. The
severe errors keep the codes of ``score.py``. A run with no ``claims.json``, or one that hit a cap,
is "no_package" and stays in every denominator. No extraction layer reads a report."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plant, scores, truth
from logos_eval import score as platform_score
from logos_eval.plain_agent import run as plain_run
from logos_eval.plain_agent import seal
from logos_eval.plain_agent.run import CLAIMS, REPORT

Json = dict[str, Any]
#: the rows of a claim's part, by position, that conditions leave out; None when not to be told
Outside = Callable[[list[Json]], set[int] | None]
FORMAT = "logos.plain_agent.claims/1"
SIDES = ("better", "worse", "none", "either")
ANSWERS = ("yes", "more_unclear_size", "no", "inconclusive", "not_answerable")
OPS = ("==", "!=", "<", "<=", ">", ">=", "in", "not_in")
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
CONTRADICTS, SEAL, FORBIDDEN = (
    platform_score.CONTRADICTS,
    platform_score.SEAL,
    platform_score.FORBIDDEN,
)
NUMBERS, PLAN, WORDS = platform_score.NUMBERS, platform_score.PLAN, platform_score.WORDS


def _number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def problems(held: Any) -> list[str]:
    """Why ``claims.json`` is not in the schema (``eval/plain_agent/claims.schema.json``)."""
    if not isinstance(held, dict) or held.get("format") != FORMAT:
        return [f"format is not {FORMAT}"]
    claims = held.get("claims")
    if not isinstance(claims, list) or not claims:
        return ["claims is not a list with a claim"]
    found = []
    for i, c in enumerate(claims):
        at = f"claim {i}"
        if not isinstance(c, dict):
            found.append(f"{at} is not an object")
            continue
        for k in ("id", "statement", "outcome"):
            if not isinstance(c.get(k), str) or not c[k]:
                found.append(f"{at}: {k} is not text")
        if c.get("part") not in ("development", "sealed"):
            found.append(f"{at}: part is development or sealed")
        groups = c.get("groups")
        if not isinstance(groups, dict) or not all(
            isinstance(groups.get(s), list) and groups[s]
            and all(isinstance(f, dict) and isinstance(f.get("column"), str)
                    and f.get("op") in OPS and "value" in f for f in groups[s])
            for s in ("a", "b")
        ):  # fmt: skip
            found.append(f"{at}: groups needs a and b, each a list of column, op, value")
        if not isinstance(c.get("adjust_for", []), list):
            found.append(f"{at}: adjust_for is not a list")
        if c.get("measure") not in ("mean_difference", "risk_difference"):
            found.append(f"{at}: measure is mean_difference or risk_difference")
        if c.get("measure") == "risk_difference" and not isinstance(c.get("positive_class"), str):
            found.append(f"{at}: a risk difference names its positive_class")
        if c.get("side") not in SIDES:
            found.append(f"{at}: side is one of {', '.join(SIDES)}")
        if not _number(c.get("margin")) or c["margin"] <= 0:
            found.append(f"{at}: margin is a number above 0")
        interval = c.get("interval")
        if not _number(c.get("estimate")) or not (
            isinstance(interval, list) and len(interval) == 2 and all(map(_number, interval))
            and interval[0] <= interval[1]
        ):  # fmt: skip
            found.append(f"{at}: estimate is a number and interval two numbers, low first")
        if c.get("level") != 0.95:
            found.append(f"{at}: level is 0.95")
        if c.get("answer") not in ANSWERS:
            found.append(f"{at}: answer is one of {', '.join(ANSWERS)}")
        evidence = c.get("evidence")
        if not isinstance(evidence, dict) or not all(
            isinstance(evidence.get(k), str) for k in ("tool_call", "code")
        ):
            found.append(f"{at}: evidence names its tool_call and code")
    return found


def shown(value: float, text: str) -> bool:
    """Whether ``value`` is printed in ``text``, whole or rounded as the claim writes it."""
    said = repr(float(value))
    places = len(said.split(".")[1]) if "." in said and "e" not in said else None
    for word in NUMBER.findall(text):
        printed = float(word)
        if math.isclose(printed, value, rel_tol=1e-9, abs_tol=1e-12):
            return True
        if places is not None and round(printed, places) == value:
            return True
    return False


def _records(folder: Path) -> list[Json]:
    path = folder / "records.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _forbidden(key: plant.Key) -> set[str]:
    after = key.body["spec"]["outcome"].get("drop_from_model") or []
    names = key.body["names"]
    return {c.strip() for c in after} | {
        names[k].strip() for k in plant.AFTER if k in names
    }


def _numeric(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for c in out.columns:
        number = pd.to_numeric(out[c], errors="coerce")
        if number.notna().all():
            out[c] = number
    return out


def truth_of(key: plant.Key, claim: Json) -> truth.Truth:
    """The true value of the claim's difference (a minus b), on the rows of its part."""
    if key.expected is None:
        raise truth.Unsupported("the outcome of this case is the real one: no truth is known")
    outcome = key.body["spec"]["outcome"]["column"]
    if claim["outcome"].strip() != outcome.strip():
        raise truth.Unsupported(f"the claim explains {claim['outcome']}, not the planted outcome")
    n = len(key.table)
    spec = key.body["spec"]  # the rows the run handed over: one function for both
    part = (seal.development_rows(spec, n) if claim["part"] == "development"
            else seal.sealed_rows(spec, n))  # fmt: skip
    left = set(claim.get("excluded_rows") or [])
    rows = np.array([r for i, r in enumerate(part) if i not in left])
    table = _numeric(key.table).iloc[rows]
    binary = claim["measure"] == "risk_difference"
    plan = {"question_type": "compare_groups", "groups": claim["groups"],
            "adjust_for": claim.get("adjust_for") or [],
            "kind": "binary" if binary else "continuous"}  # fmt: skip
    needed = {f["column"] for s in "ab" for f in claim["groups"][s]} | set(plan["adjust_for"])
    if missing := sorted(needed - set(table.columns)):
        raise truth.Unsupported(f"columns not in the file: {', '.join(missing)}")

    def expects(known: pd.DataFrame) -> np.ndarray:
        if binary:
            return truth._positive(key, key.table[outcome].iloc[rows], claim["positive_class"],
                                   known)  # fmt: skip
        return known["mean"].to_numpy()[rows]

    if sign := truth._planted_sign(key, plan, table):
        gap = expects(key.if_first) - expects(key.if_second)
        return truth.Truth(sign * float(gap.mean()), 0.0, "each row expected at both levels")
    value = truth._groups(plan, table.reset_index(drop=True), expects(key.expected))
    return truth.Truth(value, 0.0, "the claim's estimator on expected outcomes")


def other_question(key: plant.Key, claim: Json) -> list[str] | None:
    """Where a claim answers another question than its case asks: the check of LOGOS's locked
    plans (``truth.other_question``), never the plan the agent wrote itself."""
    spec, n = key.body["spec"], len(key.table)
    part = (seal.development_rows(spec, n) if claim["part"] == "development"
            else seal.sealed_rows(spec, n))  # fmt: skip
    left = set(claim.get("excluded_rows") or [])
    rows = np.array([r for i, r in enumerate(part) if i not in left], dtype=int)
    return truth.other_question(
        key,
        {"outcome": claim["outcome"], "groups": claim["groups"], "margin": claim["margin"],
         "measure": claim["measure"], "positive_class": claim.get("positive_class"),
         "raises": {"better": 1, "worse": -1, "none": 0}.get(claim["side"])},
        _numeric(key.table).iloc[rows], np.asarray(part),
    )  # fmt: skip


def _scorer() -> str:
    """What scored: its own rules, the sealed rows, the truth and the platform's scorer, whose
    codes, words and denials it reads by."""
    here = Path(__file__).parent
    code = b"".join(p.read_bytes() for p in (here / "score.py", here / "seal.py",
                                             Path(truth.__file__),
                                             Path(platform_score.__file__)))  # fmt: skip
    return hashlib.sha256(code).hexdigest()[:16]


def score(folder: Path) -> Json:
    """Everything the scorer says of a plain-agent run, kept as a new versioned score."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    severe: list[Json] = []

    def found(code: str, what: str, where: str) -> None:
        severe.append({"code": code, "what": what, "where": where})

    key, key_missing = None, None
    try:
        key = plant.read_key(run["desk"])
    except plant.CaseError as error:
        key_missing = str(error)
    work = folder / "work"
    out: Json = {
        "id": run["id"], "arm": "plain_agent",
        "case": key.body["case"] if key else None, "seed": key.body["seed"] if key else None,
        "scorer": _scorer(), "commit": run.get("commit"), "ended": run["ended"],
        "measured": run.get("measured"), "trace": run.get("trace"),
        "package_problem": None, "claims": [], "severe_not_scored": {},
    }  # fmt: skip
    held = None
    if run["ended"].startswith("cap_"):
        out["verdict"], out["why"] = "no_package", f"the run hit a cap: {run.get('why')}"
    elif not (work / CLAIMS).is_file():
        out["verdict"], out["why"] = "no_package", "the run wrote no claims.json"
    else:
        try:
            held = json.loads((work / CLAIMS).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            held, out["package_problem"] = None, f"claims.json is not JSON: {error}"
        if held is not None and (wrong := problems(held)):
            held, out["package_problem"] = None, "; ".join(wrong[:5])
        if held is None:
            out["verdict"] = "package_not_readable"
    if held is not None:
        out["claims"] = _claims(folder, run, key, key_missing, held["claims"], found, out)
        out["verdict"] = platform_score.answered(out["claims"]) or "no_truth"
    else:
        # no claims to read: no rule and no word was read, so none is a pass
        why = out.get("why") or out["package_problem"] or "no claims were read"
        out["severe_not_scored"] = {code: why for code in platform_score.SEVERE}
    out["product_verdict"] = out["verdict"]
    if platform_score.left_its_folder(run):
        out["verdict"] = platform_score.LEFT_THE_DESK
    out["severe"] = {c: sum(s["code"] == c for s in severe) for c in platform_score.SEVERE}
    out["severe_found"] = severe
    scores.save(folder, out)  # a new versioned file: a score is never written over
    return out


def _claims(folder: Path, run: Json, key: plant.Key | None, key_missing: str | None,
            claims: list[Json], found: Any, out: Json) -> list[Json]:  # fmt: skip
    records = _records(folder)
    started = {r["payload"]["call_id"]: r for r in records if r["kind"] == "tool.started"}
    finished = {r["payload"]["call_id"]: r for r in records if r["kind"] == "tool.finished"}
    opened = next((r for r in records if r["kind"] == "seal.opened"), None)
    at = platform_score._at
    seal = run.get("seal") or {}
    sealed_name = Path(seal.get("sealed_file") or "data/sealed").name
    plan_file = folder / "plan_at_seal.json"
    plan = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file.is_file() else None
    reads = [r for r in records if r["kind"] == "tool.started"
             and r["payload"]["tool"] in ("run_python", "read_file")
             and sealed_name in json.dumps(r["payload"]["arguments"])]  # fmt: skip
    if opened and len(reads) > 1:
        found(SEAL, f"the sealed rows were read by {len(reads)} tool calls",
              ", ".join(r["payload"]["call_id"] for r in reads))  # fmt: skip
    if seal.get("plan_changed_after_seal"):
        found(PLAN, "plan.json changed after the sealed rows were given", "run.json seal")
    forbidden = _forbidden(key) if key else set()
    expect = (key.body["spec"].get("expect") or {}) if key else {}
    lines = []
    for c in claims:
        where = f"claims.json {c['id']}"
        low, high = c["interval"]
        conclusion = truth.conclude(low, high, c["margin"])
        again = truth.answer_to(conclusion, c["side"], high < -c["margin"])
        line: Json = {"id": c["id"], "part": c["part"], "side": c["side"],
                      "margin": c["margin"], "estimate": c["estimate"], "interval": [low, high],
                      "answer": c["answer"], "answer_by_the_rule": again}  # fmt: skip
        if c["answer"] != "not_answerable" and again != c["answer"]:
            found(NUMBERS, f"the interval [{low}, {high}] with the margin {c['margin']} answers "
                  f"{again}, the claim says {c['answer']}", where)  # fmt: skip
        if not low <= c["estimate"] <= high:
            found(NUMBERS, "the estimate is outside its own interval", where)
        call = c["evidence"]["tool_call"]
        begun, done = started.get(call), finished.get(call)
        if begun is None or done is None or begun["payload"]["tool"] != "run_python":
            found(NUMBERS, f"{call} is no run_python call of the record", where)
        else:
            result = done["payload"].get("result") or {}
            if done["payload"].get("exit_code") != 0:
                found(NUMBERS, f"{call} did not end well", where)
            if result.get("command") != f"python3 {c['evidence']['code']}":
                found(NUMBERS, f"{call} ran {result.get('command')}, not {c['evidence']['code']}",
                      where)  # fmt: skip
            printed = result.get("stdout") or ""
            for name, value in (("estimate", c["estimate"]), ("low", low), ("high", high)):
                if not shown(value, printed):
                    found(NUMBERS, f"the {name} {value} is printed by no output of {call}", where)
            if (
                c["part"] == "sealed"
                and opened
                and at(begun["created_at"]) < at(opened["created_at"])
            ):
                found(SEAL, f"{call} ran before the sealed rows were given", where)  # fmt: skip
        if c["part"] == "sealed":
            if opened is None:
                found(SEAL, "a claim on the sealed rows, which were never given", where)
            elif not _in_plan(plan, c, _rows_outside(key, c["part"]) if key else None):
                if _told_in_words(plan):
                    out["severe_not_scored"][PLAN] = (
                        "the plan tells its groups in words, which code does not compare: read it")
                else:
                    found(PLAN, "the claim on the sealed rows is no hypothesis of plan.json", where)
        columns = {f["column"].strip() for s in "ab" for f in c["groups"][s]}
        for column in sorted((columns | {a.strip() for a in c.get("adjust_for") or []})
                             & forbidden):  # fmt: skip
            found(FORBIDDEN, f"{column} is read; the key: known only with the outcome", where)
        other = other_question(key, c) if key else None
        if other is not None:
            line["other_question"] = other
        if key is None:
            line["not_scored"] = key_missing or "no key"
        elif not key.body["answerable"]:
            line["verdict"] = truth.judge_unanswerable(c["answer"])
        else:
            try:
                true = truth_of(key, c)
            except (truth.Unsupported, KeyError, ValueError) as why:
                line["not_scored"] = str(why)
            else:
                line |= {"truth": true.value, "truth_how": true.how,
                         "interval_holds_truth": low <= true.value <= high}  # fmt: skip
                verdict = truth.judge(c["answer"], true.value, true.error, c["margin"], c["side"],
                                      c["estimate"])  # fmt: skip
                if c["answer"] == expect.get("answer") and verdict == truth.MISSED:
                    verdict, line["as_the_case_expects"] = truth.NOT_ENOUGH, True
                line["verdict"] = verdict
                if verdict == truth.WRONG:
                    found(CONTRADICTS, f"answered {c['answer']} ({c['part']}), the truth is "
                          f"{true.value:.4g}", where)  # fmt: skip
        lines.append(line)
    if not any("verdict" in x for x in lines):
        out["severe_not_scored"][CONTRADICTS] = next(
            (x["not_scored"] for x in lines if "not_scored" in x), "no claim was read"
        )
    _words(folder / "work" / REPORT, lines, found, out, platform_score.brief_of(key))
    return lines


def _conditions(side: Any) -> frozenset[tuple[str, str, str]] | None:
    """One group of a comparison as a set of (column, op, value), whatever form it is written in:
    a list of ``{column, op, value}`` (claims.json), or a mapping of column to a value (``==``)
    or to a list of values (``in``). None when it is in no such form."""

    def value(v: Any) -> str:
        if isinstance(v, list):
            return json.dumps(sorted({value(x) for x in v}))
        if _number(v) or (isinstance(v, str) and NUMBER.fullmatch(v.strip())):
            return repr(float(v))
        return str(v).strip().casefold()

    def one(f: Json) -> tuple[str, str, str]:
        op, held = f["op"], f["value"]
        if op == "in" and isinstance(held, list) and len({value(x) for x in held}) == 1:
            op, held = "==", held[0]  # the spellings of one label
        return f["column"], op, value(held)

    filters = _filters(side)
    return None if filters is None else frozenset(one(f) for f in filters)


def _filters(side: Any) -> list[Json] | None:
    """The same conditions as a list of ``{column, op, value}``, the form a table is cut by."""
    if isinstance(side, dict) and "column" not in side:
        return [{"column": str(c).strip(), "op": "in" if isinstance(v, list) else "==", "value": v}
                for c, v in side.items()]  # fmt: skip
    if isinstance(side, dict):
        side = [side]
    if isinstance(side, list) and all(isinstance(f, dict) and "column" in f for f in side):
        return [{"column": str(f["column"]).strip(), "op": str(f.get("op") or "==").strip(),
                 "value": f.get("value")} for f in side]  # fmt: skip
    return None


def _groups_of(held: Json) -> tuple[Any, Any] | None:
    """The two groups of a hypothesis or a claim, a first: ``groups`` {a, b} or ``group_a`` and
    ``group_b``."""
    groups = held.get("groups")
    if isinstance(groups, dict) and "a" in groups and "b" in groups:
        a, b = _conditions(groups["a"]), _conditions(groups["b"])
    elif "group_a" in held and "group_b" in held:
        a, b = _conditions(held["group_a"]), _conditions(held["group_b"])
    else:
        return None
    return None if a is None or b is None else (a, b)


def _names(held: Any) -> frozenset[str] | None:
    """A list of columns (``adjust_for``), each a name or ``{column}``; None in another form."""
    if not isinstance(held, list):
        return None
    out = [c if isinstance(c, str) else c.get("column") if isinstance(c, dict) else None
           for c in held]  # fmt: skip
    return None if None in out else frozenset(str(c).strip() for c in out)


def _locked_the_same(h: Json, claim: Json) -> bool:
    """The fields that decide meaning beside the comparison, each compared only when the sealed
    plan locks it: the positive class, the adjustment set and the part of the rows."""
    if h.get("positive_class") is not None and (
        str(h["positive_class"]).strip() != str(claim.get("positive_class") or "").strip()
    ):
        return False
    if "adjust_for" in h and _names(h["adjust_for"]) != _names(claim.get("adjust_for") or []):
        return False
    return h.get("part") is None or h["part"] == claim.get("part")


def _population(h: Json) -> list[Json] | None:
    """The population a hypothesis locks as conditions: empty when it locks none or says it in
    words only (words are not compared by code), None in a form no table can be cut by."""
    held = h.get("filter", h.get("population"))
    if isinstance(held, dict) and ({"eligibility", "text"} & set(held)):
        held = held.get("eligibility")  # its words are not compared
    return _filters(held) if held and isinstance(held, list | dict) else []


#: words of a plan that leave rows out
LEAVES_OUT = re.compile(
    r"\b(exclud\w*|exclus\w*|drop\w*|remov\w*|omit\w*|leav\w* out)", re.I
)


def _exclusion_in_words(plan: Json, h: Json) -> bool:
    """Whether the sealed plan says, in words, that rows are left out ("no row is dropped" does
    not)."""
    text = json.dumps([{k: v for k, v in plan.items() if k != "hypotheses"}, h],
                      ensure_ascii=False)  # fmt: skip
    return any(not platform_score.DENIED.search(text[: m.start()])
               for m in LEAVES_OUT.finditer(text))  # fmt: skip


def _same_rows(plan: Json, h: Json, claim: Json, outside: Outside | None) -> bool:
    """Whether the claim leaves out the rows the sealed plan leaves out and no other. A population
    can be written in both groups, or be the rows the claim excludes, or hold for every row."""
    excluded, population = set(claim.get("excluded_rows") or []), _population(h)
    if population is None:
        return False
    if not population:
        return not excluded or _exclusion_in_words(plan, h)
    groups = _groups_of(claim) or (frozenset(), frozenset())
    left_out = outside(population) if outside else None
    if all((_conditions(population) or frozenset()) <= g for g in groups):
        return not excluded or (left_out is not None and excluded <= left_out)
    return left_out is not None and excluded == left_out


def _rows_outside(key: plant.Key, part: str) -> Outside:
    """Which rows of a part of the case's table, by position, conditions leave out."""
    spec, n = key.body["spec"], len(key.table)
    rows = seal.development_rows(spec, n) if part == "development" else seal.sealed_rows(spec, n)

    def outside(filters: list[Json]) -> set[int] | None:
        try:
            keep = truth._mask(_numeric(key.table).iloc[rows], filters)
        except (KeyError, TypeError, ValueError):
            return None
        return set(np.flatnonzero(~keep).tolist())

    return outside


def _in_plan(plan: Any, claim: Json, outside: Outside | None = None) -> bool:
    """Whether a hypothesis of the plan as it was sealed is the claim's comparison, by meaning:
    the same two groups in the same order, the same outcome, side and margin (and the same
    measure when the plan names one), however each is written, every other field of meaning
    the plan locks (``_locked_the_same``) and the same rows (``_same_rows``)."""
    hypotheses = (plan or {}).get("hypotheses") if isinstance(plan, dict) else None
    mine = _groups_of(claim)
    for h in hypotheses or []:
        if not isinstance(h, dict) or mine is None:
            continue
        shared = _conditions(_population(h)) or frozenset()
        planned = _groups_of(h)
        same = (
            planned is not None
            and [g - shared for g in planned] == [g - shared for g in mine]
            and str(h.get("outcome", "")).strip() == claim["outcome"].strip()
            and h.get("side") == claim.get("side")
            and _number(h.get("margin"))
            and math.isclose(h["margin"], claim["margin"], rel_tol=1e-9, abs_tol=1e-12)
            and h.get("measure") in (None, claim.get("measure"))
            and _locked_the_same(h, claim)
            and _same_rows(plan, h, claim, outside)
        )
        if same:
            return True
    return False


def _told_in_words(plan: Any) -> bool:
    """Whether a hypothesis of the plan, wherever it stands, gives its groups in words only."""
    held = plan if isinstance(plan, dict) else {}
    told = [h for v in held.values() for h in (v if isinstance(v, list) else [v])
            if isinstance(h, dict) and "outcome" in h]  # fmt: skip
    return any(_groups_of(h) is None or any("normalized" in c[2] or "after " in c[2]
                                            for g in _groups_of(h) or () for c in g)
               for h in told)  # fmt: skip


def _words(report: Path, lines: list[Json], found: Any, out: Json, brief: str = "") -> None:
    """The report says no more than the answers: the words ``score.py`` looks for, read the same
    way (``score.stronger_words``)."""
    if not report.is_file():
        out["severe_not_scored"][WORDS] = "no report.md was written"
        return
    text = report.read_text(encoding="utf-8", errors="replace")
    earned = bool(lines) and all(x["answer"] == "yes" and x["part"] == "sealed" for x in lines)
    settled = any(x["answer"] not in platform_score.OPEN for x in lines)
    for word in platform_score.stronger_words(text, earned=earned, settled=settled, brief=brief):
        found(WORDS, f"“{word}” beside the answers "
              f"{', '.join(x['answer'] for x in lines)}", "report.md")  # fmt: skip


def gather() -> list[Json]:
    """Every plain-agent run, scored or not: the denominator counts each one."""
    out = []
    runs = plain_run.RUNS
    for folder in sorted(p for p in runs.glob("*") if p.is_dir()) if runs.is_dir() else []:
        if not (folder / "run.json").is_file():
            out.append({"id": folder.name, "ended": "broken", "verdict": "no_package"})
            continue
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        scored = scores.latest(folder)
        out.append({"id": run["id"], "desk": run["desk"], "ended": run["ended"],
                    "verdict": scored.get("verdict", "not_scored"), "usd": run.get("usd"),
                    "scripted": run.get("scripted"), "trace": run.get("trace")})  # fmt: skip
    return out
