"""The first page of the report: what a person who asked the question needs, in plain words: the
answer once, how sure it is, what could change it, what to do next. What only a reader who checks
the work needs follows it, under ``DETAILS``.

It reads the contents of the package (``contents.build``) and nothing else, so it can be made
again from a stored ``contents.json``; a number it prints is a number of the contents. What was
not recorded is left out, never guessed. Ids, hashes and tests stay in the appendix."""

from __future__ import annotations

import math
import re
from html import escape
from typing import Any

from logos_data.kinds import among
from logos_design.critique import NOT_INDEPENDENT
from logos_design.own import MIXED_UP
from logos_design.parts import AS_RECORDED, UNADJUSTED, drawn
from logos_design.standard import ALPHA, alpha_of, exact, number

from logos_execution import cleanings, doubts
from logos_execution.contents import earlier_studies
from logos_execution.forks import DISAGREE, agrees, two_looks
from logos_execution.measured import LEFT
from logos_execution.report import LIMITS_FILE, _limit, _point
from logos_execution.words import Scale, actions, left_open, listed, range_of, verdict

TIMING = "Nobody said for sure when this was measured; it is taken as known before the outcome: {}"
FIGURE = "figures/first-page{}.svg"
DETAILS = "# The answer in detail"
TRIED = "Tried by:"
#: what the harness names the split of rows by whether a value the models read was blank
BLANK_CELLS = "blank cells"
#: Limits on how the work went, not on what the answer rests on: whole in ``LIMITS_FILE``.
OF_THE_WORK = "phase_exit_unmet"


def _sentence(text: str, most: int = 260) -> str:
    text = " ".join(str(text).split())
    if len(text) <= most:
        return text
    cut = text[:most]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", cut)]
    return cut[: ends[-1]].strip() if ends else cut.rsplit(" ", 1)[0] + "…"


def _waves(r: dict) -> bool:
    """A relation that is no straight line, and that two straight parts do not describe."""
    bend = r.get("bend") or {}
    return not bend.get("clear") and (bend.get("curve_p") or 1) < alpha_of(r)


def _change(design: dict, r: dict, s: Scale) -> str:
    """What goes with a step more of an amount: "Each extra hour of study goes with 0.12 points
    more grade"; where the relation clearly bends, each part before the one line."""
    amount = design["exposure"]
    more = amount["more"][0].upper() + amount["more"][1:]
    if amount.get("step_from") == "quarters":
        more += " (the distance from the first to the third quarter of its values)"

    def goes(at: float, low: float, high: float) -> str:
        if s.share:
            said = (f"{s.say(abs(at))} {'more' if at >= 0 else 'fewer'} rows where {s.outcome} is "
                    f"{s.positive}")  # fmt: skip
        else:
            said = f"{s.say(abs(at))} {'more' if at >= 0 else 'less'} {s.outcome}"
        if low <= 0 <= high:
            flat = "" if _waves(r) else ", so there may be no relation at all"
            return f"{said} ({range_of(r)}: {number(-low)} less to {number(high)} more{flat})"
        ends = sorted((abs(low), abs(high)))
        return f"{said} ({range_of(r)}: {number(ends[0])} to {number(ends[1])})"

    held = design.get("adjust_for")
    alike = f" among rows alike in {', '.join(held)}" if held else ""
    bend = r.get("bend") or {}
    whole = goes(*s.of(r))  # type: ignore[misc]
    if _waves(r):
        return (
            f"The relation is not a straight line: how {s.outcome} changes is not the same all "
            f"along {amount['column']}. As one line, {amount['more']} goes with {whole}{alike}, "
            "which hides that shape."
        )
    if not bend.get("clear"):
        return f"{more} goes with {whole}{alike}."
    below, above = ([x * s.times for x in bend[k]] for k in ("below", "above"))
    at = number(bend["at"])
    return (
        f"The relation is not one straight line. Up to {at} of {amount['column']}, "
        f"{amount['more']} goes with {goes(*below)}; above {at}, with {goes(*above)}{alike}. "
        f"One line through all rows gives {whole}, which describes neither part well."
    )


def _two(design: dict, r: dict) -> tuple[str, str]:
    """The two models a result compares, by name."""
    names = {c["id"]: c["model"].replace("_", " ") for c in design.get("configs") or []}
    return names.get(r["compared"], r["compared"]), names.get(r["reference"], r["reference"])


def _finding(design: dict, r: dict, s: Scale) -> str:
    at, low, high = s.of(r)  # type: ignore[misc]
    if design.get("exposure"):
        return _change(design, r, s)
    groups = design.get("groups")
    if groups is None:
        name = str(r.get("rule_label") or r.get("metric") or s.outcome).replace("_", " ")
        if r.get("compared") and r.get("reference"):
            a, b = _two(design, r)
            better = "; lower is better" * s.lower_is_better
            name = f"the difference in {name} between {a} and {b} ({a} minus {b}{better})"
        return (
            f"{name[0].upper()}{name[1:]} is {s.say(at)} "
            f"({range_of(r)}: {number(low)} to {number(high)})."
        )
    a, b = groups["a_label"], groups["b_label"]
    what = (
        f"The share of rows where {s.outcome} is {s.positive}" if s.share
        else f"The average {s.outcome}"
    )  # fmt: skip
    out = f"{what} was {s.say(abs(at))} {'higher' if at >= 0 else 'lower'} for {a} than for {b}"
    if held := design.get("adjust_for"):
        some = ", ".join(held[:4]) + (f" and {len(held) - 4} more columns" if held[4:] else "")
        out += f", when rows alike in {some} are compared"

    size = float((design.get("rule") or {}).get("smallest_difference") or 0) * s.times
    # of a range wholly inside the size, what it leaves is said beside the size
    maybe = low <= 0 <= high and not (-size < low and high < size)
    out += f". The {range_of(r)} runs from {_ends(low, high)}"
    return out + (", so there may be no difference at all." if maybe else ".")


def _answered(found: dict, a: dict, design: dict, s: Scale) -> str:
    """The answer to what the person asks (``decide.asked_of``), by the rule locked before the
    result, with its level and what it does not show. No "yes" or "no": a question may be put
    either way round. Where no one sentence holds it, that is what is said; empty where there is
    no answer to stand on."""
    size = float((design.get("rule") or {}).get("smallest_difference") or 0) * s.times
    read = [r for r in a["results"] if s.of(r)]
    if not read or not a.get("asked") or a["level"] == "not_usable":
        return ""
    wide = [r.get("together") or r for r in read]
    ends = [sorted((r["low"] * s.times, r["high"] * s.times)) for r in wide]
    enough = f"{s.say(size)}, the size that matters"
    if all(low > 0 for low, _ in ends) or all(high < 0 for _, high in ends):
        no = "The difference found goes the other way from the one asked about."
    else:
        no = f"There is no difference as large as {enough}, on the side asked about."
    if size and all(-size < low and high < size for low, high in ends):
        no = f"There is no difference as large as {enough}."
    there, whole = a["asked"] in ("yes", "more_unclear_size"), False
    if any((r.get("bend") or {}).get("clear") or _waves(r) for r in read):
        said = "The relation is not one straight line, so no one answer holds along it."
        there = True
    elif len({r.get("answer") for r in read}) > 1:
        said = "The comparisons do not all give the same answer: read each."
    else:
        said = {
            "yes": "The difference asked about is there"
            + (f", and it is larger than {enough}." if size else "."),
            "more_unclear_size": "The difference asked about is there; whether it is large enough "
            "to matter is not settled.",
            "no": no,
            "inconclusive": "What was asked is not settled by these rows.",
        }.get(a["asked"], "")
        whole = a["asked"] in ("yes", "no")
    if not said:
        return ""
    causal = (design.get("estimand") or {}).get("claim") == "causal"
    if there and not causal and (design.get("groups") or design.get("exposure")):
        said += " What causes it is not shown."
    plain = said
    # one that only leaves columns out shows what holding them does; values as recorded come next
    if any((x["holds_too"] or x["rows"] or not x["leaves_out"])
           and not str(x.get("analysis")).startswith(AS_RECORDED)
           for x in a.get("otherwise") or []):  # fmt: skip
        said += " A planned check answers otherwise."
    if any(_rests_on_units(f) for f in _checks(found, a["design"])):
        said += " It rests on how values that look wrong were read."
    if any(DISAGREE in x for x in _odd(found, a, design, s)):
        said += f" {DISAGREE}"
    if _unproven(_run(found, a)):
        said = f"Two computations of this result disagree, so do not rely on it yet. {said}"
    return said + _lead(a, whole and said == plain)


def _lead(a: dict, whole: bool) -> str:
    """An answer nobody checked on other rows says which rows it is the answer of; one that is
    open needs no second doubt. ``whole``: the rule was met and nothing above takes from it. Said
    so, 38 of 40 readings took the answer as it stands, and 33 without, and each still knew that
    it was not checked."""
    if a["level"] != "exploration" or a.get("asked") == "inconclusive":
        return ""
    if whole:
        return (" By the rule the plan fixed, that is a full answer for these rows, not a half "
                "one. It was not checked on other rows, which could still change it.")  # fmt: skip
    return " That is the answer of these rows; it was not checked on other ones."


def _against_size(design: dict, r: dict, s: Scale) -> str:
    size = (design.get("rule") or {}).get("smallest_difference")
    if not size:
        return "No size that matters was set, so the result says nothing on whether it is large."
    size = float(size) * s.times
    _, low, high = s.of(r)  # type: ignore[misc]
    out = f"The size that matters was set at {s.say(size)} before the result. "
    if -size < low and high < size:
        return out + "The whole range is smaller than that."
    if low > size or high < -size:
        return out + "The whole range is larger than that."
    if low <= 0 <= high:
        return out + (
            "The range holds both no difference and one of that size: this is not settled."
        )
    return out + "Whether the difference reaches that size is not settled."


def _plan_part(design: dict) -> str:
    """The rows the plan's own chance (``diagnosis``) speaks of."""
    sealed = (design.get("ceiling") or {}).get("basis") == "sealed_part"
    return "sealed" if design.get("level") == "confirmation" and sealed else "development"


def _few(design: dict, r: dict, s: Scale) -> str | None:
    """The chance these rows had of seeing the size that matters, and how much too large a clear
    result then is. Nothing where the range settles the size."""
    size = (design.get("rule") or {}).get("smallest_difference")
    seen, plan = r.get("sensitivity") or {}, design.get("diagnosis") or {}
    planned = plan.get("power_at_sesoi") if r["part"] == _plan_part(design) else None
    chances = [
        f"about {x:.0%} {by}" for x, by in (
            (planned, "by the plan"), (seen.get("power"), "by the spread of this result"),
        ) if x is not None
    ]  # fmt: skip
    if not size or not chances:
        return None
    size = float(size) * s.times
    _, low, high = s.of(r)  # type: ignore[misc]
    if low > size or high < -size or (-size < low and high < size):
        return None
    out = "Not settled does not mean there is no difference. " if low <= 0 <= high else ""
    out += (f"The chance these rows had of seeing a difference of {s.say(size)}: "
            f"{', '.join(chances)}.")  # fmt: skip
    if times := seen.get("exaggeration"):
        out += (
            " If that is the true difference, a result that stands out in rows like these is on "
            f"average {times:.2g} times its size."
        )
    return out


def _side(x: float) -> str:
    return "higher" if x >= 0 else "lower"


def _ends(low: float, high: float) -> str:
    return " to ".join(f"{number(abs(x))} {_side(x)}" for x in (low, high))


def _short(design: dict, n: tuple[float, float, float], s: Scale) -> str:
    """A number and its range in the words of the finding: which side, never a sign."""
    if not design.get("groups"):
        return f"{s.say(n[0])} ({number(n[1])} to {number(n[2])})"

    low, high = sorted(map(abs, n[1:]))
    ends = f"{number(low)} to {number(high)}" if n[1] * n[2] > 0 else _ends(n[1], n[2])
    return f"{s.say(abs(n[0]))} {_side(n[0])} ({ends})"


def _together(design: dict, r: dict, s: Scale) -> str:
    """The range widened for all the results read together, which the answer is read on."""
    wide = r.get("together")
    if not wide:
        return ""
    low, high = wide["low"] * s.times, wide["high"] * s.times
    ends = _ends(low, high) if design.get("groups") else f"{number(low)} to {number(high)}"
    return f" The range wide enough for all of them ({range_of(wide)}) runs from {ends}."


REHEARSED = {
    "no_difference": "labels made up, so with no difference to find",
    "drawn_again": "its own values drawn again",
    "rows_alike": "no difference to find, and neighbouring rows alike",
    "groups_differ": "no difference to find, and groups unlike on the columns held equal",
    "own_spread": "no relation to find, and a spread that goes with the amount as in these rows",
    "finer_pattern": "no difference to find, and an outcome that goes up and down with a column "
    "held equal, as the groups do",
}


def _run(found: dict, a: dict) -> dict:
    return next((c for c in (found.get("coverage") or {}).get("runs") or []
                 if (c["design"], c["part"]) == (a["design"], a["part"])), {})  # fmt: skip


def _steps(run: dict) -> list[dict]:
    return [s for s in run.get("flow") or [] if s["step"] in LEFT]


def _count(run: dict) -> str | None:
    """The rows of this look, and where each went: the numbers add up."""
    steps = _steps(run)
    if not steps or run.get("scope_rows") is None:
        return None
    used = steps[-1]["rows"]
    gone = [
        f"{'a few' if s['dropped'] is None else format(s['dropped'], ',')} left out because "
        f"{LEFT[s['step']]}"
        for s in steps if s["dropped"] != 0
    ]  # fmt: skip
    out = f"The rows: {run['scope_rows']:,} read for this answer = {used:,} in the comparison"
    out += "".join(f" + {g}" for g in gone) + "."
    if drawn := run.get("rows_with_drawn_cells"):
        out += (
            f" Of those {used:,}, {drawn:,} had a blank cell of a column held equal, which was "
            "filled as the plan says."
        )
    return out


def _unproven(run: dict) -> list[str]:
    """Before the number: that it could not be computed a second time."""
    second = run.get("recount") or {}
    if second.get("state") != "mismatch":
        return []
    return ["**Two computations of this result disagree, so do not rely on it yet.** The second "
            f"one, written apart from the first, found: {second.get('why')}.", ""]  # fmt: skip


def _rests_on_units(f: dict) -> bool:
    """Whether a check with a column as it was recorded gives another answer than the main one."""
    return f["analysis"].startswith(AS_RECORDED) and f.get("holds") is False


def _doubts(found: dict, run: dict, design: dict, s: Scale) -> list[str]:
    """What else stands against the number itself, said right after it."""
    out = []
    rests: dict[str, list[tuple[Any, str]]] = {}
    for f in _checks(found, design["design"]):
        if _rests_on_units(f) and (n := s.of(f)):
            reads = ("leaves the question open" if f.get("conclusion") == "inconclusive"
                     else "gives another answer")  # fmt: skip
            rests.setdefault(f["analysis"].removeprefix(AS_RECORDED), []).append(
                (f.get("result"), f"{_short(design, n, s)} and {reads}"))  # fmt: skip
    for column, each in rests.items():
        finds = "; ".join(f"for {r}, {x}" if len(each) > 1 and r else x for r, x in each)
        # the check leaves out only what changed some of the rows: which ones is the judgement
        made = [x for x in found["data"].get("cleaning") or []
                if x.get("kind") == "convert_units" and column in (x.get("columns") or [])
                and any((x.get("params") or {}).get(k) is not None for k in ("above", "below"))]
        steps = "; ".join(_cleaned(x).removeprefix("- ").rstrip(".") for x in made)
        whys = dict.fromkeys(_sentence(x["reason"]) for x in made if x.get("reason"))
        why = " ".join(f"“{x.rstrip('.')}.”" for x in whys)
        out.append(
            f"**This answer rests on the change of unit made in {column}.** It holds if that "
            f"change is right{f' ({steps})' if steps else ''}. If those values were in "
            f"the unit of the others all along, the same comparison finds {finds}; if they were "
            "not, that number mixes two units and answers nothing."
            + (f" The reason given for the change: {why}" if why else "")
            + " If no original document confirms the unit, check with whoever recorded the values "
            "before you act on this answer."
        )
    for d in ((found.get("cleanings") or {}).get(design["design"]) or {}).get("doubted") or []:
        say = lambda x: s.say(x * s.times)  # noqa: E731
        if other := [r for r in d["results"] if r.get("same_answer") is False]:
            finds = "; ".join(
                f"{r['label']}, " * (len(d["results"]) > 1)
                + f"{say(r['without'])}, range {say(r['low'])} to {say(r['high'])}" for r in other
            )  # fmt: skip
            out.append(
                f"**This answer rests on {d['values']} being a real value,** which nobody could "
                f"say. Without it the plan's rule gives another answer: {finds}."
            )
    second = run.get("recount") or {}
    weighed = any(c["kind"] == "weights" for c in found["data"].get("constraints") or [])
    if weighed and not design.get("drawing") and second.get("state") != "match":
        out.append(
            "**The weights of the data were not seen to be used in this number.** The plan weighs "
            "the rows, and no second computation found the same number with the weights."
        )
    out += [f"**{x['text']}**" for x in found.get("limitations") or []
            if str(x.get("text")).startswith(MIXED_UP) and x.get("member") == design.get("member")]
    if told := design.get("drawing"):
        out.append(f"**The weights of the data are not in this number.** {told}")
    if worst := design.get("rehearsed"):
        out.append(
            "**The range above is likely too narrow.** Tried before the result on "
            f"{REHEARSED[worst['case']]}, this method's range missed the truth in "
            f"{worst['missed']:.0%} of {worst['draws']} tries; "
            f"{exact(100 * worst.get('meant', ALPHA))}% is meant."
        )
    return out


def _rows(found: dict, design: dict, part: str) -> str:
    """How many rows the look at this part analysed, in words; nothing when it is not known."""
    run = _run(found, design | {"part": part})
    n = steps[-1]["rows"] if (steps := _steps(run)) else run.get("scope_rows")
    return f"{n:,} " if n else ""


def _share(found: dict, design: dict) -> str:
    """The part of all the rows that was kept aside for the final check."""
    run = _run(found, design | {"part": "sealed"})
    kept, of = run.get("scope_rows"), run.get("version_rows")
    return f" ({kept / of:.0%} of the rows were kept aside for it)" if kept and of else ""


#: how a look stands to the hypothesis, by its answer
SIDES = {
    "yes": "fits {}", "no": "goes against {}", "inconclusive": "does not settle {}",
    "more_unclear_size": "is on the side it said, but the size is not settled",
}  # fmt: skip


def _odd(found: dict, a: dict, design: dict, s: Scale) -> list[str]:
    """After the answer: where the first look at other rows does not give the answer of the final
    check (``two_looks``)."""
    parts = {
        (r["part"], r["result"]): r for r in found["results"]
        if r["design"] == design["design"] and s.of(r)
    }  # fmt: skip
    rows, out = _rows(found, design, "development"), []
    for (part, key), last in parts.items():
        first = parts.get(("development", key))
        if part != "sealed" or a["part"] != part or first is None:
            continue
        said = two_looks(s.of(first)[1:], first.get("answer"), s.of(last)[1:], last.get("answer"))  # type: ignore[index]
        if said is None:
            continue
        says, reads = (SIDES.get(r.get("answer") or "") for r in (first, last))
        out.append(
            f"**{said}** An earlier look at {rows}other rows found "
            f"{_short(design, s.of(first), s)}"  # type: ignore[arg-type]
            + (f", which {says.format('the hypothesis')}. The answer above {reads.format('it')}. "
               if says and reads and says != reads else ". ")
            + ("Find out why before you rely on either." if said == DISAGREE
               else "The ranges meet, so neither rules the other out.")
        )  # fmt: skip
    return out


def _sure(
    found: dict, a: dict, design: dict, s: Scale, results: list[dict]
) -> tuple[list[str], list[str]]:
    """How sure the answer is: what everybody needs, then what a reader who checks it needs."""
    n = _rows(found, design, a["part"])
    out, detail = [], []
    if a.get("no_final_check"):
        out.append(f"**The final check gave no number.** {_sentence(a['no_final_check'])}")
    if a["level"] == "confirmation":
        out.append(
            (f"Checked once more on {n}rows not used to find the answer"
             + _share(found, design) if a["part"] == "sealed" else f"Read once, on all {n}rows")
            + ", by a plan fixed before the result."
        )  # fmt: skip
    elif a["level"] == "not_usable":
        out.append("The result cannot be used: the run did not pass its checks.")
    elif a["part"] == "sealed":
        out.append(
            f"Read once more, on {n}other rows, by a plan fixed before the "
            f"result. That is not a confirmation: {' '.join(a['reasons'])}"
        )
    elif any("estimate" in r for r in a["results"]):
        out.append(
            f"Not yet checked on data it has not seen{f': it rests on {n}rows' if n else ''}. "
            "It is the best answer this file gives, not a confirmed one."
        )
    out += [x for r in results if (x := _few(design, r, s))]
    run = _run(found, a)
    second = run.get("recount") or {}
    if second.get("state") == "match":
        out.append(
            "A second computation, written apart from the first, gave the same numbers."
            if second.get("interval")
            else "A second computation, written apart from the first, gave the same difference; it "
            "does not compute this range."
        )
        if any((r.get("bend") or {}).get("clear") for r in found["results"]
               if (r["design"], r["part"]) == (a["design"], a["part"])):  # fmt: skip
            out.append("That is the one line: the two parts where it bends were computed once.")
    elif second.get("state") == "unproven":
        rows = "counted the same rows; it does " if "units" in second else "does "
        out.append(
            f"A second computation, written apart from the first, {rows}not compute this result a "
            f"second time: {second['why']}."
        )
    if counted := _count(run):
        out.append(counted)
    units = next((r.get("units") for r in found["results"] if r["design"] == a["design"]
                  and r["part"] == a["part"] and r.get("units")), None)  # fmt: skip
    steps = _steps(run)
    if units and steps and units < steps[-1]["rows"]:
        out.append(
            f"The rows depend on each other: {units:,} separate cases (or stretches of time) stand "
            "behind this number, not that many rows, and its range allows for it."
        )
    mine = [r for r in found["results"] if (r["design"], r["part"]) == (a["design"], a["part"])]
    out += dict.fromkeys(x for r in mine for x in r.get("if_blanks_differ") or [])
    detail += dict.fromkeys(x for r in mine for x in r.get("counted") or [])
    beside = _checks(found, a["design"])
    held = [f for f in beside if agrees(f["analysis"], f.get("holds")) is not None]
    if not held and a["results"]:
        out.append("No analysis made another way has checked this number.")
    ran = {f"{f['name']}: {_short(design, n, s)}.": bool(f["holds"]) for f in held
           if (n := s.of(f)) and not _rests_on_units(f)}  # those: said by the answer  # fmt: skip
    if same := [line for line, holds in ran.items() if holds]:
        names = dict.fromkeys(f["name"] for f in held if f["holds"] and s.of(f)
                              and not _rests_on_units(f))  # fmt: skip
        out.append(f"Planned beside it, and answering the same: {'; '.join(names)}.")
        detail += ["The planned checks that answer the same:", *(f"- {x}" for x in same)]
    if differ := [line for line, holds in ran.items() if not holds]:
        out += ["A planned check answers otherwise:", *(f"- {x}" for x in differ)]
    crude = next((f for f in beside if f["analysis"] == UNADJUSTED), None)
    if crude and (n := s.of(crude)):
        out.append(
            f"With nothing held equal, the difference was {_short(design, n, s)}."
            + (" That is the other way round: the answer rests on how those columns are held equal."
               if any(r.get("estimate") is not None and s.of(r) and s.of(r)[0] * n[0] < 0
                      for r in a["results"]) else "")
            + (f" {crude['unrecorded']}" if crude.get("unrecorded") else "")
        )  # fmt: skip
    told, each = _by_subgroup(design, mine, s)
    out += told
    detail += each
    out += _missing(found, a, design)
    told, each = _cleanings(found, a, s)
    out += told
    detail += each
    if amount := design.get("exposure"):
        bent = next((r for r in found["results"] if r["design"] == design["design"]
                     and r["part"] == a["part"] and r.get("bend")), None)  # fmt: skip
        if bent and not (bend := bent["bend"])["clear"] and not _waves(bent):
            detail.append(
                f"No curve was found in the relation, over the middle 95% of {amount['column']}."
                if bend.get("curve_p") is not None
                else f"Only one bend was looked for, at {number(bend['at'])} of {amount['column']}"
                ", and none is clear there; another shape was not looked for."
            )
        how = design.get("assignment") or ""
        out.append(
            f"This shows what goes together, not what causes it: rows with more {amount['column']} "
            "may differ in other ways too."
            + (f" How the amounts came about, as told: “{_sentence(how)}”" if how else "")
        )
    if design.get("groups") and (design.get("estimand") or {}).get("claim") == "causal":
        asked = (r["asked"] for r in design.get("received") or [] if r["kind"] == "claim")
        out.append(drawn(next(asked, "")))
    elif design.get("groups"):
        how = design.get("assignment") or ""
        out.append(
            f"How the groups were formed, as told: “{_sentence(how)}” Where chance alone decides, "
            "the difference can be read as its effect; where somebody chooses, what they choose by "
            "may be the reason instead."
            if how else "Nobody said how the groups were formed, so this shows what goes together, "
            "not what causes it."
        )  # fmt: skip
    elif not design.get("exposure"):
        out.append("The study did not ask what causes what, so nothing here shows that.")
    return out, detail


def _by_subgroup(design: dict, results: list[dict], s: Scale) -> tuple[list[str], list[str]]:
    """Whether the result differs between the levels of a subgroup the plan declared: said by the
    test of their difference alone, as one level being clear and another not shows nothing."""
    out, detail = [], []
    for r in results:
        on = " against ".join(_two(design, r)) + ": " if len(results) > 1 and r.get(
            "compared") and r.get("reference") else ""  # fmt: skip
        for g in r.get("subgroups") or []:
            read = [x for x in g["levels"] if s.of(x)]
            if not read:
                continue  # said with the planned checks that gave none (``_missing``)
            p = g.get("p_adjusted")
            # the rows a model learned to fill cells for are no subgroup the plan declared
            by, planned = ("whether a value the models read was blank", "") if g[
                "column"] == BLANK_CELLS else (g["column"], "planned; ")  # fmt: skip
            if p is None:
                out.append(f"{on}By {by}, as planned, each level has its own number in the "
                           f"details; whether they differ is open: {g['why']}.")  # fmt: skip
            elif p < alpha_of(r):
                out.append(f"{on}The result differs by {by} ({planned}p = {p:.2g}): "
                           + "; ".join(f"{x['level']}: {_short(design, s.of(x), s)}" for x in read)
                           + "."
                           + (f" A gain in {r['metric'].replace('_', ' ')} also follows how spread "
                              "out or how common the outcome is in a level, so this need not mean "
                              "the models work differently there."
                              if r.get("compared") and r.get("metric") not in (None, "roc_auc")
                              else ""))  # fmt: skip
            else:
                out.append(f"{on}No clear difference by {by} was found ({planned}p = "
                           f"{p:.2g}). That does not show the levels are alike: each holds fewer "
                           "rows than the whole.")  # fmt: skip
            detail += [f"{on}By {by}:", *(
                f"- {x['level']} ({x['n']:,} rows): "
                + (_short(design, n, s) if (n := s.of(x)) else f"no number, {x.get('why')}")
                for x in g["levels"])]  # fmt: skip
            if g.get("blank"):
                detail.append(f"- blank ({g['blank']:,} rows): in no level, so in none of these")
    return out, detail


def _readings(found: dict, s: Scale) -> tuple[list[str], list[str]]:
    """The gap between the two groups read more than one way, and without the rows of each doubt
    left open: numbers side by side, for the reader to weigh."""
    out = [x["text"] for x in doubts.limits(found)]

    def told(x: dict) -> str:
        at, low, high = (s.say(x[k] * s.times) for k in ("estimate", "low", "high"))
        return f"{at}, range {low} to {high}"

    if len(read := found.get("readings") or []) > 1:
        out.append(
            "The gap between the two groups as they stand, with nothing held equal, "
            + "; ".join(f"{x['reading']}: {told(x)}" for x in read)
            + ". These measure different things. Where they lie apart, part of the rows carries "
            "the difference in means: a tail, many zeros, a few who respond, or values typed "
            "wrong. The numbers cannot say which."
        )
    detail = [
        f"- {x['doubt']}: "
        + (f"{x['why']}." if "why" in x else
           f"{x['a']:,} rows in the first group and {x['b']:,} in the second; without them "
           f"{told(x)}.")
        for x in found.get("without") or []
    ]  # fmt: skip
    if detail:
        detail.insert(0, "The difference between the two groups, with nothing held equal, without "
                         "the rows of each doubt left open:")  # fmt: skip
    return out, detail


def _cleanings(found: dict, a: dict, s: Scale) -> tuple[list[str], list[str]]:
    """Whether the answer holds on the other reasonable cleanings: how many were run of how many,
    how far the number moves and what moves it most; then each way that answers otherwise."""
    held = (found.get("cleanings") or {}).get(a["design"])
    if held is None:
        return [], []
    if why := held.get("why_not"):
        return [f"Whether the answer holds on other ways to clean the data was not checked: "
                f"{why}."], []  # fmt: skip
    beside, without = _readings(held.get("doubts") or {}, s)
    if held["possible"] == 1:
        return ["The record leaves no other reasonable way to clean these data open, so the answer "
                "was not set beside one.", *beside], without  # fmt: skip
    out, detail = [cleanings.counted(held), *beside], without
    mine = {r["key"].rsplit("/", 1)[1] for r in a["results"]}
    for r in held["results"]:
        if r["result"] not in mine:
            continue
        say = lambda x: s.say(x * s.times)  # noqa: E731
        n, other, moved = r["with_a_number"], r.get("other_answer") or [], r["moved_most_by"]
        on = f"{r['label']}: " if mine - {r["result"]} else ""
        line = (
            f"{on}{'the' if on else 'The'} number went from {say(r['lowest'])} to "
            f"{say(r['highest'])} over the {n} that gave one"
            if r["lowest"] != r["highest"]
            else f"{on}{'the' if on else 'The'} number was the same on all {n} that gave one"
        )
        if "same_answer" in r:
            line += (f", and {r['same_answer']} of {n} give the same answer by the plan's rule"
                     f"{cleanings.alone(held)}")  # fmt: skip
        out.append(line + ".")
        if r["no_number"]:
            out.append(f"{on}ways that gave no number to read it by: {r['no_number']}.")
        if moved:
            out.append(f"What moves it most: {moved['choice']} (by {say(moved['by'])}).")
        if other:
            detail += ["The other ways of cleaning that answer otherwise:", *(
                f"- {on}{'; '.join(x['changed'])}: {say(x['estimate'])}, range {say(x['low'])} to "
                f"{say(x['high'])}: {x['says']}." for x in other)]  # fmt: skip
    for d in held.get("doubted") or []:
        for r in d["results"]:
            if r["result"] in mine:
                on = f"{r['label']}, without" if mine - {r["result"]} else "Without"
                out.append(f"{on} {d['values']}, which may be no real value: {say(r['without'])}, "
                           f"range {say(r['low'])} to {say(r['high'])}, beside "
                           f"{say(r['estimate'])} with it.")  # fmt: skip
    out.append(
        "This checks how far the answer holds; it ran after the answer was fixed, and the answer "
        "stays the one above."
    )
    return out, detail


def _missing(found: dict, a: dict, design: dict) -> list[str]:
    """The planned checks with no number: those that come with the final check, those nobody
    carried out, and those that failed are three things."""
    waits = a["part"] == "development" and found.get("seal") is None
    waits = waits and _plan_part(design) == "sealed"
    named: dict[str, list[str]] = {}
    out = []
    for p in found.get("promises") or []:
        if (p["design"], p["state"]) != (a["design"], "not_delivered"):
            continue
        if p["kind"] == "subgroup":
            why = f": {p['detail']}" if p.get("detail") and not waits else ""
            out.append(f"Whether the result differs by {p['name']} was planned and "
                       + ("will be read with the final check." if waits
                          else f"has no answer{why}."))  # fmt: skip
        if p["kind"] != "fork":
            continue
        # the platform runs its checks once, on the rows the plan answers from
        said = "gave no result"
        if waits and p.get("by") != "assistant":
            said = "will run with the final check"
        elif p.get("by") == "assistant":
            said = "not carried out" if found.get("seal") else "not carried out yet"
        named.setdefault(said, []).append(_sentence(_named(found, design, p), 60))
    return out + [
        f"{len(names)} planned check{'s' * (len(names) > 1)} {said}: "
        f"{_sentence('; '.join(names), 400)}."
        for said, names in named.items()
    ]


def _checks(found: dict, design: str) -> list[dict]:
    """The locked analyses beside the main one that code ran, from the contents."""
    rows = (found.get("beside") or {}).get(design)
    if rows is None:  # contents stored before they had them of their own
        rows = next((f["rows"] for f in found.get("figures") or [] if f["design"] == design
                     and f["key"] == "robustness" and f.get("rows")), [])  # fmt: skip
    plan = next(d for d in found["designs"] if d["design"] == design)
    return [
        {**r, "name": _named(found, plan, {**r, "id": r["analysis"]})} for r in rows
        if r["analysis"] != "main" and r.get("by") != "assistant"
    ]  # fmt: skip


def _named(found: dict, design: dict, check: dict) -> str:
    """A check by what it changed, in the plan's words, with what a column more is."""
    fork = next((f for f in design.get("forks") or [] if f["id"] == check.get("id")), {})
    said, on = str(fork.get("name") or check.get("name")), fork.get("check") or {}
    column = on.get("adjust_for") or (on.get("restrict") or {}).get("column")
    known = next((m.get("meaning") for m in found["data"].get("dictionary") or []
                  if m.get("column") == column), None)  # fmt: skip
    if column and known:
        meaning = _sentence(known, 60).rstrip(".")
        said = re.sub(rf"(?<!\S){re.escape(column)}(?!\S)", lambda _: f"{column} ({meaning})", said,
                      count=1)  # fmt: skip
    return said


def _rivals(found: dict, design: dict) -> dict[str, str]:
    """The rival explanations and the doubts about the data of a plan, by what each says: how it
    was tried, with the rows its check left out and whether it answers otherwise, or that it was
    not, and why."""
    against = {f["analysis"] for f in _checks(found, design["design"])
               if agrees(f["analysis"], f.get("holds")) is not None and not f["holds"]}  # fmt: skip
    turned: set[str] = set()
    kept = {p["id"]: p for p in found.get("promises") or []
            if (p["kind"], p["design"]) == ("rival", design["design"])}  # fmt: skip
    tried: dict[str, list[str]] = {}
    left: dict[str, str] = {}
    by_fork: dict[str, set[str]] = {}
    for i, r in enumerate(design.get("rivals") or [], start=1):
        if (fork := (kept.get(f"R{i}") or {}).get("fork")):
            by_fork.setdefault(fork, set()).add(r["statement"])
    for i, r in enumerate(design.get("rivals") or [], start=1):
        said, promise = r["statement"], kept.get(f"R{i}") or {}
        tried.setdefault(said, [])
        fork = promise.get("fork")
        name = _named(found, design, {"id": fork}) if fork else "the main analysis itself"
        if promise.get("state") == "delivered":
            if away := r.get("leaves_out"):
                on = f", {d[0]:,} of the {d[1]:,} in doubt" if (d := r.get("in_doubt")) else ""
                name += f" ({away[0]:,} of {away[1]:,} open rows left out{on})"
            if len(shared := by_fork.get(fork, set())) > 1:
                name += f", one analysis for {len(shared)} of these explanations"
            if fork in against:
                turned.add(said)
            if name not in tried[said]:
                tried[said].append(name)
        elif why := r.get("why_not"):
            left[said] = f"Not tried: {why}"
        elif promise.get("state") == "not_delivered":
            left[said] = f"The check planned for it gave no number: {name}"
    return {
        said: f"{said.rstrip('.')}. "
        + (f"{'Tried, with another answer:' if said in turned else TRIED} {'; '.join(by)}"
           if by else left.get(said, "Nothing in the plan tries it"))
        for said, by in tried.items()
    }


def _cleaned(step: dict) -> str:
    p = step.get("params") or {}
    where = ", ".join(c for c in step.get("columns") or [] if "__" not in c) or "the table"
    kind = str(step.get("kind"))
    if kind == "map_values":
        pairs = list((p.get("mapping") or {}).items())
        done = "rewritten: " + ", ".join(
            f"“{b}” with spaces around it to “{b}”" if a != b and str(a).strip() == str(b)
            else f"“{a}” to “{b}”"
            for a, b in pairs[:3]
        )
        done += f" and {len(pairs) - 3} more" if pairs[3:] else ""
    elif kind == "convert_units" and p.get("factor"):
        by = float(p["factor"])
        whole = 1 / by if by < 1 else by
        done = f"{'divided' if by < 1 else 'multiplied'} by {number(whole)}"
    elif kind == "to_missing":
        done = "set to missing"
    else:
        done = {
            "cast": f"stored as {p.get('to')}",
            "drop_duplicates": "repeated rows taken out",
            "code": "changed by code written for this study",
        }.get(kind, kind.replace("_", " "))
    limits = [
        f"{k} {number(p[k])}" for k in ("above", "below") if isinstance(p.get(k), int | float)
    ]
    if p.get("values"):
        limits.append("equal to " + ", ".join(map(str, p["values"][:4])))
    cells, rows = step.get("cells_changed"), step.get("rows_dropped")
    count = f"{cells:,} cell{'s' * (cells > 1)} " if cells else ""
    if cells is None and kind != "cast":
        done += " (count not recorded)"
    elif cells == 0 and not rows:
        done += " (no cell changed)"
    return (
        f"- {where}: {count}{done}" + (f" (values {' or '.join(limits)})" if limits else "")
        + among(p.get("where"))
        + (f"; {rows:,} row{'s' * (rows > 1)} removed" if rows else "") + "."
    )  # fmt: skip


def _data(found: dict) -> list[str]:
    d = found["data"]
    if d.get("state") != "delivered":
        return ["The package holds no record of what was changed in the data."]
    steps = [_cleaned(x) for x in d.get("cleaning") or []]
    return steps or ["Nothing was changed."]


def _enclosed(table: dict) -> list[str]:
    """What whoever passes the package on must know: it holds every row, and whose data."""
    if not table.get("file"):
        return [f"The cleaned table is not in this package: {table['why']}."]

    def names(columns: list[str]) -> str:
        return ", ".join(f"`{c}`" for c in columns)

    personal, unread, blank = table["personal"], table["unread"], table["blank"]
    out = [f"**This package holds every row of the cleaned table**: {table['rows']:,} rows and "
           f"{table['columns']:,} columns, in `{table['file']}`. Whoever you pass it on to can "
           "read them all."]  # fmt: skip
    if personal:
        out.append(f"Columns that hold personal data: {names(personal)}.")
    if len(unread) == table["columns"]:
        out.append("Nobody has read the column names to say which hold personal data, so any "
                   "column may.")  # fmt: skip
    elif unread:
        out.append(f"Nobody has said whether these hold personal data: {names(unread)}.")
    elif not personal:
        out.append("No column was named as holding personal data.")
    if blank:
        out.append(f"{blank['rows']:,} rows were kept aside for a final check and are not known "
                   "to be opened: there, the columns known to say the outcome, or written by code "
                   f"that could read such a column, are left blank: {names(blank['columns'])}. "
                   "Columns made in a file that was joined in are not traced.")  # fmt: skip
        if blank["timing_open"]:
            out.append("Columns whose timing is still open are not blanked: "
                       f"{names(blank['timing_open'])}.")  # fmt: skip
        out.append("After the kept rows are opened and read, assemble the package again.")
    return out


def _used(design: dict) -> list[str]:
    """The columns the answer of a design is read from."""
    groups = design.get("groups") or {}
    arms = [f.get("column") for side in ("a", "b") for f in groups.get(side) or []]
    amount = (design.get("exposure") or {}).get("column")
    held = [*(design.get("adjust_for") or []), *(design.get("features") or [])]
    return [c for c in (design.get("outcome"), amount, *arms, *held) if c]


def _limits(found: dict, designs: list[dict]) -> tuple[list[str], list[str]]:
    """The doubts that bear on the answer: whether somebody independent read the work, every limit
    of the columns it uses or of the whole table, every threat and rival no check above answers,
    and what the independent review still holds against it. How many others are on
    record, those on how the work went among them. Then, for a reader who checks the work: the
    explanations whose check answers the same."""
    used = {c for d in designs for c in _used(d)}
    q = (found.get("question") or {}).get("question") or {}
    # what may be wrong comes first; who read the work, which changes no number, after it
    told, unread, others, points, fixed, tried = [], [], [], [], 0, []
    doubted = {r.get("statement") for d in designs for r in d.get("rivals") or []}
    for x in found.get("limitations") or []:
        text = str(x.get("text") or "").removeprefix("critique: ")
        columns = x.get("columns") or []
        mine = [c for c in columns if c in used]
        if text.startswith(MIXED_UP):
            continue  # said beside the number
        if x.get("kind") == OF_THE_WORK:
            others.append(x)
        elif x["source"] == "review" and x.get("kind") or text.startswith(NOT_INDEPENDENT):
            unread.append(_limit(x if designs[1:] else {**x, "member": None}))
        elif x["source"] == "data" and "independent" in text and "review" in text:
            unread.append(text)
        elif x["source"] == "review" and x.get("fixed"):
            fixed += 1  # on words that were written again since: whole in the file
        elif x["source"] == "review":
            points.append(x)
        elif x["source"] == "data" and text in doubted:
            continue  # said below with what the plan did about it
        elif x["source"] == "data" and (mine or not columns):
            told.append(TIMING.format(listed(mine)) if x.get("kind") == "timing_open" else text)
        else:
            others.append(x)
    threats = (q.get("threats") or []) if isinstance(q, dict) else []
    for d in designs:  # what a check of one plan answers stays open in another plan
        rivals = _rivals(found, d)
        for t in dict.fromkeys((*threats, *rivals)):
            said = rivals.get(t, t)
            (tried if said.startswith(f"{t.rstrip('.')}. {TRIED}") else told).append(said)
    out = [f"- {_sentence(x)}" for x in dict.fromkeys((*told, *unread)) if x]
    if more := len({_limit(x) for x in others}):
        out.append(f"- {more} more on record: see `{LIMITS_FILE}`.")
    if points:
        out += ["", "What the independent reviewer noted and did not close:", ""]
        parts = ("where", "text", "harm", "stands")
        out += [f"- {_point({k: _sentence(x[k], 160) for k in parts})}" for x in points]
    if fixed:
        out += ["", f"Points of the independent reviewer said to be fixed since, which "
                f"nobody checked again: {fixed}, each in `{LIMITS_FILE}`."]  # fmt: skip
    detail = []
    if tried := list(dict.fromkeys(tried)):
        detail += ["## Other explanations a check was made for", "",
                   *(f"- {_sentence(x)}" for x in tried), ""]  # fmt: skip
    return out, detail


def _next(found: dict, answers: list[dict]) -> list[str]:
    out = _actions(found, answers)
    for a in answers:
        if draft := a.get("round_two"):
            state = "approved" if a.get("round_two_approved") else "a draft, not started"
            out.append(
                f"- A second round ({state}) can confirm only on rows nobody has looked at: "
                + (f"{draft['sealed_rows']:,} rows of these data are still unread."
                   if draft.get("may_confirm") and draft.get("sealed_rows")
                   else "it needs new data.")
            )  # fmt: skip
    return out


def _actions(found: dict, answers: list[dict]) -> list[str]:
    """What the person said each answer would lead to: the one they tied to the answers given to
    what they ask (``decide.asked_of``), or both, when they tied none of them to it."""
    told = (found.get("question") or {}).get("purpose") or {}
    said = actions(told)
    if not answers or not said or told.get("if_a") == told.get("if_b"):
        return []  # no action that turns on the answer
    tied = [x["action"] for x in said if all(a.get("asked") in x["when"] for a in answers)]
    if len(tied) == 1:
        agent = str(told.get("by") or "agent").startswith("agent")
        who = "as the assistant recorded" if agent else "as you said"
        return [f"- What this answer leads to, {who} before the result: {tied[0]}"]
    why = (
        "None of the actions recorded before the result is tied to this answer alone"
        if any(x["when"] for x in said)
        else "Before the result, nobody said which answer leads to which"
    )
    return [f"- {why}, so the choice is yours: {' / '.join(x['action'] for x in said)}"]


def _earlier(found: dict) -> list[str]:
    """What each kept paper says (its words when checked) and how this result stands beside it."""
    rows, out = earlier_studies(found), []
    for x in rows:
        line = f"- {x['title']}. On the expected answer: {x.get('stance') or 'not said'}."
        line += f" “{_sentence(x['quote'])}”" if x["quote_checked"] else ""
        if x["relation"]:
            line += f" This result beside it: {x['relation'].replace('_', ' ')}. {x['why']}"
        out.append(line)
    if any(not x["relation"] for x in rows):
        out += ["", "Where nothing is said beside a paper, nobody said whether this result agrees."]
    return out


def answer_told(found: dict[str, Any], a: dict[str, Any]) -> str:
    """What the page says first of one answer, for who writes of it before the page is made."""
    design = next(d for d in found["designs"] if d["design"] == a["design"])
    return _answered(found, a, design, Scale(design, found["data"])) or verdict(a)


def answers_told(found: dict[str, Any]) -> str:
    """What the page opens with, and what the person said such an answer leads to: for who writes
    to them, so that the answer is given once and not judged a second time."""
    answers = found["answers"]
    return "\n".join([*(f"- {answer_told(found, a)}" for a in answers), *_actions(found, answers)])


def first_page(found: dict[str, Any]) -> tuple[str, dict[str, bytes]]:
    """The page as Markdown, without the title, and its figures by path."""
    designs = {d["design"]: d for d in found["designs"]}
    q = (found.get("question") or {}).get("question")
    out: list[str] = []
    files: dict[str, bytes] = {}
    details: list[str] = []
    if isinstance(q, dict) and q.get("text"):
        out += [f"**The question.** {q['text']}", ""]
    results = {r["key"]: r for r in found["results"]}
    answers = found["answers"]
    for i, a in enumerate(answers, start=1):
        design = designs[a["design"]]
        s = Scale(design, found["data"])
        which = f" ({i} of {len(answers)})" if answers[1:] else ""
        out += [f"## What was found{which}", "", *_unproven(_run(found, a))]
        if told := _answered(found, a, design, s):
            out += [f"**The answer.** {told}", ""]
        read = [results[r["key"]] for r in a["results"] if r["key"] in results]
        read = [r for r in read if s.of(r)]
        bends = []
        for r in read:
            against = _against_size(design, r, s)
            if (r.get("bend") or {}).get("clear"):
                bends.append(r["bend"])
                against = f"As one line: {against[:1].lower()}{against[1:]}"
            out += [f"**{_finding(design, r, s)}** {against}", ""]
            if (r.get("read_with") or []) and r.get("rule_says"):
                out += [f"Read together with {len(r['read_with'])} other results, the rule fixed "
                        f"before says: {r['rule_says']}.{_together(design, r, s)}", ""]  # fmt: skip
        if not read:
            why = "No number came out, so the question stays open."
            out += [f"**{_sentence(a.get('why_no_result') or a.get('no_final_check') or why)}**",
                    ""]  # fmt: skip
        size = (design.get("rule") or {}).get("smallest_difference")
        fits = verdict({**a, "size_that_matters": size}, bends)
        details += [f"## The hypothesis{which}", "", f"It said: “{design['question']}” {fits}", ""]
        out += [y for x in ("" if told else fits, left_open(a).strip()) if x for y in (x, "")]
        doubts = [*_doubts(found, _run(found, a), design, s), *_odd(found, a, design, s)]
        out += [x for d in doubts for x in (d, "")]
        out += [x for x in (a.get("size_unconfirmed"), "") if a.get("size_unconfirmed")]
        out += [f"## How sure this is{which}", ""]
        for lines, page in zip(_sure(found, a, design, s, read), (out, details), strict=True):
            for line in lines:
                tight = line.startswith("- ") and page[-1] == "" and page[-2].startswith("- ")
                page[-1:] = [line, ""] if tight else ["", line, ""]
        if drawn := _figure(found, a, design, s):
            path = FIGURE.format("" if i == 1 else f"-{i}")
            files[path] = drawn.encode("utf-8")
            out += [f"![The answer and each planned check on one scale]({path})", ""]
    limits, more = _limits(found, [designs[a["design"]] for a in answers])
    if limits:
        out += ["## What could change this answer", "", *limits, ""]
    details += more
    if step := _next(found, answers):
        out += ["## What to do next", "", *step, ""]
    out += ["## In the researcher's own words", ""]
    theirs = found.get("conclusions") or {}
    if theirs:
        out += ["Written by the researcher after the results came. The answer by the rule fixed "
                "before them is the one at the top.", ""]  # fmt: skip
    for member, text in theirs.items():
        out += [text, ""]
        if wrong := (found.get("numbers_not_in_results") or {}).get(member):
            out += [f"Not found among this study's results: {', '.join(wrong)}. If it is meant "
                    "as a result, check it.", ""]  # fmt: skip
        if named := (found.get("named_in_conclusions") or {}).get(member):
            out += ["In these words, " + ", ".join(f"{i} is {n}" for i, n in named.items()) + ".",
                    ""]  # fmt: skip
    if not theirs:
        out += ["Not written yet.", ""]
    out += ["## What was changed in the data", "", *_data(found), ""]
    if table := (found.get("data") or {}).get("table"):
        out += ["## The data in this package", "", " ".join(_enclosed(table)), ""]
    out += [DETAILS, "", *details]
    if told := _earlier(found):
        out += ["## What earlier studies said", "", *told, ""]
    return "\n".join(out), files


# ---- the figure ---------------------------------------------------------------------------------


def _ticks(low: float, high: float) -> list[float]:
    raw = (high - low) / 5
    base = 10 ** math.floor(math.log10(raw))
    step = next(k * base for k in (1, 2, 5, 10) if k * base >= raw)
    first = math.ceil(low / step)
    return [k * step for k in range(first, math.floor(high / step) + 1)]


def _figure(found: dict, answer: dict, design: dict, s: Scale) -> str | None:
    """The answer and each planned check as a dot and its interval, on one scale with zero and
    the size that matters. Self-contained SVG."""
    mine = [r for r in found["results"]
            if (r["design"], r["part"]) == (design["design"], answer["part"])]  # fmt: skip
    many = len({r["result"] for r in mine}) > 1
    rows = [
        (f"The answer: {r['result']}" if many else "The answer", n, True)
        for r in mine
        if (n := s.of(r))
    ]
    if not many:  # the checks of several results would each need their own strip
        rows += [(f["name"], n, False) for f in _checks(found, design["design"]) if (n := s.of(f))]
    if not mine or not rows:
        return None
    size = (design.get("rule") or {}).get("smallest_difference")
    size = float(size) * s.times if size else None
    ends = [0.0, *(x for _, n, _ in rows for x in n), *((size, -size) if size else ())]
    low, high = min(ends), max(ends)
    pad = (high - low or 1.0) * 0.05
    low, high = low - pad, high + pad
    left, wide, right, step, top = 250, 440, 170, 30, 62
    bottom = top + step * len(rows)

    def x(v: float) -> float:
        return round(left + (v - low) / (high - low) * wide, 1)

    def text(at: float, y: float, said: str, more: str = "") -> str:
        return f'<text x="{at}" y="{y}" {more}>{escape(said)}</text>'

    groups, amount = design.get("groups"), design.get("exposure")
    title = (
        f"{groups['a_label']} minus {groups['b_label']}: {s.outcome}"
        if groups
        else f"Change in {s.outcome} with {amount['more']}"
        if amount
        else s.outcome
    ) + (f" ({s.unit.strip()})" if s.unit else "")
    total = left + wide + right
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {bottom + 58}" '
        f'width="{total}" height="{bottom + 58}" role="img" font-family="sans-serif" '
        'font-size="13" fill="#222">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{total}" height="{bottom + 58}" fill="#fff"/>',
        text(12, 22, title, 'font-size="15" font-weight="bold"'),
    ]
    if size:
        a, b = x(-size), x(size)
        out.append(
            f'<rect x="{a}" y="{top - 12}" width="{round(b - a, 1)}" height="{bottom - top + 12}" '
            'fill="#eef1f4"/>'
        )
        out += [
            f'<line x1="{v}" x2="{v}" y1="{top - 12}" y2="{bottom}" stroke="#7a8794" '
            'stroke-dasharray="4 3"/>'
            for v in (a, b)
        ]
        out.append(text(12, 42, f"Grey band: smaller than the size that matters ({s.say(size)}). "
                        f"Line: {range_of(mine[0])}.", 'fill="#555" font-size="12"'))  # fmt: skip
    out.append(f'<line x1="{x(0)}" x2="{x(0)}" y1="{top - 12}" y2="{bottom}" stroke="#222"/>')
    for i, (name, (at, a, b), main) in enumerate(rows):
        y = top + step * i + 12
        ink = "#0b5cad" if main else "#6b6b6b"
        short = name if len(name) <= 36 else name[:35] + "…"
        out += [
            f"<g><title>{escape(name)}</title>",
            text(left - 12, y + 4, short,
                 'text-anchor="end"' + (' font-weight="bold"' if main else "")),
            f'<line x1="{x(a)}" x2="{x(b)}" y1="{y}" y2="{y}" stroke="{ink}" stroke-width="2.5"/>',
            f'<circle cx="{x(at)}" cy="{y}" r="5" fill="{ink}"/>',
            text(left + wide + 12, y + 4, f"{number(at)} ({number(a)} to {number(b)})"),
            "</g>",
        ]  # fmt: skip
    for v in _ticks(low, high):
        out += [
            f'<line x1="{x(v)}" x2="{x(v)}" y1="{bottom}" y2="{bottom + 5}" stroke="#7a8794"/>',
            text(x(v), bottom + 20, number(v), 'text-anchor="middle" font-size="12" fill="#555"'),
        ]
    if groups or amount:
        who = f"for {groups['a_label']}" if groups else f"with more {amount['column']}"  # type: ignore[index]
        for v, said, anchor in (
            (left, f"← lower {who}", "start"),
            (left + wide, f"higher {who} →", "end"),
        ):
            out.append(text(v, bottom + 42, said, f'text-anchor="{anchor}" fill="#555"'))
    return "\n".join([*out, "</svg>"])
