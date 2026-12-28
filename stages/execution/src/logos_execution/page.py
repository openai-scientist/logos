"""The first page of the report: what a person who asked the question needs, in plain words.

It reads the contents of the package (``contents.build``) and nothing else, so it can be made
again from a stored ``contents.json``; a number it prints is a number of the contents. What was
not recorded is left out, never guessed. Ids, hashes and tests stay in the appendix."""

from __future__ import annotations

import math
import re
from html import escape
from typing import Any

from logos_design.parts import UNADJUSTED

from logos_execution.forks import apart, contradicts, is_check
from logos_execution.words import Scale, number, range_of, verdict

TIMING = "Nobody said for sure when this was measured; it is taken as known before the outcome: {}"
FIGURE = "figures/first-page{}.svg"
#: limits of the plan the page says another way: how little few rows show is beside the number, and
#: that it is a lead is said once, without the names of the conditions
SAID_APART = ("Expected half-width", "Not met for a confirmation:")
UNFIXED = ("Known weakness:", "Asked to be fixed and left as it is:")  # and as older plans say it
MODELLED = ("comparison", "stability")
NEXT = {
    "confirm_on_sealed": "make the final check on the rows kept aside",
    "more_data": "collect more rows",
    "ask_when_it_holds": "ask when the difference holds, as it changes between parts of the data",
    "fewer_comparisons": "test fewer comparisons at once",
}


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
    return not bend.get("clear") and (bend.get("curve_p") or 1) < r.get("alpha", 0.05)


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
    at = f"{bend['at']:.3g}"
    return (
        f"The relation is not one straight line. Up to {at} of {amount['column']}, "
        f"{amount['more']} goes with {goes(*below)}; above {at}, with {goes(*above)}{alike}. "
        f"One line through all rows gives {whole}, which describes neither part well."
    )


def _finding(design: dict, r: dict, s: Scale) -> str:
    at, low, high = s.of(r)  # type: ignore[misc]
    if design.get("exposure"):
        return _change(design, r, s)
    groups = design.get("groups")
    if groups is None:
        name = str(r.get("rule_label") or r.get("metric") or s.outcome).replace("_", " ")
        if r.get("compared") and r.get("reference"):
            models = {c["id"]: c["model"].replace("_", " ") for c in design.get("configs") or []}
            a, b = (models.get(r[k], r[k]) for k in ("compared", "reference"))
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

    out += f". The {range_of(r)} runs from {_ends(low, high)}"
    return out + (", so there may be no difference at all." if low <= 0 <= high else ".")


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
    """What few rows do to this number, beside it: read from the plan's own chance of seeing the
    size that matters, never from a count of rows. Nothing where the range settles the size."""
    size = (design.get("rule") or {}).get("smallest_difference")
    seen, plan = r.get("sensitivity") or {}, design.get("diagnosis") or {}
    planned = r["part"] == _plan_part(design)
    power = plan.get("power_at_sesoi") if planned else seen.get("power")
    if not size or power is None or power >= 0.8 or planned and plan.get("adequate") is not False:
        return None
    size = float(size) * s.times
    _, low, high = s.of(r)  # type: ignore[misc]
    if low > size or high < -size or (-size < low and high < size):
        return None
    chance = f"a chance of about {power:.0%} of seeing a difference of {s.say(size)}"
    if low <= 0 <= high:
        return (
            f"Not settled does not mean there is no difference: so few rows had only {chance}, "
            "even if it is there."
        )
    if power >= 0.5:  # more likely than not to see it: the number stands as it is
        return None
    times = seen.get("exaggeration")
    much = (
        f" If that is the true difference, a result that stands out in so few rows is about "
        f"{number(times)} times too large on average."
        if times and times >= 1.2 else ""
    )  # fmt: skip
    return (
        f"**Do not act on this number alone.** So few rows had only {chance}.{much} The true "
        "difference may be much smaller, or this may be chance."
    )


def _side(x: float) -> str:
    return "higher" if x >= 0 else "lower"


def _ends(low: float, high: float) -> str:
    return " to ".join(f"{number(abs(x))} {_side(x)}" for x in (low, high))


def _short(design: dict, n: tuple[float, float, float], s: Scale) -> str:
    """A number and its range in the words of the finding: which side, never a sign."""
    if not design.get("groups"):
        return f"{s.say(n[0])} ({number(n[1])} to {number(n[2])})"

    return f"{s.say(abs(n[0]))} {_side(n[0])} ({_ends(n[1], n[2])})"


def _together(design: dict, r: dict, s: Scale) -> str:
    """The range widened for all the results read together, which the answer is read on."""
    wide = r.get("together")
    if not wide:
        return ""
    low, high = wide["low"] * s.times, wide["high"] * s.times
    ends = _ends(low, high) if design.get("groups") else f"{number(low)} to {number(high)}"
    return f" The range wide enough for all of them ({range_of(wide)}) runs from {ends}."


def _first_look(found: dict, design: dict, r: dict, s: Scale) -> str | None:
    """Beside a final check: what the first look gave, and why the two ranges differ in width.
    Two looks that contradict each other are said by ``_odd``."""
    first = next((x for x in found["results"] if x["design"] == r["design"]
                  and x["part"] == "development" and x["result"] == r["result"]), None)  # fmt: skip
    if r["part"] != "sealed" or r["kind"] in MODELLED or first is None or not s.of(first):
        return None
    (_, low, high), (was, a, b) = s.of(r), s.of(first)  # type: ignore[misc]
    if apart((low, high), (a, b)):
        return None
    rows = _rows(found, design)
    n, m = rows.get("sealed"), rows.get("development")
    out = f"The first look{f', at {m:,} rows,' if m else ''} gave {_short(design, (was, a, b), s)}."
    out += " The two looks do not contradict each other"
    if n and m and n < m and high - low > b - a:
        out += f": the final check read only {n:,} rows, so its range is wider"
    return out + "."


#: why rows are not in the estimate, by step of the count
LEFT = {
    "group_missing": "the group was blank",
    "outside_groups": "they are in neither group",
    "exposure_missing": "the amount was blank",
    "outcome_missing": "the outcome was blank",
    "held_equal_missing": "a column held equal was blank",
    "weight_missing": "they have no weight above zero",
}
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


def _count(run: dict) -> str | None:
    """The rows of this look, and where each went: the numbers add up."""
    steps = [s for s in run.get("flow") or [] if s["step"] in LEFT]
    if not steps or run.get("scope_rows") is None:
        return None
    used = steps[-1]["rows"]
    gone = [
        f"{'a few' if s['dropped'] is None else format(s['dropped'], ',')} left out because "
        f"{LEFT[s['step']]}"
        for s in steps if s["dropped"] != 0
    ]  # fmt: skip
    out = f"The rows: {run['scope_rows']:,} in this look = {used:,} in the comparison"
    out += "".join(f" + {g}" for g in gone) + "."
    if drawn := run.get("rows_with_drawn_cells"):
        out += (
            f" Of those {used:,}, {drawn:,} had a blank cell of a column held equal, which was "
            "filled as the plan says."
        )
    return out


def _doubts(run: dict, design: dict) -> list[str]:
    """What stands against the number itself, said before it."""
    out = []
    second = run.get("recount") or {}
    if second.get("state") == "mismatch":
        out.append(
            "**Two computations of this result disagree, so do not rely on it yet.** The second "
            f"one, written apart from the first, found: {second.get('why')}."
        )
    if told := design.get("drawing"):
        out.append(f"**The weights of the data are not in this number.** {told}")
    if worst := design.get("rehearsed"):
        out.append(
            "**The range below is likely too narrow.** Tried before the result on "
            f"{REHEARSED[worst['case']]}, this method's range missed the truth in "
            f"{worst['missed']:.0%} of {worst['draws']} tries; "
            f"{100 * worst.get('meant', 0.05):.4g}% is meant."
        )
    return out


def _rows(found: dict, design: dict) -> dict[str, int | None]:
    return {
        c["part"]: c.get("scope_rows") for c in (found.get("coverage") or {}).get("runs") or []
        if c["design"] == design["design"]
    }  # fmt: skip


def _odd(found: dict, design: dict, s: Scale) -> list[str]:
    """Where the first look and the final check disagree in a way more rows would not explain."""
    parts = {
        (r["part"], r["result"]): r for r in found["results"]
        if r["design"] == design["design"] and r["kind"] not in MODELLED and s.of(r)
    }  # fmt: skip
    rows = _rows(found, design)
    out = []
    for (part, key), last in parts.items():
        first = parts.get(("development", key))
        if part != "sealed" or first is None:
            continue
        (at, low, high), (was, a, b) = s.of(last), s.of(first)  # type: ignore[misc]
        if apart((low, high), (a, b)):
            out.append(
                f"**The two looks disagree.** The first look gave a difference of {s.say(was)} "
                f"({number(a)} to {number(b)}), the final check {s.say(at)} "
                f"({number(low)} to {number(high)}), and the ranges do not meet. "
                "Find out why before you rely on either."
            )
        n, m = rows.get("sealed"), rows.get("development")
        if n and m and n < m and high - low < 0.9 * (b - a):
            out.append(
                f"**The final range is narrower than it should be.** It used fewer rows than the "
                f"first look ({n:,} against {m:,}), which should make it wider. The calculation "
                "may be unstable: check it before you rely on this result."
            )
    return out


def _sure(found: dict, a: dict, design: dict, s: Scale) -> list[str]:
    rows = _rows(found, design)
    kept = (found["data"].get("sealed") or {}).get("rows")
    n = rows.get(a["part"])
    out = []
    if a.get("no_final_check"):
        out.append(f"**The final check gave no number.** {_sentence(a['no_final_check'])}")
    if a["level"] == "confirmation":
        out.append(
            f"This is a final check on the {n:,} rows kept aside, made once, by a plan fixed "
            "before the result."
            if n
            else "This is a final check, made once, by a plan fixed before the result."
        )
    elif a["level"] == "not_usable":
        out.append("The result cannot be used: the run did not pass its checks.")
    elif a["part"] == "sealed":
        out.append(
            f"This was read on the {f'{n:,} ' if n else ''}rows kept aside, by a plan fixed before "
            f"the result. It is still a lead, not a confirmed result. {' '.join(a['reasons'])}"
        )
    elif any("estimate" in r for r in a["results"]):
        out.append(
            f"This is a first look{f' at {n:,} rows' if n else ''}. It is a lead, not a "
            "confirmed result."
            + (f" The {kept:,} rows kept aside were not opened."
               if kept and found.get("seal") is None else "")
        )  # fmt: skip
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
    steps = [x for x in run.get("flow") or [] if x["step"] in LEFT]
    if units and steps and units < steps[-1]["rows"]:
        out.append(
            f"The rows repeat the same cases: {units:,} separate cases stand behind this number, "
            "not that many rows, and its range allows for it."
        )
    out += dict.fromkeys(
        x for r in found["results"] if (r["design"], r["part"]) == (a["design"], a["part"])
        for x in r.get("counted") or []
    )  # fmt: skip
    out += _odd(found, design, s)
    beside = _checks(found, a["design"])
    held = [f for f in beside if f.get("holds") is not None and is_check(f["analysis"])]
    if not held and second.get("state") != "match" and a["results"]:
        out.append("No other calculation has checked this number yet.")
    if held:
        other = [f for f in held if not f["holds"]]
        out.append(
            f"{len(held) - len(other)} of the {len(held)} planned checks that ran lead to the "
            "same answer."
        )
        out += [
            f"- **Differs:** {f['name']}: {_short(design, n, s)}." for f in other if (n := s.of(f))
        ]
    crude = next((f for f in beside if f["analysis"] == UNADJUSTED), None)
    if crude and (n := s.of(crude)):
        out.append(
            f"With nothing held equal, the difference was {_short(design, n, s)}."
            + (" That is the other way round: the answer rests on how those columns are held equal."
               if any(r.get("estimate") is not None and s.of(r) and s.of(r)[0] * n[0] < 0
                      for r in a["results"]) else "")
        )  # fmt: skip
    out += _missing(found, a, design)
    if amount := design.get("exposure"):
        bent = next((r for r in found["results"] if r["design"] == design["design"]
                     and r["part"] == a["part"] and r.get("bend")), None)  # fmt: skip
        if bent and not (bend := bent["bend"])["clear"] and not _waves(bent):
            out.append(
                f"No curve was found in the relation, over the middle 95% of {amount['column']}."
                if bend.get("curve_p") is not None
                else f"Only one bend was looked for, at {bend['at']:.3g} of {amount['column']}, "
                "and none is clear there; another shape was not looked for."
            )
        how = design.get("assignment") or ""
        out.append(
            f"This shows what goes together, not what causes it: rows with more {amount['column']} "
            "may differ in other ways too."
            + (f" How the amounts came about, as told: “{_sentence(how)}”" if how else "")
        )
    if design.get("groups") and (design.get("estimand") or {}).get("claim") == "causal":
        out.append(
            "The groups were assigned at random, so a clear difference can be read as their "
            "effect, as far as the assignment was kept and few outcomes are missing."
        )
    elif design.get("groups"):
        how = design.get("assignment") or ""
        out.append(
            "This compares groups as they were. It shows a cause only if a random draw formed "
            "the groups. "
            + (f"How they were formed, as told: “{_sentence(how)}”" if how
               else "No draw is recorded, so read it as an association.")
        )  # fmt: skip
    return out


def _unsteady(found: dict, a: dict, design: dict) -> str | None:
    """Beside the number: that planned checks speak against it, whatever the level."""
    mains = {(r["part"], r["result"]): r for r in found["results"]
             if r["design"] == design["design"]}  # fmt: skip
    ran = [
        (f, m) for f in _checks(found, design["design"])
        if f.get("holds") is not None and f.get("estimate") is not None
        and is_check(f["analysis"])
        and (m := mains.get((f.get("part"), f.get("result")))) and m.get("estimate") is not None
    ]  # fmt: skip
    against = [
        f for f, m in ran
        if contradicts(f.get("conclusion"), (f["low"], f["high"]), m.get("conclusion"),
                       m["estimate"])
    ]  # fmt: skip
    if not against or a["answer"] == "not_answerable":
        return None
    change = {f["id"]: f.get("change") for f in design.get("forks") or []}
    what = list(dict.fromkeys(c for f in against if (c := change.get(f.get("analysis")))))
    more = f" (and {len(what) - 3} more)" if what[3:] else ""
    return (
        f"**This answer is not steady.** {len(against)} of the {len(ran)} planned checks that ran "
        "contradict it, so do not rest a decision on this number alone."
        + (f" What they changed: {' '.join(what[:3])}{more}" if what else "")
    )


def _missing(found: dict, a: dict, design: dict) -> list[str]:
    """The planned checks with no number: those that come with the final check, those nobody
    carried out, and those that failed are three things."""
    waits = a["part"] == "development" and found.get("seal") is None
    waits = waits and _plan_part(design) == "sealed"
    named: dict[str, list[str]] = {}
    for p in found.get("promises") or []:
        if (p["kind"], p["design"], p["state"]) != ("fork", a["design"], "not_delivered"):
            continue
        # the platform runs its checks once, on the rows the plan answers from
        said = "gave no result"
        if waits and p.get("by") != "assistant":
            said = "will run with the final check"
        elif p.get("by") == "assistant":
            said = "not carried out" if found.get("seal") else "not carried out yet"
        named.setdefault(said, []).append(_sentence(p["name"], 60))
    return [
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
    return [r for r in rows if r["analysis"] != "main" and r.get("by") != "assistant"]


def _cleaned(step: dict) -> str:
    p = step.get("params") or {}
    where = ", ".join(c for c in step.get("columns") or [] if "__" not in c) or "the table"
    kind = str(step.get("kind"))
    if kind == "map_values":
        pairs = list((p.get("mapping") or {}).items())
        done = "rewritten: " + ", ".join(f"“{a}” to “{b}”" for a, b in pairs[:3])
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
        + (f"; {rows:,} row{'s' * (rows > 1)} removed" if rows else "") + "."
    )  # fmt: skip


def _data(found: dict) -> list[str]:
    d = found["data"]
    if d.get("state") != "delivered":
        return ["The package holds no record of what was changed in the data."]
    steps = [_cleaned(x) for x in d.get("cleaning") or []]
    return steps or ["Nothing was changed."]


def _used(design: dict) -> list[str]:
    """The columns the answer of a design is read from."""
    groups = design.get("groups") or {}
    arms = [f.get("column") for side in ("a", "b") for f in groups.get(side) or []]
    amount = (design.get("exposure") or {}).get("column")
    held = [*(design.get("adjust_for") or []), *(design.get("features") or [])]
    return [c for c in (design.get("outcome"), amount, *arms, *held) if c]


def _limits(found: dict, designs: list[dict]) -> list[str]:
    """The two or three doubts recorded that could change the answer: those named against the
    question, the limits of the columns it uses, the rival explanations of the plan, then the
    limits of the whole table. A limit of columns it does not use stays in the appendix."""
    used = {c for d in designs for c in _used(d)}
    q = (found.get("question") or {}).get("question") or {}
    told = list(q.get("threats") or []) if isinstance(q, dict) else []
    whole = []
    for x in found.get("limitations") or []:
        if x.get("source") != "data":
            continue
        text = str(x.get("text") or "").removeprefix("critique: ")
        columns = x.get("columns") or []
        if not columns:
            whole.append(text)
        elif mine := [c for c in columns if c in used]:
            told.append(TIMING.format(", ".join(mine)) if x.get("kind") == "timing_open" else text)
    told += [r.get("statement") for d in designs for r in d.get("rivals") or []]
    told += whole
    told += [
        x["text"] for x in found.get("limitations") or []
        if x.get("source") == "plan" and not x["text"].startswith((*UNFIXED, *SAID_APART))
    ]  # fmt: skip
    return [f"- {_sentence(x)}" for x in dict.fromkeys(t for t in told if t)][:3]


def _next(found: dict, answers: list[dict]) -> list[str]:
    out = []
    for a in answers:
        if draft := a.get("round_two"):
            steps = "; ".join(NEXT.get(c, c.replace("_", " ")) for c in draft["changes"])
            state = "approved" if a.get("round_two_approved") else "a draft, not started"
            out.append(f"- Next round ({state}): {steps}.")
    return out


def _actions(found: dict, answers: list[dict]) -> list[str]:
    """What the person said each answer would lead to: the one they tied to the answers given,
    or both, when they tied none of them to it."""
    told = (found.get("question") or {}).get("purpose") or {}
    if not answers or told.get("if_a") == told.get("if_b"):  # no action that turns on the answer
        return []
    tied = [k for k in ("a", "b") if told.get(f"if_{k}")
            and all(a["answer"] in (told.get(f"{k}_when") or []) for a in answers)]  # fmt: skip
    if len(tied) == 1:
        return [f"For this answer, as you said before the result: {told[f'if_{tied[0]}']}"]
    why = (
        "None of what you said before the result is tied to this answer alone"
        if told.get("a_when") or told.get("b_when")
        else "Before the result, nobody said which answer leads to which"
    )
    return [f"{why}, so the choice is yours:", ""] + [
        f"- {told[k]}" for k in ("if_a", "if_b") if told.get(k)
    ]


def first_page(found: dict[str, Any]) -> tuple[str, dict[str, bytes]]:
    """The page as Markdown, without the title, and its figures by path."""
    designs = {d["design"]: d for d in found["designs"]}
    q = (found.get("question") or {}).get("question")
    out: list[str] = []
    files: dict[str, bytes] = {}
    said: dict[str, str] = {}
    if isinstance(q, dict) and q.get("text"):
        out += [f"**The question.** {q['text']}", ""]
    results = {r["key"]: r for r in found["results"]}
    answers = found["answers"]
    for i, a in enumerate(answers, start=1):
        design = designs[a["design"]]
        s = Scale(design, found["data"])
        which = f" ({i} of {len(answers)})" if answers[1:] else ""
        out += [f"## What was found{which}", ""]
        out += [x for d in _doubts(_run(found, a), design) for x in (d, "")]
        read = [results[r["key"]] for r in a["results"] if r["key"] in results]
        read = [r for r in read if s.of(r)]
        bends = []
        for r in read:
            against = _against_size(design, r, s)
            if (r.get("bend") or {}).get("clear"):
                bends.append(r["bend"])
                against = f"As one line: {against[:1].lower()}{against[1:]}"
            out += [f"**{_finding(design, r, s)}** {against}", ""]
            beside = (_few(design, r, s), _first_look(found, design, r, s))
            out += [x for note in beside if note for x in (note, "")]
            if (r.get("read_with") or []) and r.get("rule_says"):
                out += [f"Read together with {len(r['read_with'])} other results, the rule fixed "
                        f"before says: {r['rule_says']}.{_together(design, r, s)}", ""]  # fmt: skip
        if not read:
            why = a.get("why_no_result") or a.get("no_final_check") or "no run gave a number."
            out += [f"**No number came out, so the question stays open.** {_sentence(why)}", ""]
        if steady := _unsteady(found, a, design):
            out += [steady, ""]
        size = (design.get("rule") or {}).get("smallest_difference")
        said[a["design"]] = verdict({**a, "size_that_matters": size}, bends)
        out += [f"The hypothesis said: “{design['question']}” {said[a['design']]}", ""]
        out += [f"## How sure this is{which}", ""]
        for line in _sure(found, a, design, s):
            tight = line.startswith("- ") and out[-1] == "" and out[-2].startswith("- ")
            out[-1:] = [line, ""] if tight else ["", line, ""]
        if drawn := _figure(found, design, s):
            path = FIGURE.format("" if i == 1 else f"-{i}")
            files[path] = drawn.encode("utf-8")
            out += [f"![The result, each look and each planned check on one scale]({path})", ""]
    out += ["## What was changed in the data", "", *_data(found), ""]
    if limits := _limits(found, [designs[a["design"]] for a in answers]):
        out += ["## What could change this answer", "", *limits, ""]
    out += ["## The researcher's own conclusion", ""]
    theirs = found.get("conclusions") or {}
    for member, text in theirs.items():
        out += [text, ""]
        for a in answers:
            if a.get("member") == member:
                level = "a confirmed result" if a["level"] == "confirmation" else "a lead"
                out += [f"Beside these words, what the results say: {said[a["design"]]} It is "
                        f"{level}.", ""]  # fmt: skip
        if wrong := (found.get("numbers_not_in_results") or {}).get(member):
            out += [f"No result here gives {', '.join(wrong)}: check it before you use it.", ""]
    if not theirs:
        out += ["Not written yet.", ""]
    if then := _actions(found, answers):
        out += ["## What each answer would lead to", "", *then, ""]
    if step := _next(found, answers):
        out += ["## What to do next", "", *step, ""]
    return "\n".join(out), files


# ---- the figure ---------------------------------------------------------------------------------


def _ticks(low: float, high: float) -> list[float]:
    raw = (high - low) / 5
    base = 10 ** math.floor(math.log10(raw))
    step = next(k * base for k in (1, 2, 5, 10) if k * base >= raw)
    first = math.ceil(low / step)
    return [k * step for k in range(first, math.floor(high / step) + 1)]


def _figure(found: dict, design: dict, s: Scale) -> str | None:
    """Each look and each planned check as a dot and its interval, on one scale with zero and
    the size that matters. Self-contained SVG."""
    names = {"development": "First look", "sealed": "Final check"}
    mine = [r for r in found["results"] if r["design"] == design["design"]]
    many = len({r["result"] for r in mine}) > 1
    rows = [
        (names[r["part"]] + (f": {r['result']}" if many else ""), n, True)
        for r in mine
        if (n := s.of(r))
    ]
    if not many:  # the checks of several results would each need their own strip
        rows += [(f["name"], n, False) for f in _checks(found, design["design"]) if (n := s.of(f))]
    if not rows:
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
