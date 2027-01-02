"""The overview of a data Workspace: what a person learns about their own data.

``results`` gathers what each phase ran; this orders it by what it says, for someone who may use no
other Workspace: a first screen, the takeaways with the most serious first, the journey phase by
phase, every column on one line, every analysis as numbers ready to draw, how far the data can be
used and what to ask next. Nothing is dropped to make it short: the order is the guide.

Code computes every number here. A takeaway names the analysis that shows it (``figure``), what it
rests on (``basis``), its section of the package and its ``importance``, from 5 (it would break a
conclusion) to 1 (a note)."""

from __future__ import annotations

import re
from collections import Counter
from statistics import mean
from typing import Any

from logos_data.kinds import NOT_PROBLEMS
from logos_data.kinds import words as kind_words
from logos_dataset import explain
from logos_dataset import handoff as core
from logos_dataset.findings import analysis
from logos_dataset.steps import STEP_WORDS
from logos_design.standard import exact

from management.workspace import guard, timeline
from management.workspace.data import files, service

#: states of a pattern that was looked at again and not kept
DROPPED = ("rejected", "unstable")
SET_ASIDE = ("not_relevant", "duplicate")
IMPORTANCE = {
    5: "would break a conclusion if missed",
    4: "answers what the data show",
    3: "changed the data, or is still open",
    2: "good to know before using the data",
    1: "a note",
}
#: what separates a relation worth a word from one that says next to nothing, on the 0 to 1 scale
WEAK = 0.1


def overview(h: Any, analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """``h``: the record held (``results.Held``). ``analyses``: ``logos_dataset.analyses``."""
    found = {(a["key"], a.get("outcome")): a for a in analyses}
    failed = getattr(h, "failed", [])
    made_ = [
        guard.call(f"data takeaways {f.__name__}", make, [], failed)
        for f, make in (
            (_from_outcome, lambda: _from_outcome(h, found)),
            (_from_table, lambda: _from_table(h, found)),
            (_from_patterns, lambda: _from_patterns(h)),
            (_from_prediction, lambda: _from_prediction(h)),
            (_from_recipes, lambda: _from_recipes(h)),
            (_from_problems, lambda: _from_problems(h)),
            (_from_review, lambda: _from_review(h)),
        )
    ]

    def part(what: str, make: Any, fallback: Any = None) -> Any:
        return guard.call(f"data overview {what}", make, fallback, failed)

    made = {
        "headline": part("headline", lambda: _headline(h), None),
        "quality": part("quality", lambda: _quality(h, found), []),
        "journey": part("journey", lambda: timeline.journey(h.visits), []),
        "columns": part("columns", lambda: _columns(h, found), []),
        "analyses": analyses,
        "comparisons": {
            "cleaning": h.compared,
            "other_recipes": part("other recipes", lambda: _other_recipes(h), []),
            "clean_versions": h.versions,
            "expected_and_seen": h.expected,
            "assistant_and_critic": h.critics,
        },
        "use": part("use", lambda: _use(h), {"level": None, "levels": []}),
        "next": part("next", lambda: _next(h, found), {"questions": []}),
        "report": h.report,
        "take_away": part("take away", files.listed, []),
    }
    broken = [a for a in analyses if a.get("failed")]
    gone = [*failed, *({"what": a["key"], "error": a["failed"]} for a in broken)]
    if gone:
        made_.append([_takeaway(
            3, "warning", "evidence", "verify",
            f"{len(gone)} parts of these results could not be made: "
            + _listed([x["what"] for x in gone]) + ".",
            why="Each says why in its place; the rest stands.", failed=gone,
        )])  # fmt: skip
    made["takeaways"] = sorted(
        [t for group in made_ for t in group], key=lambda t: -t["importance"]
    )
    made["objects"] = part("objects", lambda: _objects(h, made["takeaways"]), {})
    first = part("first screen", lambda: _first_screen(made, h), {})
    gone = [*failed, *({"what": a["key"], "error": a["failed"]} for a in broken)]
    return {"first_screen": first, **made, "failed": gone}


def _objects(h: Any, takeaways: list[dict[str, Any]]) -> dict[str, Any]:
    """Each object a takeaway rests on, as the record holds it: where its numbers are read."""
    wanted = {i for t in takeaways for i in t.get("ids") or []} - set(h.withheld)
    return {x.id: service.dump(x) for x in h.record.items() if x.id in wanted}


def _rows(found: dict, key: str, outcome: str | None = None) -> list[dict[str, Any]]:
    return (found.get((key, outcome)) or {}).get("rows") or []


def _listed(items: list[str], most: int = 6) -> str:
    """The first ones named, the rest counted: the figure holds them all."""
    more = len(items) - most
    return ", ".join(items[:most]) + (f" and {more} more" if more > 0 else "")


def _count(n: int, name: str) -> str:
    return f"{n:,} {name}{'' if n == 1 else 's'}"


def _go(n: int) -> str:
    """``1 column goes``, ``3 columns go``."""
    return f"{_count(n, 'column')} {'goes' if n == 1 else 'go'}"


def _share(value: float) -> str:
    return f"{value:.1%}" if abs(value) < 0.995 else f"{value:.0%}"


# ---- the first screen and what the data are ------------------------------------------------------


#: the words of the first screen a newcomer may not know, said plainly
TERMS = {
    "open rows": "the rows anyone may look at while exploring. The other rows stay sealed until a "
    "question and its test are written down, so what is found here can be checked on rows nobody "
    "has seen.",
    "part": "one of a few equal slices of the open rows, taken in the order of the file (the "
    "first slice holds the first rows). Comparing parts shows whether something holds all along "
    "the file or only in some of it.",
    "strength": "how much knowing a column tells about the outcome, from 0 (nothing) to 1 (it "
    "settles it). For an outcome of classes it is Cramér's V; for a number it is the correlation "
    "ratio (eta). Below 0.1 is usually called weak.",
    "sealed": "set aside unread. Sealed rows are opened once, to test a question written down "
    "before; nobody looks at them while exploring.",
    "exploration": "looking at the open rows to describe them and find leads. A lead found this "
    "way is not tested yet.",
    "confirmation": "testing, on the sealed rows, a question written down before they were "
    "opened. Only that can confirm a lead.",
    "unit of observation": "what one row stands for: a person, a call, a visit. If one case can "
    "fill several rows, the rows are not independent.",
    "raised after looking": "a question that came from looking at the data. The same rows cannot "
    "test it: test it on other rows.",
    "importance": "how much a takeaway matters, from 5 (it would break a conclusion if missed) "
    "to 1 (a note).",
    "Cramér's V": "how strongly two groupings go together, from 0 (not at all) to 1 (one "
    "settles the other).",
    "correlation ratio": "how strongly a number goes with a grouping, from 0 (the groups have "
    "the same mean) to 1 (the grouping settles the number). Also called eta.",
    "VIF": "variance inflation factor: how far a number can be worked out from the other "
    "numbers. Over 10, its own effect cannot be told apart from theirs.",
    "ROC AUC": "how well a score ranks the rows: 0.5 is a coin toss, 1 ranks every positive "
    "row above every negative one.",
    "multiverse": "the same data cleaned in several reasonable ways, to see which numbers "
    "change with the choice.",
}
#: what each level of readiness lets a person do with the data, plainly
LEVELS = {
    "exploration": "the data can carry an exploration: describing them and finding leads. "
    "Nothing is tested yet.",
    "analysis": "the data can carry an analysis: a question can be tested on these rows, with "
    "the limits named below. Nothing is tested yet: every finding here is a lead.",
    "confirmation": "the data can carry a confirmation: a question written down in advance can "
    "be tested on the rows kept sealed. Nothing is confirmed yet: every finding here is a lead, "
    "to be tested on the sealed rows.",
}
SEALED = {
    "random": "chosen at random",
    "tail_by_order": "the last rows of the file",
    "by_time": "the latest rows by {columns}",
    "by_group": "whole groups of {columns}",
}


def _outcome_line(made: dict[str, Any], h: Any) -> list[str]:
    """Each outcome's classes on the rows they were counted on, and which rows those are: the base
    rate every other figure about the outcome is read against."""
    head, out = made["headline"], []
    seal = getattr(getattr(h, "work", None), "seal", None)
    how = None
    if seal is not None and getattr(seal, "method", "none") != "none":
        how = SEALED.get(seal.method, seal.method).format(columns=", ".join(seal.columns))
    for o in head["outcomes"]:
        shares = o.get("shares") or {}
        if not isinstance(shares, dict) or not shares:
            continue
        positive = o.get("positive")
        order = sorted(shares, key=lambda k: (k != positive, -shares[k]))
        said = ", ".join(f"{k} on {_share(shares[k])}" for k in order)
        m = (getattr(h, "meanings", None) or {}).get(o["column"])
        name = f"{o['column']} ({m.meaning})" if m and m.meaning else o["column"]
        line = f"The outcome {name} is {said}"
        if o.get("rows_read"):
            line += f" of the {o['rows_read']:,} open rows"
        if head["rows_kept_aside"]:
            line += (
                f"; the other {head['rows_kept_aside']:,} rows"
                + (f" ({how})" if how else "")
                + " stay sealed to confirm what is found"
            )
        out.append(line + ".")
    return out


def _first_screen(made: dict[str, Any], h: Any = None) -> dict[str, Any]:
    """What a person reads in half a minute; the rest of the overview opens each line. Each line
    is made by itself: one that cannot be made is None and named in ``failed``."""
    failed = getattr(h, "failed", None)
    head, use, takeaways = made["headline"] or {}, made["use"] or {}, made["takeaways"]
    top = _top(takeaways)

    def what() -> str:
        said = f"{head['rows']:,} rows and {head['columns']} columns"
        said += f". One row is: {head['row_is']}" if head["row_is"] else ""
        added = [str(c) for c in h.cleaned.columns if c not in h.frame.columns] if h else []
        if added:
            said += (
                f". The cleaned table has {head['columns_now']} columns: the repairs added "
                f"{_count(len(added), 'column')} ({_listed(added)})"
                + (", each marking the rows where a code was read as missing"
                   if all(c.endswith("__unknown") for c in added) else "")
            )  # fmt: skip
        return said + "."

    def done() -> str:
        work = head["work"]
        return (f"{work['checks']} kinds of automatic check, {work['findings']} findings, "
                f"{work['steps_applied']} repairs, {work['analyses']} analyses, "
                f"{work['code_runs']} pieces of analysis code the assistant ran")  # fmt: skip

    def sound() -> list[str]:
        return [
            f"{q['question']} {_said(q['value'])} {_unit(q['value'], q['unit'])}"
            + (f"; {q['still_open']} still open" if q.get("still_open") else "")
            for q in made["quality"]
        ]

    def asked() -> list[str]:
        return [q["text"] for q in made["next"]["questions"]][:3] or _first_steps(made, h)

    lines = {
        "what_it_is": what,
        "about": lambda: head["domain"],
        "outcome": lambda: _outcome_line(made, h),
        "what_was_done": done,
        "most_important": lambda: [
            {k: t.get(k) for k in ("text", "why", "importance", "figure")} for t in top
        ],
        "more_takeaways": lambda: len(takeaways) - len(top),
        "usable_for": lambda: use["level"],
        "usable_for_means": lambda: LEVELS.get(use["level"] or "", "not yet ready for any use"),
        # what holds the data back from the next level, then every limitation the check of the
        # cleaned table leaves and every one the study recorded
        "limits_to_state": lambda: list(
            dict.fromkeys(
                [
                    *next((x["missing"] for x in use["levels"] if x["missing"]), []),
                    *((use.get("clean_check") or {}).get("limitations") or []),
                    *(x["text"] for x in use.get("limits") or []),
                ]
            )
        ),
        "what_next": asked,
        # kept in view whatever the outcome shows: what was repaired and how sound the table is
        "repairs": lambda: [t["text"] for t in takeaways if t["kind"] == "repaired"],
        "how_sound": sound,
        "terms": lambda: _terms(made, h),
    }
    return {k: guard.call(f"data first screen {k}", make, None, failed)
            for k, make in lines.items()}  # fmt: skip


def _terms(made: dict[str, Any], h: Any) -> dict[str, str]:
    """The words of the first screen and of the first takeaways, each in one plain sentence; the
    outcome by its name and its meaning."""
    outcomes = [o["column"] for o in (made["headline"] or {}).get("outcomes") or []]
    named = []
    for c in outcomes:
        m = (getattr(h, "meanings", None) or {}).get(c)
        named.append(f"{c} ({m.meaning})" if m and m.meaning else c)
    what = "the column the study explains or predicts"
    return {**TERMS, "outcome": f"{what}: here {', '.join(named)}." if named else f"{what}."}


def _unit(value: Any, unit: str) -> str:
    """``columns known …`` after 1 is ``column known …``."""
    first, _, rest = unit.partition(" ")
    if value == 1 and first in ("columns", "rows", "repairs", "cells"):
        return f"{first[:-1]} {rest}".strip()
    return unit


def _said(value: Any) -> str:
    if isinstance(value, float) and 0 <= value <= 1:
        return _share(value)
    return f"{value:,}" if isinstance(value, int | float) else str(value)


def _first_steps(made: dict[str, Any], h: Any) -> list[str]:
    """With no question raised yet: what the person does next, in order."""
    out = []
    waiting = len(made["next"]["open_questions"])
    if h is not None and getattr(h, "gated", False):
        waiting = len(core.timing_questions(h.work, gated=True))
    if waiting:
        timed = next((q for q in made["quality"] or [] if q.get("side") == "on time"), {})
        answered = f"{timed['answered']} of {timed['of']} columns have an answer. " if (
            timed.get("of")) else ""  # fmt: skip
        out.append(f"Say whether each column is known before the outcome: a column filled in "
                   f"later cannot be used to predict it. {answered}"
                   f"{_count(waiting, 'column')} still {'waits' if waiting == 1 else 'wait'} "
                   "for an answer.")  # fmt: skip
    if h is not None and getattr(h, "gated", False):
        out.append("Ask the assistant to open the charts of the outcome. You may say first what "
                   "you expect of it.")  # fmt: skip
    if not out and made["next"]["could_be_an_outcome"]:
        out.append(
            "Choose the column you want to explain or predict: "
            + _listed([c["column"] for c in made["next"]["could_be_an_outcome"]])
            + "."
        )
    return out


def _top(takeaways: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """At most three warnings, then the best of what the data show, then the rest: five in all, so
    a reader sees what to beware of and what was found."""
    warnings = [t for t in takeaways if t["importance"] == 5][:3]
    findings = [t for t in takeaways if t["importance"] == 4][: 5 - len(warnings)]
    chosen = [*warnings, *findings]
    return [*chosen, *(t for t in takeaways if t not in chosen)][:5]


def _headline(h: Any) -> dict[str, Any]:
    about = h.document["understanding"] or {}
    sheet = about.get("datasheet") or {}
    problems = [f for f in h.findings if f["kind"] not in NOT_PROBLEMS]
    drawn = [*h.story["items"], *h.story["more"]]
    return {
        "domain": about.get("domain"),
        "certainty": about.get("certainty"),
        "row_is": sheet.get("unit_of_observation"),
        "time_and_place": sheet.get("time_and_place"),
        "collected_by": sheet.get("creator"),
        "made_for": sheet.get("purpose"),
        "source": h.document["dataset_version"]["source"],
        "not_known": about.get("unknowns") or [],
        "rows": int(len(h.frame)),
        "columns": int(h.frame.shape[1]),
        "rows_now": int(len(h.cleaned)),
        "columns_now": int(h.cleaned.shape[1]),
        "rows_kept_aside": h.kept_aside,
        "outcomes": _outcomes(h),
        "work": {
            "checks": len({f["check"] for f in h.findings if f["source"] == "library"}),
            "findings": len(problems),
            "errors": sum(f["status"] == "error" for f in problems),
            "steps_applied": len(h.applied),
            "analyses": h.analyses,
            "charts": sum(i["spec"] is not None for i in drawn) + len(h.charts),
            "code_runs": len(h.runs),
        },
    }


def _outcomes(h: Any) -> list[dict[str, Any]]:
    """Each outcome with its classes as the check after the seal counted them, and whether its
    relation to the other columns was opened."""
    profiles = {f["columns"][0]: f for f in h.findings if f["kind"] == "outcome_profile"}
    return [
        {
            "column": name,
            "positive": h.document["positive_class"] if name == h.outcome else None,
            "shares": ((profiles.get(name) or {}).get("statistics") or {}).get("shares"),
            "rows_read": ((profiles.get(name) or {}).get("counts") or {}).get("n_rows"),
            "part": (profiles.get(name) or {}).get("part"),
            "opened": name == h.outcome and h.opened,
        }
        for name in h.protected
    ]


# ---- takeaways -----------------------------------------------------------------------------------


def _takeaway(
    importance: int,
    kind: str,
    section: str,
    phase: str,
    text: str,
    *,
    exact: bool = False,
    **more: Any,
) -> dict[str, Any]:
    """``exact``: the cells given are every cell the sentence reads, and nothing is added to them;
    otherwise the figure's analysis, its rows and the whole rows of each column named are added,
    which hold nearly any number a sentence could name."""
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    # ``basis``: the cells a number rests on, {analysis, where, field}; the ids of the objects it
    # rests on go to ``ids``
    given = kept.pop("basis", [])
    ids = [b for b in given if isinstance(b, str)]
    cells = [b for b in given if isinstance(b, dict)]
    figure = None if exact else kept.get("figure")
    if figure and not any(c.get("field") for c in cells if "analysis" in c):
        cells = [{"analysis": figure["analysis"], "where": figure.get("where") or {},
                  "field": FIELD.get(figure["analysis"])}, *cells]  # fmt: skip
    if figure:
        on = {"analysis": figure["analysis"],
              **({"outcome": figure["outcome"]} if figure.get("outcome") else {})}  # fmt: skip
        where = figure.get("where") or {}
        # the analysis itself (its rows read, its comparisons), how many rows the figure shows,
        # and the whole rows of each column it names: the counts and intervals said with them
        cells += [{**on, "where": {}, "field": None}, {**on, "where": where, "count": True}]
        # a column whose own rows a cell already names is read there alone: the other groups of
        # the column hold nearly any rate a sentence could name
        pinned = {(c.get("where") or {}).get("column") for c in cells
                  if c.get("analysis") == on["analysis"]
                  and len(c.get("where") or {}) > 1}  # fmt: skip
        cells += [{**on, "where": {"column": c}, "field": None}
                  for c in kept.get("columns") or [] if c not in pinned]  # fmt: skip
    # each object it rests on, down to its numbers (``objects`` of the overview)
    cells += [] if exact else [{"object": i} for i in ids]
    if cells:
        kept["basis"] = cells
    if ids:
        kept["ids"] = ids
    return {
        "importance": importance,
        "because": IMPORTANCE[importance],
        "kind": kind,
        "section": section,
        "phase": phase,
        "text": text,
        **kept,
    }


def _shown(key: str, outcome: str | None = None, **where: Any) -> dict[str, Any]:
    """The analysis that shows a takeaway, and the rows of it to point at."""
    return {
        "analysis": key,
        **({"outcome": outcome} if outcome else {}),
        **({"where": where} if where else {}),
    }


LEAD = "Found by looking at rows that were open: a lead to test, not a conclusion."
#: the scale of a strength and the bound of a weak one, as the first screen's terms say them
SCALE = {"overview": "first_screen.terms.strength"}


def _cell(key: str, y: str | None, field: str | None, **where: Any) -> dict[str, Any]:
    """One field of the rows of ``key`` that hold ``where``; with no field, how many rows."""
    return {"analysis": key, **({"outcome": y} if y else {}), "where": where,
            **({"field": field} if field else {"count": True})}  # fmt: skip


def _among(key: str, y: str | None, column: str, names: list[str]) -> dict[str, Any]:
    """How many rows of ``key`` are those of the ``names`` listed."""
    return _cell(key, y, None, **{column: {"in": names}})


#: the field of each analysis a takeaway's number is read from, when it names no other
FIELD = {
    "outcome_relations": "strength", "outcome_by_group": "value", "outcome_by_group_and_part":
    "value", "outcome_along_the_rows": "value", "outcome_two_columns": "extra", "plain_model":
    "model", "associations": "strength", "repeated_columns": "vif", "drift": "change",
    "along_the_rows": "median", "outliers": "mean_without", "missing_with": "strength",
    "clusters": "profile", "missing": "share", "levels": "share", "before_after": "missing_after",
}  # fmt: skip


def _from_outcome(h: Any, found: dict) -> list[dict[str, Any]]:
    if not h.opened:
        return []
    y, out = h.outcome, []
    relations = _rows(found, "outcome_relations", y)
    basis = h.opening
    late = [r for r in relations if r["known_before"] is False]
    usable = [r for r in relations if r["known_before"] is True]
    unsaid = [r for r in relations if r["known_before"] is None]
    for r in late:
        strong = r["strength"] >= WEAK
        out.append(
            _takeaway(
                5 if strong else 2, "warning", "understanding", "understand",
                f"{r['column']} is known only after {y}, so it cannot be used to predict it. "
                f"It goes with {y} at strength {r['strength']:.2f} on a scale from 0 to 1.",
                why="A model given this column would look better than it can be in real use."
                if strong else f"It says little about {y} anyway.",
                columns=[r["column"]], exact=True,
                basis=[*basis, _cell("outcome_relations", y, "strength", column=r["column"]),
                       SCALE],
                figure=_shown("outcome_relations", y, column=r["column"]),
            )
        )  # fmt: skip
    if unsaid:
        out.append(
            _takeaway(
                3, "open", "understanding", "understand",
                f"Nobody said yet whether {_count(len(unsaid), 'column')} "
                f"{'is' if len(unsaid) == 1 else 'are'} known before {y}: "
                + _listed([r["column"] for r in unsaid])
                + ". The researcher is asked it on the page that hands the data on.",
                why="A column filled in later would make a prediction look better than it is.",
                columns=[r["column"] for r in unsaid], figure=_shown("outcome_relations", y),
            )
        )  # fmt: skip
    out += _strongest(y, [*usable, *unsaid], basis)
    out += _unsteady(y, [*usable, *unsaid], basis)
    out += _groups(h, found, y, basis)
    out += _over_the_rows(found, y, basis)
    out += _together(h, found, y, basis)
    return [*out, *_model(found, y, basis)]


def _strongest(y: str, usable: list[dict], basis: list[str]) -> list[dict[str, Any]]:
    """Both numbers side by side: over all the rows, and inside a part of them. The columns whose
    strength goes inside a part are told by ``_unsteady``, not counted here as found."""
    if not usable:
        return []
    fading = [r for r in usable if _fades(r)]
    usable = [r for r in usable if not _fades(r)]
    worth = sorted((r for r in usable if r["strength"] >= WEAK), key=lambda r: -r["strength"])
    if fading and usable and not worth:
        best = max(usable, key=lambda r: r["strength"])
        inside = best["inside_a_part"]
        return [
            _takeaway(
                4, "finding", "eda", "explore",
                f"No column goes with {y} strongly all along the file. Of the {len(usable)} that "
                f"do not just follow the file, the closest is {best['column']}: strength "
                f"{best['strength']:.2f} over the open rows"
                + ("" if inside is None else f" and {inside:.2f} inside one part of them (one "
                   f"of {_slices([best])} equal slices in file order)")
                + ", on a scale from 0 (says nothing of it) to 1 (settles it).",
                why="Columns may still say more together, and a small group may still stand out.",
                columns=[best["column"]], basis=basis, figure=_shown("outcome_relations", y),
            )
        ]  # fmt: skip
    if not usable:
        return []
    if not worth:
        best = max(usable, key=lambda r: r["strength"])
        return [
            _takeaway(
                4, "finding", "eda", "explore",
                f"No single column says much about {y}: the closest is {best['column']}, at "
                f"strength {best['strength']:.2f} on a scale from 0 to 1.",
                why="Columns may still say more together.", columns=[best["column"]], basis=basis,
                figure=_shown("outcome_relations", y),
            )
        ]  # fmt: skip
    return [
        _takeaway(
            4, "finding", "eda", "explore",
            f"{len(worth)} of {_go(len(usable) + len(fading))} with {y} at strength {WEAK} "
            "or more and keep it along the file, on a scale from 0 to 1 (in brackets, the typical "
            f"strength inside one part: one of {_slices(worth)} equal slices of the open rows in "
            "file order): "
            + _listed([f"{r['column']} {r['strength']:.2f} ({_two(r['inside_a_part'])})"
                       for r in worth]) + ".",
            why=LEAD, columns=[r["column"] for r in worth], exact=True,
            basis=[*basis, {"analysis": "outcome_relations", "outcome": y, "count": True,
                            "where": {"known_before": {"in": [True, None]}}},
                   _among("outcome_relations", y, "column", [r["column"] for r in worth]), SCALE,
                   *_part_cells(y, worth, "strength", "inside_a_part")],
            figure=_shown("outcome_relations", y),
        )
    ]  # fmt: skip


def _part_cells(y: str, rows: list[dict], *fields: str) -> list[dict[str, Any]]:
    """The cells of each column's row of ``outcome_relations`` a sentence reads, and how many
    parts it was cut into."""
    return [
        *(_cell("outcome_relations", y, f, column=r["column"]) for r in rows for f in fields),
        *({"analysis": "outcome_relations", "outcome": y, "where": {"column": r["column"]},
           "field": "parts", "count": True} for r in rows),
    ]  # fmt: skip


def _slices(rows: list[dict[str, Any]]) -> int:
    return max((len(r.get("parts") or []) for r in rows), default=0)


def _two(value: float | None) -> str:
    return "not readable" if value is None else f"{value:.2f}"


def _fades(r: dict[str, Any]) -> bool:
    inside = r["inside_a_part"]
    return r["strength"] >= WEAK and inside is not None and inside <= r["strength"] / 2


def _unsteady(y: str, usable: list[dict], basis: list[str]) -> list[dict[str, Any]]:
    out = []
    fading = [r for r in usable if _fades(r)]
    if fading:
        out.append(
            _takeaway(
                5, "warning", "eda", "explore",
                f"{_go(len(fading))} with {y} mainly because both change along the file. "
                f"Inside one part, at least half of the strength is gone. A part is one of "
                f"{_slices(fading)} equal slices of the open rows, in file order. Strength over "
                "all the open rows, then inside a part: "
                + _listed([f"{r['column']} {r['strength']:.2f}, then {r['inside_a_part']:.2f} "
                           f"({r['parts_read']} parts read)"
                           for r in fading]) + ".",
                why="Read over all the rows, they seem to say more than they do in any one part.",
                columns=[r["column"] for r in fading], exact=True,
                basis=[*basis, _among("outcome_relations", y, "column",
                                      [r["column"] for r in fading]),
                       *_part_cells(y, fading, "strength", "inside_a_part", "parts_read")],
                figure=_shown("outcome_relations", y),
            )
        )  # fmt: skip
    for r in (r for r in usable if r["holds"] == "reverses"):
        ways = {w: [p["part"] for p in r["parts"] if (p.get("direction") or {}).get("way") == w]
                for w in ("up", "down")}  # fmt: skip
        out.append(
            _takeaway(
                5, "warning", "eda", "explore",
                f"{r['column']} changes direction: {y} rises with it in "
                f"{_parts(ways['up'])} of the open rows and falls with it in "
                f"{_parts(ways['down'])} (the parts are {len(r['parts'])} equal slices in file "
                "order).",
                why="One number for the whole table hides this; both sides are clear of zero.",
                columns=[r["column"]], exact=True,
                basis=[*basis, *_part_cells(y, [r], "parts")],
                figure=_shown("outcome_by_group_and_part", y, column=r["column"]),
            )
        )  # fmt: skip
    return out


def _parts(numbers: list[int]) -> str:
    return ("part " if len(numbers) == 1 else "parts ") + ", ".join(map(str, numbers))


def _groups(h: Any, found: dict, y: str, basis: list[str]) -> list[dict[str, Any]]:
    """For each column that differs beyond chance, the group furthest from the rest."""
    best: dict[str, dict] = {}
    for r in _rows(found, "outcome_by_group", y):
        if r["known_before"] is False or r.get("p_adjusted") is None or r["p_adjusted"] >= 0.05:
            continue
        if r["column"] not in best or abs(r["difference"]) > abs(best[r["column"]]["difference"]):
            best[r["column"]] = r
    same: dict[tuple, list[dict]] = {}
    for r in sorted(best.values(), key=lambda r: -abs(r["difference"])):
        same.setdefault((r["class"], r["n"], r["value"]), []).append(r)
    out = []
    made = found.get(("outcome_by_group", y)) or {}
    compared = made.get("comparisons")
    unseen = (made.get("hidden") or {}).get("by_column") or {}
    lead = 0
    for r, *others in same.values():
        # a marker a repair added (``pdays__unknown``) restates its column: it never takes the
        # place of a column of the data among the first takeaways
        marker = r["column"] in h.added
        lead += not marker
        named = f"{y} is {r['class']}" if r["class"] is not None else f"the mean of {y} is"
        put = _share if r["class"] is not None else exact
        where = f"{r['column']} is {r['group']}"
        if others:
            where += (
                " (the same rows as "
                + _listed([f"{x['column']} {x['group']}" for x in others])
                + ")"
            )
        text = (
            f"Where {where}, {named} in {put(r['value'])} of {r['n']:,} rows "
            f"(95%: {put(r['low'])} to {put(r['high'])}), against {put(r['rest'])} elsewhere."
            if r["class"] is not None else
            f"Where {where}, {named} {put(r['value'])} over {r['n']:,} rows "
            f"(95%: {put(r['low'])} to {put(r['high'])}), against {put(r['rest'])} elsewhere."
        )  # fmt: skip
        if r.get("difference_low") is not None:
            gap = _share if r["class"] is not None else exact
            text = text[:-1] + (
                f"; the difference is {gap(r['difference'])} (95%: {gap(r['difference_low'])} "
                f"to {gap(r['difference_high'])})."
            )
        out.append(
            _takeaway(
                4 if lead <= 3 and not marker else 2, "finding", "eda", "explore", text,
                why=f"The largest difference among the groups shown of this column, after "
                f"paying for {compared} comparisons"
                + _not_shown((unseen.get(r["column"]) or {}).get("groups", 0), h.min_cell)
                + f". {LEAD}",
                columns=[r["column"], *(x["column"] for x in others)], rows_read=r["n"],
                basis=[*basis, *_group_cells(y, r, others)], exact=True,
                figure=_shown("outcome_by_group", y, column=r["column"]),
            )
        )  # fmt: skip
    return out


def _group_cells(y: str, r: dict, others: list[dict]) -> list[dict[str, Any]]:
    """The cells a sentence on one group reads: that group's row, field by field, and the groups
    it names as the same rows."""
    row = {"column": r["column"], "group": r["group"], "class": r["class"]}
    fields = ("group", "value", "n", "low", "high", "rest", "difference", "difference_low",
              "difference_high")  # fmt: skip
    return [
        *({"analysis": "outcome_by_group", "outcome": y, "where": row, "field": f}
          for f in fields if r.get(f) is not None),
        *({"analysis": "outcome_by_group", "outcome": y, "field": "group",
           "where": {"column": x["column"], "group": x["group"], "class": x["class"]}}
          for x in others),
    ]  # fmt: skip


def _not_shown(groups: int, least: int) -> str:
    """How many groups of the column the comparison could not show: too few rows or cases."""
    if not groups:
        return ""
    verb = "is" if groups == 1 else "are"
    return f"; {_count(groups, 'group')} of fewer than {least} rows or cases {verb} not shown"


def _over_the_rows(found: dict, y: str, basis: list[str]) -> list[dict[str, Any]]:
    """Whether the outcome itself moves: its lowest and highest parts clear of each other."""
    keys = [k for k, o in found if o == y and k.startswith("outcome_along_")]
    out = []
    for key in keys:
        by: dict[Any, list[dict]] = {}
        for r in _rows(found, key, y):
            if r["value"] is not None:
                by.setdefault(r["class"], []).append(r)
        for cls, rows in by.items():
            low, high = min(rows, key=lambda r: r["value"]), max(rows, key=lambda r: r["value"])
            if low["high"] is None or low["high"] >= high["low"]:
                continue
            put = exact if cls is None else _share
            periods = found[(key, y)].get("periods")
            at = [f"part {r['part']}" if periods is None else periods[r["part"] - 1]
                  for r in (low, high)]  # fmt: skip
            out.append(
                _takeaway(
                    5, "warning", "eda", "explore",
                    f"{y}{'' if cls is None else f' = {cls}'} is not steady: "
                    f"{put(low['value'])} in {at[0]} and {put(high['value'])} in {at[1]} "
                    f"of {'the dates' if periods else 'the rows, in file order'}.",
                    why="A result read on all the rows mixes these. Test on later rows, not on "
                    "rows drawn at random.",
                    basis=[*basis, *({"analysis": key, "outcome": y, "field": None,
                                      "where": {"class": cls, "part": r["part"]}}
                                     for r in (low, high))],
                    figure=_shown(key, y),
                )
            )  # fmt: skip
    return out


def _together(h: Any, found: dict, y: str, basis: list[str]) -> list[dict[str, Any]]:
    late = sorted(c for c, k in h.known.items() if k is False)
    pairs = [r for r in _rows(found, "outcome_two_columns", y)
             if r["extra"] >= 0.01 and r["p_adjusted"] < 0.05
             and not any(h.known.get(c) is False for c in (r["a"], r["b"]))]  # fmt: skip
    counted = {"analysis": "outcome_two_columns", "outcome": y, "count": True, "where": {
        "extra": {">=": 0.01}, "p_adjusted": {"<": 0.05}, "a": {"not_in": late},
        "b": {"not_in": late}}}  # fmt: skip
    if not pairs:
        return []
    return [
        _takeaway(
            2, "finding", "eda", "explore",
            f"{len(pairs)} pairs of columns say more of {y} together than side by side. The "
            "share of its spread each adds: "
            + _listed([f"{r['a']} with {r['b']} {_share(r['extra'])}" for r in pairs]) + ".",
            why=f"What one column means depends on the other. {LEAD}",
            columns=list(dict.fromkeys(c for r in pairs for c in (r["a"], r["b"]))),
            basis=[*basis, counted,
                   *(_cell("outcome_two_columns", y, "extra", a=r["a"], b=r["b"]) for r in pairs)],
            figure=_shown("outcome_two_columns", y), exact=True,
        )
    ]  # fmt: skip


def _model(found: dict, y: str, basis: list[str]) -> list[dict[str, Any]]:
    made = found.get(("plain_model", y)) or {}
    read = [r for r in made.get("rows") or [] if r["model"] is not None]
    if not read:
        return []
    main = read[0]["measure"]
    folds = [r for r in read if r["measure"] == main]
    ahead = sum(r["model"] > r["guess"] for r in folds)
    words = {"roc_auc": "ranks the rows with a score of", "r2": "explains a share of the spread of",
             "accuracy": "is right in a share of"}  # fmt: skip
    return [
        _takeaway(
            4, "finding", "eda", "explore",
            f"A plain model on {len(made['columns'])} columns {words[main]} "
            f"{mean(r['model'] for r in folds):.2f}, against {mean(r['guess'] for r in folds):.2f} "
            f"for a guess, ahead in {ahead} of {len(folds)} folds kept aside "
            f"({made['folds']}).",
            why="A reference for how much the columns hold, not a model to use.",
            basis=[*basis,
                   *({"analysis": "plain_model", "outcome": y, "where": {"measure": main},
                      "field": f} for f in ("model", "guess")),
                   {"analysis": "plain_model", "outcome": y, "where": {"measure": main},
                    "count": True},
                   {"analysis": "plain_model", "outcome": y, "count": True,
                    "where": {"measure": main, "model": {">": {"field": "guess"}}}},
                   {"analysis": "plain_model", "outcome": y, "of": "columns", "count": True}],
            figure=_shown("plain_model", y),
        )
    ]  # fmt: skip


def _from_review(h: Any) -> list[dict[str, Any]]:
    """The points of the independent review that travel with the work: they stop nothing when they
    break no integrity rule, so a reader meets them first."""
    from management.workspace.data.critic import points  # it imports this Workspace's tools

    review = h.critique or {}
    left = [p for p in points(review.get("critique") or {})
            if p.travels and p.level != "minor"]  # fmt: skip
    if not left:
        return []
    return [
        _takeaway(
            5, "warning", "evidence", "verify",
            "An independent review raised what could change the answer, and did not close it.",
            why=" ".join(p.text for p in left[:3]),
            points=[{"point": p.id, "text": p.text} for p in left],
        )
    ]  # fmt: skip


def _from_table(h: Any, found: dict) -> list[dict[str, Any]]:
    """What the table shows with no outcome read. A marker column that cleaning added repeats the
    column it was made of, so it is named in the analyses and not here."""
    out = []
    contents = found.get(("contents", None)) or {}
    copies = contents.get("repeated_rows") or 0
    if copies and not any(f["check"] == "exact_duplicates" and f["kind"] not in NOT_PROBLEMS
                          for f in h.findings):  # fmt: skip
        out.append(
            _takeaway(
                3, "open", "ida", "diagnose",
                f"{copies:,} rows of {contents['n']:,} repeat an earlier row on every column but "
                "the outcome.",
                why="Either the same case twice or different cases that look alike: the file alone "
                "does not say which.", figure=_shown("contents"),
            )
        )  # fmt: skip
    for measure, least, words in (
        ("spearman", 0.7, "rise or fall together"),
        ("cramers_v", 0.5, "are two groupings that mostly agree"),
        ("correlation_ratio", 0.7, "are a number and a grouping that mostly agree"),
    ):
        pairs = [r for r in _rows(found, "associations")
                 if r["measure"] == measure and r["strength"] >= least
                 and not {r["a"], r["b"]} & h.added]  # fmt: skip
        if pairs:
            out.append(
                _takeaway(
                    2, "structure", "ida", "explore",
                    f"{_count(len(pairs), 'pair')} of columns {words}: "
                    + _listed([f"{r['a']} and {r['b']} {r['value']:.2f}" for r in pairs]) + ".",
                    why="Two columns that say the same thing count twice in an explanation.",
                    columns=list(dict.fromkeys(c for r in pairs for c in (r["a"], r["b"]))),
                    figure=_shown("associations", measure=measure), exact=True,
                    basis=[{"analysis": "associations", "count": True,
                            "where": {"measure": measure, "strength": {">=": least},
                                      "a": {"not_in": sorted(h.added)},
                                      "b": {"not_in": sorted(h.added)}}},
                           {"analysis": "associations", "field": "value",
                            "where": {"measure": measure, "strength": {">=": least}}}],
                )
            )  # fmt: skip
    copied = [r for r in _rows(found, "repeated_columns") if r["vif"] is None or r["vif"] > 10]
    if copied:
        out.append(
            _takeaway(
                2, "structure", "ida", "explore",
                f"{len(copied)} numbers can be worked out almost entirely from the others: "
                + _listed([r["column"] for r in copied]) + ".",
                why="In a regression their separate effects cannot be told apart.",
                columns=[r["column"] for r in copied], figure=_shown("repeated_columns"),
            )
        )  # fmt: skip
    moving = [r for r in _rows(found, "drift") if r["change"] >= 0.3]
    if moving:
        out.append(
            _takeaway(
                2, "structure", "ida", "explore",
                f"{len(moving)} columns look different at the end of the file than at its start "
                "(0 is the same, 1 is nothing in common): "
                + _listed([f"{r['column']} {r['change']:.2f}" for r in moving]) + ".",
                why="What holds on the first rows may not hold on the last.",
                columns=[r["column"] for r in moving], figure=_shown("drift"),
                basis=[{"analysis": "drift", "where": {"change": {">=": 0.3}}, "count": True},
                       {"analysis": "drift", "where": {"change": {">=": 0.3}}, "field": "change"}],
            )
        )  # fmt: skip
    gaps = [r for r in _rows(found, "missing_with")
            if r["strength"] >= 0.3 and r["goes_with"] not in h.added]  # fmt: skip
    # columns empty on exactly the same rows are told once, together
    empty = {c: h.cleaned[c].isna().to_numpy() for c in dict.fromkeys(r["missing"] for r in gaps)
             if c in h.cleaned}  # fmt: skip
    told: set[str] = set()
    for c in empty:
        if c in told:
            continue
        same = [d for d in empty if d != c and (empty[d] == empty[c]).all()]
        told |= {c, *same}
        goes = [r for r in gaps if r["missing"] == c and r["goes_with"] not in same]
        with_ = _listed([f"{r['goes_with']} ({r['strength']:.2f})" for r in goes])
        if same:
            text = (
                f"{_listed([c, *same])} are empty on the same {int(empty[c].sum()):,} rows: "
                "one cause empties them together"
                + (
                    f"; their gaps go with {with_}, so they are not missing completely at random"
                    if goes
                    else ""
                )
                + "."
            )
        else:
            text = f"{c} is not missing completely at random: its gaps go with {with_}."
        out.append(
            _takeaway(
                3, "warning", "ida", "diagnose", text,
                why="Leaving those rows out, or filling them with one number, can bias a result. "
                "Whether the gaps also depend on the missing values themselves cannot be read "
                "from the data.",
                columns=[c, *same, *(r["goes_with"] for r in goes)],
                figure=_shown("missing_with", missing=c),
                basis=[{"analysis": "missing_with", "where": {"missing": c,
                        "goes_with": r["goes_with"]}, "field": "strength"} for r in goes]
                + [{"analysis": "missing", "where": {"column": c, "when": "after"},
                    "field": "missing"}],
            )
        )  # fmt: skip
    far = [r for r in _rows(found, "outliers")
           if r["sd"] and abs(r["mean"] - r["mean_without"]) >= 0.1 * r["sd"]]  # fmt: skip
    if far:
        out.append(
            _takeaway(
                2, "structure", "ida", "survey",
                f"In {len(far)} numbers a few far values move the mean: "
                + _listed([f"{r['column']} {exact(r['mean'])} with them, "
                           f"{exact(r['mean_without'])} without" for r in far], 4) + ".",
                why="Report the median beside the mean for these.",
                columns=[r["column"] for r in far], figure=_shown("outliers"), exact=True,
                basis=[_among("outliers", None, "column", [r["column"] for r in far]),
                       *(_cell("outliers", None, f, column=r["column"])
                         for r in far for f in ("mean", "mean_without"))],
            )
        )  # fmt: skip
    groups = found.get(("clusters", None)) or {}
    if (groups.get("result") or {}).get("structure"):
        steady = sum(r["stable"] for r in groups["rows"])
        read = f"{groups['n']:,} of the {len(h.cleaned):,} rows (those filled in every column read)"
        kinds = [
            f"kind {r['cluster']} ({r['rows']:,} rows): "
            + ", ".join(f"{c} {'high' if v > 0 else 'low'} ({v:+.1f} sd)"
                        for c, v in list((r.get("profile") or {}).items())[:3])
            for r in groups["rows"]
        ]  # fmt: skip
        out.append(
            _takeaway(
                2, "structure", "mining", "explore",
                f"Read on {read}, the rows fall into {len(groups['rows'])} kinds, {steady} of "
                "them found again when the rows are drawn anew. What sets each apart: "
                + "; ".join(kinds) + ".",
                why="Beyond what one cloud of points would give by chance.",
                figure=_shown("clusters"),
                basis=[{"analysis": "clusters", "where": {"cluster": r["cluster"]}, "field": None}
                       for r in groups["rows"]]
                + [{"analysis": "clusters", "where": {}, "count": True},
                   {"analysis": "clusters", "where": {"stable": True}, "count": True}],
            )
        )  # fmt: skip
    return out


def _from_patterns(h: Any) -> list[dict[str, Any]]:
    """What the mining found, with the other explanation each was tried against. Those not kept say
    why; a candidate still to judge is open, never a finding."""
    out = []
    for p in h.patterns:
        # a pattern another explanation accounts for is not a pattern of the data any more
        fell = p["stands"] == "falls"
        dropped = p["status"] in DROPPED or fell
        aside = p["status"] in SET_ASIDE and not fell
        waiting = p["status"] == "pending"
        out.append(
            _takeaway(
                2 if dropped or aside else 3,
                "did_not_hold" if dropped else "set_aside" if aside
                else "open" if waiting else "pattern",
                "opportunities" if p["status"] == "opportunity" else "mining", "explore",
                ("Another explanation accounts for it: " if fell else "") + p["description"],
                challenge=p["challenge"], stands=p["stands"],
                claim=p["claim_label"], status=p["status"], decided=p["status_reason"],
                columns=p["columns"], rows_read=p["size"], basis=[p["id"], p["run"]],
            )
        )  # fmt: skip
    return out


def _from_prediction(h: Any) -> list[dict[str, Any]]:
    """What was expected of the outcome before the look at it, against what the look showed."""
    out = []
    for i, e in enumerate(h.expected):
        if not e["expected"]:
            continue
        counts = [{"overview": f"comparisons.expected_and_seen.{i}.{k}", "count": True}
                  for k in ("expected", "held", "did_not", "not_expected")]  # fmt: skip
        told = f"Before looking, {len(e['expected'])} columns were expected to go with {h.outcome}"
        out.append(
            _takeaway(
                2, "finding", "eda", "explore",
                f"{told}: " + "; ".join(
                    f"{len(names)} {said} ({_listed(names)})"
                    for names, said in ((e["held"], "did"), (e["did_not"], "did not"),
                                        (e["not_expected"], "came as a surprise")) if names
                ) + ".",
                why="A surprise is where the data may teach something new, or where chance speaks.",
                columns=[*e["expected"], *e["not_expected"]], basis=[*e["basis"], *counts],
            )
        )  # fmt: skip
    return out


def _from_recipes(h: Any) -> list[dict[str, Any]]:
    made = _other_recipes(h)
    if made is None:
        return []
    moved = list(dict.fromkeys(m["column"] for m in made["moves"]))
    n = len(made["recipes"])
    return [
        _takeaway(
            2, "noted", "cleaning", "treat",
            f"The data were cleaned in {n} reasonable ways. "
            + (f"The numbers of {len(moved)} columns move with the choice: {_listed(moved)}."
               if moved else "No main number moves with the choice."),
            why="A result on a column that moves should be checked under each way.",
            columns=moved, basis=[*made["basis"],
                {"overview": "comparisons.other_recipes.recipes", "count": True},
                {"overview": "comparisons.other_recipes.moves", "field": "column",
                 "count": "distinct"}],
        )
    ]  # fmt: skip


def _from_problems(h: Any) -> list[dict[str, Any]]:
    """What was wrong, one entry per repair; then every other finding, by kind and the reason it
    was settled with: ``open`` when it is an error or not settled, ``noted`` when it was read as a
    trait of the data."""
    shown = {
        f["id"]: f for f in h.findings if f["kind"] not in NOT_PROBLEMS and f["id"] in h.objects
    }
    cells = ((h.compared or {}).get("what") or {}).get("cells_by_column") or {}
    out, used = [], set()
    for s in h.applied:
        ids = [i for i in s["findings"] if i in shown]
        used.update(ids)
        changed = sum(cells.get(c, 0) for c in s["columns"])
        done = f"{', '.join(s['columns'])}: {step_name(s['kind'])}"
        out.append(
            _takeaway(
                3, "repaired", "cleaning", "treat",
                done + (f", {changed:,} cells changed." if changed else "."),
                why=_tidy(s["reason"]), columns=s["columns"],
                basis=[s["id"], *ids, {"overview": "comparisons.cleaning.what.cells_by_column",
                                       "field": s["columns"], "sum": True}],
                details=[explain.finding(h.objects[i]).see for i in ids],
                decided=s.get("review_reason"), figure=_shown("before_after"),
            )
        )  # fmt: skip
    groups: dict[tuple, list[str]] = {}
    for i, f in shown.items():
        if i not in used:
            look = analysis(f["check"], f["columns"], f["reads_outcome"])
            section = "eda" if look == "eda" else "ida"  # leakage screening stands with the checks
            groups.setdefault((f["kind"], f["status"], f.get("reason"), section), []).append(i)
    for (_, status, reason, section), ids in groups.items():
        read = [explain.finding(h.objects[i]) for i in ids]
        still = status in ("error", "unknown")
        out.append(
            _takeaway(
                3 if still else 1, "open" if still else "noted", section, "diagnose",
                read[0].see,
                why=read[0].why, decided=reason, details=[r.see for r in read[1:]],
                # what each finding found and the settings it was found with, not its version
                basis=[*ids, *({"object": i, "field": "columns", "count": True} for i in ids),
                       *({"object": i, "field": f} for i in ids
                         for f in ("counts", "statistics", "params")
                         if getattr(h.objects[i], f, None))],
                columns=list(dict.fromkeys(c for i in ids for c in shown[i]["columns"])),
                exact=True,
            )
        )  # fmt: skip
    return out


def _tidy(text: str | None) -> str | None:
    """A reason joined from parts, each with its own full stop: one stop between them."""
    return None if text is None else re.sub(r"\.(\s*\.)+", ".", text)


def step_name(kind: str) -> str:
    return STEP_WORDS.get(kind, kind.replace("_", " "))


# ---- quality, the journey, every column ----------------------------------------------------------


def _quality(h: Any, found: dict) -> list[dict[str, Any]]:
    """The usual sides of data quality, each with its numbers and never one grade."""
    contents = _rows(found, "contents")
    cells = sum(r["filled"] for r in contents)
    of = max(sum(len(h.cleaned) for _ in contents), 1)
    wrong = [f for f in h.findings if f["kind"] not in NOT_PROBLEMS]
    status = Counter(f["status"] for f in wrong)
    copies = (found.get(("contents", None)) or {}).get("repeated_rows")
    # the columns of the file, as the questions on timing ask them: not the outcome, nor a marker
    # cleaning added (it is known when its column is)
    asked = [str(c) for c in h.frame.columns if c not in h.protected]
    late = [c for c in asked if h.known.get(c) is False]
    said = [c for c in asked if h.known.get(c) is not None]
    return [
        {"side": "complete", "question": "Are the cells filled?", "value": round(cells / of, 4),
         "unit": "of the cells are filled, after the repairs", "figure": _shown("missing")},
        {"side": "valid", "question": "Do the values make sense?",
         "value": len(h.applied), "unit": "repairs made",
         "still_open": status["error"] + status["unknown"]},
        {"side": "unique", "question": "Is a row counted once?", "value": copies,
         "unit": "rows that repeat an earlier one", "figure": _shown("contents")},
        {"side": "consistent", "question": "Does the file say one thing from start to end?",
         "value": sum(r["change"] >= 0.3 for r in _rows(found, "drift")),
         "unit": "columns that change from the first rows to the last", "figure": _shown("drift")},
        {"side": "on time", "question": "Is each column known when it is needed?",
         "value": len(late), "unit": "columns known only after the outcome",
         "answered": len(said), "of": len(asked), "columns": late},
    ]  # fmt: skip


def _columns(h: Any, found: dict) -> list[dict[str, Any]]:
    """A column as a person asks about it: what it means, how it looked and looks, what was found,
    what was done, how it goes with the outcome, whether it is known in time. An outcome gives its
    name and meaning only."""
    by = {key: {r["column"]: r for r in _rows(found, key)}
          for key in ("contents", "before_after", "numeric_summary")}  # fmt: skip
    beside = {r["column"]: r for r in _rows(found, "outcome_relations", h.outcome)}
    problems: dict[str, list[dict[str, Any]]] = {}
    for f in h.findings:
        if f["kind"] in NOT_PROBLEMS:
            continue
        for c in dict.fromkeys(f["columns"]):
            problems.setdefault(c, []).append(
                {"id": f["id"], "kind": f["kind"], "status": f["status"], "columns": f["columns"]}
            )
    out = []
    for name in map(str, [*h.frame.columns, *(c for c in h.cleaned.columns if c not in h.frame)]):
        m = h.meanings.get(name)
        row = {
            "name": name,
            "meaning": m.meaning if m else None,
            "unit": m.unit if m else None,
            "role": m.role if m else None,
            "meaning_source": None if m is None else "documented" if m.sourced else "inferred",
            "quote": m.quote if m else None,
        }
        if name in h.protected:
            out.append({**row, "outcome": True})
            continue
        r = beside.get(name) or {}
        out.append(
            {
                **row,
                "added": name not in h.frame.columns,
                "removed": name not in h.cleaned.columns,
                "known_before_outcome": h.known.get(name),
                "now": {**(by["contents"].get(name) or {}), **by["numeric_summary"].get(name, {})},
                "before_after": by["before_after"].get(name),
                "found": problems.get(name, []),
                "done": [{"step": s["id"], "kind": s["kind"], "name": step_name(s["kind"]),
                          "why": s["reason"]} for s in h.applied if name in s["columns"]],
                "strength": r.get("strength"),
                "strength_inside_a_part": r.get("inside_a_part"),
                "holds": r.get("holds"),
            }
        )  # fmt: skip
    return out


# ---- other recipes, use, next --------------------------------------------------------------------


def _other_recipes(h: Any) -> dict[str, Any] | None:
    """Had the data been cleaned another reasonable way: each number that moves, its value under
    each recipe. An empty ``moves`` says the choices did not matter to these numbers."""
    made = h.multiverse
    tables = [
        u for u in (made or {}).get("universes", []) if (u.get("numbers") or {}).get("columns")
    ]
    if not tables:
        return None
    moves = []
    for name in dict.fromkeys(c for t in tables for c in t["numbers"]["columns"]):
        if name in h.protected:
            continue
        sides = [t["numbers"]["columns"].get(name) or {} for t in tables]
        for number in dict.fromkeys(k for s in sides for k in s):
            got = [s.get(number) for s in sides]
            held = [v for v in got if isinstance(v, int | float)]
            if held and (len(held) < len(got) or min(held) != max(held)):
                moves.append({"column": name, "number": number, "by_recipe": got,
                              "lowest": min(held), "highest": max(held)})  # fmt: skip
    return {
        "recipes": [{"choice": t["choice"], "name": recipe_name(h, t["choice"])} for t in tables],
        "choices": made["choices"],
        "moves": moves,
        "basis": [made["id"]],
    }


def recipe_name(h: Any, choice: dict[str, str]) -> str:
    """A recipe in words: what was done about each finding the recipes differ on."""
    words = []
    for found, option in choice.items():
        f = h.objects.get(found)
        about = "" if f is None else kind_words(f.kind)
        where = "" if f is None or len(f.columns) > 3 else f" in {', '.join(f.columns)}"
        done = step_name(option.split(" instead", 1)[0])
        words.append(f"{about}{where}: {done}" if about else done)
    return "; ".join(words)


#: the label of the check of a cleaned table, as ``logos_dataset.verify`` writes it
CLEAN = re.compile(
    r"^(?P<not>Not )?[Cc]lean v(?P<v>\d+)(?: by checks \S+, (?P<left>\d+) limitations left)?"
    r"(?:: (?P<why>.*?))?; changed: (?P<rows>\d+) rows dropped, (?P<cells>\d+) cells changed, "
    r"(?P<cols>\d+) columns dropped by (?P<steps>\d+) steps$"
)


def _plain_clean(label: str) -> str:
    """The check of the cleaned table in words for someone new to it."""
    m = CLEAN.match(label or "")
    if m is None:
        return label
    done = (f"Its {_count(int(m['steps']), 'step')} changed {int(m['cells']):,} cells, dropped "
            f"{_count(int(m['rows']), 'row')} and {_count(int(m['cols']), 'column')}.")  # fmt: skip
    if m["not"]:
        why = re.sub(r"^not met ", "", m["why"] or "")
        why = "; ".join(re.findall(r"\(([^()]*)\)", why)) or why
        return f"The cleaned table (version {m['v']}) is not clean yet: not met: {why}. {done}"
    left = int(m["left"] or 0)
    return (f"The cleaned table (version {m['v']}) was checked again from the source and the "
            f"repairs, and is clean. {done} {_count(left, 'limitation')} "
            f"{'is' if left == 1 else 'are'} left: see limitations.")  # fmt: skip


def _plain_limit(x: dict[str, Any]) -> str:
    """One limitation the check of the cleaned table leaves, in words."""
    if x.get("kind") == "coverage":
        return f"not checked: {x.get('name') or x.get('error')}"
    if x.get("kind") == "limitation":
        return str(x.get("text") or x.get("limitation"))
    what = kind_words(str(x.get("finding") or x.get("check") or "a finding"))
    where = f" in {', '.join(x['columns'])}" if x.get("columns") else ""
    return f"{what}{where}: not settled" + (f" ({x['note']})" if x.get("note") else "")


def _use(h: Any) -> dict[str, Any]:
    ready = h.document["readiness"]
    checked = h.document.get("verification") or {}
    left = [_plain_limit(x) for x in checked.get("limitations") or []]

    def said(c: dict[str, Any]) -> str:
        return _plain_clean(c["why"]) if c.get("name") == "verified_clean" else c["why"]

    return {
        "level": ready["level"],
        "levels": [
            {
                "level": x["level"],
                "reached": x["reached"],
                "holds": [said(c) for c in x["conditions"] if c["holds"]],
                "missing": [said(c) for c in x["conditions"] if not c["holds"]],
                **(
                    {"limitations": left}
                    if any(c.get("name") == "verified_clean" for c in x["conditions"])
                    else {}
                ),
            }
            for x in ready["levels"]
        ],
        "clean_check": {"said": _plain_clean(checked.get("label") or ""), "limitations": left}
        if checked
        else None,
        "rules": h.document["constraints"],
        "limits": h.document["limitations"],
        "verified": (h.document["verification"] or {}).get("clean"),
    }


def _next(h: Any, found: dict) -> dict[str, Any]:
    """The questions the data raise; with no outcome yet, the columns that could be one and what
    each would let a person ask."""
    patterns = {p["id"]: p for p in h.patterns}
    questions = []
    for q in h.document["candidate_questions"]:
        # the claim in the code's words, the other explanation in the assistant's own words
        tried = (patterns.get(q.get("source")) or {}).get("challenge")
        if tried and str(q.get("claim", "")).endswith(f": {tried}"):
            q = {**q, "claim": q["claim"][: -len(tried) - 2], "challenge": tried}
        questions.append(q)
    return {
        "questions": questions,
        "open_questions": h.document["open_questions"],
        "could_be_an_outcome": [] if h.protected else _candidates(found),
    }


def _candidates(found: dict) -> list[dict[str, Any]]:
    out = []
    for r in _rows(found, "contents"):
        if r["read_as"] not in ("number", "category") or r["filled_share"] < 0.5:
            continue
        if r["distinct"] == 2:
            ask, test = "what goes with one of its two values", "logistic regression, chi-square"
        elif r["read_as"] == "number" and r["distinct"] > 10:
            ask, test = "what goes with it being high or low", "linear regression, rank tests"
        elif r["distinct"] <= 10:
            ask, test = "what tells its groups apart", "multinomial regression, chi-square"
        else:
            continue
        out.append({"column": r["column"], "could_ask": f"{r['column']}: {ask}", "tests": test})
    return out
