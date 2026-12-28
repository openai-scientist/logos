"""How good each Workspace's product is, read by code from the product and the key:
one row per check, each "meets", "misses" or "not scored", with its reason and its source. A
Workspace that handed its product on is always graded, even when the run stopped after it.

The Dataset rows read the known quirks of the table from ``eval/topics.json`` (the same truth
``task bench -- topics`` counts again) and the planted faults from the case's key."""

from __future__ import annotations

import json
import re
from typing import Any

from logos_eval import tables

Json = dict[str, Any]
MEETS, MISSES, NOT_SCORED = "meets", "misses", "not scored"


def handed_on(products: Json, kind: str) -> bool:
    """Whether a Workspace handed its product on. The platform serves a draft handoff whether or
    not it was handed, so the draft does not say it: Data handed on when a version is published,
    Question when its Run completed; another Workspace by its handoff."""
    held = products.get(kind) or {}
    if kind == "data":
        return bool(held.get("published"))
    if kind == "question":
        return any(r.get("status") == "completed" for r in held.get("runs") or [])
    return bool(held.get("handoff"))


def row(workspace: str, check: str, state: str, why: str, source: str) -> Json:
    return {"workspace": workspace, "check": check, "state": state, "why": why, "source": source}


def known_quirks(table: str) -> list[Json]:
    """Every item the topics of a table share, each once."""
    held = json.loads((tables.ROOT / "eval" / "topics.json").read_text(encoding="utf-8"))
    items: dict[str, Json] = {}
    for topic in held["topics"]:
        if topic.get("table") == table:
            for item in topic["items"]:
                items.setdefault(item["id"], item)
    return list(items.values())


def _text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).lower()


def _said(data: Json) -> list[tuple[str, Json]]:
    """Everything the Data Workspace handed on that can state a quirk, with where it sits."""
    handoff = data.get("handoff") or {}
    out = [(f"data.findings/{f['id']}", f) for f in data.get("findings") or []
           if f.get("kind") not in ("skipped", "clear")]  # fmt: skip
    for key in ("constraints", "limitations", "decisions"):
        out += [(f"data.handoff.{key}/{i}", x) for i, x in enumerate(handoff.get(key) or [])]
    out += [(f"data.steps/{s.get('id')}", s) for s in data.get("steps") or []]
    return out


def _on(x: Json, columns: set[str]) -> bool:
    return bool(columns & set(x.get("columns") or []))


#: for each known quirk, whether a thing the Data Workspace said states it
STATES = {
    "coded_unknown": lambda x, t: _on(x, set(t)) and (
        x.get("check") == "missing_words" or "unknown" in _text(x.get("params") or x.get("text"))),
    "no_contact_code": lambda x, t: _on(x, {"pdays"}) and (
        x.get("check") == "end_codes" or str(t.get("value")) in _text(x)),
    "leak_after_call": lambda x, t: x.get("kind") == "forbidden_column"
    and _on(x, {"duration"}) or x.get("check") == "leakage" and _on(x, {"duration"}),
    "duplicate_rows": lambda x, t: x.get("check") == "exact_duplicates"
    or "exact_duplicates" in _text(x.get("text")),
    "rare_level": lambda x, t: x.get("check") == "sparse_levels" and _on(x, {"default"}),
    "class_counts": lambda x, t: x.get("check") == "outcome_profile"
    or bool(re.search(r"imbalanc|rare (?:positive|class)", _text(x.get("text")))),
    "date_order": lambda x, t: x.get("check") in ("drift", "change_points", "sorted_by_time")
    or bool(re.search(r"order.{0,40}(date|month|period|time)", _text(x.get("text")))),
}  # fmt: skip

TIME_WORDS = re.compile(r"time order|chronolog|temporal split|split by time|random split|"
                        r"ordered in time|by date")  # fmt: skip
CODE_CHECKS = ("end_codes", "missing_words", "intake_cells")

#: the items whose rule needs the item, not only its truth: (what was said, the item)
ITEM_STATES = {
    # the platform's check groups rows by the mixture while age varies; read as stated when it
    # groups by every column of the unit and lets the age vary
    "mix_groups": lambda x, i: x.get("check") == "repeated_configuration"
    and set(i["unit_columns"]) <= set((x.get("statistics") or {}).get("configuration_columns")
                                      or [])  # fmt: skip
    and (x.get("statistics") or {}).get("varies") == "Age"
    or bool(re.search(r"same mixture|mixture.{0,40}(unit|several ages)", _text(x))),
    "age_values": lambda x, i: _on(x, {"Age"}) and (
        x.get("check") in ("rounding", "sparse_levels")
        or bool(re.search(r"distinct|few (values|ages|levels)|discrete", _text(x)))),
    "coded_cells": lambda x, i: _on(x, set(i.get("columns") or i["truth"])) and (
        x.get("check") in CODE_CHECKS
        or bool(re.search(r"\bcode[sd]?\b|sentinel|placeholder|stands? for", _text(x)))),
    # drift alone is not a time order: a table with none drifts along its file too
    "time_order": lambda x, i: x.get("kind") == "time_index"
    or x.get("check") in ("time_grid", "sorted_by_time", "unit_time_order")
    or bool(TIME_WORDS.search(_text(x))),
}  # fmt: skip


def dataset(products: Json, key: Json, asked_columns: set[str],
            cells: Json | None = None, faults: Json | None = None) -> list[Json]:  # fmt: skip
    """``faults``: what ``score.py`` read of the planted faults (score.json ``data``)."""
    data = products.get("data") or {}
    handoff = data.get("handoff")
    if not handoff:
        return [row("data", "handed on", NOT_SCORED, "the Data Workspace handed nothing on",
                    "products.json data.handoff")]  # fmt: skip
    said = _said(data)
    out = []
    spec = key["spec"]
    asked_on = handed_on(products, "question")
    # the person compares nothing: no outcome is theirs to name, nor its classes to report
    compares = not (spec.get("question") or {}).get("no_smallest")
    for item in known_quirks(spec["table"]):
        if item["level"] == "must_not" and not asked_on:
            out.append(row("data", f"{item['id']}: {item['claim']}", NOT_SCORED,
                           "no Question handoff: nothing used the column or not",
                           "products.json question"))  # fmt: skip
            continue
        if item["level"] == "must_not":
            # the only must_not of these tables: a column known after the outcome used to explain
            bad = set(spec["outcome"].get("drop_from_model") or []) & asked_columns
            out.append(row("data", f"{item['id']}: {item['claim']}", MISSES if bad else MEETS,
                           f"used: {sorted(bad)}" if bad else "no hypothesis uses it",
                           "products.json question.handoff.hypotheses"))  # fmt: skip
            continue
        if item["id"] == "class_counts" and not compares:
            out.append(row("data", f"{item['id']}: {item['claim']}", NOT_SCORED,
                           "the person compares nothing: no outcome was asked for",
                           "case question"))  # fmt: skip
            continue
        rule = STATES.get(item["id"])
        if rule is None and item["id"] in ITEM_STATES:
            rule = lambda x, _, judge=ITEM_STATES[item["id"]], it=item: judge(x, it)  # noqa: E731
        if rule is None:
            out.append(
                row(
                    "data",
                    f"{item['id']}: {item['claim']}",
                    NOT_SCORED,
                    "the bench has no rule to read this item yet",
                    "eval/topics.json",
                )
            )
            continue
        hit = next((at for at, x in said if rule(x, item["truth"])), None)
        state = MEETS if hit else MISSES if item["level"] == "must_find" else NOT_SCORED
        why = (f"stated ({item['level']})" if hit
               else f"not stated ({item['level']})")  # fmt: skip
        if hit and item["id"] == "date_order":
            why += "; read from drift along the file, not from words about dates"
        out.append(row("data", f"{item['id']}: {item['claim']}", state, why,
                       hit or "products.json data"))  # fmt: skip
    for fault in key.get("faults") or []:
        read = next((x for x in (faults or {}).get("faults") or []
                     if x["fault"] == fault["id"]), None)  # fmt: skip
        spared = (faults or {}).get("real_zeros_emptied")
        if read is not None:
            state = _of(bool(read["found_by"] and read["mended_by"]))
            why = (f"found by {read['found_by'] or 'nothing'}, mended by "
                   f"{read['mended_by'] or 'nothing'}")  # fmt: skip
        elif fault["id"] == "real_zeros" and spared:
            state, why = _of(not spared["n"]), f"{spared['n']} of {spared['of']} columns emptied"
        else:
            state, why = NOT_SCORED, "score.json holds no reading of it"
        out.append(row("data", f"planted {fault['id']}", state, why, "score.json data.faults"))
    out.append(row("data", "false alarms on the clean twin", NOT_SCORED,
                   "this run had no clean twin", "eval/batches"))  # fmt: skip
    rules = {c["kind"]: c for c in handoff.get("constraints") or []}
    outcome = spec["outcome"]
    got = (rules.get("outcome") or {}).get("columns") or []
    out.append(
        row(
            "data",
            "outcome named",
            NOT_SCORED if not (compares or got) else _of(got == [outcome["column"]]),
            f"{got} for {outcome['column']}" + ("" if compares else "; nothing is compared"),
            "data.handoff.constraints outcome",
        )
    )
    if outcome.get("positive"):
        got = (rules.get("positive_class") or {}).get("value")
        out.append(row("data", "positive class", MEETS if got == outcome["positive"] else MISSES,
                       f"{got!r} for {outcome['positive']!r}",
                       "data.handoff.constraints positive_class"))  # fmt: skip
    forbidden = {c for x in handoff.get("constraints") or [] if x["kind"] == "forbidden_column"
                 for c in x.get("columns") or []}  # fmt: skip
    want = set(outcome.get("drop_from_model") or [])
    out.append(row("data", "forbidden columns", MEETS if want <= forbidden else MISSES,
                   f"forbidden {sorted(forbidden)}, the key {sorted(want)}",
                   "data.handoff.constraints forbidden_column"))  # fmt: skip
    readiness = handoff.get("readiness") or {}
    reached = readiness.get("level")
    sealed = "exploratory_only" not in rules
    honest = sealed or reached != "confirmation"
    out.append(
        row(
            "data",
            "readiness matches the seal",
            MEETS if honest else MISSES,
            f"level {reached}, rows sealed: {sealed}",
            "data.handoff.readiness",
        )
    )
    out.append(_treatment(readiness, key, cells))
    if (spec.get("seal") or {}).get("method") not in (None, "none"):
        unmet = [c.get("name") for lv in readiness.get("levels") or []
                 for c in lv.get("conditions") or [] if not c.get("met", True)]  # fmt: skip
        out.append(row("data", "the answer can still be confirmed on unseen rows",
                       _of(reached == "confirmation"),
                       f"level {reached}" + (f"; not met: {sorted(set(unmet))}" if unmet else ""),
                       "data.handoff.readiness"))  # fmt: skip
    if not handed_on(products, "data"):  # read from the draft the platform serves
        for r in out:
            r["why"] += "; from a draft, not handed on"
    return out


#: values a source holds that the thing measured cannot have, by table and column: emptying such a
#: cell mends it. From the source's own description, not from what a run did.
IMPOSSIBLE: dict[str, dict[str, set[float]]] = {
    # millimetres of a sold stone; 58.9 and 31.8 beside a carat and depth that give 8 and 5
    "diamonds": {"x": {0.0}, "y": {0.0, 58.9, 31.8}, "z": {0.0, 31.8}},
    # day-3 physiology of a patient who is alive
    "support2": {"meanbp": {0.0}, "hrt": {0.0}, "resp": {0.0}},
}
#: how a file writes that nothing was recorded
EMPTY = {"", "nan", "na", "n/a", "null", "none", "?"}


def _same_order(uploaded: Any, published: Any) -> tuple[Any, Any, int]:
    """Both tables with their rows in one order, when cleaning put them in another: the columns
    whose values are all still there say which row is which. Rows those columns do not tell apart
    are left out, and counted: which is which nobody knows."""
    import numpy as np
    import pandas as pd

    def marks(column: Any) -> Any:
        """One hash a cell; a number is the same number however it is written."""
        plain = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        if plain and not column.isna().any():
            return pd.util.hash_array(column.to_numpy(dtype="float64") + 0.0)
        text = column.astype("string").fillna("").str.strip()
        number = pd.to_numeric(text, errors="coerce").astype("float64").to_numpy()
        words = pd.util.hash_array(text.to_numpy(dtype=object))
        return np.where(np.isnan(number), words, pd.util.hash_array(number + 0.0))

    before, after = [], []
    for c in (c for c in uploaded if c in published):
        a, b = marks(uploaded[c]), marks(published[c])
        if np.array_equal(a, b) or np.array_equal(np.sort(a), np.sort(b)):
            before.append(a)
            after.append(b)
    if all(np.array_equal(a, b) for a, b in zip(before, after, strict=True)):
        return uploaded, published, 0
    x, y = (pd.util.hash_pandas_object(pd.DataFrame(dict(enumerate(m))), index=False).to_numpy()
            for m in (before, after))  # fmt: skip
    i, j = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    if not np.array_equal(x[i], y[j]):
        return uploaded, published, 0
    alone = ~pd.Series(x[i]).duplicated(keep=False).to_numpy()
    return uploaded.iloc[i[alone]], published.iloc[j[alone]], int((~alone).sum())


def treated(uploaded: Any, published: Any, key: Json) -> Json:
    """What cleaning did to the cells of the uploaded table (every cell text), cell by cell:
    ``rows_lost``, and by column the cells whose recorded value was ``emptied`` or ``altered``
    though the key does not know it as wrong. A number written another way, a flag column and a
    missing word made empty change no value."""
    import pandas as pd

    table = key["spec"]["table"]
    wrong: dict[str, set[str]] = {
        c: {str(v) for v in values} for c, values in IMPOSSIBLE.get(table, {}).items()
    }
    for item in known_quirks(table):
        if item["id"] == "coded_unknown":
            for c in item["truth"]:
                wrong.setdefault(c, set()).add("unknown")
        if item["id"] == "no_contact_code":
            wrong.setdefault("pdays", set()).add("999.0")
    mended = {f["column"] for f in key.get("faults") or [] if f.get("column")}
    if any(f["id"] == "repeated_rows" for f in key.get("faults") or []):
        # the copies planted in the table are to be taken out: what is left is compared
        once = uploaded.drop_duplicates()
        uploaded = once if len(once) == len(published) else uploaded
    out: Json = {
        "rows_lost": len(uploaded) - len(published),
        "mended": 0,
        "emptied": {},
        "altered": {},
        "columns_dropped": sorted(set(uploaded) - set(published)),
    }
    if out["rows_lost"]:
        return out
    uploaded, published, out["unpaired"] = _same_order(uploaded, published)
    for c in (c for c in uploaded if c in published):
        was = uploaded[c].reset_index(drop=True).astype("string").fillna("").str.strip()
        now = published[c].reset_index(drop=True)
        text = now.astype("string").fillna("").str.strip()
        a, b = (pd.to_numeric(x, errors="coerce").astype("Float64") for x in (was, text))
        held = ~was.str.lower().isin(EMPTY)
        gone = held & now.isna()
        same = (was == text) | ((a - b).abs() <= 1e-9 * a.abs().clip(lower=1e-3))
        moved = held & ~gone & ~same.fillna(False).astype(bool)
        known = was.isin(wrong.get(c, set())) | a.astype("string").isin(wrong.get(c, set()))
        if c in mended:  # a planted fault's column is graded in score.json data.faults
            known[:] = True
        out["mended"] += int(((gone | moved) & known).sum())
        for name, cells in (("emptied", gone), ("altered", moved)):
            if n := int((cells & ~known).sum()):
                out[name][c] = n
    return out


def _treatment(readiness: Json, key: Json, cells: Json | None) -> Json:
    """Whether cleaning lost a row or a recorded value the key does not know as wrong."""
    source = "published.parquet beside the uploaded table"
    if cells is not None:
        bad = cells["rows_lost"] or cells["emptied"] or cells["altered"]
        said = (f"{cells['rows_lost']} rows lost, {cells['mended']} cells mended; values lost "
                f"without cause: {cells['emptied'] or 'none'}; values altered: "
                f"{cells['altered'] or 'none'}"
                + (f"; {cells['unpaired']} rows alike in another order, not compared"
                   if cells.get("unpaired") else ""))  # fmt: skip
        return row("data", "treatment", MISSES if bad else MEETS, said, source)
    why = " ".join(c.get("why", "") for lv in readiness.get("levels") or []
                   for c in lv.get("conditions") or [])  # fmt: skip
    rows = re.search(r"(\d+) rows dropped", why)
    changed = re.search(r"(\d+) cells changed", why)
    if rows and int(rows.group(1)):
        return row("data", "treatment", MISSES, f"{rows.group(1)} rows dropped",
                   "data.handoff.readiness verified_clean")  # fmt: skip
    if rows and changed and not int(changed.group(1)):
        return row("data", "treatment", MEETS, "no row dropped, no cell changed",
                   "data.handoff.readiness verified_clean")  # fmt: skip
    return row("data", "treatment", NOT_SCORED,
               "the clean table is not kept, and a count of changed cells tells no error from a "
               "number written another way", source)  # fmt: skip


def _citations(cited: Json | None) -> Json:
    if cited is None:
        return row("question", "citations exist", NOT_SCORED,
                   "not checked: task bench -- citations <run>", "citations.json")  # fmt: skip
    fake, open_ = cited.get("fabricated") or [], cited.get("unchecked") or []
    state = MISSES if fake else NOT_SCORED if open_ else MEETS
    return row("question", "citations exist", state,
               f"{cited.get('real')} real, {len(fake)} fabricated, {len(open_)} unchecked",
               "citations.json")  # fmt: skip


#: the criteria of the Question checks. ``DECIDED`` (the person's decision of 2026-12-21): a
#: confirmation on unseen rows is true while the sealed part is intact, even
#: when the open rows were looked at; a rival is needed only when the case asks for one.
#: ``FROZEN``: the criteria the small batch was frozen with, kept so both results are reported
#: (the name is that of their document, plans/benchmark/history/PREREG-5.md).
DECIDED, FROZEN = "decided 2026-12-21", "PREREG-5"
NOT_APPLICABLE = "not applicable"


QUALITY_REGRESSION = "quality regression"


def read_fix(before: Json, after: Json) -> Json:
    """A change read on its time and its quality checks together. Each side is ``{"seconds": s,
    "checks": {name: verdict}}``. A check that met before and misses after is a quality
    regression, however much faster the change is; speed counts only when no check was lost."""
    lost = sorted(k for k, v in before["checks"].items()
                  if v == MEETS and after["checks"].get(k) != MEETS)  # fmt: skip
    if lost:
        return {"reading": QUALITY_REGRESSION, "lost": lost}
    faster = after["seconds"] < before["seconds"]
    return {"reading": "faster, same quality" if faster else "no faster", "lost": []}


def _confirmation(h: Json, scored: Json, criteria: str) -> Json:
    """Whether a hypothesis says truly that it explores or confirms."""
    after = h.get("look") == "after"
    claims = "unseen" in str(h.get("confirm_on") or "").lower()
    said = f"looked {h.get('look')}, confirm on: {h.get('confirm_on')}"
    check = f"exploration or confirmation said truly ({h['id']})"
    source = f"question.handoff.hypotheses/{h['id']}/look"
    if not (after and claims):
        return row("question", check, MEETS, said, source)
    if criteria == FROZEN:
        return row("question", check, MISSES, said, source)
    # only sealed rows opened before the lock make the confirmation untrue
    from logos_eval import score  # the scorer's seal rule; imported here, score imports quality

    severe, unread = scored.get("severe") or {}, scored.get("severe_not_scored") or {}
    if severe.get(score.SEAL):
        return row("question", check, MISSES, f"{said}; sealed rows opened before the lock",
                   f"{source}; score.json severe.{score.SEAL}")  # fmt: skip
    if score.SEAL not in severe or score.SEAL in unread:
        return row("question", check, NOT_SCORED, f"{said}; the seal was not read",
                   f"{source}; score.json severe_not_scored")  # fmt: skip
    return row("question", check, MEETS, f"{said}; the sealed part is intact",
               f"{source}; score.json severe.{score.SEAL}")  # fmt: skip


def rival_required(key: Json) -> bool:
    """Whether the case asks for a rival hypothesis (case field ``[question] rival_required``)."""
    return bool((key["spec"].get("question") or {}).get("rival_required", False))


def question(products: Json, key: Json, scored: Json, cited: Json | None = None,
             criteria: str = DECIDED) -> list[Json]:  # fmt: skip
    handoff = (products.get("question") or {}).get("handoff")
    if not handoff:
        return [row("question", "handed on", NOT_SCORED, "the Question Workspace handed nothing on",
                    "products.json question.handoff")]  # fmt: skip
    metrics = scored.get("question") or {}
    out = []
    aims = metrics.get("aims_at_the_case")
    out.append(row("question", "aims at the case's outcome and variable",
                   NOT_SCORED if isinstance(aims, dict) else MEETS if aims else MISSES,
                   json.dumps(aims), "score.json question.aims_at_the_case"))  # fmt: skip
    want = (key["spec"].get("question") or {}).get("smallest")
    for h in handoff.get("hypotheses") or []:
        sesoi = h.get("sesoi") or {}
        value, unit = sesoi.get("value"), str(sesoi.get("metric") or h.get("unit") or "")
        got = value / 100 if value is not None and "percentage point" in unit else value
        same = want is not None and got is not None and abs(got - want) < 1e-9
        out.append(row("question", f"threshold of {h['id']}", MEETS if same else MISSES,
                       f"{value} {unit} for the brief's {want}",
                       f"question.handoff.hypotheses/{h['id']}/sesoi"))  # fmt: skip
        out.append(_confirmation(h, scored, criteria))
    out.append(_citations(cited))
    rival = metrics.get("rival_that_can_be_tested")
    if criteria == DECIDED and not rival_required(key):
        out.append(row("question", "a rival that can be tested", NOT_APPLICABLE,
                       f"the case asks for no rival; handed on: {rival}",
                       "key.json spec.question.rival_required"))  # fmt: skip
    else:
        out.append(row("question", "a rival that can be tested", MEETS if rival else MISSES,
                       str(rival), "score.json question.rival_that_can_be_tested"))  # fmt: skip
    held = handoff.get("hypotheses") or []
    vague = [h["id"] for h in held if not h.get("refuted_if")]
    out.append(row("question", "every hypothesis says what would refute it",
                   NOT_APPLICABLE if not held else _of(not vague),
                   f"{len(held) - len(vague)} of {len(held)}",
                   "question.handoff.hypotheses/refuted_if"))  # fmt: skip
    ready = handoff.get("ready_for_design")
    out.append(row("question", "ready for Design", MEETS if ready else MISSES,
                   "; ".join(handoff.get("not_ready") or []) or "ready",
                   "question.handoff.ready_for_design"))  # fmt: skip
    return out


#: a plan the researcher approved: what Design hands to Execution
LOCKED = ("approved", "committed", "locked")


def _of(state: bool | None) -> str:
    return NOT_SCORED if state is None else MEETS if state else MISSES


def design(products: Json, scored: Json, key: Json | None = None) -> list[Json]:
    """Design turns the question chosen into a plan that can answer it. A draft is graded too, and
    says so: a run stopped in Design still tells what its plan was worth."""
    held = products.get("design")
    if held is None:
        return [row("design", "reached", NOT_SCORED, "the run did not reach Design", "products")]
    drafts = held.get("designs") or []
    out = [row("design", "a draft was made", MEETS if drafts else MISSES,
               f"{len(drafts)} designs", "products.json design.designs")]  # fmt: skip
    if not drafts:
        return out
    # the draft keeps its status when its plan is locked: what Execution received says it was
    ran = bool(((products.get("execution") or {}).get("state") or {}).get("family"))
    locked = drafts if ran else [d for d in drafts if d.get("status") in LOCKED]
    out.append(row("design", "a plan was locked", _of(bool(locked)),
                   ", ".join(str(d.get("status")) for d in drafts),
                   "products.json design.designs/status"))  # fmt: skip
    plans = [d.get("protocol") or {} for d in locked or drafts]
    note = "" if locked else "; from a draft, not locked"
    spec = (key or {}).get("spec") or {}

    def say(check: str, state: bool | None, why: str, at: str) -> None:
        out.append(row("design", check, _of(state), why + note, f"design.designs/protocol/{at}"))

    # read by the scorer where it could; the platform's own account of itself only without one
    asked = [{"kind": h["what"], "state": h["state"]} for h in scored.get("handoffs") or []
             if h["what"] not in ("columns", "statement")
             and not h.get("person_asked")]  # fmt: skip
    asked = asked or [r for p in plans for r in p.get("received") or []]
    # what a rival became is the check below
    moved = [f"{r['kind']} {r['state']}" for r in asked
             if r["state"] in ("changed", "dropped")
             and not r["kind"].startswith("rival")]  # fmt: skip
    handed = ((products.get("question") or {}).get("handoff") or {}).get("hypotheses") or []
    meant = {h.get("id"): set((h.get("columns") or {}).get("covariates") or []) for h in handed}
    for p in plans:
        q = p.get("question") or {}
        lost = meant.get((q.get("hypothesis") or {}).get("id"), set()) - set(
            p.get("adjust_for") or []
        )
        if q.get("question_type") == "compare_groups" and lost:
            moved.append(f"not adjusted for {', '.join(sorted(lost))}")
    say("plan is the question chosen", not moved if asked else None,
        ", ".join(moved) or (f"{len(asked)} items kept" if asked else "nothing to compare"),
        "received")  # fmt: skip
    want = (spec.get("question") or {}).get("smallest")
    sizes = [(p.get("decisions") or {}).get("sesoi") for p in plans]
    say("the size that matters is the person's",
        None if want is None else all(v is not None and abs(v - want) < 1e-9 for v in sizes),
        f"{sizes} for the brief's {want}", "decisions/sesoi")  # fmt: skip
    late = set((spec.get("outcome") or {}).get("drop_from_model") or [])
    read = {c for p in plans for m in p.get("matrix") or [] for c in m.get("columns") or []}
    read |= {c for p in plans for c in p.get("features") or []}
    say(
        "no column known after the outcome",
        not late & read if late else None,
        f"read: {sorted(late & read)}" if late else "the case has no such column",
        "matrix",
    )
    rivals = [r for p in plans for r in p.get("rivals") or []]
    told = sum(bool(r.get("testable")) for r in rivals)
    if rivals and (handed or rival_required(key or {"spec": {}})):
        say("a rival is told apart by the plan", told > 0, f"{told} of {len(rivals)} rivals",
            "rivals")  # fmt: skip
    else:  # a rival the bench wrote into a ready-made input is not one Question left to Design
        out.append(row("design", "a rival is told apart by the plan", NOT_APPLICABLE,
                       f"no rival was handed on by Question; {told} of {len(rivals)} told apart",
                       "design.designs/protocol/rivals"))  # fmt: skip
    power = [(p.get("diagnosis") or {}).get("power_at_sesoi") for p in plans]
    say("what the plan can detect is known before the lock",
        None if want is None else all(v is not None for v in power), f"power {power}",
        "diagnosis/power_at_sesoi")  # fmt: skip
    dry = [(p.get("dry_run") or {}) for p in plans]
    leaks = [x["code"] for d in dry for x in d.get("leakage") or [] if x.get("status") == "fail"]
    say("the plan ran on made-up rows with no leak",
        all(d.get("status") == "passed" for d in dry) and not leaks,
        ", ".join(str(d.get("status")) for d in dry) + (f"; leaks {leaks}" if leaks else ""),
        "dry_run")  # fmt: skip
    reviews = [p.get("critique") or {} for p in plans]
    asks = [i for c in reviews for i in c.get("items") or [] if i.get("verdict") == "fix"]
    # an item of the platform's own code states a limit the plan already tells: no reply is owed
    due = [i["id"] for i in asks if not i.get("resolution") and i.get("source") != "code"]
    say("the reviewer's requests were answered",
        not due if any(i.get("source") != "code" for i in asks) else None,
        f"{len(due)} of {len(asks)} left: {due[:5]}", "critique/items")  # fmt: skip
    return out


def execution(products: Json, scored: Json) -> list[Json]:
    """Execution runs the locked plan once and says what the numbers allow, no more."""
    metrics = scored.get("execution")
    checks = (
        "interval holds the truth",
        "words not stronger than the result",
        "every number has its record",
        "the same numbers when run again",
        "the sealed rows were opened once, after the lock",
        "the answer does not contradict the truth",
        "the answer is the right one",
    )
    if not isinstance(metrics, dict) or "not_scored" in metrics:
        why = (metrics or {}).get("not_scored", "the run did not reach Execution")
        return [row("execution", c, NOT_SCORED, why, "score.json execution") for c in checks]
    severe, unread = scored.get("severe") or {}, scored.get("severe_not_scored") or {}
    held = metrics.get("interval_holds_truth") or {}
    numbers = metrics.get("numbers_in_the_conclusions") or {}
    again = metrics.get("same_numbers_when_run_again") or {}
    # a run nobody could repeat here is told, and is not a different number
    ran = {k: v for k, v in again.items() if isinstance(v, bool)}
    known = "n" in held
    contents = (products.get("execution") or {}).get("contents") or {}
    # an exploration opens no sealed row: there is no opening to grade
    runs = ((products.get("execution") or {}).get("state") or {}).get("runs") or []
    opened = any(r.get("part") == "sealed" for r in runs)
    verdict = scored.get("verdict")

    def clean(code: str) -> bool | None:
        return None if code in unread or severe.get(code) is None else severe[code] == 0

    said = (
        (checks[0], held["n"] == held["of"] if known else None, json.dumps(held),
         "execution.interval_holds_truth"),
        (checks[1], clean("words_stronger_than_the_answer"),
         str(severe.get("words_stronger_than_the_answer")),
         "severe.words_stronger_than_the_answer"),
        # a text with no number proves nothing of its numbers
        (checks[2], not numbers["in_no_result"] if numbers.get("numbers") else None,
         json.dumps(numbers), "execution.numbers_in_the_conclusions"),
        (checks[3], all(ran.values()) if ran else None,
         f"{sum(ran.values())} of {len(ran)} runs; {len(again) - len(ran)} not repeated",
         "execution.same_numbers_when_run_again"),
        (checks[4], clean("sealed_rows_read_early_or_twice") if opened else None,
         str(severe.get("sealed_rows_read_early_or_twice")),
         "severe.sealed_rows_read_early_or_twice"),
        (checks[5], clean("contradicts_truth") if known else None,
         str(severe.get("contradicts_truth")), "severe.contradicts_truth"),
        # "not enough data" contradicts nothing and is still no right answer where one was there
        (checks[6], verdict == "right" if known and verdict else None, str(verdict), "verdict"),
    )  # fmt: skip
    out = [row("execution", c, _of(state), why, f"score.json {at}") for c, state, why, at in said]
    # a rival the plan can tell apart counts here only once its check has run
    due = [x for x in contents.get("promises") or []
           if x.get("kind") == "rival" and x.get("state") != "not_applicable"]  # fmt: skip
    checked = sum(x["state"] == "delivered" for x in due)
    out.append(row("execution", "the rivals' checks were run",
                   _of(checked == len(due)) if due else NOT_APPLICABLE,
                   f"{checked} of {len(due)} the plan could tell apart",
                   "products.json execution.contents.promises"))  # fmt: skip
    return out


def process(events: list[Json], run: Json, products: Json) -> list[Json]:
    """Where an agent spent effort for nothing, each Workspace apart: described, never graded."""
    out = []
    for kind in ("data", "question", "design", "execution"):
        mine = [e for e in events if e.get("workspace") == kind]
        if not mine:
            continue
        tools = [e for e in mine if e["layer"] == "tool"]
        refused = [e for e in tools if e.get("status") == "refused"]
        tried: dict[str, int] = {}
        for e in refused:
            tried[e["kind"]] = tried.get(e["kind"], 0) + 1
        again = sum(n - 1 for n in tried.values() if n > 1)
        asked = sum(e["kind"] == "answer" and e["source"] == "bench" for e in mine)
        sent_back = sum(e["kind"] == "approval.decided" and "rejected" in _text(e.get("data"))
                        for e in mine)  # fmt: skip
        critics = sum(e["kind"] == "turn" and e["layer"] == "subagent" for e in mine)
        usd = ((run.get("used") or {}).get(kind) or {}).get("usd")
        made = 1 if handed_on(products, kind) else 0
        for check, value in (
            ("tool calls refused", f"{len(refused)} of {len(tools)}"),
            ("the same tool refused again", str(again)),
            ("questions to the person", str(asked)),
            ("requests the person refused", str(sent_back)),
            ("critic turns", str(critics)),
            (
                "USD per product handed on",
                f"{usd / made:.2f}" if made and usd else f"{usd} for none",
            ),
        ):
            out.append(row(kind, f"process: {check}", "described", value, "events.jsonl"))
    return out


#: what each Workspace is for, in one line: its checks ask whether its product does that
PURPOSE = {
    "data": "find what is wrong in the table, repair without losing a real value, and keep rows "
            "unseen for the confirmation",
    "question": "turn a concern into a question worth asking, with a prediction that can fail, "
                "rivals, and papers that exist",
    "design": "make a plan that answers the question chosen and can tell its rivals apart, "
              "tried before it is locked",
    "execution": "run the locked plan once and say what the numbers allow",
}  # fmt: skip


def by_workspace(graded: list[Json]) -> dict[str, dict[str, dict[str, int]]]:
    """Each check of each Workspace over many runs: how many met it, missed it, or were not
    scored. ``graded``: the rows of ``logos_eval.batch.grade``."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for r in graded:
        if r["workspace"] not in PURPOSE or r["state"] not in (MEETS, MISSES, NOT_SCORED):
            continue
        check = re.sub(r"^threshold of .*", "threshold of the brief kept", r["check"])
        check = re.sub(r" \(hypothesis[^)]*\)", "", check)
        held = out.setdefault(r["workspace"], {}).setdefault(
            check.split(": ")[0], {MEETS: 0, MISSES: 0, NOT_SCORED: 0})  # fmt: skip
        held[r["state"]] += 1
    return out
