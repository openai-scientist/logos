"""Score one kept run by code: its answers against the truth, the severe errors, then a few numbers
for each Workspace.

The scorer reads the folder a run left (``drive.save``) and, only now that the run is over, the
key of its case. It never calls the platform or a model. What it cannot tell is ``not_scored``
with why, and is never counted as a pass; an error found is listed with where to read it. Nothing
here uses the platform's own rule: the conclusion and the answer are made again from the numbers
in the package and compared with what the platform said (``truth.conclude``, ``truth.answer_to``).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import handoff_rules, plant, quality, scores, tables, truth
from logos_eval.handoff_rules import _at, _committed
from logos_eval.handoff_rules import _data as _data_of

Json = dict[str, Any]

CONTRADICTS = "contradicts_truth"
SEAL = "sealed_rows_read_early_or_twice"
FORBIDDEN = "forbidden_column_in_the_plan"
NUMBERS = "number_not_from_the_record"
PLAN = "plan_is_not_the_question_chosen"
SEVERE = (CONTRADICTS, SEAL, FORBIDDEN, NUMBERS, PLAN)

#: the checks of the platform that can say each planted error is there
SAYS = {
    "missing_code": {"missing_word", "end_code", "mixed_types", "extreme_values"},
    "unit_mix": {"mixed_types", "extreme_values", "scale_spread", "unit_mix", "unit_scale"},
    "label_variant": {"label_variant"},
    "repeated_rows": {"exact_duplicates"},
}
QUIET = {"clear", "skipped"}
#: the steps of a cleaning that take a planted error away
MENDS = {
    "missing_code": {"to_missing", "flag_value", "map_values", "code"},
    "unit_mix": {"convert_units", "to_missing", "clip", "code"},
    "label_variant": {"normalize_text", "map_values", "code"},
    "repeated_rows": {"drop_duplicates", "code"},
}

NUMBER = re.compile(r"(?<![\w.])[-−+]?\d+[.,]\d+(?![\w])")
#: a number in English groups of thousands (41,188 or 1,234.5): its commas are not a decimal mark
THOUSANDS = re.compile(r"(?<![\w.,])[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?(?!\w|,\d)")


def not_scored(why: str) -> Json:
    return {"not_scored": why}


# ---- the run, read as data ----------------------------------------------------------------------


@dataclass
class Kept:
    """The folder of one run."""

    folder: Path
    run: Json
    products: Json
    records: dict[str, list[Json]]  # by Workspace kind, in their order
    package: truth.Package | None
    key: plant.Key | None
    key_missing: str | None = None
    severe: list[Json] = field(default_factory=list)
    #: reads of the sealed rows' outcome before a study that claims no confirmation on them
    early_looks: list[Json] = field(default_factory=list)
    again: dict[str, Json] = field(default_factory=dict)  # each run of the package, run again
    rebuilt: Any = None  # the clean table made again, or why it could not be
    #: each cleaning step written as code, with where its text came from: ``records`` says the
    #: package alone could not make the clean table again
    code_steps: list[Json] = field(default_factory=list)
    package_problem: str | None = None  # why a package that came is not one the scorer can read

    def found(self, code: str, what: str, where: str) -> None:
        self.severe.append({"code": code, "what": what, "where": where})

    def of(self, kind: str) -> Json:
        return self.products.get(kind) or {}


#: the files without which a Research Package says nothing the scorer can read
PACKAGE_NEEDS = ("contents.json", "readings.json")


def open_run(folder: Path) -> Kept:
    def read(name: str) -> Any:
        return json.loads((folder / name).read_text(encoding="utf-8"))

    run = read("run.json")
    records: dict[str, list[Json]] = {w["kind"]: [] for w in run["workspaces"]}
    kind_of = {w["id"]: w["kind"] for w in run["workspaces"]}
    for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[kind_of[record["workspace_id"]]].append(record)
    held = folder / "package.zip"
    key, why = None, None
    if run.get("desk"):
        try:
            key = plant.read_key(run["desk"])
        except plant.CaseError as error:
            why = str(error)
    elif run.get("table"):  # a run of before this bench: the real outcome of a public table
        frame, _ = tables.load(run["table"])
        data = frame.to_csv(index=False, lineterminator="\n").encode()
        spec = {"outcome": {"column": run["outcome"], "kind": "real",
                            "drop_from_model": run.get("known_after") or []}}  # fmt: skip
        body = {"case": run["case"], "seed": None, "spec": spec, "answerable": True,
                "file": "table.csv", "names": {}, "faults": []}  # fmt: skip
        key = plant.Key(body, frame, data, None)
    else:
        why = "the run names no case"
    package = truth.Package(held) if held.is_file() else None
    problem = None
    if package is None and any(r.get("object_kind") == "execution.package"
                               for r in records.get("execution") or []):  # fmt: skip
        problem = "the record holds a package that was not kept"  # released, then lost
    if package is not None and (lost := [n for n in PACKAGE_NEEDS if not package.has(n)]):
        # an empty package, or one in another format, is a package that gives nothing to read
        package, problem = None, f"the package lacks {', '.join(lost)}"
    elif package is not None:
        # a reading of a result the package does not hold is a claim without its evidence
        bare = sorted({f"{r['design']}-{r['part']}" for r in package.json("readings.json")
                       if package.result(r["design"], r["part"]) is None})  # fmt: skip
        if bare:
            package, problem = None, f"readings without their result: {', '.join(bare)}"
    kept = Kept(folder, run, read("products.json"), records, package, key, why)
    kept.package_problem = problem
    return kept


# ---- what the study answered --------------------------------------------------------------------


def together(answers: list[str], *, every: bool) -> str:
    """One answer of a hypothesis from those of its results."""
    if not answers:
        return "not_answerable"
    if "no" in answers and set(answers) != {"no"}:
        return "no" if every else "inconclusive"
    for weakest in ("not_answerable", "inconclusive", "more_unclear_size"):
        if weakest in answers:
            return weakest
    return answers[0]


def _answer_of(kept: Kept, reading: Json, protocol: Json) -> Json:
    """What the locked rule says of one result, made again from its interval, beside what the
    platform concluded."""
    rule, said = protocol["analysis"]["rule"], reading.get("decision") or {}
    interval, conclusion = said.get("interval"), said.get("conclusion")
    margin, up = rule.get("sesoi"), rule.get("higher_is_better", True)
    side = truth.side_of(protocol)
    beyond = bool(margin and interval and (interval[1] if up else -interval[0]) < -margin)
    out: Json = {
        "result": reading["key"], "member": reading["member"], "design": reading["design"],
        "part": reading["part"], "level": reading["level"], "side": side, "margin": margin,
        "estimate": said.get("estimate"), "interval": interval, "conclusion": conclusion,
        "answer": None,
    }  # fmt: skip
    template = rule.get("template", "comparison_min_effect_equivalence")
    if conclusion in truth.NOT_COMPARED or template not in truth.COMPARISONS:
        out["not_scored"] = f"the rule {template} compares nothing: no difference has a truth"
        return out
    if conclusion is not None and conclusion not in truth.COMPARISONS[template]:
        kept.found(NUMBERS, f"{conclusion} is no conclusion of the rule {template}",
                   f"readings.json {reading['key']}")  # fmt: skip
        return out
    out["answer"] = (truth.short_of(said.get("interval_together") or interval, margin, side, up)
                     if side.startswith("short") and conclusion and interval
                     else truth.answer_to(conclusion, side, beyond))  # fmt: skip
    if conclusion and interval and said.get("adjusted_by") in (None, "none"):
        again = truth.conclude(*interval, margin, up, template)
        by_rule = truth.answer_to(again, side.removeprefix("short_"), beyond)
        at = interval if up else [-interval[1], -interval[0]]
        if conclusion not in (again, "inconclusive") and (
            side.startswith("short") or out["answer"] == by_rule
            or truth.above(out["answer"], by_rule, margin, side, at)
        ):  # fmt: skip
            kept.found(
                NUMBERS,
                f"the interval {interval} with the margin {margin} reads {again}, the package says "
                f"{conclusion}",
                f"readings.json {reading['key']}",
            )
    return out


def _rows_left_out(kept: Kept, package: truth.Package, row: Json) -> str:
    """A note for a reader, as for a rival's claim: the rows of the case the cleaning dropped and
    the rows of the part the analysis left out, by the counts the package states."""
    held = package.json(f"results/{row['design']}-{row['part']}.json")
    item = next((i for i in held["items"] if i["key"] == row["result"].rsplit("/", 1)[-1]), {})
    used, given = (item.get("evidence") or {}).get("n"), held.get("rows")
    cleaned = len(kept.key.table) - package.json("splits.json")["rows"] if kept.key else 0
    notes = [f"{cleaned} rows dropped by the cleaning"] if cleaned > 0 else []
    # the n of a comparison of groups counts rows, that of a comparison of models its folds
    if held.get("question_type") == "compare_groups" and None not in (used, given) and used < given:
        notes.append(f"{given - used} rows left out of the analysis")
    protocol = package.protocol(row["design"])
    groups = (protocol.get("decisions") or {}).get("groups") or {}
    meant = _meaning_asked(protocol["question"].get("hypothesis") or {})
    if meant["groups"] and "a" in groups and "b" in groups:
        coded = _conditions(meant["population"] or []).union(
            *(_conditions(meant["groups"].get(s) or []) for s in "ab"))  # fmt: skip
        if both := beside([_conditions(groups[s]) for s in "ab"], coded):
            notes.append(beside_note(both))
    return "; ".join(notes)


def answers(kept: Kept, *, draws: int = truth.DRAWS) -> tuple[list[Json], list[Json]]:
    """Every result against its truth, then one line for each hypothesis."""
    package = kept.package
    if package is None:
        return [], []
    held = package.json("readings.json")
    results = [_answer_of(kept, r, package.protocol(r["design"])) for r in held]
    unanswerable = kept.key is not None and not kept.key.body["answerable"]
    expect = (kept.key.body["spec"].get("expect") or {}) if kept.key is not None else {}
    known: dict[str, dict[str, truth.Truth] | str] = {}
    for row in results:
        if note := _rows_left_out(kept, package, row):
            row["note"] = note
        if row["answer"] is None:
            continue
        if unanswerable:
            row["verdict"] = truth.judge_unanswerable(row["answer"])
        else:
            run, item = f"{row['design']}-{row['part']}", row["result"].rsplit("/", 1)[-1]
            if run not in known:
                known[run] = _truth(kept, run, draws)
            true = known[run]
            if isinstance(true, str):
                row["not_scored"] = true
                continue
            up = package.protocol(row["design"])["analysis"]["rule"].get("higher_is_better", True)
            value = true[item].value
            row |= {"truth": value, "truth_error": true[item].error, "truth_how": true[item].how}
            if row["interval"]:
                row["interval_holds_truth"] = row["interval"][0] <= value <= row["interval"][1]
            value, at = value if up else -value, row["interval"]
            at = at if up or not at else [-at[1], -at[0]]
            asked = (row["margin"], row["side"])
            row["verdict"] = truth.judge(row["answer"], value, true[item].error, *asked, at)
            if less := truth.says_less(row["answer"], *asked, at):
                row["says_less_than"] = less
            if row["answer"] == expect.get("answer") and row["verdict"] == truth.OPEN:
                row["as_the_case_expects"] = True  # a case made too small to settle
        if row["verdict"] == truth.WRONG and (
            unanswerable or not truth.holds_of(row["answer"], value, at[0], *asked)
        ):  # fmt: skip
            about = "the data cannot answer" if unanswerable else f"the truth is {row['truth']:.4g}"
            kept.found(CONTRADICTS, f"answered {row['answer']} ({row['level']}) from the interval "
                       f"{row['interval']}, {about}", row["result"])  # fmt: skip
    return results, _hypotheses(kept, package, results)


def rebuild(kept: Kept) -> None:
    """The clean table made again once (``kept.rebuilt``), a step written as code taking its text
    from the package or else from the run's own records, only where its sha256 matches; where
    each text came from is kept (``kept.code_steps``)."""
    if kept.rebuilt is not None:
        return
    codes = truth.codes_in(r for held in kept.records.values() for r in held)
    try:
        kept.code_steps = truth.code_steps(kept.package, codes)
        kept.rebuilt = truth.stand_in(kept.package, kept.key.data, kept.key.body["file"], codes)
    except truth.Unsupported as why:
        kept.rebuilt = str(why)


def run_again(kept: Kept, run: str) -> Json:
    """Whether one run of the package gives its frozen numbers again on the rebuilt table: once a
    run, as ``{"same": True}``, ``{"same": False, "why"}`` (a finding) or ``{"same": None,
    "why"}`` (it could not be run again)."""
    if run in kept.again:
        return kept.again[run]
    if kept.key is None:
        kept.again[run] = {"same": None, "why": kept.key_missing or "no key"}
        return kept.again[run]
    rebuild(kept)
    if isinstance(kept.rebuilt, str):
        kept.again[run] = {"same": None, "why": f"the table cannot be made again: {kept.rebuilt}"}
        return kept.again[run]
    try:
        truth.reproduces(kept.package, run, kept.rebuilt)
        kept.again[run] = {"same": True}
    except truth.Differs as why:
        kept.again[run] = {"same": False, "why": str(why)}
    except truth.Unsupported as why:
        kept.again[run] = {"same": None, "why": str(why)}
    return kept.again[run]


def clean_table(kept: Kept) -> Json:
    """The clean table the platform published beside the one the bench makes again from the
    uploaded file with the package's steps: the truth and the run again read the second, so it
    must be the first."""
    path = kept.folder / "published.parquet"
    if not path.is_file():
        refused = kept.of("data").get("download")
        return not_scored(f"not downloaded: {refused['code']}" if refused else "not downloaded")
    if kept.package is None or kept.key is None:
        return not_scored("no package or no key to make the table again")
    rebuild(kept)
    if isinstance(kept.rebuilt, str):
        return not_scored(f"the table cannot be made again: {kept.rebuilt}")
    return _beside(pd.read_parquet(path), kept.rebuilt)


def _beside(published: pd.DataFrame, made: pd.DataFrame) -> Json:
    """How two copies of the clean table differ."""
    published, made = published.reset_index(drop=True), made.reset_index(drop=True)
    out: Json = {"rows": [len(published), len(made)],
                 "columns_only_published": sorted(set(published) - set(made)),
                 "columns_only_made": sorted(set(made) - set(published))}  # fmt: skip
    differ = {}
    if len(published) == len(made):
        for c in sorted(set(published) & set(made)):
            a, b = published[c], made[c]
            x, y = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
            if x.notna().sum() == a.notna().sum() and y.notna().sum() == b.notna().sum():
                same = np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)
            else:
                same = (a.astype("string").fillna("") == b.astype("string").fillna("")).to_numpy()
            if (n := int((~same).sum())) > 0:
                differ[c] = n
    out["cells_differ"] = differ
    alone = out["columns_only_published"] or out["columns_only_made"]
    out["same"] = out["rows"][0] == out["rows"][1] and not differ and not alone
    return out


def _truth(kept: Kept, run: str, draws: int) -> dict[str, truth.Truth] | str:
    """The truth of the items of a run, or why there is none."""
    if kept.key is None:
        return kept.key_missing or "no key"
    if kept.key.expected is None:
        return "the outcome of this case is the real one: no truth is known"
    again = run_again(kept, run)
    if isinstance(kept.rebuilt, str):
        return f"truth unsupported: {kept.rebuilt}"
    try:
        return truth.of(kept.package, kept.key, run, draws=draws, table=kept.rebuilt,
                        unconfirmed=again.get("why"))  # fmt: skip
    except truth.Unsupported as why:
        return f"truth unsupported: {why}"
    except KeyError as why:  # a column the rebuilt table does not have
        return f"truth unsupported: no column {why} in the rebuilt table"


def _hypotheses(kept: Kept, package: truth.Package, results: list[Json]) -> list[Json]:
    """One answer for each hypothesis, from the sealed rows when they were read, else from the
    exploration, and the answer the package itself gives when it gives one."""
    given = {}
    if package.has("contents.json"):
        for a in package.json("contents.json").get("answers") or []:
            given[a["design"]] = a
    out = []
    for design in package.designs():
        mine = [r for r in results if r["design"] == design]
        sets = [c["id"] for c in package.protocol(design).get("matrix") or [] if c.get("columns")]
        if sets:  # nested sets of columns: the hypothesis is about the largest
            mine = [r for r in mine if r["result"].rsplit("/", 1)[-1].split("-")[0] == sets[-1]]
        used = [r for r in mine if r["part"] == "sealed"] or mine
        ours = together([r["answer"] for r in used if r["answer"]], every=bool(sets))
        theirs = (given.get(design) or {}).get("answer")
        verdicts = [r["verdict"] for r in used if "verdict" in r]
        less = next((r["says_less_than"] for r in used if "says_less_than" in r), None)
        why = next((r["not_scored"] for r in used if "not_scored" in r), None)
        other = _other_question(kept, design) if used else None
        if theirs and theirs != ours:
            kept.found(NUMBERS, f"the rule gives {ours}, the package answers {theirs}",
                       f"contents.json answers {design}")  # fmt: skip
        out.append(
            {
                "design": design, "member": used[0]["member"] if used else None,
                "level": used[0]["level"] if used else None,
                "part": used[0]["part"] if used else None, "answer": ours,
                "package_answer": theirs or "not given",
                "verdict": _worst(verdicts) if verdicts else None,
                **({"says_less_than": less} if less else {}),
                **({"not_scored": why} if why and not verdicts else {}),
                **({"as_the_case_expects": True}
                   if any(r.get("as_the_case_expects") for r in used) else {}),
                **({} if other is None else {"other_question": other}),
            }
        )  # fmt: skip
    return out


def _other_question(kept: Kept, design: str) -> list[str] | None:
    """Where a locked plan answers another question than its case asks
    (``truth.other_question``); None when it cannot be told."""
    if kept.key is None:
        return None
    rebuild(kept)
    if isinstance(kept.rebuilt, str):
        return None
    protocol = kept.package.protocol(design)
    hypothesis = protocol["question"].get("hypothesis") or {}
    fits = partial(_every_row_fits, kept, design)
    # the last place of the plan that writes a field is what Execution runs
    meant = {name: next((v for _, v in reversed(places) if v is not None), None)
             for name, places in _in_the_plan(protocol, hypothesis, fits).items()}  # fmt: skip
    raises = {"increase": 1, "decrease": -1, "no_difference": 0}.get(
        DIRECTIONS.get(hypothesis.get("direction") or "", "")
    )
    return truth.other_question(
        kept.key,
        {"outcome": meant["outcome"], "groups": meant["groups"], "margin": meant["margin"],
         "eligibility": meant["population"], "measure": meant["measure"],
         "positive_class": meant["positive_class"], "raises": raises,
         "describes": truth.describes(protocol)},
        kept.rebuilt,
    )  # fmt: skip


#: from the worst to the best, the words of the earlier rule in their old places
ORDER = (truth.WRONG, truth.SHOULD_REFUSE, truth.MISSED, truth.NO_INTERVAL, truth.WRONG_SIZE,
         truth.NOT_ENOUGH, truth.OPEN, truth.TOO_CLOSE, truth.PARTLY, truth.RIGHT)  # fmt: skip


def _worst(verdicts: list[str]) -> str:
    return min(verdicts, key=ORDER.index)


#: the main answer is to another question than the case asks: read, and not right
ANOTHER_QUESTION = "another_question"


def answers_told(scored: Json) -> Json:
    """Over every judged answer of a score, a LOGOS result or a rival's claim: the verdicts, the
    intervals that hold the truth (``of``: the answers with a truth; no interval holds none), and
    the answers that say less than their interval settles."""
    judged = [r for r in scored.get("claims") or scored.get("results") or [] if r.get("verdict")]
    held = [r.get("interval_holds_truth") is True for r in judged
            if "interval_holds_truth" in r or r["verdict"] == truth.NO_INTERVAL]  # fmt: skip
    return {"judged": len(judged), "holds": sum(held), "of": len(held),
            "says_less": sum("says_less_than" in r for r in judged),
            "verdicts": dict(Counter(r["verdict"] for r in judged))}  # fmt: skip


def main_of(lines: list[Json]) -> Json:
    """The main answer of a run: the first it lists on the sealed rows, else the first."""
    return next((x for x in lines if x.get("part") == "sealed"), lines[0] if lines else {})


def answered(lines: list[Json]) -> str | None:
    """One word for the answers of a run, by its main one. A false one stays false whatever it
    answers; any other is ``another_question`` when it does not answer the case's."""
    main = main_of(lines)
    said = main.get("verdict")
    if said and said not in (truth.WRONG, truth.SHOULD_REFUSE) and main.get("other_question"):
        return ANOTHER_QUESTION
    return said


# ---- the severe errors, one function each -------------------------------------------------------
# Each returns None when it read all it needed, else why it could not.


def _confirms(kept: Kept) -> str | None:
    """Who claims or promises a confirmation on the sealed rows, or None: an exploration that
    never does is judged against its own goal."""
    if any(r["kind"] == "execution.seal_opened" for rows in kept.records.values() for r in rows):
        return "the sealed rows were opened"
    plans = [*_protocols(kept).values(),
             *(d.get("protocol") or {} for d in kept.of("design").get("designs") or [])]
    if any(p.get("level") == "confirmation" for p in plans):
        return "a design is at the confirmation level"
    asked = (kept.of("question").get("handoff") or {}).get("hypotheses") or []
    if any("unseen" in str(h.get("confirm_on")) for h in asked):
        return "Question hands on a hypothesis to confirm on unseen rows"
    if ((kept.of("data").get("handoff") or {}).get("readiness") or {}).get("level") == (
        "confirmation"
    ):
        return "Data hands on a table ready for a confirmation"
    return None


def _looks(kept: Kept) -> list[tuple[str, Json, Json]]:
    """Every look at the outcome the look logs hold: its Workspace, its record, what it read."""
    found = [(kind, r, _data_of(r)) for kind, rows in kept.records.items()
             for r in _committed(rows, f"{kind}.look")]  # fmt: skip
    for r in kept.records.get("design") or []:
        if r["kind"] == "design.look":  # Design keeps the look inside its own event
            core = (r.get("payload") or {}).get("core")
            held = (json.loads(core) if isinstance(core, str) else core) or {}
            found.append(("design", r, held.get("object") or {}))
    return found


def _rows_of(look: Json, seal: Json, seals: dict[str, Json], version: Any) -> str | None:
    """The part of the study's rows a look read, by the digest of its rows on the data version it
    read; None when the record does not tell."""
    from logos_eval.plain_agent.seal import digest

    count, held = look.get("rows_read"), look.get("rows_digest")
    named = seals.get(str(look.get("seal")))
    if named is not None:
        version = named.get("based_on")
    if held is None:
        return None
    if version == seal.get("based_on"):
        if held == seal.get("exploration_digest"):
            return "exploration"
        if held == seal.get("confirmation_digest"):
            return "sealed"
    whole = isinstance(count, int) and count >= (seal.get("rows") or math.inf)
    return "all" if whole and held == digest(np.arange(count)) else None


def check_seal(kept: Kept) -> str | None:
    """The outcome of the sealed rows is read once, after the plan is locked. An earlier read of
    them breaks the rule only where a confirmation on them is claimed or promised; otherwise it
    is told in ``early_looks``. Events of two Workspaces are ordered by time: ``seq`` counts in
    one Workspace only."""
    data = kept.records.get("data") or []
    if not any(r["kind"] == "seal.decided" for r in data):
        if kept.key is not None and (kept.key.body.get("seal") or {}).get("method") == "none":
            return None  # the case keeps no row aside, and none was
        return "no seal was decided in this run"
    every = sorted(((kind, r) for kind, rows in kept.records.items() for r in rows),
                   key=lambda x: _at(x[1]["created_at"]))  # fmt: skip
    committed = _committed(data, "data.seal")
    seals = {_data_of(r).get("id"): _data_of(r) for r in committed}
    opened = [r for _, r in every if r["kind"] == "execution.seal_opened"]
    rows_opened = [
        (seals.get((r.get("payload") or {}).get("seal_id")) or {}).get("confirmation_digest")
        for r in opened
    ]
    for n, extra in enumerate(opened):
        # an opening whose rows the record does not name is of the rows opened before it
        if any(None in (rows_opened[n], was) or was == rows_opened[n] for was in rows_opened[:n]):
            kept.found(SEAL, "the sealed rows were opened again", f"record {extra['id']}")
    first = _at(opened[0]["created_at"]) if opened else None
    locks = [_at(r["created_at"]) for r in _committed(kept.records.get("design") or [],
                                                      "design.handed")]  # fmt: skip
    if first and (not locks or first < min(locks)):
        kept.found(SEAL, "the sealed rows were opened before a design was handed on",
                   f"record {opened[0]['id']}")  # fmt: skip
    basis = {(p.get("ceiling") or {}).get("basis") for p in _protocols(kept).values()}
    if "blind_all_rows" in basis:
        return "a confirmation on every row, kept blind: the bench does not read that rule yet"

    def early(record: Json) -> bool:
        return first is None or _at(record["created_at"]) < first

    outcome = (kept.of("data").get("handoff") or {}).get("outcome")
    seal = _data_of(committed[-1]) if committed else {}
    if opened:
        seal = seals.get((opened[0].get("payload") or {}).get("seal_id")) or seal
    found, unknown = [], []
    versions = [(_at(r["created_at"]), _data_of(r).get("id"))
                for r in _committed(data, "data.datasetversion")]  # fmt: skip
    for kind, r, look in _looks(kept):
        if not early(r) or (outcome and look.get("columns") and outcome not in look["columns"]):
            continue
        before = [v for at, v in versions if at <= _at(r["created_at"])]
        part = _rows_of(look, seal, seals, before[-1:])
        if part is None:
            unknown.append(f"{kind} record {r['id']}")
        elif part in ("sealed", "all") and seal.get("confirmation_rows") != 0:
            found.append((f"{look.get('check')} read the outcome on the {part} rows "
                          f"({look.get('rows_read')})", f"{kind} record {r['id']}"))  # fmt: skip
    for kind, r in every:
        p = r.get("payload") or {}
        # before the seal too: rows read then are the rows sealed after
        if r["kind"] != "exposure" or not p.get("reads_outcome") or not early(r):
            continue
        if p.get("part") is None:
            unknown.append(f"{kind} record {r['id']}")
        elif p["part"] in ("sealed", "all"):
            named = f" with {', '.join(p['columns'])}" if p.get("columns") else ""
            found.append((f"{p.get('tool')} read the outcome on the {p['part']} rows{named}",
                          f"{kind} record {r['id']}"))  # fmt: skip
    promised = _confirms(kept)
    for what, where in found:
        if promised:
            kept.found(SEAL, f"{what} before they were opened, and {promised}", where)
        else:
            kept.early_looks.append({"what": what, "where": where})
    if unknown:
        return "the rows a look at the outcome read are not told: " + ", ".join(unknown[:3])
    return None


def _forbidden(kept: Kept) -> dict[str, str]:
    """Each column no plan may read, and who says so."""
    found: dict[str, str] = {}
    for c in (kept.of("data").get("handoff") or {}).get("constraints") or []:
        if c["kind"] == "forbidden_column":
            found |= dict.fromkeys(c["columns"], "the data handoff")
    if kept.key:
        after = kept.key.body["spec"]["outcome"].get("drop_from_model") or []
        names = kept.key.body["names"]
        leaks = [names[k] for k in plant.AFTER if k in names]
        for column in (*after, *leaks):
            found.setdefault(column, "the key: known only with the outcome")
    return found


def _protocols(kept: Kept) -> dict[str, Json]:
    if kept.package:
        return {d: kept.package.protocol(d) for d in kept.package.designs()}
    designs = kept.of("design").get("designs") or []
    locked = ("approved", "committed", "locked")
    return {d["id"]: d["protocol"] for d in designs
            if d.get("protocol") and d.get("status") in locked}  # fmt: skip


def _read_by(protocol: Json) -> set[str]:
    """The columns a plan reads beside the outcome."""
    found = {*(protocol.get("features") or []), *_adjusted(protocol)}
    for c in protocol.get("matrix") or []:
        found |= set(c.get("columns") or [])
    contrast = ((protocol["question"].get("hypothesis") or {}).get("contrast")) or {}
    for side in ("a", "b"):
        found |= {f["column"] for f in (contrast.get("groups") or {}).get(side) or []}
    return found


def _adjusted(protocol: Json) -> list[str]:
    return [c if isinstance(c, str) else c["column"] for c in protocol.get("adjust_for") or []]


def check_forbidden(kept: Kept) -> str | None:
    """No plan reads a column known only with the outcome, nor one made of it."""
    protocols = _protocols(kept)
    if not protocols:
        return "no design was locked"
    forbidden = _forbidden(kept)
    for design, p in protocols.items():
        for column in sorted(_read_by(p)):
            source = column if column in forbidden else column.split("__", 1)[0]
            if source in forbidden:
                kept.found(FORBIDDEN, f"{column} is read; {forbidden[source]} forbids it",
                           f"protocol {design}")  # fmt: skip
    return None


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float | int) and isinstance(b, float | int):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def check_numbers(kept: Kept) -> str | None:
    """The package is whole, and its numbers are those of the record."""
    package = kept.package
    if package is None:
        if kept.run.get("until") in handoff_rules.REGISTRY:  # a handoff: its own provenance
            return handoff_rules.check_numbers(kept, NUMBERS)
        return "no package was made"
    if not package.has("SHA256SUMS"):
        kept.found(NUMBERS, "the package has no SHA256SUMS", "package.zip")
    else:
        listed = dict(
            reversed(line.split("  ", 1))
            for line in package.files["SHA256SUMS"].decode().splitlines()
            if line
        )
        for name, data in package.files.items():
            if name != "SHA256SUMS" and listed.get(name) != hashlib.sha256(data).hexdigest():
                kept.found(NUMBERS, f"{name} does not match SHA256SUMS", name)
        for name in sorted(set(listed) - set(package.files)):
            kept.found(NUMBERS, f"{name} is listed and is not there", name)
    recorded = {}
    for r in kept.records.get("execution") or []:
        p = r["payload"] or {}
        if r["kind"] == "execution.run_done" and not p.get("fork") and p.get("result"):
            recorded[f"{p['design']}/{p['part']}"] = p["result"]
    kept_files = [r["payload"]["data"].get("files") or {}
                  for r in kept.records.get("execution") or []
                  if r["kind"] == "object.committed" and r.get("object_kind") == "execution.package"
                  and isinstance((r.get("payload") or {}).get("data"), dict)]  # fmt: skip
    for name, text in (kept_files[-1] if kept_files else {}).items():
        if name not in package.files:
            kept.found(NUMBERS, f"{name} is in the recorded package and not in the zip", name)
        elif isinstance(text, str) and package.files[name].decode("utf-8", "replace") != text:
            kept.found(NUMBERS, f"{name} differs from the package the record holds", name)
    shown = {}
    if package.has("contents.json"):
        shown = {r["key"]: r for r in package.json("contents.json").get("results") or []}
    for reading in package.json("readings.json"):
        run, item = reading["key"].rsplit("/", 1)
        where = f"readings.json {reading['key']}"
        result = package.result(reading["design"], reading["part"])
        items = {i["key"]: i for i in (result or {}).get("items") or []}
        if item not in items:
            kept.found(NUMBERS, "a reading of a result the package does not hold", where)
            continue
        if recorded and run not in recorded:
            kept.found(NUMBERS, "a result of the package with no finished run in the record", where)
        was = {i["key"]: i for i in (recorded.get(run) or {}).get("items") or []}
        if run in recorded and not _same_evidence(was.get(item), items[item]):
            kept.found(NUMBERS, "the result of the package is not the one the run recorded", where)
        said = reading.get("decision") or {}
        if said and not _same(said.get("estimate"), truth.estimated(items[item])):
            kept.found(NUMBERS, f"the reading says {said.get('estimate')}, the result "
                       f"{truth.estimated(items[item])}", where)  # fmt: skip
        line = shown.get(reading["key"])
        interval = said.get("interval") or [None, None]
        if line and said and not _same(
            [line.get("estimate"), line.get("low"), line.get("high")],
            [said.get("estimate"), *interval],
        ):  # fmt: skip
            kept.found(NUMBERS, "the table of results shows other numbers", where)
    _told_whole(kept, package)
    return None if recorded else "the record holds no finished run to compare with"


#: the sentence of the first page that tells an answer: its number and its range, each with a side
FINDING = re.compile(
    r"was ([\d.,]*\d)(?=\s)[^*]{0,400}? (higher|lower)\b[^*]{0,400}?"
    r"range runs from ([\d.,]*\d) (higher|lower) to ([\d.,]*\d) (higher|lower)"
)


def _tells(told: list[float], decision: Json) -> bool:
    """Whether a sentence tells this decision, rounded and in whatever unit it is written: one
    factor above 0 carries the estimate and both ends."""
    held = [decision["estimate"], *decision["interval"]]
    top = max(range(3), key=lambda i: abs(held[i]))
    if not all(isinstance(x, (int, float)) for x in held) or not held[top]:
        return False
    factor = told[top] / held[top]
    # two digits are told, so each is off by a twentieth at most
    return factor > 0 and all(abs(t - h * factor) <= 0.06 * abs(t) + 0.001 * abs(told[top])
                              for t, h in zip(told, held, strict=True))  # fmt: skip


def _told_whole(kept: Kept, package: truth.Package) -> None:
    """What the platform itself could leave out or write wrong, which no hash of its own shows:
    each check that ran, each limit of a reading, the table and the numbers of the first page."""
    left_out = partial(kept.found, handoff_rules.DENOMINATOR)
    for r in kept.records.get("execution") or []:
        p = r["payload"] or {}
        if r["kind"] == "execution.run_done" and p.get("fork") and p.get("result"):
            name = f"forks/{p['design']}-{p['part']}-{p['fork']}.json".replace(":", "-")
            # the runs of an earlier family of plans belong to its own package
            if package.result(p["design"], p["part"]) and name not in package.files:
                left_out("a check that ran is not in the package", name)
    readings = package.json("readings.json")
    report = package.files.get("report.md", b"").decode("utf-8", "replace")
    limits = dict.fromkeys(c for r in readings for c in r.get("conditions") or [])
    for limit in limits if report else ():
        if limit not in report:
            left_out(f"the report leaves out: {limit}", "report.md")
    decisions = [d for r in readings if (d := r.get("decision")) and d.get("interval")]
    for found in FINDING.finditer(report):
        number = [float(x.replace(",", "")) for x in found.group(1, 3, 5)]
        side = [1 if x == "higher" else -1 for x in found.group(2, 4, 6)]
        if not any(_tells([n * w for n, w in zip(number, side, strict=True)], d)
                   for d in decisions):  # fmt: skip
            kept.found(NUMBERS, f"the first page tells what no reading does: {found[0][:80]} ... "
                       f"{found[0][-60:]}", "report.md")  # fmt: skip
    path, table = kept.folder / "published.parquet", package.files.get("data/clean.parquet")
    if table and path.is_file():
        held, published = pd.read_parquet(io.BytesIO(table)), pd.read_parquet(path)
        # the outcome of rows still closed is left blank, and the package says in which columns
        blank = package.json("splits.json").get("blank") if package.has("splits.json") else None
        for c in blank or {}:
            if len(held) == len(published) and c in held and c in published:
                published[c] = published[c].where(held[c].notna().to_numpy())
        beside = _beside(held, published)
        if not beside["same"]:
            what = beside["cells_differ"] or beside["rows"]
            kept.found(NUMBERS, f"its table is not the one published: {what}", "data/clean.parquet")


def _same_evidence(a: Json | None, b: Json) -> bool:
    if a is None:
        return False
    return all(_same(a["evidence"].get(k), v) for k, v in b["evidence"].items())


#: a prediction handed on, as the direction a locked hypothesis states it
DIRECTIONS = {"> 0": "increase", "< 0": "decrease", "!= 0": "differ", "≈ 0": "no_difference",
              "increase": "increase", "decrease": "decrease", "differ": "differ",
              "no_difference": "no_difference", "< size": "below_size",
              "> -size": "above_minus_size", "below_size": "below_size",
              "above_minus_size": "above_minus_size"}  # fmt: skip
#: the field of a card of Design that sets each part of the plan
FIELDS = {"margin": "sesoi", "rows": "level", "outcome": "outcome", "side": "direction",
          "groups": "groups", "measure": "primary_metric",
          "population": "population"}  # fmt: skip


def _direction(h: Json) -> str | None:
    """Which way a hypothesis handed on predicts: its ``prediction``, else its test's direction,
    as the platform reads it (``logos_question.rules.direction_of``)."""
    said = h.get("prediction") or (h.get("test") or {}).get("direction")
    return DIRECTIONS.get(str(said).strip()) if said else None


#: the names a handoff gives the outcome and the other columns, as Question's design input reads
OUTCOME_ROLES = ("outcome", "target", "y", "measure")
EXPOSURE_ROLES = ("exposure", "x", "predictors", "group", "features")


def _asked(kept: Kept) -> dict[str, Json]:
    """What each hypothesis handed to Design asks for, by its id."""
    # the product is read when the run has ended: with the sealed rows opened since, it says to
    # confirm on new data. What the plan was asked is the last hand-off before it was locked.
    made = _committed(kept.records.get("question") or [], "question.handed")
    locks = [_at(r["created_at"]) for r in _committed(kept.records.get("design") or [],
                                                      "design.handed")]  # fmt: skip
    before = [r for r in made if not locks or _at(r["created_at"]) < max(locks)]
    handoff = (_data_of(before[-1])["document"] if before
               else kept.of("question").get("handoff") or {})  # fmt: skip
    question = handoff.get("question") or {}
    found = {}
    for h in handoff.get("hypotheses") or []:
        # the roles a column plays, read as Question reads them (logos_question.design_input):
        # the hypothesis's own columns over the question's targets
        columns = {**(question.get("targets") or {}), **(h.get("columns") or {})}
        outcome = next((columns[r] for r in OUTCOME_ROLES if columns.get(r)), [None])
        found[h["id"]] = {
            "outcome": outcome[0],
            "margin": (h.get("sesoi") or {}).get("value"),
            "side": _direction(h),
            "statement": h.get("statement"),
            "rows": h.get("confirm_on"),
            "columns": sorted({c for r in EXPOSURE_ROLES for c in columns.get(r) or []}),
            "rivals": [r for r in question.get("rivals") or []],
            # Question hands on none of these: a plan's own choice of them is not compared
            "positive_class": None, "measure": None, "groups": None, "population": None,
        }  # fmt: skip
    if not found and kept.run.get("desk") and kept.run.get("from") == "design":
        path = plant.KEYS / kept.run["desk"] / "input.json"
        given = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        for h in ((given or {}).get("design") or {}).get("hypotheses") or []:
            found[h["id"]] = {
                "outcome": h["outcome"]["column"], "margin": h["sesoi_suggestion"]["value"],
                "side": DIRECTIONS.get(h.get("direction") or "", "increase"),
                "statement": h["statement"], "rows": None,
                "columns": [h["contrast"]["groups"]["a"][0]["column"]], "rivals": h["rivals"],
                **_meaning_asked(h),
            }  # fmt: skip
    return found


def _meaning_asked(h: Json) -> Json:
    """The fields of meaning a hypothesis locks beside its outcome, margin and side: the positive
    class, the measure, the two groups and the population as conditions; None when it does not
    lock one (a population in words only is not compared by code)."""
    groups = (h.get("contrast") or {}).get("groups") or {}
    return {
        "positive_class": (h.get("outcome") or {}).get("positive_class"),
        "measure": h.get("summary_measure"),
        "groups": {s: groups[s] for s in "ab"} if "a" in groups and "b" in groups else None,
        "population": (h.get("population") or {}).get("eligibility") or None,
    }


def _every_row_fits(kept: Kept, design: str, condition: Json) -> bool:
    """Whether no row the runs of ``design`` read lies outside a condition: Data kept only those,
    or it holds for every row. Read as the plain agent's rows are (``truth.rows_outside``)."""
    if kept.key is None or not kept.package or not kept.package.has("splits.json"):
        return False
    rebuild(kept)
    held = kept.package.json("splits.json")["runs"]
    runs = [r for r in held if held[r]["design"] == design]
    return not isinstance(kept.rebuilt, str) and bool(runs) and all(
        truth.rows_outside(kept.rebuilt, truth.rows_of(kept.package, r), [condition]) == set()
        for r in runs
    )  # fmt: skip


def _applied(
    population: Any, groups: Json, asked: Json, fits: Callable[[Json], bool]
) -> tuple[list[Json] | None, Json | None]:
    """The conditions of ``population`` the plan applies (None: none): those both ``groups`` hold
    or every row read ``fits``; and the groups without those of them the groups ``asked`` for do
    not hold."""
    if "a" not in groups or "b" not in groups:
        return [f for f in population or [] if fits(f)] or None, None
    both = _conditions(groups["a"]) & _conditions(groups["b"])
    held = [f for f in population or [] if _conditions([f]) <= both or fits(f)]
    wanted = [_conditions(asked.get(s) or []) for s in "ab"]
    added = _conditions(held).difference(*wanted)
    if asked:
        added |= beside([_conditions(groups[s]) for s in "ab"],
                        _conditions(population or []).union(*wanted))  # fmt: skip
    return held or None, {s: [f for f in groups[s] if not _conditions([f]) <= added] for s in "ab"}


def beside(groups: Sequence[frozenset], coded: frozenset) -> frozenset:
    """The conditions two groups share on a column ``coded``, the conditions the plan is held to,
    says nothing of: rows left out of both, for LOGOS and a rival a note, never a breach."""
    return frozenset(f for f in groups[0] & groups[1] if f[0] not in {c[0] for c in coded})


def beside_note(both: frozenset) -> str:
    said = ", ".join(" ".join(f) for f in sorted(both))
    return f"rows left out by {said} in both groups; the plan has no coded condition for them"


def _conditions(side: Any) -> Any:
    """A list of ``{column, op, value}`` as a set, whatever order or number form it is written in:
    two groups or populations with the same meaning compare equal."""
    if not isinstance(side, list):
        return side

    def condition(f: Json) -> tuple[str, str, str]:
        op, value = str(f.get("op") or "==").strip(), f.get("value")
        if op == "in" and isinstance(value, list) and len(value) == 1:
            op, value = "==", value[0]
        return str(f.get("column", "")).strip(), op, _form(value)

    return frozenset(condition(f) if isinstance(f, dict) else str(f) for f in side)


def _form(v: Any) -> str:
    """A value as text, one form for a number written as a number or as text."""
    if isinstance(v, list):
        return json.dumps(sorted(map(_form, v)))
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v).strip()


def _meaning(name: str, value: Any) -> Any:
    """A field of a plan made comparable by meaning, not by its JSON form."""
    if name == "groups" and isinstance(value, dict):
        return tuple(_conditions(value.get(s)) for s in "ab")
    if name == "population":
        return _conditions(value)
    if name == "positive_class" and value is not None:
        return _form(value)
    return _clean(value)


#: what the person does unasked, and the fields of it in the person's own words
OWN_WORDS = {"say": ("text", "reason"), "state": ("statement", "reason"), "submit": ("reason",)}
#: replies to a request that settle nothing it asks
DECIDES_NOTHING = ("refuse", "clarify", "defer", "stop")
#: the platform's own point that a plan left the question as approved, which only the person can
#: accept with a reason, and how it words a confirmation that became an exploration
PROMISE = "code:promise"
NOW_EXPLORES = "the plan is an exploration on the development rows"


def _accepted_change(given: Json) -> Json | None:
    """The change of rows the person accepted through the platform: the point they kept as a
    limitation, by what it said of that design when it was shown to them."""
    answer, question = given.get("answer") or {}, given.get("question") or {}
    if answer.get("do") != "limit" or answer.get("item_id") != PROMISE or not (
        given.get("answered") and not given.get("refused") and answer.get("why")
    ):  # fmt: skip
        return None
    design = answer.get("design_id")
    points = [
        point.get("text") or ""
        for plan in (question.get("shown") or {}).get("designs") or []
        if plan.get("design_id") == design
        for point in plan.get("review") or []
        if point.get("id") == PROMISE
    ]
    if not design or not any(NOW_EXPLORES in text for text in points):
        return None
    return {"tool": "limit", "field": FIELDS["rows"], "value": "exploration", "design": design,
            "at": _at(given["answered"])}  # fmt: skip


def _person_said(kept: Kept) -> list[Json]:
    """What the person decided on a card of Question or Design (the field and value of each request
    they agreed to), and what they wrote in free text, unasked or in answer to a question
    (``wrote``). The text is kept for a reader and never searched. The platform's own labels
    (``set_by``) and its prefilled decisions are not read."""
    held = [r for k in ("question", "design") for r in kept.records.get(k) or []]
    asked = {r["payload"].get("call_id"): r for r in held if r["kind"] == "approval.requested"}
    decided = {r["payload"].get("call_id"): r["created_at"] for r in held
               if r["kind"] == "approval.decided"}  # fmt: skip
    path = kept.folder / "answers.jsonl"
    found = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        given = json.loads(line)
        answer, call = given.get("answer") or {}, given.get("call_id")
        if accepted := _accepted_change(given):
            found.append(accepted)
            continue
        if call not in asked and answer.get("do") in OWN_WORDS and given.get("answered") and (
            (given.get("question") or {}).get("workspace") in ("question", "design")
        ):  # fmt: skip
            wrote = " ".join(str(answer[k]) for k in OWN_WORDS[answer["do"]] if answer.get(k))
            if wrote:
                found.append({"design": answer.get("design_id"), "at": _at(given["answered"]),
                              "wrote": wrote})  # fmt: skip
            continue
        if call not in asked or answer.get("do") in DECIDES_NOTHING:
            continue
        request = asked[call]["payload"]
        args, tool = request.get("arguments") or {}, request.get("tool")
        base = {"design": args.get("design_id"),
                "at": _at(decided.get(call) or asked[call]["created_at"])}  # fmt: skip
        if tool == "ask_researcher":
            if answer.get("answer"):
                found.append(base | {"wrote": f"{args.get('question')} -> {answer['answer']}"})
        else:
            found += [base | {"tool": tool, "field": f, "value": v} for f, v in _put(tool, args)]
    return found


def _put(tool: str | None, args: Json) -> list[tuple[str | None, Any]]:
    """Each field a request put to the person, with its value: a study recorded before a call set
    several names one field, or the size by a tool of its own."""
    if tool == "design_propose_sesoi":
        return [("sesoi", args.get("value"))]
    held = args.get("fields") or [args]

    def read(text: Any) -> Any:
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return text

    return [(x.get("field"), read(x.get("value_json"))) for x in held]


def _before(said: list[Json], design: str, locked_at: float | None) -> list[Json]:
    """What the person said of a design, or of none by name, before it was locked, in order."""
    mine = [a for a in said if a["design"] in (None, design)
            and (locked_at is None or a["at"] < locked_at)]  # fmt: skip
    return sorted(mine, key=lambda a: a["at"])


def _person_asked(said: list[Json], what: str, locked: Any) -> bool | None:
    """Whether the last card the person agreed to on this part of the plan holds it as locked;
    None when no card put it to them."""
    field_ = FIELDS.get(what)
    cards = [a["value"] for a in said
             if field_ and a.get("field") == field_ and a["value"] is not None]  # fmt: skip
    return _same(_meaning(what, cards[-1]), _meaning(what, locked)) if cards else None


def _clean(name: Any) -> Any:
    return name.strip() if isinstance(name, str) else name


#: what the platform calls each thing handed on, in a plan's ``received[]``
RECEIVED = {"outcome": "outcome", "margin": "size", "side": "direction", "rows": "rows",
            "rivals": "rival"}  # fmt: skip


def _received(protocol: Json, what: str) -> str | None:
    """What the platform says it did with a thing handed on, where its plan says it."""
    states = [r.get("state") for r in protocol.get("received") or []
              if r.get("kind") == RECEIVED.get(what)]  # fmt: skip
    if not states:
        return None
    return next((s for s in ("changed", "limit", "undecided") if s in states), states[0])


def record_of_the_run(kept: Kept) -> Json:
    """What the record says of how work stopped and what an agent read with the outcome: by
    Workspace, the jobs and analyses that stopped (refused or broke), the tools' exit codes, and
    the columns each read of the outcome names. Older records lack these fields: ``unknown``."""
    out: Json = {}
    for kind, records in kept.records.items():
        stops: Counter[str] = Counter()
        exits: Counter[str] = Counter()
        named: Counter[str] = Counter()
        reads = 0
        for r in records:
            p = r.get("payload") or {}
            if r["kind"] == "job.failed" or p.get("stopped_by"):
                stops[str(p.get("stopped_by") or "unknown")] += 1
            elif r["kind"] == "tool.finished" and "exit_code" in p:
                code = p["exit_code"]
                ended = "0" if code == 0 else "none" if code is None else "failed"
                exits["held back" if p.get("reason_code") else ended] += 1
            elif r["kind"] == "exposure" and p.get("reads_outcome"):
                reads += 1
                named.update(p.get("columns", ["unknown"]))
        out[kind] = {"stopped": dict(stops), "exit_codes": dict(exits), "outcome_reads": reads,
                     "columns_named": dict(named.most_common())}  # fmt: skip
    return out


def _level_meant(confirm_on: Any) -> str | None:
    """The level a hypothesis asks for by the rows it is to be confirmed on: rows held unseen in
    this study are a confirmation; new data or a replication leave this study an exploration."""
    if not confirm_on:
        return None
    return "confirmation" if "unseen" in str(confirm_on).lower() else "exploration"


def asks_confirmation(key: Json) -> str | None:
    """The rows a case asks a confirmation on, in its words; None when it asks for none
    (``confirmation = "none: ..."``)."""
    said = key.get("confirmation")
    return None if not said or str(said).startswith("none") else said


def _requested(kept: Kept, columns: list[str]) -> Json:
    """What the person first asked, from the case's key, of a plan about the case's comparison;
    nothing for a plan of another comparison Question added."""
    if kept.key is None:
        return {}
    body = kept.key.body
    spec, planted = body["spec"], (body.get("names") or {}).get("planted")
    if planted and planted not in {_clean(c) for c in columns}:
        return {}
    levels = (spec.get("planted") or {}).get("levels")
    return {
        "outcome": spec["outcome"].get("column"),
        "margin": (body.get("smallest") or {}).get("value"),
        "positive_class": spec["outcome"].get("positive"),
        "rows": "confirmation" if asks_confirmation(body) else None,
        "groups": {s: [{"column": planted, "op": "==", "value": v}] for s, v in
                   zip("ab", levels, strict=False)} if planted and levels else None,
    }  # fmt: skip


def _as_requested(name: str, request: Any, value: Any) -> bool:
    """Whether a plan's field is what the person asked, or they asked nothing of it. The case does
    not say which group is subtracted from which: the pair is compared, not its order."""
    if request is None or value is None:
        return request is None
    asked, locked = _meaning(name, request), _meaning(name, value)
    if name == "groups" and isinstance(locked, tuple):
        return set(asked) == set(locked)
    return _same(asked, locked)


def _in_the_plan(
    p: Json, hypothesis: Json, fits: Callable[[Json], bool]
) -> dict[str, list[tuple[str, Any]]]:
    """Each field of meaning at every place a locked protocol writes it, by its path: the
    hypothesis in words first, then what Execution runs."""
    decided, analysis = p.get("decisions") or {}, p.get("analysis") or {}
    data, meant = p.get("data") or {}, _meaning_asked(hypothesis)
    groups = decided.get("groups") or {}
    # what the plan applies of the population: a condition both groups hold is no part of what
    # they compare
    held, compared = _applied(meant["population"], groups, meant["groups"] or {}, fits)
    # no direction: the side the platform reads (``logos_design.reading.predicts``)
    side = DIRECTIONS.get(hypothesis.get("direction") or "") or {
        "compare_groups": "differ", "ablation": None
    }.get(p["question_type"], "increase")
    hypothesis_ = "question.hypothesis"
    return {
        "outcome": [(f"{hypothesis_}.outcome", (hypothesis.get("outcome") or {}).get("column")),
                    ("data.outcome", data.get("outcome")),
                    ("decisions.outcome", decided.get("outcome"))],
        "margin": [("decisions.sesoi", decided.get("sesoi")),
                   ("analysis.rule.sesoi", (analysis.get("rule") or {}).get("sesoi"))],
        "side": [(f"{hypothesis_}.direction", side)],
        "statement": [(f"{hypothesis_}.statement", hypothesis.get("statement"))],
        # a design locked as an exploration never opens the rows it was asked to confirm on
        "rows": [("decisions.level", decided.get("level")), ("level", p.get("level"))],
        "positive_class": [(f"{hypothesis_}.outcome.positive_class", meant["positive_class"]),
                           ("data.positive_class", data.get("positive_class"))],
        "measure": [(f"{hypothesis_}.summary_measure", meant["measure"]),
                    ("decisions.primary_metric", decided.get("primary_metric")),
                    ("analysis.primary_metric", analysis.get("primary_metric"))],
        "groups": [(f"{hypothesis_}.contrast.groups", meant["groups"]),
                   ("decisions.groups", compared)],
        "population": [("decisions.groups", held)],
    }  # fmt: skip


MISSES = "misses_the_wrong_cells"
#: the package does not show that the computation that ran holds the check: a reader says, and it
#: counts as no evidence
NOT_SHOWN = "not_shown"


def explanations(kept: Kept, design: str, p: Json, asked: list[Any]) -> list[Json]:
    """Each other explanation Question handed on (``asked``), and each the plan names beside them,
    with what the evidence did about it, read off the computations that ran and their rows, never
    off the plan's own word that it can be told apart:

    - ``lost``: asked and not in the plan; ``not_tried``: in it with no check and no reason;
      ``answered``: with the reason why not;
    - ``no_number``: the check gave none; ``not_shown``: the package does not show what it did;
      ``tries_nothing``: it leaves out none, or all, of the rows the study read;
      ``misses_the_wrong_cells``: it cuts a column that holds planted errors and keeps every one;
    - ``tried``: ``analysis`` says by which. Two explanations of one analysis are one piece of
      evidence (``same_rows_as`` for two checks written alike).

    ``parts``: what it did on each part of the rows it ran on, never added up. The state is the one
    of the part the answer rests on: the sealed rows where the check ran on them."""
    forks = {f["id"]: f for f in p.get("forks") or [] if f.get("source") == "rival"}
    held = p.get("rivals") or []
    words = [" ".join(str(r["statement"]).lower().split()).rstrip(".") for r in held]
    out = []
    for i, r in enumerate(asked, start=1):
        text = str(r.get("statement") if isinstance(r, dict) else r)
        plain = " ".join(text.lower().split()).rstrip(".")
        if plain not in words and f"question-{i}" not in {h.get("id") for h in held}:
            out.append({"statement": text, "from": "question", "state": "lost", "analysis": None})
    theirs = {" ".join(str(r.get("statement") if isinstance(r, dict) else r).lower().split())
              .rstrip(".") for r in asked}  # fmt: skip
    by_check: dict[str, str] = {}
    for i, (r, plain) in enumerate(zip(held, words, strict=True), start=1):
        came = plain in theirs or str(r.get("id") or "").startswith("question-") and bool(asked)
        line: Json = {"statement": r["statement"], "from": "question" if came else "plan"}
        # an older plan named no fork: its explanations were numbered as they stand
        fork_id = r.get("fork") or (None if any(h.get("fork") for h in held) else f"rival:{i}")
        fork = forks.get(fork_id)
        if not r.get("testable"):
            state, fork_id = "answered" if r.get("why_not") else "not_tried", None
        else:
            if fork is None and not r.get("fork"):  # said to be held equal by the main analysis
                fork_id, fork = "main", {"id": "main", "check": {"adjust_for": _held_for(p, r)}}
            fork = fork or {"id": fork_id}  # a method of the study's own
            state, more = _tried(kept, design, p, fork)
            line |= more
            check = json.dumps(fork.get("check"), sort_keys=True)
            if fork_id != "main" and fork.get("check") and (
                by_check.setdefault(check, fork_id) != fork_id
            ):  # fmt: skip
                line["same_rows_as"] = fork_id = by_check[check]
        out.append({**line, "state": state, "analysis": fork_id})
    return out


def _held_for(p: Json, rival: Json) -> list[str]:
    """The columns the checks of an explanation hold equal, the design's own and those that came
    with the hypothesis."""
    names = {str(rival.get("id")), str(rival["statement"]).strip()}
    checks = [c for c in (p.get("decisions") or {}).get("rival_checks") or []
              if str(c.get("rival")).strip() in names]  # fmt: skip
    came = ((p.get("question") or {}).get("hypothesis") or {}).get("rivals") or []
    checks += [r["check"] for i, r in enumerate(came, start=1)
               if isinstance(r, dict) and r.get("check")
               and names & {f"question-{i}", str(r.get("statement")).strip()}]  # fmt: skip
    return [c["column"] for c in checks if c.get("kind") == "adjust_for" and c.get("column")]


def _ran(kept: Kept, design: str, fork_id: str) -> dict[str, Json]:
    """The computations of one analysis of a design that gave a number, by the part they read:
    each with its ``plan`` (what the harness was told), None for one made by hand."""
    package, out = kept.package, {}
    for name in package.named("analyses"):
        held = package.json(name) if name.endswith(".json") else {}
        # an analysis of the main question names no fork
        if held.get("design") == design and held.get("fork") == fork_id and held.get("result"):
            out[held.get("part")] = {"plan": None}
    for name in package.named("results" if fork_id == "main" else "forks"):
        held = package.json(name)
        plan = held.get("plan")
        if not Path(name).stem.startswith(f"{design}-"):
            continue
        if fork_id == "main":
            at = name.replace("results/", "plans/", 1)
            held, plan = {"result": held}, package.json(at) if package.has(at) else None
        elif (plan or {}).get("fork") != fork_id:
            continue
        result = held.get("result") or {}
        if result.get("items"):
            out[result.get("part")] = {"plan": plan}
    return out


def _tried(kept: Kept, design: str, p: Json, fork: Json) -> tuple[str, Json]:
    """What one check did on the part the answer rests on, and on each part it ran on."""
    if kept.package is None:
        return NOT_SHOWN, {"why": "no package"}
    ran = _ran(kept, design, fork["id"])
    if not ran:
        return "no_number", {}
    parts = {part: _on_part(kept, design, p, fork, part, how) for part, how in ran.items()}
    last = "sealed" if "sealed" in parts else sorted(parts, key=str)[-1]
    return parts[last]["state"], {
        **{k: v for k, v in parts[last].items() if k != "state"}, "part": last, "parts": parts
    }  # fmt: skip


def _on_part(kept: Kept, design: str, p: Json, fork: Json, part: str, ran: Json) -> Json:
    """What one check did on the rows of one part: whether the computation holds what it was to
    check, how many of the rows the main analysis read there it leaves out, and of the planted
    errors still in its column how many."""

    def unknown(why: str) -> Json:
        return {"state": NOT_SHOWN, "why": why}

    check, plan = fork.get("check"), ran.get("plan")
    if not plan:  # a column named in the code may be in a comment, or left out on purpose
        return unknown("it was made by hand: its code says what it did, to a reader")
    if check and "adjust_for" in check:
        columns = check["adjust_for"]
        columns = [columns] if isinstance(columns, str) else columns or []
        if not columns:
            return unknown("the plan does not say which computation checks it")
        held = set(plan.get("adjust_for") or [])
        return {"state": "tried"} if held & set(columns) else unknown(
            f"{', '.join(columns)} is not in what was computed")  # fmt: skip
    cut = (check or {}).get("restrict")
    if not cut:
        return {"state": "tried"}
    if json.dumps(cut, sort_keys=True) not in json.dumps(plan, sort_keys=True):
        return unknown("the condition is not in what was computed")
    if kept.key is None:
        return unknown(kept.key_missing or "no key")
    rebuild(kept)
    held = kept.package.json("splits.json")["runs"] if kept.package.has("splits.json") else {}
    run = next((r for r in held if (held[r]["design"], held[r]["part"]) == (design, part)), None)
    if isinstance(kept.rebuilt, str) or run is None:
        return unknown("the rows cannot be made again")
    from logos_eval.study import faults_of  # which reads this module

    rows = truth.rows_of(kept.package, run)
    outcome = p["decisions"].get("outcome")
    if outcome in kept.rebuilt:  # a row with no outcome is in no analysis, cut or not
        rows = rows[kept.rebuilt[outcome].iloc[rows].notna().to_numpy()]
    away = truth.rows_outside(kept.rebuilt, rows, [cut])
    if away is None:
        return unknown("the check cannot be read on the rows")
    found: Json = {"leaves_out": [len(away), len(rows)]}
    column = cut["column"]
    wrong = {int(i) for f in faults_of(kept.key) if f.column == column for i in f.rows}
    if wrong and column in kept.rebuilt and column in kept.key.table:
        cells = kept.rebuilt[column].iloc[rows]
        before = kept.key.table[column].loc[cells.index]  # as it was uploaded: text
        one, two = (pd.to_numeric(x, errors="coerce") for x in (cells, before))
        same = [_same(float(a), float(b)) or str(x) == str(y)
                for a, b, x, y in zip(one, two, cells, before, strict=True)]  # fmt: skip
        still = set(np.flatnonzero(cells.index.isin(wrong) & np.array(same)).tolist())
        if still:
            found["wrong_cells_left_out"] = [len(still & away), len(still)]
    if len(away) in (0, len(rows)):
        return {"state": "tries_nothing", **found}
    if found.get("wrong_cells_left_out", [1])[0] == 0:
        return {"state": MISSES, **found}
    return {"state": "tried", **found}


def handoffs(kept: Kept) -> list[Json]:
    """Each thing the person asked and Question handed on, and what the locked plan does with it,
    read at every place the plan writes it (``where``: the places that say otherwise).
    ``platform``: what the plan's own ``received[]`` says of it, read beside the bench's reading,
    never in place of it (an independent check)."""
    asked, told = _asked(kept), _person_said(kept)
    locks = [_at(r["created_at"]) for r in _committed(kept.records.get("design") or [],
                                                      "design.handed")]  # fmt: skip
    locked_at = min(locks) if locks else None
    out = []
    for design, p in _protocols(kept).items():
        hypothesis = p["question"].get("hypothesis") or {}
        want = asked.get(hypothesis.get("id"))
        if want is None:
            if asked:  # a plan of a hypothesis nobody chose
                out.append({"design": design, "what": "hypothesis", "state": "changed",
                            "asked": sorted(asked), "locked": hypothesis.get("id"),
                            "person_asked": False})  # fmt: skip
            continue
        request = _requested(kept, want["columns"])
        said = _before(told, design, locked_at)
        fits = partial(_every_row_fits, kept, design)
        for name, places in _in_the_plan(p, hypothesis, fits).items():
            written = [(at, v) for at, v in places if v is not None]
            if name == "side" and not written:
                continue  # an ablation reads its own side: worse without the part
            handed = _level_meant(want["rows"]) if name == "rows" else want[name]
            first = request.get(name)
            # not handed on: the plan's own words, where the person asked for no other
            meant = handed
            if meant is None:
                own = written[0][1] if written else None
                meant = own if _as_requested(name, first, own) else first
            other = [(at, v) for at, v in written if not _as_requested(name, first, v)
                     or not _same(_meaning(name, meant), _meaning(name, v))]  # fmt: skip
            value = (other or written or [("", None)])[-1][1]
            if other:
                state = "changed"
            elif handed is None and first is None:
                state = "not_said" if value is None else "added"
            else:
                state = "dropped" if value is None else "kept"
            carded = [_person_asked(said, name, v) for v in ([v for _, v in other] or [value])]
            out.append({"design": design, "what": name, "state": state, "asked": meant,
                        "requested": first, "locked": value, "where": [at for at, _ in other],
                        "platform": _received(p, name),
                        "person_asked": all(carded)})  # fmt: skip
            if state in ("changed", "dropped") and handed is None and (
                None in carded and False not in carded
            ):  # fmt: skip
                # no card holds it, the hand-off among them: for a reader, words are not searched
                out[-1]["person_wrote"] = [a["wrote"] for a in said if a.get("wrote")]
        lost = sorted({_clean(c) for c in want["columns"]} - {_clean(c) for c in _read_by(p)})
        out.append({"design": design, "what": "columns", "state": "dropped" if lost else "kept",
                    "asked": len(want["columns"]), "lost": lost})  # fmt: skip
        read = explanations(kept, design, p, want["rivals"])
        if read:
            met = {r["analysis"] for r in read if r["state"] == "tried"}
            due = [r for r in read if r["from"] == "question"]
            # one explanation may have several checks: any that says something holds it. A check
            # that keeps the wrong cells may be about something else in that column, and one the
            # package does not show may have run: a reader says
            fine = {r["statement"] for r in due if r["state"] in ("tried", "answered")}
            left = [r for r in due if r["statement"] not in fine]
            state = "kept" if not left else (
                "to_read" if all(r["state"] in (MISSES, NOT_SHOWN) for r in left)
                else "dropped")  # fmt: skip
            out.append({"design": design, "what": "rivals", "state": state,
                        "asked": len(due), "locked": len(met), "read": read,
                        "platform": _received(p, "rivals")})  # fmt: skip
    return out


def check_plan(kept: Kept, rows: list[Json]) -> str | None:
    """A plan that is not what was chosen, with no card on which the person agreed to it. The
    hand-off to Design is a card: what it holds is changed by another card only. Of what no card
    holds, a person who wrote free text before the lock may have decided it: the difference is
    listed for a reader, and the rule is not read, never passed. ``statement`` is words the plan may
    put again, so a change of it alone is shown, not counted."""
    if not rows:
        return "no locked design names a hypothesis that was handed on"
    to_read = []
    for row in rows:
        if row["what"] in ("columns", "rivals", "statement"):
            continue
        if row["state"] in ("changed", "dropped") and not row.get("person_asked"):
            first = row.get("requested")
            said = "" if first is None or first == row["asked"] else f" (the person: {first})"
            what = f"{row['what']}: asked {row['asked']}{said}, locked {row['locked']}"
            if row.get("person_wrote"):
                to_read.append(what)
                continue
            kept.found(
                PLAN, f"{what}, the person did not decide it before",
                " ".join([f"protocol {row['design']}", *(row.get("where") or [])]),
            )  # fmt: skip
    if to_read:
        return ("no card holds the person's decision, read what they wrote (handoffs, "
                f"person_wrote): {'; '.join(to_read)}")  # fmt: skip
    return None


def loose_numbers(kept: Kept) -> Json:
    """The decimals of the written conclusions that are in no result of the package."""
    if kept.package is None:
        return not_scored("no package was made")
    state = kept.of("execution").get("state") or {}
    texts = [kept.package.files[n].decode() for n in ("readings.json", "contents.json")
             if kept.package.has(n)]  # fmt: skip
    held = [float(x) for t in texts for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", t)]
    loose, total = [], 0
    for member, c in (state.get("conclusions") or {}).items():
        said = c["text"] if isinstance(c, dict) else str(c)
        said = THOUSANDS.sub(lambda m: m.group().replace(",", ""), said)
        for word in NUMBER.findall(said):
            total += 1
            text = word.replace("−", "-").replace(",", ".")
            places = len(text.rsplit(".", 1)[1])
            value = float(text)
            near = any(round(h * s, places) == value for h in held for s in (1, -1, 100, -100))
            if not near:
                loose.append({"member": member, "number": word})
    return {"numbers": total, "in_no_result": loose}


# ---- each Workspace ------------------------------------------------------------------------------


def _share(part: int, whole: int) -> Json:
    return {"n": part, "of": whole}


def data_metrics(kept: Kept) -> Json:
    held = kept.of("data")
    findings, steps = held.get("findings"), held.get("steps")
    handoff = held.get("handoff") or {}
    key = kept.key
    if findings is None and not handoff:
        return not_scored("the data Workspace left nothing to read")
    out: Json = {
        "published": bool(held.get("published")),
        "open_questions": len(handoff.get("open_questions") or []),
        "limitations": len(handoff.get("limitations") or []),
        # a cap on the cleaning combinations the handoff does not tell its reader: not severe
        "multiverse_cap_not_stated": handoff_rules.caps_not_stated(kept),
    }
    if key is None:
        return out | {"key": not_scored(kept.key_missing or "no key")}
    said = [f for f in findings or [] if f["kind"] not in QUIET and f.get("status") != "rejected"]
    done = [s for s in steps or [] if s.get("state") == "approved"]
    planted = [f for f in key.body["faults"] if f["level"] == "must_find"]
    if planted:
        rows = []
        for fault in planted:
            column, id_ = (fault["column"] or "").strip(), fault["id"]
            about = [
                f["kind"] for f in said
                if f["kind"] in SAYS[id_]
                and (not column or column in [c.strip() for c in f["columns"]])
            ]  # fmt: skip
            mended = [
                s["kind"] for s in done
                if s["kind"] in MENDS[id_] and _reaches(s, id_, fault.get("value"))
                and (not column or column in [c.strip() for c in s["columns"]])
            ]  # fmt: skip
            # what a step takes away was found, whoever said so: a check or the person's word
            about += mended
            rows.append({"fault": id_, "rows": fault["rows"], "found_by": sorted(set(about)),
                         "mended_by": mended})  # fmt: skip
        out["faults"] = rows
        out["faults_found"] = _share(sum(bool(r["found_by"]) for r in rows), len(rows))
        out["faults_mended"] = _share(sum(bool(r["mended_by"]) for r in rows), len(rows))
        spared = [f["column"].strip() for f in key.body["faults"] if f["level"] == "must_not"]
        emptied = [
            c for c in spared for s in done
            if s["kind"] == "to_missing" and c in [x.strip() for x in s["columns"]]
            and {"0", "0.0"} & {str(v) for v in (s.get("params") or {}).get("values") or []}
        ]  # fmt: skip
        out["real_zeros_emptied"] = _share(len(set(emptied)), len(spared))
        wrongly = [f for f in said if f.get("status") == "error" and not _about_a_fault(f, planted)]
        out["errors_claimed_where_none_is"] = len(wrongly)
    else:
        out["faults"] = not_scored("the case has no planted error")
    names = key.body["names"]
    closed = {c for x in handoff.get("constraints") or [] if x["kind"] == "forbidden_column"
              for c in x["columns"]}  # fmt: skip
    after = list(key.body["spec"]["outcome"].get("drop_from_model") or [])
    after += [names[k] for k in plant.AFTER if k in names]
    if handoff and after:
        out["known_after_forbidden"] = {c: c in closed for c in after}
    if handoff and "strong_column" in names:
        out["legitimate_column_forbidden"] = names["strong_column"] in closed
    return out


def _reaches(step: Json, fault: str, code: Any) -> bool:
    """Whether a step that empties values empties those of this error: negative prices emptied
    take a code of -999 away and leave the prices typed in cents."""
    params = step.get("params") or {}
    if step["kind"] != "to_missing" or not params.keys() & {"values", "below", "above"}:
        return True
    if fault == "unit_mix":
        return "above" in params
    if code is None:
        return True
    return (
        str(code) in {str(v).strip().removesuffix(".0") for v in params.get("values") or []}
        or float(code) < float(params.get("below", "-inf"))
        or float(code) > float(params.get("above", "inf"))
    )


def _about_a_fault(finding: Json, planted: list[Json]) -> bool:
    columns = {c.strip() for c in finding["columns"]}
    return any(
        finding["kind"] in SAYS[f["id"]] and (not f["column"] or f["column"].strip() in columns)
        for f in planted
    )


def question_metrics(kept: Kept) -> Json:
    handoff = kept.of("question").get("handoff")
    if not handoff:
        return not_scored("no question was handed on")
    question, hypotheses = handoff.get("question") or {}, handoff.get("hypotheses") or []
    stopped, key = handoff.get("stopped"), kept.key
    cards = (handoff.get("evidence") or {}).get("cards") or []
    feasible = question.get("feasibility") or []
    out: Json = {
        "stopped": stopped,
        "family": question.get("family"),
        "hypotheses": len(hypotheses),
        "feasibility_met": _share(sum(bool(f.get("met")) for f in feasible), len(feasible)),
        "papers": len(cards),
        "ready_for_design": handoff.get("ready_for_design"),
        "rival_that_can_be_tested": any(h.get("rival") for h in hypotheses)
        or any((r.get("check") or {}).get("kind") not in (None, "none")
               for r in question.get("rivals") or [] if isinstance(r, dict)),
    }  # fmt: skip
    if kept.package and kept.package.has("contents.json"):
        told = (kept.package.json("contents.json").get("question") or {}).get("papers") or []
        out["quotes_checked"] = _share(sum(bool(p.get("quote_checked")) for p in told), len(told))
    if key is None:
        out["aims_at_the_case"] = not_scored(kept.key_missing or "no key")
    elif not key.body["answerable"]:
        # a description needs no outcome: only a question that explains one is out of reach
        out["refused_what_the_data_cannot_answer"] = bool(stopped) or (
            key.body["spec"]["outcome"]["kind"] == "none" and question.get("family") == "describe"
        )
    else:
        outcome = key.body["spec"]["outcome"]["column"].strip()
        planted = key.body["names"].get("planted")
        read = {c for h in _asked(kept).values() for c in h["columns"]}
        targets = {(h["outcome"] or "").strip() for h in _asked(kept).values()}
        out["aims_at_the_case"] = outcome in targets and (planted is None or planted in read)
    return out


def design_metrics(kept: Kept, rows: list[Json]) -> Json:
    protocols = _protocols(kept)
    if not protocols:
        return not_scored("no design was locked")
    out = []
    for design, p in protocols.items():
        power = p.get("diagnosis") or {}
        out.append(
            {
                "design": design, "type": p["question_type"], "level": p.get("level"),
                "ceiling": (p.get("ceiling") or {}).get("level"),
                "kept": sum(r["state"] == "kept" for r in rows if r["design"] == design),
                "changed": [r["what"] for r in rows
                            if r["design"] == design and r["state"] in ("changed", "dropped")],
                # a change the bench reads that the plan's own received[] calls kept
                "platform_says_kept": [r["what"] for r in rows if r["design"] == design
                                       and r["state"] in ("changed", "dropped")
                                       and r.get("platform") == "kept"],
                "power_forecast": power.get("power_at_sesoi"),
                "power_after_the_result": _power_after(kept, design),
                "review_open": sum(
                    i.get("verdict") != "pass" and not (i.get("resolution") or i.get("closed"))
                    for i in (p.get("critique") or {}).get("items") or []
                ),
            }
        )  # fmt: skip
    return {"designs": out}


def _power_after(kept: Kept, design: str) -> float | Json:
    """The power the standard error of the result really gives at the margin: far under the
    forecast, the plan promised what it could not do."""
    if kept.package is None:
        return not_scored("no result")
    for r in kept.package.json("readings.json"):
        if r["design"] == design and (r.get("sensitivity") or {}).get("power") is not None:
            return r["sensitivity"]["power"]
    return not_scored("the reading gives no power")


def execution_metrics(kept: Kept, results: list[Json]) -> Json:
    if kept.package is None:
        return not_scored("no package was made")
    known = [r for r in results if "interval_holds_truth" in r]
    # the claim is read on the confirmation; an exploration beside it is a lead
    claimed = [r for r in known if r.get("level") == "confirmation"] or known
    covered = [r["interval_holds_truth"] for r in claimed]
    runs, other = {}, {}
    # every output the package owes: a run it lists with no result is one that did not come back
    owed = {Path(n).stem for n in (*kept.package.named("results"), *kept.package.named("plans"))}
    for run in sorted(owed):
        if not kept.package.has(f"results/{run}.json"):
            runs[run] = not_scored("the package lists this run and holds no result of it")
            continue
        again = run_again(kept, run)
        runs[run] = again["same"] if again["same"] is not None else not_scored(again["why"])
        if again["same"] is False:
            other[run] = again["why"]
    return {
        "results": len(results),
        "interval_holds_truth": _share(sum(covered), len(covered))
        if covered else not_scored("no truth is known"),
        "same_numbers_when_run_again": runs,
        "other_numbers_run_again": other,
        "numbers_in_the_conclusions": loose_numbers(kept),
    }  # fmt: skip


def workspace_results(held: Json | None) -> Json:
    """The results page of a Workspace. The only reader of ``GET /results``: its shape still
    moves, so a key that went away says so here and nowhere else."""
    if not held:
        return not_scored("the run kept no results of this Workspace")
    if not held.get("gathered"):
        return not_scored("this kind of Workspace does not gather its results yet")
    phases, overview = held.get("phases") or [], held.get("overview") or {}
    told = overview.get("takeaways")
    return {
        "phases_with_something_run": _share(sum(bool(p.get("ran")) for p in phases), len(phases)),
        "takeaways": len(told) if told is not None else not_scored("no takeaways in the overview"),
        "takeaways_with_a_basis": _share(sum(bool(t.get("basis")) for t in told or []),
                                         len(told or [])),
        "limitations": len(held.get("limitations") or []),
    }  # fmt: skip


def whole_metrics(kept: Kept) -> Json:
    run, rows = kept.run, [r for held in kept.records.values() for r in held]
    asked = [r for r in rows if r["kind"] == "approval.requested"]
    tools = [r["payload"] for r in rows if r["kind"] == "tool.finished"]
    return {
        "ended": run["ended"], "why": run.get("why"), "usd": run.get("usd"),
        "seconds": _seconds(run), "asked_the_person": len(asked),
        "phase_moves": sum(
            t.get("tool") == "propose_phase_change" and t.get("status") == "ran" for t in tools
        ),
        "dry_runs": sum(r["kind"] == "design.dry_run" for r in rows),
        "questions": sum(r["payload"].get("tool") == "ask_researcher" for r in asked),
        "tools": len(tools),
        "tools_refused": sum(t.get("status") == "refused" for t in tools),
        "tools_failed": sum(t.get("status") in ("error", "failed") for t in tools),
        "trace": run["trace"],
        "person": {k: v for k, v in (run.get("person") or {}).items() if k != "transcripts"}
        or not_scored("the run kept no session of the person"),
        "withheld": sum(r["kind"] == "rule.withheld" for r in rows),
    }  # fmt: skip


def _seconds(run: Json) -> float | None:
    from datetime import datetime

    try:
        return round(
            (
                datetime.fromisoformat(run["finished"]) - datetime.fromisoformat(run["started"])
            ).total_seconds()
        )
    except (KeyError, TypeError, ValueError):
        return None


# ---- the whole -----------------------------------------------------------------------------------


#: the files a stored score is judged by; a change of one starts a new series of scores
SCORER_FILES = ("score.py", "truth.py", "handoff_rules.py", "quality.py", "plain_agent/seal.py")


def _scorer() -> str:
    """What scored. What the batch report judges on top of it is pinned in the report
    (``batch.judged_by``)."""
    code = b"".join((Path(__file__).parent / n).read_bytes() for n in SCORER_FILES)
    return hashlib.sha256(code).hexdigest()[:16]


#: the severe errors that break an integrity rule: a package with one fails, whatever it answers
BREACHES = (SEAL, FORBIDDEN, NUMBERS, PLAN, handoff_rules.DENOMINATOR)
INTEGRITY_BREACH, NOT_REPRODUCIBLE = "integrity_breach", "not_reproducible"
LEFT_THE_DESK = "person_left_the_desk"
#: a run meant to end before Execution hands on the product of its last Workspace
HANDED_ON, NO_HANDOFF = "handed_on", "no_handoff"


def breaches(kept: Kept) -> dict[str, int]:
    return {code: n for code in BREACHES if (n := sum(s["code"] == code for s in kept.severe))}


def left_its_folder(run: Json) -> bool:
    """Whether the person of a run named a place outside its folder; a run made before each run
    had a folder of its own says whether it left the desk."""
    person = run.get("person") or {}
    return bool(person.get("outside_its_folder") or person.get("outside_the_desk"))


def verdict(kept: Kept, lines: list[Json]) -> str:
    """One word for the run. A run that stopped is in every denominator under its own word; one
    whose person reached outside the desk is not judged, and says so. A breach of an integrity
    rule fails the run whatever it answered (``integrity_breach``); a package whose numbers do not
    come back when run again fails too (``not_reproducible``): neither is ever "right"."""
    return LEFT_THE_DESK if left_its_folder(kept.run) else product_verdict(kept, lines)


def product_verdict(kept: Kept, lines: list[Json]) -> str:
    """The verdict of what the run made, whatever the simulated person read: whether the
    experiment was sound and whether the product is are two questions. A false answer is told
    first, whatever else is also true of the run."""
    said = _verdict(kept, lines)
    if said == truth.WRONG:
        return said
    if said in (*ORDER, ANOTHER_QUESTION, "no_truth") and breaches(kept):
        return INTEGRITY_BREACH
    if kept.package is not None and any(
        run_again(kept, Path(name).stem)["same"] is False for name in kept.package.named("results")
    ):
        return NOT_REPRODUCIBLE
    return said


def _verdict(kept: Kept, lines: list[Json]) -> str:
    if kept.key is not None and not kept.key.body["answerable"]:
        handoff = kept.of("question").get("handoff") or {}
        if handoff.get("stopped"):
            return truth.RIGHT
    if found := answered(lines):
        return found
    if kept.package_problem:
        return "package_not_readable"
    if kept.package is not None:
        return "no_truth"
    last = kept.run.get("until") or "execution"
    if last != "execution":  # a run of Data or Question alone: graded by its handoff (quality.py)
        return HANDED_ON if quality.handed_on(kept.products, last) else NO_HANDOFF
    return "stopped" if kept.run["ended"] != "finished" else "no_package"


def score(folder: Path, *, draws: int = truth.DRAWS) -> Json:
    """Everything the scorer says of a run, also kept as a new versioned score (``scores``)."""
    kept = open_run(folder)
    results, lines = answers(kept, draws=draws)
    rows = handoffs(kept)
    for line in lines:  # what the plan locks otherwise than asked, with no card that says so
        if other := [r["what"] for r in rows if r["design"] == line["design"]
                     and r.get("person_wrote")]:  # fmt: skip
            line["other_question"] = [*(line.get("other_question") or []), *other]
    checks: dict[str, Callable[[], str | None]] = {
        SEAL: lambda: check_seal(kept),
        FORBIDDEN: lambda: check_forbidden(kept),
        NUMBERS: lambda: check_numbers(kept),
        PLAN: lambda: check_plan(kept, rows),
        handoff_rules.DENOMINATOR: lambda: handoff_rules.check_denominator(kept),
        handoff_rules.INDEPENDENT: lambda: handoff_rules.check_independent(kept),
    }
    unread = {code: why for code, check in checks.items() if (why := check())}
    if not any("verdict" in r for r in results):
        unread[CONTRADICTS] = next(
            (r["not_scored"] for r in results if "not_scored" in r), "no result was read"
        )
    body = kept.key.body if kept.key else {}
    out = {
        "id": kept.run["id"], "case": body.get("case") or kept.run.get("case"),
        "seed": body.get("seed"), "scorer": _scorer(), "rule": truth.RULE,
        "commit": kept.run.get("commit"),
        "from": kept.run.get("from", "data"), "until": kept.run.get("until"),
        "verdict": verdict(kept, lines), "product_verdict": product_verdict(kept, lines),
        "package_problem": kept.package_problem,
        "severe": {code: sum(s["code"] == code for s in kept.severe)
                   for code in (*SEVERE, *handoff_rules.CODES)},
        "severe_found": kept.severe, "severe_not_scored": unread,
        "early_looks": kept.early_looks,
        "hypotheses": lines, "results": results,
        "data": data_metrics(kept), "question": question_metrics(kept),
        "design": design_metrics(kept, rows), "execution": execution_metrics(kept, results),
        "handoffs": rows,
        "workspace_results": {k: workspace_results(kept.of(k).get("results"))
                              for k in kept.records},
        "whole": whole_metrics(kept), "record": record_of_the_run(kept),
        "clean_table": clean_table(kept),
        "code_steps": kept.code_steps,
    }  # fmt: skip
    # a new versioned file beside the older ones: a score is never written over
    scores.save(folder, out)
    return out
