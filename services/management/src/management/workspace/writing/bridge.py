"""The research package of the Execution Workspace as the inputs of the writing engine.

The writing engine (``stages/writing``) reads three documents: the experiment result package
(``platform.experiment_result/v1``), the research case and the literature (``hypothesis.evidence``).
This module builds the three from the package Execution froze (``contents.json`` with the
results, protocols, splits and checksums beside it), so the engine writes from the four
Workspaces' records without any change of its own.

Nothing is computed here that the package does not hold: every number is copied. Where the
package holds a spread over origins and no interval, the comparison carries no interval and says
so in its note, so no reader takes a spread for a 95% interval. Hypotheses are named H1, H2 in the
order of the family (``logos_execution.layout.labels``); a platform id never reaches the paper.
Each document is validated by the contract the engine itself reads it with."""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from typing import Any

from logos_contract.artifacts.experiment_result import (
    AS_DESCRIBED,
    AS_LOCKED,
    WITHDRAWN,
    ExperimentResultPackage,
    check_result_package,
)
from logos_contract.artifacts.hypothesis import EvidenceArtifact
from logos_contract.artifacts.locked_plans import LockedPlan
from logos_contract.case import ResearchCase
from logos_design.rules import MARGIN_TEMPLATE, comparison, shared_comparison

from management.workspace.record import MARK

Json = dict[str, Any]
SCHEMA = "platform.experiment_result/v1"
DELIVERED = "delivered"
#: how an older hand-on told a reviewer's point nobody had decided
OPEN_PREFIX, OPEN_SUFFIX = "critique: ", " (both sides reproduced; waiting for your decision)"


#: the constant prediction of every run: its config in a result file (``logos_execution.results
#: .FLOOR``), the ED standard's names of the model (``logos_design.fill.CONSTANT``) and the id of
#: its treatment when no design names it as a baseline
FLOOR_CONFIG = "floor"
FLOOR_MODELS = ("constant", "no_skill")
FLOOR_ID = "CONST"


#: How this package's rows were split, in the words its record uses: set from the plan
#: (``_split_words``) before anything is worded. A design validated over origins in time order
#: scores each model on rows after those it learned on, and its sealed part is the later block
#: (C01, I08); folds drawn at random are folds, and a part sealed at random is no later block
#: (I05's random folds were printed as "origins", its random sealed rows as "later rows").
#: Packages are built side by side in worker threads (every study a paper may be written from), so
#: each thread holds the words of its own package, and none is left once the package is built.
class _Words(threading.local):
    def __init__(self) -> None:
        self.held: dict[str, str] = {}

    def __getitem__(self, key: str) -> str:
        return self.held[key]

    def get(self, key: str, other: str) -> str:
        return self.held.get(key, other)


_SPLIT = _Words()
_BY_TIME = {
    "one": "origin",
    "many": "origins",
    "scored": "(each model scored on rows after those it learned on)",
}
_AT_RANDOM = {
    "one": "fold",
    "many": "folds",
    "scored": "(each model scored on rows it was not fitted on)",
}


def _split_words(designs: list[Json], seal: Json) -> int:
    """Set the words of the split from the first design's scheme and the seal's method, and
    return how many times the development rows were scored: its origins, or its folds times
    their repeats."""
    v = designs[0].get("validation") or {}
    timed = bool(v.get("origins")) or str(v.get("scheme") or "").startswith("rolling_origin")
    # ``logos_dataset`` seals a tail of the rows in their order, or a random part
    later = " later" if "order" in str(seal.get("method") or "") else ""
    _SPLIT.held = (_BY_TIME if timed else _AT_RANDOM) | {"later": later}
    # a metric written for the study has its better side in the locked rule, not in the standard
    _SPLIT.held |= {
        f"better {d['metric']}": "higher" if d["rule"].get("higher_is_better", True) else "lower"
        for d in designs
        if d.get("metric") and d.get("rule") and d.get("question_type") != "compare_groups"
    }
    counts = [
        int(x.get("origins") or 0) or int(x.get("folds") or 0) * int(x.get("repeats") or 1) or 1
        for x in ((d.get("validation") or {}) for d in designs)
    ]
    return max(counts or [1])


class BridgeRefused(ValueError):
    """The package cannot be handed to the writing engine: what is missing, in plain words."""


def _short(text: Any, limit: int = 600) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _n(count: Any) -> str:
    """A count of rows as the paper prints one: 2,947, never 2947 beside 2,947."""
    return f"{int(count):,}"


def _model_id(model: str) -> str:
    """A treatment's id from its model: ``logistic_regression`` -> ``LR``."""
    words = [w for w in re.split(r"[_\s]+", model) if w]
    return "".join(w[0].upper() for w in words) or "M"


def _free_id(name: str, taken: Json) -> str:
    """A short id for a group of rows, one no other treatment has."""
    base = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")[:24] or "G"
    return next(x for i in range(1, 99) if (x := base if i == 1 else f"{base}-{i}") not in taken)


def _arm_id(arm: str) -> str:
    """The short id of an arm's level: ``imbalance:smote`` -> ``SMOTE``, ``imbalance:class_weight``
    -> ``CW``."""
    level = arm.split(":", 1)[-1]
    words = [w for w in re.split(r"[_\s]+", level) if w]
    return level.upper() if len(words) == 1 and len(level) <= 6 else _model_id(level)


def _words(key: Any) -> str:
    """A key in words; a metric by the name the ED standard gives it (``metrics.names``)."""
    from logos_design.standard import load

    text = str(key or "")
    return (
        load().metric_name(text)
        if text in load().data["metrics"].get("names", {})
        else (text.replace("_", " "))
    )


def _sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "  " in line:
            digest, name = line.split("  ", 1)
            out[name.strip()] = digest.strip()
    return out


def _labels(contents: Json) -> dict[str, str]:
    """H1, H2… for the members in the order of the designs (a short id is kept)."""
    out: dict[str, str] = {}
    for d in contents.get("designs") or []:
        member = str(d.get("member") or "")
        if member and member not in out:
            out[member] = member if re.fullmatch(r"[A-Z]\d{1,2}", member) else f"H{len(out) + 1}"
    return out


def locked_plans(
    files: dict[str, str], study: str = "", ids: dict[str, str] | None = None
) -> list[Json]:
    """The plan file of each design of the package, as its lock left it, for the submission
    package (``LockedPlans``). ``ids``: the id the paper gives each hypothesis of the study, when
    it is not the study's own. A file that is not the one its digest is of is left out: it is not
    the plan that was locked."""
    contents = json.loads(files.get("contents.json") or "{}")
    labels, sums = _labels(contents), _sums(files.get("SHA256SUMS", ""))
    out = []
    for d in contents.get("designs") or []:
        name = f"protocols/{d.get('design')}.json"
        label = labels.get(str(d.get("member") or ""), "")
        if not label or name not in files or name not in sums:
            continue
        plan = LockedPlan(
            study=study,
            hypothesis=(ids or {}).get(label, label),
            sha256=sums[name],
            body=files[name],
        )
        if plan.intact():
            out.append(plan.model_dump(mode="json"))
    return out


#: Two full stops where a sentence ends: an older record joined reasons that already ended by one.
_DOUBLED_STOP = re.compile(r"(?<!\.)\.\.(?=\s|$)")


#: A pointer to an object of a Workspace put in brackets after the words it backs (``record.MARK``
#: joins a core id to the Workspace): it means nothing outside the platform.
_POINTED = re.compile(rf"\s*\(\s*(?:[\w.-]*{MARK}[0-9a-f]{{8}}[\s,;]*)+\)")


def _one_stop(value: Any) -> Any:
    """The record with each sentence ended by one full stop and with no pointer to an object of
    the platform, wherever its text is held (the model card of the joint paper of 25 December 2026
    printed nine such pointers)."""
    if isinstance(value, str):
        return _DOUBLED_STOP.sub(".", _POINTED.sub("", value))
    if isinstance(value, dict):
        return {k: _one_stop(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_one_stop(v) for v in value]
    return value


def _with_own_words(build: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(build)
    def built(*args: Any, **kwargs: Any) -> Any:
        try:
            return tuple(_one_stop(part) for part in build(*args, **kwargs))
        finally:
            _SPLIT.held = {}

    return built


@_with_own_words
def build(
    files: dict[str, str],
    *,
    generated_at: datetime | None = None,
    locked_at: datetime | None = None,
    started_at: datetime | None = None,
    relocked: list[Json] | None = None,
    opened_at: datetime | None = None,
    source_rows: int | None = None,
    data_context: Json | None = None,
) -> tuple[Json, Json, Json]:
    """(experiment result package, research case, evidence) of one research package; ``files``
    maps each text file of the package to its text. ``locked_at``: when every design was first
    locked, ``started_at``: when Execution's first run started, ``relocked``: the designs locked
    again after that (``{"design", "at"}``) and ``opened_at``: when the sealed rows were opened,
    as the Workspaces recorded them (the package does not carry them); the time of the build
    stands in for the first two only when they are not given. ``source_rows``: the rows of the
    source file as the Data Workspace read it, which tells whether any row was removed since.
    ``data_context``: what the Data Workspace settled of where the rows come from and what their
    columns describe, each with the words of the documentation it rests on
    (``logos_dataset.context.DataContext``)."""
    if "contents.json" not in files:
        raise BridgeRefused("The research package has no contents.json")
    contents = json.loads(files["contents.json"])
    if data_context:
        contents.setdefault("data", {})[SETTLED] = data_context
    designs = contents.get("designs") or []
    if not designs:
        raise BridgeRefused("The research package holds no locked design")
    labels = _labels(contents)
    sums = _sums(files.get("SHA256SUMS", ""))
    at = (generated_at or datetime.now(UTC)).isoformat()
    protocols = {
        name.split("/", 1)[1].removesuffix(".json"): json.loads(body)
        for name, body in files.items()
        if name.startswith("protocols/") and name.endswith(".json")
    }
    # the direction each design locked for its hypothesis (``no_difference``: an equivalence)
    for d in designs:
        locked = ((protocols.get(str(d.get("design"))) or {}).get("question") or {}).get(
            "hypothesis"
        ) or {}
        if isinstance(locked, dict) and locked.get("direction"):
            d["locked_direction"] = locked["direction"]
    results_files = [
        json.loads(body)
        for name, body in sorted(files.items())
        if name.startswith("results/") and name.endswith(".json")
    ]
    order = {str(d.get("design")): i for i, d in enumerate(designs)}
    results_files.sort(
        key=lambda r: (order.get(str(r.get("design")), len(order)), r.get("part") == "sealed")
    )
    _groups_compared(contents, results_files)
    dated = _dated(contents)
    locked_at, started_at, opened_at = (
        locked_at or dated["locked_at"],
        started_at or dated["started_at"],
        opened_at or dated["opened_at"],
    )
    erp = _package(contents, labels, sums, protocols, results_files, files, at, source_rows)
    erp["execution"]["started_at"] = started_at.isoformat() if started_at else at
    # a lock the record does not date was printed with the day the paper was built, "after the
    # first run" (the machine package: 2 January for runs of 30 December)
    erp["protocol"]["lock"] |= (
        {"frozen_at": locked_at.isoformat()}
        if locked_at
        else {"frozen_at": erp["execution"]["started_at"], "dated": False}
    )
    # a plan locked again after the first run is told beside the first lock (COIL's Methods said
    # the plan was locked at 05:47, "before the first run" at 05:42)
    member = {str(d.get("design")): labels.get(str(d.get("member"))) for d in designs}
    if again := [
        {
            "hypothesis_id": member[str(x["design"])],
            "at": x["at"].isoformat(),
            "before_seal": x["at"] < opened_at if opened_at else None,
        }
        for x in relocked or []
        if member.get(str(x["design"]))
    ]:
        erp["protocol"]["lock"]["relocked"] = again
    if opened_at:
        for x in erp["protocol"]["deviations"]:
            if datetime.fromisoformat(str(x["declared_at"])) < opened_at:
                x["found"] = "Before the sealed rows were opened"
    case = _case(contents, labels)
    evidence = _evidence(contents, labels)
    _validated(erp, case, evidence)
    return erp, case, evidence


def _dated(contents: Json) -> dict[str, datetime | None]:
    """When the plan was approved, the first run finished and the sealed rows were opened, as the
    package dates them: a paper built from it alone dated both lock and first run by its build."""
    seal = contents.get("seal") or {}

    def first(found: list[Any]) -> datetime | None:
        return min((datetime.fromisoformat(str(x)) for x in found if x), default=None)

    runs = ((contents.get("trace") or {}).get("runs") or {}).values()
    return {
        "locked_at": first([x.get("at") for x in seal.get("approved") or []]),
        "started_at": first([x.get("at") for x in runs if isinstance(x, dict)]),
        "opened_at": first([seal.get("at")]),
    }


#: A group of rows of a comparison of two groups, where the other designs name a model.
GROUP = "group:"


def _groups_compared(contents: Json, results_files: list[Json]) -> None:
    """A comparison of two groups of rows as the two things it compares: Execution records one
    estimate, "high minus normal", where a comparison of models names a pair of configurations."""
    grouped = {
        str(d["design"]): d
        for d in contents["designs"]
        if d.get("question_type") == "compare_groups" and d.get("groups")
    }
    for d in grouped.values():
        d["configs"] = [
            {"id": side, "model": f"{GROUP}{d['groups'][f'{side}_label']}", "role": role,
             "rows": _rows_said(d["groups"][side])}
            for side, role in (("a", "compared"), ("b", "reference"))
        ]  # fmt: skip
    for res in results_files:
        for item in res.get("items") or [] if str(res.get("design")) in grouped else []:
            if item.get("kind") == "estimate":
                item |= {"kind": "comparison", "compared": "a", "reference": "b"}


def _rows_said(filters: list[Json]) -> str:
    """The rows of a group in words: "rows with set_point == high"."""
    said = [f"{f.get('column')} {f.get('op')} {f.get('value')}" for f in filters or []]
    return "rows with " + " and ".join(said) if said else "the rows of this group"


# ---- the experiment result package --------------------------------------------------------------


def _json(text: str | None):
    """A JSON file of the package, or None when it is absent or not JSON."""
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _model_name(model: str) -> str:
    """A model as the ED standard labels its arm ("Logistic regression", "No-skill baseline
    (constant prediction)"); its key in words when the standard has no such arm."""
    from logos_design.standard import load

    arm = load().arm(f"model:{model}")
    return arm.label if arm is not None else _words(model).capitalize()


def _arm_phrase(arm: str, label: Any) -> str:
    """How an arm's level is said after the model's name, as the ED standard words it
    (``in_treatment``: "with balanced class weights"); else "with" and its label (I05 printed
    "Logistic regression with no handling")."""
    from logos_design.standard import load

    return load().arm_in_treatment(arm) or f"with {_first_lower(str(label or arm))}"


def _floor_name() -> str:
    """The constant prediction as the ED standard labels its arm, under either of its names."""
    from logos_design.standard import load

    arm = next((a for m in FLOOR_MODELS if (a := load().arm(f"model:{m}")) is not None), None)
    return arm.label if arm is not None else "Constant prediction"


def _outcome(data: Json) -> Json | None:
    """The outcome as the Data Workspace defined it: its column, what the dictionary says it
    means, and the class counted as positive. The editor holds a paper whose record does not
    define its outcome (C01: the package named ``col10`` and its positive class, and the record
    the writing read had neither)."""
    column = data.get("outcome")
    if not column:
        return None
    line = next(
        (x for x in data.get("dictionary") or [] if (x.get("name") or x.get("column")) == column),
        {},
    )
    meaning = str(line.get("meaning") or "").strip()
    # a line no source stands behind that tells what the researcher asked defines no outcome
    # ("The researcher asks whether warm-up raises HNR" was printed as the definition)
    if line.get("sourced") is False and re.match(r"the researcher\b", meaning, re.I):
        meaning = ""
    positive = data.get("positive_class")
    word = _class_word({"positive_class": positive, "meaning": meaning}) if positive else ""
    definition = (meaning.rstrip(".") or f"The values of {column}") + f" (column {column})"
    if positive not in (None, ""):
        definition += f"; class {positive} is counted as positive"
    return {
        "column": str(column),
        "kind": str(data.get("outcome_kind") or ""),
        "positive_class": None if positive in (None, "") else str(positive),
        # the dictionary's words alone, and what the positive class is called in them
        "meaning": meaning.rstrip("."),
        "positive_word": word or None,
        "definition": definition + ".",
    }


#: The scripts a research package carries for its reader, with the command its README gives.
SCRIPTS = (
    ("rerun.py", "python rerun.py <clean table>"),
    ("verify.py", "python verify.py"),
)


def _objective(q: Json) -> str:
    """What the answer is for, in the Question Workspace's own words (``why_it_matters``): a
    statement, which the paper gives as recorded (``objective_as_recorded``). Its first verb was
    once put in its plain form to follow "To …", which turned "Analysts need …" into "analyst
    need": the record's words are not rewritten. ``done_when`` is how the answer is reported,
    never the aim. A sentence said to the researcher ("the amount you said would make it
    worthwhile") is part of their talk, not of the record a paper prints."""
    said = re.split(r"(?<=[.!?])\s+", str(q.get("why_it_matters") or "").strip())
    return " ".join(x for x in said if not re.search(r"\byou(?:rs?)?\b", x, re.I))


def _serves(question: Json) -> Json:
    """What the study's answer is for and who uses it, as the Question Workspace recorded them
    (``purpose``: ``use`` and ``users``). A users' text the use already holds is not said again."""
    purpose = (question.get("purpose") or {}) if question.get("state") == DELIVERED else {}
    use, users = (str(purpose.get(k) or "").strip() for k in ("use", "users"))
    if users.rstrip(".").lower() in use.lower():
        users = ""
    return {k: v for k, v in (("use", use), ("users", users)) if v}


def _split_rule(
    validation: Json,
    seal: Json | None,
    data: Json | None = None,
    singleton: bool = False,
    fits_nothing: bool = False,
) -> str:
    """How the rows were split, in words: the development scheme over the earlier rows (its
    origins or folds, and the unit kept whole) and the sealed later block scored once, with how
    a random seal drew it."""
    scheme = _words(validation.get("scheme")) or "the planned scheme"
    parts = [str(validation.get("origins") or validation.get("folds") or "").strip()]
    many = "origins" if validation.get("origins") else "folds" if validation.get("folds") else ""
    if many == "folds" and int(validation.get("repeats") or 1) > 1:
        many = f"folds, repeated {int(validation['repeats'])} times"
    unit = ", ".join(validation.get("unit") or [])
    rule = (f"{parts[0]} development {many} ({scheme})" if parts[0] and many else f"{scheme}") + (
        f", with the rows of each {unit} kept on one side" if unit and not singleton else ""
    )
    if fits_nothing:
        rule = "the development rows, read first as a lead" if seal else "every row, read once"
    if seal:
        how = str(seal.get("method") or "")
        which = (
            f"the last {_n(seal['rows'])} rows"
            if "order" in how or validation.get("origins")
            else f"{_n(seal['rows'])} rows drawn at random"
            if how == "random"
            else f"{_n(seal['rows'])} rows"
        )
        rule += f"; then {which}, sealed before any look at the outcome"
        rule += _seal_draw(data or {}, seal, unit or None, singleton)
        rule += ", read once" if fits_nothing else ", scored once by the locked models"
    return rule


#: ``logos_dataset.seal.NOT_STRATIFIED``: the limit a seal carries when a class was too small to
#: put a row on each side, so the draw was not made within each outcome class
NOT_STRATIFIED = "seal_not_stratified"


def _seal_draw(data: Json, seal: Json, group: str | None, singleton: bool = False) -> str:
    """How the seal chose its rows (``_drawn``), as it goes on from the rows it names, with the
    note that a group of one row is a row."""
    drawn = _drawn(data, seal, group, singleton)
    if not drawn:
        return ""
    return f", {drawn}" + (
        f"; each {group} holds one row, so the folds and the resampling are by row"
        if singleton and group
        else ""
    )


def _drawn(data: Json, seal: Json, group: str | None, singleton: bool = False) -> str:
    """How a random or by-group seal chose its rows (``logos_dataset.seal``): a share of the rows
    or groups drawn at random with a seed taken from the data file's checksum, within each class
    of a categorical outcome unless the data carries the limit that it could not be (I16: the
    paper never said how its 14,652 sealed rows were chosen); "" for a cut by order or time."""
    how = str(seal.get("method") or "")
    rows, total = int(seal.get("rows") or 0), int(data.get("rows") or 0)
    if how not in ("random", "by_group") or not rows or not total:
        return ""
    stratified = data.get("outcome_kind") in ("binary", "categorical") and not any(
        x.get("kind") == NOT_STRATIFIED for x in data.get("limitations") or []
    )
    of = "rows" if how == "random" or singleton or not group else f"{group} groups"
    return (
        f"a random {round(100 * rows / total)}% of the {of}"
        + (" drawn within each outcome class" if stratified else "")
        + ", with the seed taken from the checksum of the data file"
    )


def _group_name(data: Json, features: list[str]) -> str:
    """The predictors by what the data dictionary says they are: the words that end the first
    clause of every meaning ("Cytology score", "Bare nuclei cytology score": cytology scores);
    "Predictors" when they share none."""
    meanings = {
        str(x.get("name") or x.get("column")): str(x.get("meaning") or "")
        for x in data.get("dictionary") or []
    }
    heads = [re.split(r"[,;:(]", meanings.get(f, ""))[0].lower().split() for f in features]
    shared: list[str] = []
    while heads and all(len(h) > len(shared) for h in heads):
        word = heads[0][-1 - len(shared)]
        if any(h[-1 - len(shared)] != word for h in heads):
            break
        shared.insert(0, word)
    if not shared:
        return "Predictors"
    head = " ".join(shared).capitalize()
    return head if head.endswith("s") else f"{head}s"


def _runtime(readme: str, env: Any) -> str:
    """The Python the runs recorded, as the package's README states it."""
    found = re.search(r"\bpython (\d+\.\d+(?:\.\d+)?)", readme, re.I)
    if found:
        return f"Python {found.group(1)}"
    if isinstance(env, dict) and env.get("python"):
        return f"Python {env['python']}"
    return "Python (version not recorded)"


def _decision_rules(designs: list[Json], labels: dict[str, str]) -> str:
    """The rule each hypothesis is decided by. The rules of one template differ by the pair and
    the margin alone, and the pair is said with the analysis: they are said once, with each
    margin (COIL run c8ae194c printed one rule of five conditions three times in a paragraph)."""
    rules = [(str(labels.get(str(d.get("member")))), d.get("rule") or {}) for d in designs]
    margins = {name: r["smallest_difference"] for name, r in rules if _by_margin(r)}
    if len(rules) > 1 and len(margins) == len(rules):
        return shared_comparison([(name, float(margins[name])) for name, _ in rules])
    # the plan's own words for what each result would mean, which also say what leaves the answer
    # open; the locked text of the test where the plan holds none
    plans = [
        str(d.get("statement") or "") if d.get("statement") != d.get("question") else ""
        for d in designs
    ]
    return " ".join(
        f"{name}: {_short(plan or r.get('text'), 2000)}"
        for (name, r), plan in zip(rules, plans, strict=True)
    )


#: Whether the hypothesis names the upper side, by the direction Design locked.
SIDES = {"increase": True, "below_size": True, "decrease": False, "above_minus_size": False}
#: The claims read against the margin in a way of their own (``DecisionRule`` reads a gain past it).
CLAIMS = {"equivalence": "equivalence", "below the margin": "below"}


def _no_result(contents: Json, design: Json) -> str:
    """Why the confirmation of a design holds no comparison to read, in the package's words."""
    key = str(design.get("design"))
    why = [
        str(a.get("why_no_conclusion"))
        for a in contents.get("results") or []
        if a.get("design") == key and a.get("part") == "sealed" and a.get("why_no_conclusion")
    ] + [
        str(x).removeprefix(f"{key} on the sealed rows: ")
        for x in contents.get("not_computed") or []
        if str(x).startswith(f"{key} on the sealed rows: ")
    ]
    return _short(" ".join(why) or "its confirmation gave no comparison of two arms to read", 600)


def _by_margin(rule: Json) -> bool:
    """Whether a locked rule is the shared comparison against a smallest difference, word for
    word: a rule worded otherwise is printed as it was locked."""
    margin = rule.get("smallest_difference")
    if rule.get("template") != MARGIN_TEMPLATE or margin is None:
        return False
    text = " ".join(str(rule.get("text") or "").split())
    compared = text.split(" is better by a meaningful amount", 1)[0]
    asked = comparison(
        sesoi=float(margin),
        higher_is_better=bool(rule.get("higher_is_better")),
        compared=compared,
        reference="",
    )
    return text == asked.text


#: Where one sentence of a researcher's answer ends and the next begins.
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
#: The form of a hypothesis that claims a difference smaller than the margin, on one side of it.
BELOW = "below the margin"


def _form(contents: Json, design: Json) -> str:
    """The form the question stage gave the design's hypothesis (``performance``,
    ``equivalence``...), matched by its statement; "" when the package does not say. A design
    locked to read "no difference" claims equivalence, the claim its rule decides (I16: a
    non-inferiority hypothesis tested by the stricter equivalence within its margin was read
    as a performance claim, and its equivalence as "trivial")."""
    if design.get("locked_direction") == "no_difference":
        return "equivalence"
    if design.get("locked_direction") in ("below_size", "above_minus_size"):
        return BELOW
    said = str(design.get("question") or "")
    for h in (contents.get("question") or {}).get("hypotheses") or []:
        if str(h.get("statement") or "") == said:
            return str(h.get("form") or "")
    return ""


def _read_as(form: str, margin: Any, span: str = "95% interval", up: bool = True) -> str:
    """How the comparison a hypothesis is decided by is read against its margin, said with what
    it estimates: an equivalence is a claim of its own kind, and a difference with no margin and
    no test beside it reads as a comparison that cannot show one (I05: the engine's reading of
    the question found no analysis answering "practically equivalent", the record naming a
    difference only)."""
    if margin is None:
        return ""
    if form == "equivalence":
        return (
            "; the hypothesis claims practical equivalence, and the two are read as equivalent "
            f"when the {span} of the difference lies wholly within ±{float(margin):g}"
        )
    if form == BELOW:
        side, edge = ("below", float(margin)) if up else ("above", -float(margin))
        return (
            f"; the hypothesis claims a difference short of {edge:g}, and it holds when the "
            f"whole {span} lies {side} {edge:g}"
        )
    return (
        f"; the difference is read as one that matters when its {span} lies wholly beyond "
        f"{float(margin):g}"
    )


def _group_estimand(design: Json, metric: str, on_rows: str = "") -> str:
    """What a comparison of two groups estimates, with what it holds equal."""
    held, groups = design.get("adjust_for") or [], design["groups"]
    return (
        f"{_words(metric).capitalize()} in {design.get('outcome') or 'the outcome'}, "
        f"{groups['a_label']} minus {groups['b_label']}"
        + (f", on {on_rows}" if on_rows else "")
        + (f", with {', '.join(map(str, held))} held equal" if held else "")
    )


def _reason_given(said: Any) -> str | None:
    """Why the margin has its size: the amount and its reason, the first two sentences of the
    researcher's answer. What they went on to ask of the assistant ("just tell me which is
    higher, I do not need anything else") is no reason, and the Methods printed it."""
    if not said:
        return None
    plain = re.sub(r"\s*\(record:[^)]*\)", "", str(said))  # where the assistant noted it
    return " ".join(SENTENCE.split(plain.strip())[:2])


def _group_unit(design: Json, metric: str) -> str:
    """The unit of a difference between two groups: a share, or the outcome's own unit."""
    return "share" if metric == "risk_difference" else f"the unit of {design.get('outcome')}"


def _metric_range(metric: str, groups: bool) -> Json:
    """The values a metric can take: a difference of means has no bound."""
    if not groups:
        return {"valid_min": 0, "valid_max": 1}
    bound = 1 if metric == "risk_difference" else None
    return {"valid_min": None if bound is None else -bound, "valid_max": bound}


def _over_units(method: str, protocol: Json, unit: str | None) -> str:
    """The method of a comparison of groups, with the repeated unit its interval is over by name.
    An estimator written for the study respects it when it is given that column: the rehearsal
    tried it on rows whose units stay together."""
    if not unit:
        return method
    own = any(
        unit in (m.get("columns") or [])
        for m in (protocol.get("decisions") or {}).get("own_methods") or []
        if m.get("kind") == "estimator" and not m.get("beside")
    )
    if own and "written for this study" in method:
        return f"{method}, over the rows of each {unit}"
    return re.sub(r"\bover the units\b", f"over the units ({unit})", method, count=1)


def _group_descriptives(
    contents: Json, config_treatment: Json, treatments: Json, analyses: Json
) -> list[Json]:
    """The outcome in each group, as Execution measured it: its mean or share, and its rows."""
    out, seen = [], set()
    for f in contents.get("figures") or []:
        if f.get("key") != "groups":
            continue
        design = next(d for d in contents["designs"] if d.get("design") == f.get("design"))
        side = {design["groups"][f"{s}_label"]: s for s in ("a", "b")}
        for row in f.get("rows") or []:
            tid = config_treatment.get((str(design["design"]), side.get(row.get("group"))))
            if not tid or (tid, row["part"]) in seen:
                continue
            seen.add((tid, row["part"]))
            value = row.get("share") if "from" not in row else row.get("mean")
            if value is None:  # an older package holds no mean: its rows stand in the comparison
                continue
            what = "Share of rows with the outcome" if "from" not in row else "Mean outcome"
            on = "the sealed rows" if row["part"] == "sealed" else "the development rows"
            out.append(
                {
                    "descriptive_id": f"D-{tid}" + ("-sealed" if row["part"] == "sealed" else ""),
                    # the comparison it stands under: the paper's table of the results by group
                    "analysis_id": analyses.get((str(design["design"]), row["part"])),
                    "metric_id": None,
                    "label": f"{what} in {treatments[tid]['name']}",
                    "value": float(value),
                    "n": int(row["n"]),
                    "unit": "share" if "from" not in row else "value",
                    "run_ids": [],
                    "basis": f"on {on}"
                    + (f"; SD {row['sd']:.6g}" if row.get("sd") is not None else ""),
                }
            )
    return out


def _rows_used(design: Json, recount: Json) -> Json:
    """The rows one comparison of two groups was computed from, and each group's among them."""
    if not design.get("groups") or not recount.get("rows"):
        return {}
    return {
        "n_used": int(recount["rows"]),
        "n_by_group": [
            {"label": design["groups"][f"{s}_label"], "n": int(recount[f"rows_{s}"])}
            for s in ("a", "b")
            if recount.get(f"rows_{s}") is not None
        ],
    }


def _no_outcome(contents: Json) -> str:
    """How many rows each part lost for having no outcome: "315 of 32,000 development rows"."""
    out = []
    for run in (contents.get("coverage") or {}).get("runs") or []:
        gone = sum(int(x.get("dropped") or 0) for x in run.get("flow") or []
                   if x.get("step") == "outcome_missing")  # fmt: skip
        said = f"{_n(gone)} of {_n(run.get('scope_rows') or 0)} {run.get('part')} rows"
        if gone and said not in out:
            out.append(said)
    return f" ({' and '.join(out)})" if out else ""


def _reasoning(contents: Json, design: Json) -> Json:
    """The mechanism and theory the question stage recorded with a design's hypothesis."""
    said = str(design.get("question") or "")
    for h in (contents.get("question") or {}).get("hypotheses") or []:
        if str(h.get("statement") or "") == said:
            return {
                k: _short(h[k], 600)
                for k in ("mechanism", "theory")
                if isinstance(h.get(k), str) and h[k].strip()
            }
    return {}


def _verdict(
    member: str,
    aid: str,
    read: Json,
    form: str,
    interval,
    rule: Any,
    *,
    flat: bool = False,
    margin: float | None = None,
    says: str | None = None,
    span: str = "95% interval",
) -> Json:
    """The verdict Execution's locked rule reached on the sealed rows, in the result package's
    words: the rule's conclusion (``better_meaningful``, ``equivalent``...) read against what the
    hypothesis claims. An equivalence claims no difference that matters, so "equivalent" supports
    it and a meaningful difference either way contradicts it; any other claim is supported by a
    meaningful gain, contradicted by a loss, and trivial when the two are equivalent. The rule
    says "worse" of every loss whose interval leaves zero, so for an equivalence it contradicts
    only when the interval lies wholly beyond ``margin``: one that crosses the margin leaves
    open whether the loss matters (Letter Recognition: 0.0010 to 0.0034 against 0.002 was
    handed over as "contradicted", where the locked statement calls it not settled).

    ``says``: what the locked plan reads the conclusion as for the hypothesis (``fits``,
    ``against``...): where the package holds it, it decides, as it knows the side the hypothesis
    predicts (a group predicted lower on a measure where higher reads "better").

    ``flat``: neither model of the comparison was shown to beat a constant prediction on these
    rows (Execution's ``Reading.no_skill``). The rule's conclusion is kept in the reason, and the
    hypothesis is not shown either way: a difference, or its absence, between two models that
    do not predict is no evidence about models that do (I08: two models ranking at chance were
    read as "practically equivalent")."""
    conclusion = str(read.get("conclusion"))
    if form == "equivalence":
        verdict = {"equivalent": "equivalent", "better_meaningful": "contradicted",
                   "worse": "contradicted"}.get(conclusion, "not_shown")  # fmt: skip
        crosses = margin is not None and interval and min(map(abs, interval)) <= abs(margin)
        if conclusion == "worse" and crosses:
            verdict = "not_shown"
    else:
        verdict = {"better_meaningful": "supported", "worse": "contradicted",
                   "equivalent": "trivial"}.get(conclusion, "not_shown")  # fmt: skip
    if says:
        verdict = {
            # "below 0.3" is a claim on one side: what fits it need not be an equivalence
            "fits": "equivalent" if conclusion == "equivalent" and form != BELOW else "supported",
            "against": "trivial" if conclusion == "equivalent" else "contradicted",
        }.get(says, "not_shown")
    span = f" ({span} {interval[0]:.4g} to {interval[1]:.4g})" if interval else ""
    unread = (
        "; neither model was shown to beat a constant prediction on these rows, so the "
        "difference between them does not answer the hypothesis"
        if flat
        else ""
    )
    return {
        "hypothesis_id": member,
        "verdict": "not_shown" if flat else verdict,
        "reason": f"{read.get('text') or conclusion}{span}, under the locked rule: {rule}{unread}"
        if rule
        else f"{read.get('text') or conclusion}{span}{unread}",
        "analysis_ids": [aid],
        "comparison_ids": [aid],
    }


def _package(contents, labels, sums, protocols, results_files, files, at, source_rows=None) -> Json:
    designs = contents["designs"]
    trace = contents.get("trace") or {}
    first = designs[0]
    question = contents.get("question") or {}
    q = (question.get("question") or {}) if question.get("state") == DELIVERED else {}
    data = contents.get("data") or {}
    level = (
        "exploration" if all(d.get("level") == "exploration" for d in designs) else "confirmation"
    )
    phase = "exploratory" if level == "exploration" else "confirmatory"
    est = first.get("estimand") or {}
    outcome = _outcome(data)

    # treatments: one per model, or per model and arm where the arms are no models (the same
    # model with and without a step: I08 compared logistic regression with and without SMOTE,
    # and one treatment per model read "LR − LR"), shared by the designs that compare it
    treatments: dict[str, Json] = {}
    config_treatment: dict[tuple[str, str], str] = {}
    # the label each design declared for a method outside the standard (``own_methods``)
    own_labels = {
        f"own:{m.get('id')}": str(m.get("label"))
        for p in protocols.values()
        for m in (p.get("decisions") or {}).get("own_methods") or []
        if m.get("id") and m.get("label")
    }
    ran = {str(d.get("design")): _run_code(files, str(d.get("design"))) for d in designs}
    grouped = [d for d in designs if d.get("question_type") == "compare_groups" and d.get("groups")]
    for d in designs:
        for c in d.get("configs") or []:
            model = str(c.get("model") or c.get("id"))
            if model.startswith(GROUP):
                name = model.removeprefix(GROUP)
                # the same words may name other rows in another design of the family
                same = (
                    t for t, x in treatments.items() if (x["name"], x["model"]) == (name, c["rows"])
                )
                tid = next(same, None) or _free_id(name, treatments)
                config_treatment[(str(d["design"]), str(c["id"]))] = tid
                treatments.setdefault(
                    tid,
                    {
                        "treatment_id": tid,
                        "name": name,
                        "role": "control" if c["role"] == "reference" else "proposed",
                        "role_said": "compared",
                        "model": c["rows"],
                        "inputs": [],
                        "grid": {},
                        "reference": None,
                    },
                )
                continue
            arm = str(c.get("arm") or "")
            declared = model.startswith("own:")
            own_arm = bool(arm) and not arm.startswith("model:") and arm != model
            tid = _model_id(model[4:] if declared else model) + (
                f"-{_arm_id(arm)}" if own_arm else ""
            )
            # a model arm with the steps of another design's untreated arm of the same model is
            # that treatment (I16: "LR" in H2 and "LR-NONE" in H1 were the same fitted model)
            if arm.startswith("model:"):
                tid = next(
                    (
                        config_treatment[(str(o["design"]), str(oc.get("id")))]
                        for o in designs
                        for oc in o.get("configs") or []
                        if str(oc.get("arm")) == "imbalance:none"
                        and str(oc.get("model")) == model
                        and list(oc.get("steps") or []) == list(c.get("steps") or [])
                        and (str(o["design"]), str(oc.get("id"))) in config_treatment
                    ),
                    tid,
                )
            config_treatment[(str(d["design"]), str(c.get("id")))] = tid
            if tid not in treatments:
                treatments[tid] = {
                    "treatment_id": tid,
                    # a method the design declared is named by the label it declared
                    "name": own_labels.get(model, _words(model[4:]).capitalize())
                    if declared
                    else _model_name(model)
                    + (f" {_arm_phrase(arm, c.get('arm_label'))}" if own_arm else ""),
                    # the plan's roles in the package's words: what the others are read
                    # against is a baseline, the same contrast's untreated arm in another model
                    # its control, and what is tried the proposed (I05 called the unweighted
                    # boosting model "proposed")
                    "role": {"baseline": "baseline", "reference": "control"}.get(
                        str(c.get("role")), "proposed"
                    ),
                    # the plan's own word for what is set beside its baseline: a study that
                    # compares known ways of doing a thing proposes none (COIL's paper called
                    # the class weights whose harm it tests "the proposed model")
                    **({"role_said": "compared"} if c.get("role") == "compared" else {}),
                    "model": _first_lower(own_labels.get(model, _words(model)))
                    if declared
                    else _words(model),
                    "inputs": ["F"],
                    # the grid the run's code searched (its ``CONFIGS``), not the plan's word for
                    # it: C01's S3 said "fixed" of two models the code tuned
                    "grid": _grid_of(ran[str(d["design"])], str(c.get("id"))),
                    "reference": None,
                }
    # what each tuned model's search chose: the fit scored on the sealed rows, and how often
    # each setting was chosen over the development folds (an outside review of I05 asked which
    # C the logistic regressions used)
    for r in results_files:
        for config, fits in (r.get("chosen") or {}).items():
            tid = config_treatment.get((str(r.get("design")), str(config)))
            if not tid or tid not in treatments or not fits:
                continue
            said = treatments[tid].setdefault("chosen", {})
            if r.get("part") == "sealed":
                said["sealed"] = dict(fits[0])
            else:
                counts: dict[str, dict[str, int]] = {}
                for fit in fits:
                    for k, v in fit.items():
                        counts.setdefault(k, {})
                        counts[k][str(v)] = counts[k].get(str(v), 0) + 1
                said["development"] = {"fits": len(fits), "counts": counts}
    # the constant prediction Execution scores beside every design's models (``Result.floor``):
    # the plan's own constant baseline when it has one, else a treatment of its own
    if any(r.get("floor") for r in results_files):
        floor_tid = next(
            (
                config_treatment[(str(d["design"]), str(c.get("id")))]
                for d in designs
                for c in d.get("configs") or []
                if str(c.get("model")) in FLOOR_MODELS
            ),
            FLOOR_ID,
        )
        treatments.setdefault(
            floor_tid,
            {
                "treatment_id": floor_tid,
                "name": _floor_name(),
                "role": "baseline",
                "model": "a constant prediction: the mean of the outcome of the training rows "
                "of each run, which reads no predictor and is scored beside every model",
                "inputs": [],
                "grid": {},
                "reference": None,
            },
        )
        for r in results_files:
            if r.get("floor"):
                config_treatment.setdefault((str(r.get("design")), FLOOR_CONFIG), floor_tid)
    origins = _split_words(designs, data.get("sealed") or {})
    metric = str(first.get("metric") or "score")
    features = list(first.get("adjust_for" if first in grouped else "features") or [])

    # the unit whole rows are kept by (validation.unit), named by the data dictionary
    group = next(iter((first.get("validation") or {}).get("unit") or []), None)
    meaning = next(
        (
            str(x.get("meaning") or "")
            for x in data.get("dictionary") or []
            if (x.get("name") or x.get("column")) == group
        ),
        "",
    ).split(";")[0]
    seal = data.get("sealed") or {}
    sealed_parts = level == "confirmation" and bool(seal.get("rows"))
    # every group one row (I16: person_id was the row position): a split and a bootstrap by the
    # group are ones by row, and saying "rows nested in <group>" names a nesting there is not
    singleton = bool(group) and any(
        int(r.get("units") or 0) == int(seal.get("rows") or -1)
        for r in _json(files.get("readings.json")) or []
        if isinstance(r, dict) and str(r.get("key") or "").split("/")[1:2] == ["sealed"]
    )
    # a comparison of groups takes its interval over the units wherever rows repeat one, and says
    # so: where the platform's method does not, each unit is one row
    said = [str(r.get("method") or "") for r in contents.get("results") or []]
    singleton |= first in grouped and not any(
        re.search(r"\bunits?\b|written for this study", x) for x in said
    )

    # design and execution: one job and one run per treatment and origin, and on the sealed rows.
    # The package holds the runs that gave a result and counts no attempt that failed or was
    # repeated, so none is claimed: "no failed runs and no retries" was printed of I16, whose
    # rerun without tuning had stopped with a software error first.
    jobs, runs = [], []
    # two groups of rows are compared by one run on each part, not by a run a group
    compared = {tid for d in grouped for (x, _), tid in config_treatment.items()
                if x == str(d["design"])}  # fmt: skip
    by_group: dict[tuple[str, str], str] = {}
    for d in grouped:
        key = str(d["design"])
        for part in sorted({str(r.get("part")) for r in results_files if r.get("design") == key}):
            of = labels.get(str(d.get("member")), str(d.get("member")))
            by_group[(key, part)] = run = f"{of}-{part}"
            jobs.append({"job_id": f"{of}/{part}", "treatment_id": config_treatment[(key, "a")],
                         "levels": {"model": " vs ".join(config_treatment[(key, x)] for x in "ab"),
                                    "origin": "sealed" if part == "sealed" else "1"},
                         "seed": None,
                         "split_id": "sealed" if part == "sealed" and sealed_parts
                         else None})  # fmt: skip
            runs.append({"run_id": run, "job_id": f"{of}/{part}", "ees_version": 1,
                         "phase": "confirmatory" if part == "sealed" else phase,
                         "status": "completed", "status_reason": None})  # fmt: skip
    for tid in [x for x in treatments if x not in compared]:
        for k in range(1, origins + 1):
            jid = f"{tid}/o{k}"
            jobs.append(
                {
                    "job_id": jid,
                    "treatment_id": tid,
                    "levels": {"model": tid, "origin": str(k)},
                    # the package records no rows of each origin: no split is named
                    "seed": None,
                    "split_id": None,
                }
            )
            runs.append(
                {
                    "run_id": f"{tid}-o{k}",
                    "job_id": jid,
                    "ees_version": 1,
                    "phase": phase,
                    "status": "completed",
                    "status_reason": None,
                }
            )
    if sealed_parts:
        for tid in [x for x in treatments if x not in compared]:
            jobs.append({"job_id": f"{tid}/sealed", "treatment_id": tid,
                         "levels": {"model": tid, "origin": "sealed"}, "seed": None,
                         "split_id": "sealed"})  # fmt: skip
            runs.append({"run_id": f"{tid}-sealed", "job_id": f"{tid}/sealed", "ees_version": 1,
                         "phase": "confirmatory", "status": "completed",
                         "status_reason": None})  # fmt: skip

    def ran_in(design: str, tid: str, part: str) -> list[str]:
        """The runs a number of ``part`` came from."""
        if (design, part) in by_group:
            return [by_group[(design, part)]]
        if part == "sealed" and sealed_parts:
            return [f"{tid}-sealed"]
        return [f"{tid}-o{k}" for k in range(1, origins + 1)]

    counted = {
        (str(x.get("design")), str(x.get("part"))): x.get("recount") or {}
        for x in (contents.get("coverage") or {}).get("runs") or []
    }

    # analyses and comparisons: each comparison a result file holds
    analyses, comparisons, descriptives, verdicts = [], [], [], []
    scored: dict[tuple[str, str], float] = {}  # (treatment, part): its score on those rows
    also: dict[tuple[str, str, str], float] = {}  # (treatment, part, metric): another metric
    folds: dict[tuple[str, str], list] = {}  # (treatment, metric): its score at each origin
    seen_desc: set[tuple[str, str]] = set()
    n = 0
    # the reading of each result (readings.json): its 95% interval and the locked rule's
    # conclusion, by "<design>/<part>/<item key>"; a result file holds the bootstrap draws only
    readings = {
        str(r.get("key")): r for r in _json(files.get("readings.json")) or [] if isinstance(r, dict)
    }
    # (design, part): its first comparison; (design, part, item key): that item's comparison
    main_aid: dict[tuple, str] = {}
    taken: set[tuple[str, str, str, str]] = set()  # (design, part, target, control) compared
    bounds: list[tuple[str, str]] = []  # (hypothesis, an interval cut by the metric's bound)
    # (hypothesis, its models not shown to beat a constant, the descriptives of their scores)
    flats: list[tuple[str, str, list[str]]] = []
    # (hypothesis, its equivalence margin holds the constant prediction too, the same descriptives)
    wide: list[tuple[str, str, list[str]]] = []
    # (hypothesis, aid, form, reading) of the comparison each hypothesis is decided by on the
    # sealed rows, and the development aid of the same pair: what the precision flags read
    decided: list[tuple[str, str, str, Json, str | None]] = []
    lowered: dict[str, str] = {}  # hypothesis: why its claim is no longer a confirmation
    # (hypothesis, aid, form, result key) of the same comparisons: the planned family
    deciding: list[tuple[str, str, str, str]] = []
    sealed_rows = ((contents.get("data") or {}).get("sealed") or {}).get("rows")
    # what each conclusion says of its hypothesis, as the locked plan reads it
    says = {x.get("key"): x.get("for_the_hypothesis") for x in contents.get("results") or []}
    for res in results_files:
        design = str(res.get("design"))
        part = str(res.get("part") or "development")
        # the sealed rows confirm; the development rows only lead (the plan read them)
        sealed = part == "sealed" and phase == "confirmatory"
        member = labels.get(str(res.get("member")), str(res.get("member")))
        d = next((x for x in designs if str(x.get("design")) == design), {})
        rule = d.get("rule") or {}
        for arm in [*(res.get("arms") or []), *(res.get("floor") or [])]:
            tid = config_treatment.get((design, str(arm.get("config"))))
            if tid and arm.get("value") is not None and arm.get("metric", metric) == metric:
                scored.setdefault((tid, part), float(arm["value"]))
            if tid and arm.get("value") is not None and arm.get("metric", metric) != metric:
                also.setdefault((tid, part, str(arm["metric"])), float(arm["value"]))
            if tid and part != "sealed" and isinstance(arm.get("by_fold"), list):
                # each development origin's own score of the treatment: what its runs observed
                folds.setdefault((tid, str(arm.get("metric", metric))), list(arm["by_fold"]))
            if (
                not tid
                or (tid, part) in seen_desc
                or arm.get("value") is None
                or arm.get("metric", metric) != metric
            ):
                continue
            seen_desc.add((tid, part))
            on_sealed = part == "sealed"
            descriptives.append(
                {
                    "descriptive_id": f"D-{tid}-sealed" if on_sealed else f"D-{tid}",
                    "analysis_id": None,
                    "metric_id": metric,
                    "label": f"{_words(metric)} of {treatments[tid]['name']} on the sealed rows"
                    if on_sealed
                    else f"Mean {_words(metric)} of {treatments[tid]['name']}",
                    "value": float(arm["value"]),
                    "n": int(arm.get("folds") or 1)
                    if on_sealed
                    else int(arm.get("folds") or origins),
                    "unit": "sealed part" if on_sealed else _SPLIT["one"],
                    "run_ids": ran_in(design, tid, part),
                    "basis": "scored once on the sealed rows"
                    if on_sealed
                    else f"mean over {arm.get('folds') or origins} {_SPLIT['many']}",
                }
            )
        for item in res.get("items") or []:
            if item.get("kind") != "comparison":
                continue
            target = config_treatment.get((design, str(item.get("compared"))))
            control = config_treatment.get((design, str(item.get("reference"))))
            if not target or not control:
                continue
            if (design, part, control, target) in taken:
                continue  # the same pair read the other way round: one difference, said once
            taken.add((design, part, target, control))
            n += 1
            aid = f"A{n}"
            main_aid.setdefault((design, part), aid)
            main_aid[(design, part, str(item.get("key")))] = aid
            dm = str(d.get("metric") or metric)  # this design's own primary metric
            # The analysis the plan decides the hypothesis by: on the sealed rows of a
            # confirmation, or, in a design locked as an exploration, its first comparison, read
            # by the rule locked before the run. Planned is the plan's reporting class
            # (``analysis_class``); the rows it ran on are ``design_class``, and an exploration's
            # result stays a lead (a flag says so, and no sealed row was read).
            # A design may hold a second pair its plan reports beside the first and decides
            # nothing by (the same contrast in another model): one comparison of a design
            # decides its hypothesis, on the sealed rows as in an exploration (I05: two sealed
            # pairs of one design gave its hypothesis two verdicts, which the package refuses).
            decides = main_aid[(design, part)] == aid
            lead = (
                level == "exploration"
                and not sealed
                and decides
                and bool((readings.get(f"{design}/{part}/{item.get('key')}") or {}).get("decision"))
            )
            planned = (sealed and decides) or lead
            ev = item.get("evidence") or {}
            reading = readings.get(f"{design}/{part}/{item.get('key')}") or {}
            # Execution brings a claim down when its test changed after a result was seen: the
            # numbers stand, and the paper may not call them a confirmation
            weaker = (
                " ".join(map(str, reading.get("reasons") or [])) or "Its claim is an exploration."
                if sealed and reading.get("level") == "exploration"
                else ""
            )
            if weaker and decides:
                lowered[member] = weaker
            read = reading.get("decision") or {}
            interval = read.get("interval") if isinstance(read.get("interval"), list) else None
            # the level the locked plan reads its intervals at
            ci_level = 1 - float(read.get("alpha") or 0.05)
            span = f"{100 * ci_level:g}% interval"
            # the side the hypothesis names: of two groups the one it locked, else the better one
            up = SIDES.get(str(d.get("locked_direction")) if d in grouped else "",
                           bool(rule.get("higher_is_better", True)))  # fmt: skip
            units = reading.get("units")
            on_rows = (
                "the development rows"
                if part != "sealed"
                else f"the {_n(sealed_rows)} sealed{_SPLIT['later']} rows"
                if sealed_rows
                else "the sealed rows"
            )
            by_units = (
                f", resampled by row (each of the {_n(units)} {group} values holds one row)"
                if units and group and singleton
                else f", resampled by {units} units of {group} ({meaning})"
                if units and group
                else ""
            )
            values = [float(v) for v in ev.get("values") or [] if v is not None]
            spread = ev.get("method") == "spread"
            # an interval over the development origins (a test on the folds), not on sealed rows
            groups = d in grouped
            folded = not spread and part != "sealed" and not groups
            over = f"over the {len(values) or origins} development {_SPLIT['many']}"
            # the control's score in this design's own metric (``scored`` holds the first
            # design's metric only: I05's ROC AUC comparison was told its control "scored 0.153",
            # that model's Brier score)
            control_score = (
                scored.get((control, part)) if dm == metric else also.get((control, part, dm))
            )
            sesoi = rule.get("smallest_difference")
            method = (
                _over_units(
                    str(item.get("method") or (d.get("estimator") or {}).get("interval") or ""),
                    protocols.get(str(d.get("design"))) or {},
                    None if singleton else group,
                )
                if groups
                else _fold_method(ev, spread)
                if spread or folded
                else f"{_bootstrap(ev)}{by_units}"
            )
            analyses.append(
                {
                    "analysis_id": aid,
                    "analysis_class": "confirmatory" if planned else "exploratory",
                    "design_class": "confirmatory" if sealed and not weaker else "exploratory",
                    "analysis_class_reason": (
                        _short(f"The plan locked this as a confirmation. {weaker}", 600)
                        if weaker
                        else "The plan locked this comparison and its decision rule before the run "
                        "as an exploration: it is read by that rule on the development rows, and "
                        "its result is a lead, not a confirmed finding"
                        if lead
                        else "The plan reports this pair beside the comparison the hypothesis is "
                        "decided by, on the same sealed rows; it decides nothing"
                        if sealed and not decides
                        else None
                    ),
                    "hypothesis_ids": [member],
                    "metric_id": dm,
                    # What the plan set out to estimate, never what the runs gave: with the
                    # reference's sealed score in it, the plan "as it was locked" showed
                    # results, in Methods and in its supplementary table (COIL run c8ae194c).
                    # Each model's own score stands in the results, beside the others.
                    "estimand": f"Mean difference in {_words(dm)} between "
                    f"{treatments[target]['name']} and {treatments[control]['name']} {over}"
                    if spread or folded
                    else _group_estimand(d, dm, on_rows)
                    + _read_as(_form(contents, d), sesoi if planned else None, span, up)
                    if groups
                    else f"Difference in {_words(dm)} between {treatments[target]['name']} "
                    f"and {treatments[control]['name']} on {on_rows}"
                    + _read_as(
                        _form(contents, d), sesoi if planned and not spread else None, span, up
                    ),
                    "comparison": f"{target} vs {control}, paired by {_SPLIT['one']}"
                    if spread or folded
                    else f"{target} vs {control}, two groups of rows"
                    if groups
                    else f"{target} vs {control}, paired on the same sealed rows",
                    "method": method,
                    "interval": "No interval: the lowest and highest difference over the "
                    + _SPLIT["many"]
                    if spread
                    else span,
                    "unit_of_analysis": _SPLIT["one"]
                    if spread or folded
                    else group or "row"
                    if groups
                    else "row, resampled by unit",
                    "multiplicity": _multiplicity(contents, sealed),
                    "failure_policy": "Every planned run is analysed; a failed run is reported",
                    "decision": {
                        "null_value": 0.0,
                        "direction": "greater" if up else "less",
                        "min_effect": float(sesoi) if sesoi is not None else None,
                        # a claim of equivalence is read within the margin, not past it
                        **({"claim": claims} if (claims := CLAIMS.get(_form(contents, d))) else {}),
                    },
                    "sesoi_state": "stated" if sesoi is not None else "asked_none",
                    # why the margin has its size: dropped here, it read in the first paper on
                    # three studies as a choice nobody had given a reason for
                    "sesoi_source": _reason_given(rule.get("smallest_difference_source"))
                    if sesoi is not None
                    else None,
                    "reference": _method_works(d, bool(group)),
                }
            )
            # said of the comparison the hypothesis is decided by; a pair reported beside it
            # shows its own scores against the constant in the table of the models
            if sealed and decides and read:
                decided.append(
                    (member, aid, _form(contents, d), reading,
                     main_aid.get((design, "development", str(item.get("key")))))
                )  # fmt: skip
                deciding.append(
                    (member, aid, _form(contents, d), f"{design}/{part}/{item.get('key')}")
                )
            flat = (
                _no_skill(res, item, treatments, target, control, dm, part, member)
                if planned and reading.get("no_skill")
                else None
            )
            loose = (
                _margin_holds_constant(res, item, treatments, control, dm, sesoi, member)
                if sealed and decides and read.get("conclusion") == "equivalent" and not flat
                else None
            )
            if flat or loose:
                # the scores it names, by the descriptives that hold them, so the paper may
                # print them (a number of a flag no record holds is cut to a word: "low")
                floor_tid = config_treatment.get((design, FLOOR_CONFIG))
                named = [
                    f"D-{tid}" + ("" if dm == metric else f"-{dm}")
                    + ("-sealed" if part == "sealed" else "")
                    for tid in (floor_tid, target, control)
                    if tid
                ]  # fmt: skip
                if flat and all(x[:2] != (member, flat) for x in flats):
                    flats.append((member, flat, named))
                if loose:
                    wide.append((member, loose, named))
            if planned and read.get("conclusion"):
                verdicts.append(
                    _verdict(
                        member, aid, read, _form(contents, d), interval, rule.get("text"),
                        flat=bool(flat), margin=rule.get("smallest_difference"),
                        says=says.get(f"{design}/{part}/{item.get('key')}"), span=span,
                    )
                )  # fmt: skip
            p_side = _adjusted_side(
                contents, f"{design}/{part}/{item.get('key')}", _form(contents, d)
            )
            if sealed and planned and p_side and _form(contents, d) != BELOW:
                descriptives.append(
                    {
                        "descriptive_id": f"{aid}-p",
                        "analysis_id": aid,
                        "metric_id": None,
                        "label": f"{p_side[2]}-value of {member} for {p_side[1]}",
                        "value": p_side[0],
                        "n": None,
                        "unit": "p-value",
                        "run_ids": [],
                        "basis": P_SCALE
                        if p_side[2] == "p"
                        else f"adjusted across the confirmatory hypotheses; {P_SCALE}",
                    }
                )
            bound = _at_bound(interval, control_score, dm) if sealed else None
            if bound:
                bounds.append((member, f"For {target} − {control}, {bound}."))
            comparisons.append(
                {
                    "comparison_id": aid,
                    "analysis_id": aid,
                    "role": "primary",
                    "label": f"{target} − {control}",
                    "metric_id": dm,
                    "target_treatment_id": target,
                    "control_treatment_id": control,
                    "run_ids": list(
                        dict.fromkeys(ran_in(design, target, part) + ran_in(design, control, part))
                    ),
                    # the rows the estimate was computed from, as the recount counted them
                    **_rows_used(d, counted.get((design, part)) or {}),
                    "excluded": [],
                    "estimate": float(ev.get("estimate") or 0.0),
                    "ci_low": None if spread or not interval else float(interval[0]),
                    "ci_high": None if spread or not interval else float(interval[1]),
                    "ci_level": None if spread or not interval else ci_level,
                    "read_as": _reading_of(read.get("conclusion"), rule, groups),
                    "method": method,
                    "per_seed": values or None,
                    "note": (
                        f"No interval: over {len(values)} {_SPLIT['many']} the difference ran from "
                        f"{min(values):.6g} to {max(values):.6g}, a spread, not a {span}"
                        if spread and values
                        else "; ".join(
                            x
                            for x in (
                                _adjusted_p(contents, f"{design}/{part}/{item.get('key')}")
                                if sealed
                                else _lead(read),
                                _at_bound(interval, control_score, dm) if sealed else None,
                            )
                            if x
                        )
                        or None
                    ),
                }
            )

    if grouped:
        descriptives += _group_descriptives(contents, config_treatment, treatments, main_aid)

    # a confirmation that gave no number leaves its hypothesis open, with the reason: what the
    # development rows showed still stands beside it, as a lead
    unread = {
        labels.get(str(d.get("member")), str(d.get("member"))): _no_result(contents, d)
        for d in designs
        if level == "confirmation" and (str(d.get("design")), "sealed") not in main_aid
    }
    hypotheses = []
    for d in designs:
        member = labels.get(str(d.get("member")), str(d.get("member")))
        if any(h["hypothesis_id"] == member for h in hypotheses):
            continue
        hypotheses.append(
            {
                "hypothesis_id": member,
                # whole: a statement cut mid-sentence prints "… lies wholly beyond 0…" in Methods
                # the claim: how it is decided (the design's ``statement``) is the decision rule
                "statement": _short(d.get("question") or d.get("statement"), 2000),
                # an exploration explores its hypotheses: none is a primary one it confirms
                "priority": "primary" if level == "confirmation" else "secondary",
                "status": "deferred" if (none := unread.get(member)) else "planned",
                "reason": none,
                "metric_ids": [metric],
                # the reasoning the hypothesis was stated from, as the question stage recorded it
                # before the run: a Discussion may say a result is what it predicts (an outside
                # review of I05: the equivalence in ROC AUC was presented as a finding, though
                # the recorded mechanism, a shift of the scale that keeps the order, predicts it)
                **_reasoning(contents, d),
            }
        )

    checks = []
    for d in designs:
        for i, item in enumerate(d.get("leakage") or [], start=1):
            if item.get("status") == "not_applicable":
                continue  # no model is fitted, so nothing can leak into one
            status = {"pass": "met", "fail": "violated", "warn": "violated"}.get(
                str(item.get("status")), "not_checked"
            )
            evidence = item.get("evidence") or item.get("detail") or item.get("text")
            # scoring rows with a training row's values when every unit is one row and the split
            # is by row: no row is both fitted and scored, so the assumption holds; the matches
            # are other rows (I16: "the no-copy assumption was violated ... but were not the same
            # rows", one sentence saying both)
            if singleton and group and item.get("code") == "L1.4" and status == "violated":
                status = "met"
                evidence = (
                    f"{_first_sentence(str(item.get('detail') or ''))} Each {group} holds one "
                    "row and the split is by row, so these are other rows with the same values "
                    "of the predictors, not a row both fitted and scored."
                ).strip()
            # a design may use columns whose timing the data stage left open, on the assumption
            # that they are known before the outcome: it passes, and nothing settled it (COIL's
            # record said "no open timing question among the variables" beside a limit on 72)
            unsettled = _open_timing(contents, d)
            if unsettled and item.get("code") == "L2" and status == "met":
                status = "not_checked"
                n = len(unsettled)
                evidence = (
                    "No forbidden column and no column measured after the outcome is among the "
                    f"variables. It is not settled when {n:,} of them {'is' if n == 1 else 'are'} "
                    "measured: the design assumes that they are known before the outcome."
                )
            checks.append(
                {
                    "check_id": f"{labels.get(str(d.get('member')))}-L{i}",
                    "analysis_id": next(
                        (
                            a["analysis_id"]
                            for a in analyses
                            if labels.get(str(d.get("member"))) in a["hypothesis_ids"]
                        ),
                        "A1",
                    ),
                    # what the check is of, so Methods can tell a check of the design's
                    # leakage from an assumption of a test, whose finding is a result
                    "concerns": "leakage",
                    "assumption": _short(item.get("text"), 300),
                    "status": status,
                    "evidence": _row_counts(_short(evidence, 400)),
                }
            )
    flags = _flags(contents, labels, group if singleton else None)
    if level == "exploration":
        flags.append(
            {
                "flag_id": f"L{len(flags) + 1}",
                "affected_ids": sorted(set(labels.values())),
                "severity": "warning",
                "rationale": "The designs were locked as explorations: each result was read on the "
                "development rows by the rule locked before the run, so it is a lead for a later "
                "study, not a confirmed finding"
                + (
                    "; the sealed rows were not opened"
                    if (contents.get("data") or {}).get("sealed") and not contents.get("seal")
                    else ""
                )
                + ".",
            }
        )
    flags += [
        {"flag_id": f"L{len(flags) + i}", "affected_ids": [h], "severity": "warning",
         "rationale": text}
        for i, (h, text) in enumerate(bounds, 1)
    ]  # fmt: skip
    # the precision of the sealed rows, read from each decided result's own interval, in place
    # of the power the plan estimated before the run on the development folds of another pair
    # (I05 printed "3% power" beside a result read as equivalent)
    precise = _precision_flags(decided, readings, int(sealed_rows or 0), comparisons)
    if precise:
        said = {h for h, *_ in precise}
        flags = [f for f in flags if not ("_power" in f and set(f["affected_ids"]) <= said)]
        flags += [
            {"flag_id": "", "affected_ids": [h, *keys], "severity": "warning", "rationale": text,
             "kind": "sealed_precision"}
            for h, text, keys, _ in precise
        ]  # fmt: skip
        descriptives += [
            {"descriptive_id": key, "analysis_id": None, "metric_id": None, "label": label,
             "value": value, "n": None, "unit": unit, "run_ids": [],
             "basis": "read from the interval on the sealed rows after the run"}
            for *_, values in precise
            for key, label, value, unit in values
        ]  # fmt: skip
    flags += [
        {"flag_id": "", "affected_ids": [h], "severity": "serious", "kind": "claim_lowered",
         "rationale": f"The result of {h} is a lead, not a confirmation: {_first_lower(why)}"}
        for h, why in lowered.items()
    ]  # fmt: skip
    flags += _sensitive_flags(contents, sorted(set(labels.values())))
    flags += _ethics_flags(contents, sorted(set(labels.values())))
    shifted, ranges = _shift_flags(designs, results_files, config_treatment, treatments, labels)
    flags += shifted
    descriptives += ranges
    # models that do not predict: said first among the limits, as it bounds every other reading
    flags = [
        {"flag_id": "", "affected_ids": [h], "severity": "serious", "rationale": text,
         "kind": "no_skill", "_values": named}
        for h, text, named in flats
    ] + [
        {"flag_id": "", "affected_ids": [h], "severity": "serious", "rationale": text,
         "kind": "margin_holds_constant", "_values": named}
        for h, text, named in wide
    ] + flags  # fmt: skip
    for i, flag in enumerate(flags, 1):
        flag["flag_id"] = f"L{i}"
    robust, not_run, asks = _robustness(
        contents, labels, config_treatment, main_aid, ran_in,
        {tid: str(x["name"]) for tid, x in treatments.items()},
    )  # fmt: skip
    # a family adjusted over more comparisons than the plan names is a deviation, and the p
    # the paper prints is the planned family's when no conclusion changes by it
    family_deviation, planned_p = _family_deviation(contents, deciding)
    not_run += _withdrawn(contents)
    if family_deviation:
        not_run.insert(0, family_deviation)
        for x in descriptives:
            p = planned_p.get(str(x.get("descriptive_id")))
            if p is not None:
                x["value"] = p
    # one that compares something else (nothing held equal) is shown and doubts nothing
    alike = [c for c in robust if asks.get(c["comparison_id"]) != "another"]
    open_to = _rests_on(comparisons, alike, analyses)
    for x in verdicts:
        mine = [o for o in open_to if o[0] in x["analysis_ids"]]
        # only what no row can settle withholds the claim: the other answer comes from the values
        # nobody has. Any other alternative is told beside the answer, which stays the main
        # comparison's (``logos_execution.answer``: a price read with its known slips in it)
        turned = [text for _, c, text, turn in mine if turn and asks.get(c) == "unknown"]
        mine = [(c, text) for _, c, text, turn in mine
                if not (turn and asks.get(c) == "unknown")]  # fmt: skip
        if turned:
            # how far the unknown outcomes would have to lie, where Execution computed it
            would = [
                str(w)
                for r in contents.get("results") or []
                if r.get("part") == "sealed"
                and labels.get(str(r.get("member"))) == x["hypothesis_id"]
                for w in r.get("if_blanks_differ") or []
            ]
            x["reason"] += ". " + " ".join(turned)
            x["assessment"] = {
                "value": "inconclusive",
                "codes": ["planned_alternative_disagrees"],
                "reason": " ".join([*turned, *would]),
            }
        if mine:
            x["reason"] += ". " + " ".join(text for _, text in mine)
            flags.append({"flag_id": f"L{len(flags) + 1}", "severity": "serious",
                          "affected_ids": [x["hypothesis_id"], *(c for c, _ in mine)],
                          "rationale": " ".join(text for _, text in mine),
                          "kind": "sensitivity"})  # fmt: skip
        concluded = (contents.get("conclusions") or {}).get(
            next((m for m, h in labels.items() if h == x["hypothesis_id"]), "")
        )
        if concluded:
            x["reason"] += f". What the researcher concluded from it: {_short(concluded, 1500)}"
    comparisons += robust
    descriptives += _planned_tables(contents, main_aid, metric)
    descriptives += _secondary(results_files, config_treatment, treatments, ran_in, metric)
    added, explored, secondary = _explored(contents, labels, metric, at, files, config_treatment)
    analyses += secondary
    descriptives += explored
    # the numbers a flag states are values of the record: the power the design had is a
    # descriptive of its own, and a flag names the descriptives whose values it gives
    for flag in flags:
        low, power = flag.pop("_power", (None, None))
        for key, value, which in (("P", power, ""), ("PL", low, ", lower figure of its range")):
            if value is None:
                continue
            descriptives.append(
                {
                    "descriptive_id": f"{key}-{flag['flag_id']}",
                    "analysis_id": None,
                    "metric_id": None,
                    "label": "Power of the design to show the smallest difference that matters, "
                    f"estimated before the run{which}",
                    "value": float(value),
                    "n": None,
                    "unit": "share",
                    "run_ids": [],
                    "basis": "estimated by Experimental Design before any result",
                }
            )
            flag["affected_ids"] = [*flag["affected_ids"], f"{key}-{flag['flag_id']}"]
        held = {d["descriptive_id"] for d in descriptives}
        flag["affected_ids"] = [
            *flag["affected_ids"],
            *(k for k in flag.pop("_values", []) if k in held and k not in flag["affected_ids"]),
        ]

    artifacts = [
        {
            "artifact_id": f"F{i}",
            "kind": _kind(name),
            "uri": f"package/{name}",
            "sha256": digest,
            "size_bytes": len(files.get(name, "").encode("utf-8")),
            "media_type": _media(name),
            "run_id": None,
            "deviation_id": None,
            "access": "open",
            "included": name in files,
            "withheld_reason": None if name in files else "binary file of the package",
            "checksum_verified": name in files,
        }
        for i, (name, digest) in enumerate(sorted(sums.items()), start=1)
    ]
    env = (
        next(
            (r.get("environment") for r in results_files if isinstance(r.get("environment"), dict)),
            {},
        )
        or {}
    )
    listing = next((n for n in sorted(sums) if n.startswith("results/")), None)
    splits = json.loads(files.get("splits.json") or "{}")
    lock_hash = str(
        next(
            (
                m.get("lock_hash")
                for m in (protocols.values())
                if isinstance(m, dict) and m.get("lock_hash")
            ),
            "",
        )
        or sums.get(f"protocols/{first['design']}.json", "")
    )
    spec_hash = sums.get(f"protocols/{first['design']}.json", lock_hash) or "0" * 64
    package = {
        "schema": SCHEMA,
        "erp_id": "erp-" + str((trace.get("package") or {}).get("object_id", "package")),
        "version": 1,
        "supersedes_version": None,
        "status": "complete" if not contents.get("not_computed") else "partial",
        "generated_at": at,
        "generated_by": "execution workspace research package",
        "conventions": {
            "timezone": "UTC",
            # how the record counts and rounds, for a reader repeating a value: it states none
            "notes": [],
        },
        "protocol": {
            "specification": {
                "ees_id": str(
                    ((contents.get("trace") or {}).get("family") or {}).get("object_id") or "family"
                ),
                "version": 1,
                "sha256": spec_hash,
                "document_artifact_id": None,
                "title": _short(contents.get("title"), 300),
                "question": _short(q.get("text") or first.get("question"), 600),
                "objective": _short(_objective(q) or q.get("text") or first.get("question"), 600),
                **({"objective_as_recorded": True} if _objective(q) else {}),
                # what the answer is for and who uses it: Methods says both (TRIPOD+AI asks for
                # the intended use and users), and the package held them while the record did not
                **{f"intended_{k}": _short(v, 600) for k, v in _serves(question).items()},
                "population": _short(est.get("population") or "the rows of the data", 400),
                **({"outcome": outcome} if outcome else {}),
                "claim_kind": _claim(est.get("claim")),
                "classification": {
                    "objectives": ["prediction", "comparison"]
                    if first.get("question_type") in ("predict", "compare_methods")
                    else ["comparison"],
                    # the plan claims a cause only where the source says a lot made the groups
                    "methods": ["controlled_experiment"]
                    if est.get("claim") == "causal"
                    else ["observational_evaluation" if first in grouped else "offline_evaluation"],
                    "strategy": "exploratory" if level == "exploration" else "confirmatory",
                    "result_kinds": [
                        *([] if first in grouped else ["model"]),
                        "empirical_finding",
                    ],
                    "templates": [],
                },
                "units": [
                    {
                        "unit_id": "row",
                        "name": "Row",
                        "definition": f"one row; each {group} value holds one row"
                        if singleton
                        else _short(est.get("unit") or "one row of the data", 200),
                        "nested_in": None if singleton else group,
                    }
                ]
                + (
                    [
                        {
                            "unit_id": group,
                            "name": meaning or group,
                            "definition": f"rows sharing {group} ({meaning or 'a unit'}) are "
                            + (
                                "one independent unit"
                                if first in grouped
                                else "kept on one side of every split and resampled together"
                            ),
                            "nested_in": None,
                        }
                    ]
                    if group and not singleton
                    else []
                ),
                "factors": [
                    {
                        "factor_id": "model",
                        "name": "Group of rows" if first in grouped else "Model",
                        "role": "treatment",
                        "levels": list(treatments),
                    },
                    {
                        "factor_id": "origin",
                        "name": f"Evaluation {_SPLIT['one']}",
                        "role": "block",
                        "levels": [str(k) for k in range(1, origins + 1)]
                        + (["sealed"] if sealed_parts else []),
                    },
                ],
                "inputs": [
                    {
                        "group_id": "F",
                        "name": "Columns held equal between the groups"
                        if first in grouped
                        else _group_name(data, features),
                        "columns": len(features),
                        "known_at": "before the outcome",
                        "used": True,
                        "note": None,
                        "column_names": features,
                    }
                ]
                if features or first not in grouped
                else [],
                "treatments": list(treatments.values()),
                "metrics": [
                    {
                        "metric_id": metric,
                        "name": _named(metric),
                        "definition": _group_estimand(first, metric)
                        if first in grouped
                        else _metric_definition(metric, outcome, sealed_parts)
                        + _imbalance(designs),
                        "unit": _group_unit(first, metric) if first in grouped else "score",
                        # which side is better, as the ED standard says of the metric (a Brier
                        # score is better lower: I08's record first said "higher")
                        "direction": _direction(metric) or "higher",
                        # the development reads a mean over the origins; the confirmation scores
                        # each locked model once, on all the sealed rows
                        "aggregation": "one estimate on the development rows and one on the "
                        f"{_n(seal['rows'])} sealed rows"
                        if first in grouped and sealed_parts
                        else "one estimate on all the rows read"
                        if first in grouped
                        else f"mean over {origins} development {_SPLIT['many']}; once "
                        f"on the {_n(seal['rows'])} sealed rows"
                        if sealed_parts
                        else f"mean over {origins} {_SPLIT['many']}",
                        "granularity": "every row of the two groups"
                        if first in grouped
                        else f"scoring rows of one {_SPLIT['one']}, or the whole sealed part"
                        if sealed_parts
                        else f"scoring rows of one {_SPLIT['one']}",
                        "primary": True,
                        **_metric_range(metric, first in grouped),
                    }
                ]
                + _secondary_metrics(
                    descriptives, metric, origins, int(seal["rows"]) if sealed_parts else 0
                ),
                "hypotheses": hypotheses,
                "analyses": analyses,
                "decision_rule": _decision_rules(designs, labels),
                **({"literature_search": said} if (said := _search_said(question)) else {}),
                "exclusion_rule": (
                    f"Rows with no outcome are left out of the comparison{_no_outcome(contents)}"
                    if first in grouped
                    else "Rows with no outcome are left out of fitting and scoring"
                )
                + _none_removed(data, results_files, source_rows),
                "prior_knowledge": list(
                    dict.fromkeys(
                        # whole: a text cut at a length prints "…its format was c…." in Methods
                        _short(d.get("known_before"), 2000)
                        for d in designs
                        if d.get("known_before")
                    )
                )[:3]
                or ["Not recorded"],
                "tuning": (
                    tuned := _tuning(first, ran[str(first["design"])], metric, sealed_parts)
                ),
                # why nothing was tuned, and at what the settings were held, in the plan's words
                "tuning_reason": _chosen_why(first, "validation.tuning")
                if tuned == "none"
                else None,
                "preprocessing": [
                    {
                        "step": own_labels.get(s)
                        or _step(s, files.get(f"code/{first['design']}.py", "")),
                        "fitted_on": _learned_on(sealed_parts),
                    }
                    for s in dict.fromkeys(
                        s
                        for d in designs
                        for s in (d.get("validation") or {}).get("learned_in_fold") or []
                    )
                    # a declared method that is a model of its own is a treatment, not a step
                    if own_labels.get(s) not in {t["name"] for t in treatments.values()}
                ],
            },
            "lock": {
                "ees_version": 1,
                "ees_sha256": spec_hash,
                "matrix_sha256": spec_hash,
                "frozen_at": at,
                "frozen_by": "project_manager",
            },
            "amendments": [],
            "deviations": [
                _deviation(i, x, at)
                for i, x in enumerate(_once(contents.get("deviations") or []), 1)
            ]
            + [
                {
                    **x,
                    "deviation_id": f"D{len(_once(contents.get('deviations') or [])) + i}",
                    "declared_at": at,
                }
                for i, x in enumerate(not_run, 1)
            ],  # fmt: skip
        },
        "design": {
            "matrix_id": "family",
            "ees_version": 1,
            "sha256": spec_hash,
            "generation_mode": "full",
            "jobs": jobs,
            "randomization": {
                "method": _split_rule(
                    first.get("validation") or {},
                    seal if sealed_parts else None,
                    data,
                    singleton,
                    fits_nothing=first in grouped,
                ),
                # how the rows came into the groups compared: another thing than the split
                **(
                    {"assignment": _short(first["assignment"], 600)}
                    if first in grouped and first.get("assignment")
                    else {}
                ),
                # how the sealed rows were drawn, apart from their count: a paper on several
                # studies says it once for those that drew them alike
                "drawn": _drawn(data, seal, group, singleton) if sealed_parts else "",
                # what the models that score the sealed rows learned on, where models are fitted
                "fitted_on": EVERY_DEVELOPMENT_ROW
                if sealed_parts and first.get("question_type") not in FITS_NOTHING
                else "",
                "seeds": [],
                "splits": [
                    {
                        "split_id": "sealed",
                        "seed": 0,
                        "method": (
                            f"time-ordered later block ({_words(seal.get('method'))}): "
                            f"the last {_n(seal['rows'])} rows in arrival order, kept aside before "
                            "any look at the outcome"
                            if _SPLIT["later"]
                            else f"sealed part ({_words(seal.get('method'))}): {_n(seal['rows'])} "
                            "rows kept aside before any look at the outcome"
                            + _seal_draw(data, seal, group, singleton)
                        )
                        + (f", with every {group} on one side" if group and not singleton else ""),
                        "hash": str(seal.get("id") or "seal"),
                        "n_train": int(data.get("rows") or 0) - int(seal["rows"]),
                        "n_test": int(seal["rows"]),
                        "facts": {},
                        # a comparison of groups trains nothing on the rows it read first
                        **({"parts": ["development", "sealed"]} if first in grouped else {}),
                    }
                ]
                if sealed_parts
                else [],
            },
        },
        "execution": {"started_at": at, "runs": runs, "attempts": [], "resource_usage": []},
        "results": {
            "observations": [
                {
                    "observation_id": f"O-{by_group[(str(r['design']), str(r['part']))]}",
                    "run_id": by_group[(str(r["design"]), str(r["part"]))],
                    "attempt_id": None,
                    "metric_id": metric,
                    "status": "recorded",
                    "value": float(x["evidence"]["estimate"]),
                }
                for r in results_files
                if (str(r.get("design")), str(r.get("part"))) in by_group
                for x in (r.get("items") or [])[:1]
                if (x.get("evidence") or {}).get("estimate") is not None
                and (x.get("metric") or metric) == metric
            ]
            + [
                {
                    "observation_id": f"O-{tid}-sealed",
                    "run_id": f"{tid}-sealed",
                    "attempt_id": None,
                    "metric_id": metric,
                    "status": "recorded",
                    "value": scored[(tid, "sealed")],
                }  # fmt: skip
                for tid in treatments
                if sealed_parts and (tid, "sealed") in scored
            ]
            # each secondary metric the record declares, scored once on the sealed rows by the
            # same run (C01's Table 2 left its Brier column empty: only the primary was observed)
            + [
                {
                    "observation_id": f"O-{tid}-sealed-{m}",
                    "run_id": f"{tid}-sealed",
                    "attempt_id": None,
                    "metric_id": m,
                    "status": "recorded",
                    "value": v,
                }
                for (tid, part, m), v in also.items()
                if sealed_parts and part == "sealed" and tid in treatments and _direction(m)
            ]
            # the score of each development run, by origin: a record of an exploration holds no
            # sealed run, and one with no observation at all reads as a proposal with no result
            # (I08: the claim ceiling fell to "none" and the argument had no main claim)
            + [
                {
                    "observation_id": f"O-{tid}-o{k}" + ("" if m == metric else f"-{m}"),
                    "run_id": f"{tid}-o{k}",
                    "attempt_id": None,
                    "metric_id": m,
                    "status": "recorded",
                    "value": float(v),
                }
                for (tid, m), values in folds.items()
                if not sealed_parts and tid in treatments and (m == metric or _direction(m))
                for k, v in enumerate(values[:origins], start=1)
                if v is not None
            ],
            "descriptives": descriptives,
            "comparisons": comparisons,
            "verdicts": verdicts,
            "checks": checks,
            "flags": flags,
            "failures": [],
            "added_analyses": added,
        },
        "artifacts": artifacts,
        "figures": [],
        # the calibration of the deciding models on the sealed rows, by tenths of the predicted
        # probability: a paper on several studies draws them side by side
        **({"calibration": curves} if (curves := _curves(contents, config_treatment)) else {}),
        "provenance": {
            "data": [
                {
                    "data_id": "data",
                    "name": _short(data.get("dataset") or "the clean data version", 200),
                    "version": f"release {data['version']} of the cleaned data"
                    if data.get("version")
                    else None,
                    "uri": f"dataset-version:{splits.get('clean_version_id', 'unknown')}",
                    "sha256": str(splits.get("clean_sha256") or "0" * 64),
                    "personal_data": bool((data.get("table") or {}).get("personal")),
                    **(
                        {"described_as": said} if (said := _short(data.get("context"), 300)) else {}
                    ),
                    **({"prepared": done} if (done := _prepared(data)) else {}),
                    "rows": int(data.get("rows") or splits.get("rows") or 0),
                    "columns": int((data.get("table") or {}).get("columns") or len(features) + 1),
                    "classes": {},
                    "facts": _data_facts(contents, features),
                    "data_kind": "published",
                }
            ],
            # what a reader runs: the package's own scripts, each by its command in the README
            "code": [
                {
                    "code_id": name.removesuffix(".py"),
                    "entrypoint": name,
                    "command": command,
                    "sha256": sums[name],
                }
                for name, command in SCRIPTS
                if name in sums
            ],
            "environments": [
                {
                    "environment_id": "sandbox",
                    "runtime": _runtime(files.get("README.md") or "", env),
                    # each result names the software it was computed with, and its versions
                    "lockfile": listing,
                    "lockfile_sha256": sums[listing],
                    "packages": sum(1 for v in env["libraries"].values() if v),
                    "hardware": str(env.get("machine") or "unknown"),
                    "os": env.get("system"),
                }
            ]
            # an older package names none: "the 0 packages pinned" was printed of it
            if env.get("libraries") and listing
            else [],
        },
        "quality": {
            "gates": [
                {
                    "gate_id": f"QG{i:02d}",
                    "name": _short(r.get("topic"), 120),
                    # a topic a reporting guideline asks about and the package does not tell (who
                    # paid for the study) is for the author to add, not a check that failed
                    "status": "passed" if r.get("state") == "held" else "waived",
                    "evidence_refs": [],
                    "rationale": r.get("why")
                    if r.get("state") == "held"
                    else r.get("why")
                    or "The research package does not tell it; the author adds it",
                    "reviewer": None if r.get("state") == "held" else "author",
                    "decided_at": None,
                }
                for i, r in enumerate(contents.get("reporting") or [], start=1)
            ],
            # what the evidence rests on: an exploration a lead (E1), a confirmation on rows kept
            # aside within one study (E3); the conditions are the reasons and limits it carries
            "assurance": {
                "target": "E1" if level == "exploration" else "E3",
                # what was reached, not what was planned: nothing is confirmed when every claim
                # was lowered or gave no result
                "achieved": "E1"
                if level == "exploration" or len(lowered) + len(unread) >= len(hypotheses)
                else "E3",
                "unmet": [f"{h}: {_short(why, 300)}" for h, why in (lowered | unread).items()],
                "conditions": list(
                    dict.fromkeys(
                        [
                            _short(r, 300)
                            for d in designs
                            for r in (d.get("ceiling") or {}).get("reasons") or []
                        ]
                        + [f["rationale"] for f in flags[:6]]
                    )
                ),
            },
            "validation": {"missing_items": [], "checksum_failures": [], "warnings": []},
        },
    }
    spec = package["protocol"]["specification"]
    package["figures"] = _figures(
        comparisons,
        analyses,
        spec["metrics"],
        kept_apart=any(r.get("part") == "sealed" for r in contents.get("results") or []),
    )
    outcome = spec.get("outcome") or {}
    measured = _first_lower(_called(outcome.get("meaning"), 70)) or "the outcome"
    for f in package["figures"]:
        f["y"]["label"] = f["y"]["label"].replace(str(outcome.get("column")), measured)
    package["figures"] += _delivered_figures(contents, config_treatment, treatments, measured)
    return package


# ---- what the package holds beyond its main comparisons ----------------------------------------

#: The sources of a package limit that are limits of this study's evidence: a check of the dry
#: run (with the researcher's answer, which the plan's critic carries), the power diagnosis and
#: the reviewer of the results. The plan critic's other points read the protocol's text before
#: the run, which the run then settled (C01: "the bootstrap unit is not confirmed" while the
#: results resampled 128 units), so as limits they make the paper contradict its record; the rest
#: of the list is the Workspaces' own process (the Question Workspace's phase checks, the names of
#: the data scans, the literature screening, leads no question took up, a request to another
#: Workspace, the level label the analyses carry): kept in the package, never a limit a reader
#: weighs.
#: A product replaced by a corrected one (``products``) bears on every number.
STUDY_LIMITS = ("dry_run", "diagnosis", "review", "products")
#: How the data stage words a finding the researcher kept (``logos_dataset.decisions``).
KEPT = re.compile(r"^([\w-]+) on ([\w, -]+) kept as it is: (.+)$", re.DOTALL)


#: The data stage's notes that are its own process, not limits of the study.
DATA_PROCESS = re.compile(r"^(?:score \S+ with |A step the agent wrote as code )")


#: ``logos_dataset.handoff.PHASE_EXIT``: a criterion of the data stage's own process not met when
#: it moved on (I16: "1 patterns still pending in the candidate registry"), not a limit of what
#: the study's evidence shows; what such a criterion bears on comes on as its own limit
PHASE_EXIT = "phase_exit_unmet"


#: Where ``build`` puts what the Data Workspace settled of the data's context.
SETTLED = "settled_context"

#: How a critique of the preparation says that the handoff leaves a fact out.
UNSAID = re.compile(
    r"^(?:the )?(?:handoff|report|dossier|datasheet)s? (?:do|does) not "
    r"(?:\w+ly )?(?:record|state|say|document|mention)s? (?:that |whether )?",
    re.IGNORECASE,
)
#: The least share of the missed fact's words a documented statement holds to be that fact.
SAME_FACT = 0.6


#: Words that carry no fact of their own.
GRAMMAR = frozenset(
    "the and are was were been that this these those for from with not nor but its has have had "
    "any all each per can may which who whose into than then also".split()
)


def _fact_words(text: str) -> set[str]:
    """The words a fact is told by: its nouns, verbs and numbers, a plural as its singular."""
    words = re.findall(r"[a-z]{3,}|\d+", text.lower())
    return {w.removesuffix("s") for w in words if w not in GRAMMAR}


def _settled(point: str, context: Json) -> str:
    """The fact a critique says the handoff leaves out, as the data's documentation states it and
    with what the Data Workspace drew from it, or "" when no statement it settled holds it.
    COIL's critic wrote "the handoff does not explicitly record that attributes 1–43 are
    zip-code-derived area aggregates", the Data Workspace had settled exactly that from the
    documentation, and the paper told its reader the point was unclear."""
    said = UNSAID.match(point)
    if said is None:
        return ""
    missed = _fact_words(re.split(r", so |[.;]", point[said.end() :], maxsplit=1)[0])
    if not missed:
        return ""

    def share(text: str) -> float:
        return len(missed & _fact_words(text)) / len(missed)

    found = [
        (share(clause), clause.strip(), str(item.get("implication") or "").strip())
        for item in context.get("understanding") or []
        for e in item.get("evidence") or []
        for clause in re.split(r"(?<=[.;])\s+", str(e.get("quote") or ""))
    ]
    best = max(found, key=lambda x: x[0], default=(0.0, "", ""))
    if best[0] < SAME_FACT:
        return ""
    told = [f"The data's documentation states: “{best[1].rstrip('.;')}”.", best[2]]
    # what stays unknown of the same thing, with what cannot be done for it
    for x in context.get("unknowns") or []:
        what, follows = str(x.get("what") or ""), str(x.get("implication") or "")
        if follows and len(missed & _fact_words(what)) >= 2:
            told.append(f"Not known: {_first_lower(what.rstrip('.'))}. {follows}")
    return " ".join(t for t in told if t)


def _open_timing(contents: Json, design: Json) -> list[str]:
    """The columns a design's models read whose time of measuring the data stage left open."""
    used = set(design.get("features") or [])
    return [
        str(c)
        for x in (contents.get("data") or {}).get("limitations") or []
        if x.get("kind") == "timing_open"
        for c in x.get("columns") or []
        if c in used
    ]


def _data_limit(contents: Json, text: str) -> str:
    """A limit the data stage handed on, as a limit of the study: "" for its process (a phase
    criterion not met), and, for a limit on columns no model read, the fact that the models left
    them out and why, not what the recipe did to them (I16: "taken out as missing, with a flag
    beside each column" became "we … used column flags" for three columns no model used)."""
    data = contents.get("data") or {}
    handed = next((x for x in data.get("limitations") or [] if x.get("text") == text), {})
    kind = str(handed.get("kind") or "")
    if kind == PHASE_EXIT:
        return ""
    used = {f for d in contents.get("designs") or [] for f in d.get("features") or []}
    if kind == "critique" or text.startswith(OPEN_PREFIX):
        point = text.removeprefix(OPEN_PREFIX).split(OPEN_SUFFIX, 1)[0].strip().rstrip(".")
        # a point left undecided about columns no model reads changes nothing the models read or
        # how their rows were scored: the data stage's record keeps it, the Limitations do not
        # (an outside review of I16: "A preparation reviewer proposed removing group-wise
        # sealing" on person_id, "may have proposed retaining the original column unused" on
        # the dropped fnlwgt, both kept as limits of the evidence)
        known = {str(c.get("name")) for c in data.get("columns") or [] if c.get("name")} | {
            str(c) for x in data.get("limitations") or [] for c in x.get("columns") or []
        }
        named = [c for c in known if re.search(rf"(?<![\w]){re.escape(c)}(?![\w])", point)]
        if used and named and not any(c in used for c in named):
            return ""
        # what the critic missed in the handoff, and the data's own documentation says, is a fact
        # of the data with what follows from it, not an open question
        if settled := _settled(point, data.get(SETTLED) or {}):
            return settled
        # otherwise said as an open question of the preparation, in its own words, never as what
        # a reviewer or "a critique" said, and as a proposal left open, so the writer cannot read
        # its imperative ("retain the column unused") as what the preparation did (I16 run 4:
        # "the preparation handoff instead specified retaining the original column unused")
        return (
            f"An open question about the data preparation, left undecided: {_first_lower(point)}."
            if point
            else ""
        )
    columns = [str(c) for c in handed.get("columns") or []]
    if kind == "timing_open" and used and columns:
        # an open timing question limits only the columns a model reads (I16: "when 15 columns
        # are measured is not settled" named fnlwgt, person_id and four columns no model used)
        read = [c for c in columns if c in used]
        if not read:
            return ""
        if len(read) < len(columns):
            head, _, assumed = text.partition(" is not settled: ")
            rest = assumed.rsplit(": ", 1)[0] if ": " in assumed else assumed
            return (
                f"when the {len(read)} columns the models read are measured is not settled: "
                f"{rest}: {', '.join(read)}"
            )
    # the columns the limit names (a package before they were carried: the column names in it)
    named = [str(c) for c in handed.get("columns") or []] or [
        str(c.get("name"))
        for c in data.get("columns") or []
        if c.get("name") and re.search(rf"(?<![\w]){re.escape(str(c.get('name')))}(?![\w])", text)
    ]
    # only a limit on what the cells of the columns mean is one of the models' inputs; a critique
    # or a recipe step that names a column (an identifier, a dropped weight) is not (I16:
    # "the split-by-person constraint is unnecessary" named person_id)
    if kind != "code_meaning_unknown" or not used or not named or any(c in used for c in named):
        return text
    why = text.split(": ", 1)[0].strip()
    left = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
    # why they were left out (``logos_design.ceiling.data_level``: the data stage holds a column
    # whose missing cells have no known reason at exploration, and a confirmation reads only
    # columns held at confirmation)
    rule = (
        ", and a confirmatory model reads no column whose missing cells have no known reason"
        if kind == "code_meaning_unknown"
        else ""
    )
    return f"The models did not use {left}; {why}{rule}."


def _members_in(text: str, labels: dict[str, str]) -> list[str]:
    return [h for m, h in labels.items() if m and m in text]


def _flags(contents: Json, labels: dict[str, str], row_unit: str | None = None) -> list[Json]:
    """The limits of the study's evidence, one flag each (a limit two hypotheses share is one
    flag on both): the study's own sources (``STUDY_LIMITS``) and the data decisions the
    researcher took (a limit the data stage kept whose words are the reason of a decision)."""
    found: dict[str, list[str]] = {}
    powers: dict[str, Any] = {}  # a power limit's text: the power it states
    # what sort of limit each is, in the record's own names: the kind the data stage filed it
    # under, the code of the design check that found it, else its source. A paper on several
    # studies says the limits of one kind once.
    sort: dict[str, str] = {}
    filed = {
        _short(x.get("text"), 2000): str(x["kind"])
        for x in (contents.get("data") or {}).get("limitations") or []
        if x.get("kind")
    }
    # how each design's power was diagnosed (``logos_design.diagnosis``), by its member
    methods = {
        str(d.get("member")): (d.get("diagnosis") or {}).get("method")
        for d in contents.get("designs") or []
    }
    planned = [_short(x.get("text"), 2000) for x in contents.get("limitations") or []
               if x.get("source") == "plan"]  # fmt: skip
    for x in contents.get("limitations") or []:
        source = str(x.get("source") or "")
        text = _short(x.get("text"), 2000)
        of_kind = (filed.get(text) if source == "data" else x.get("code")) or source
        if source == "diagnosis":
            text = _power_limit(x, methods.get(str(x.get("member") or "")))
        elif source == "dry_run":
            # what the check found (the first sentence of its detail: the dry run states the
            # finding, then advises the researcher, ``logos_design.check``) with the researcher's
            # answer the plan's critic carries in its closing parentheses; the check's name is
            # what it hoped to see and its advice is what to do, neither a fact of the study (C01:
            # "if they are the same unit … ask the data stage" became "the split does not group
            # by it", while the split kept every sample code on one side)
            answered = next((p for p in planned if p.startswith(text)), "")
            seen = _row_counts(_first_sentence(str(x.get("detail") or ""))) or text
            answer = _closing_note(answered)
            # rows matching training rows when every unit is one row: no row was scored and
            # trained on, the matches are other rows with the same values (I16: "the check that
            # no scoring row was a copy of a training row was violated")
            if row_unit and x.get("code") == "L1.4":
                seen += (
                    f" Each {row_unit} holds one row and the split is by row, so these are other "
                    "rows with the same values of the predictors, not a row both fitted and scored."
                )
            text = _short(f"{seen} {answer}" if answer else seen, 2000)
        elif source == "data":
            # a limit the data stage hands on is a limit of the study (a finding kept as it is,
            # a unit it could not establish, a code whose meaning is unknown, columns whose
            # timing is assumed), except its own process: the metric it advised
            # (``logos_dataset.decisions``: "score <outcome> with …") and how a step was built
            # (``logos_dataset.verify.CODE_LIMITATION_TEXT``)
            text = "" if DATA_PROCESS.match(text) else _data_limit(contents, text)
        elif source not in STUDY_LIMITS:
            text = ""
        if not text:
            continue
        member = str(x.get("member") or "")
        named = (
            [labels[member]] if member in labels else _members_in(str(x.get("on") or ""), labels)
        )
        found.setdefault(text, [])
        sort.setdefault(text, str(of_kind))
        found[text] += [h for h in (named or sorted(set(labels.values()))) if h not in found[text]]
        if source == "diagnosis":
            powers[text] = (x.get("power_at_the_margin_low"), x.get("power_at_the_margin"))
    # Findings of one kind the researcher kept, each on its own column, are one limit of the
    # data, said where the first stands (I05: three "missing_word … kept as it is" notes, one a
    # column, made three limitations of one decision).
    kinds: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for text, ids in found.items():
        if KEPT.match(text):
            kinds.setdefault((text.split(" on ", 1)[0], tuple(ids)), []).append(text)
    meanings = _meanings(contents)
    kept = {texts[0]: _kept(texts, meanings) for texts in kinds.values()}
    sort |= {kept[text]: sort[text] for text in kept}
    found = {
        kept.get(text, text): ids
        for text, ids in found.items()
        if text in kept or not KEPT.match(text)
    }
    return [
        {
            "flag_id": f"L{i}",
            "affected_ids": sorted(ids),
            "severity": "warning",
            "rationale": text,
            "kind": sort[text],
            **({"_power": powers[text]} if powers.get(text, (None, None))[1] is not None else {}),
        }
        for i, (text, ids) in enumerate(found.items(), start=1)
    ]


def _kept(texts: list[str], meanings: dict[str, str]) -> str:
    """Findings of one kind the researcher kept, as one limit: the columns kept for one reason
    named together, with the reason once (COIL: "extreme_values on mgodrk kept as it is: …" stood
    three times over with the same reason, a line for each column)."""
    reasons: dict[str, list[str]] = {}
    kind = ""
    for text in texts:
        m = KEPT.match(text)
        kind = m[1].replace("_", " ")
        reasons.setdefault(m[3].strip(), []).extend(x.strip() for x in m[2].split(","))
    said = []
    for reason, columns in reasons.items():
        named = list(dict.fromkeys(columns))
        kept = "it is" if len(named) == 1 else "they are"
        said.append(f"{kind} on {_columns(named, meanings)} kept as {kept}: {reason}")
    return " ".join(x[0].upper() + x[1:] for x in said)


def _first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.!?])(?:\s|$)", text.strip())
    return m.group(1) if m else text.strip()


#: A count of rows in the words of a design check ("1277 of the 6875 scoring rows").
ROW_COUNT = re.compile(r"(?<![\w.,])\d{4,}(?= (?:of the \d|scoring rows?\b))")


def _row_counts(text: str) -> str:
    """The counts of rows a design check gives, printed as the paper prints counts: a package
    sealed before ``logos_design.check`` printed them so holds them bare."""
    return ROW_COUNT.sub(lambda m: _n(m.group()), text)


def _closing_note(text: str) -> str:
    """The text inside a statement's closing parentheses (nested ones kept), or ""."""
    text = text.rstrip()
    if not text.endswith(")"):
        return ""
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(text[i], 0)
        if depth == 0:
            return text[i + 1 : -1].strip()
    return ""


#: The conclusion of the locked rule that supports each form of hypothesis.
CLAIMED = {"equivalence": "equivalent"}


def _precision_flags(
    decided: list[tuple[str, str, str, Json, str | None]],
    readings: dict[str, Json],
    rows: int,
    comparisons: list[Json],
) -> list[tuple[str, str, list[str], list[tuple[str, str, float, str]]]]:
    """For each hypothesis decided on the sealed rows: how wide its interval was against its
    margin, and, when the rule did not reach what the hypothesis claims while the same pair on
    the development rows did, that the sealed rows lacked the precision to show it, which is no
    evidence that it is absent (an outside review of I05: development −0.024 [−0.030, −0.017],
    sealed −0.015 [−0.030, 0.001], reported as "not shown" and nothing more)."""
    by_id = {c["comparison_id"]: c for c in comparisons}
    out = []
    for member, aid, form, reading, dev_aid in decided:
        d = reading.get("decision") or {}
        interval = d.get("interval")
        margin = (reading.get("sensitivity") or {}).get("true_difference")
        if not isinstance(interval, list) or len(interval) != 2 or not margin:
            continue
        half = (float(interval[1]) - float(interval[0])) / 2
        text = (
            f"On the {_n(rows)} sealed rows the 95% interval of {member}'s difference had a "
            f"half-width of {half:.2g}, against a margin of {float(margin):g}"
        )
        # no power computed after the run from the observed spread: the half-width against the
        # margin says the same without it (an outside review of I05 v3 on "post-run power")
        # the numbers the limit states are values of the record, so the paper may print them
        values = [(f"W-{member}", "Half-width of the 95% interval on the sealed rows", half,
                   "value")]  # fmt: skip
        keys = [aid, *(k for k, *_ in values)]
        claimed = CLAIMED.get(form, "better_meaningful")
        dev = readings.get(str(reading.get("key", "")).replace("/sealed/", "/development/"))
        dev_d = (dev or {}).get("decision") or {}
        if (
            d.get("conclusion") != claimed
            and dev_d.get("conclusion") == claimed
            and dev_aid in by_id
        ):
            c = by_id[dev_aid]
            text += (
                f". On the development rows, a lead read by the same rule, the same difference "
                f"({c['label']}) was {c['estimate']:.3f} (95% interval {c['ci_low']:.3f} to "
                f"{c['ci_high']:.3f}), which the rule reads as what {member} claims; on the "
                f"sealed rows the interval was too wide to show it, so {member} not being "
                "shown there is a lack of precision, not evidence that the difference is absent"
            )
            keys.append(dev_aid)
        out.append((member, text + ".", keys, values))
    return out


def _shift_flags(
    designs: list[Json],
    results_files: list[Json],
    config_treatment: dict[tuple[str, str], str],
    treatments: dict[str, Json],
    labels: dict[str, str],
) -> tuple[list[Json], list[Json]]:
    """When a design's baseline model scored on the sealed rows outside the range of its own
    development folds, the sealed part read differently from the rows the plan was built on: a
    limit on how far its results carry (an outside review of I05: ROC AUC 0.76 over the folds,
    0.83 on the sealed rows, and calibration slopes near 1 on the folds but 1.5 on the sealed
    rows, which the paper never mentioned). The fold range is a value of the record."""
    flags: list[Json] = []
    values: list[Json] = []
    seen: set[str] = set()
    for d in designs:
        design = str(d.get("design"))
        base = next(
            (str(c.get("id")) for c in d.get("configs") or [] if c.get("role") == "baseline"),
            None,
        )
        tid = config_treatment.get((design, base or ""))
        if not tid or tid in seen:
            continue
        dev = next((r for r in results_files if r.get("design") == design
                    and r.get("part") == "development"), None)  # fmt: skip
        sealed = next((r for r in results_files if r.get("design") == design
                       and r.get("part") == "sealed"), None)  # fmt: skip
        if not dev or not sealed:
            continue
        said, keys = [], []
        for arm in dev.get("arms") or []:
            m = str(arm.get("metric") or "")
            folds = [float(v) for v in arm.get("by_fold") or []]
            if arm.get("config") != base or not folds or _direction(m) is None:
                continue
            on = next((float(a["value"]) for a in sealed.get("arms") or []
                       if a.get("config") == base and a.get("metric") == m), None)  # fmt: skip
            if on is None or min(folds) <= on <= max(folds):
                continue
            better = (on > max(folds)) == (_direction(m) == "higher")
            lo, hi = f"X-{tid}-{m}-lo", f"X-{tid}-{m}-hi"
            for key, v, end in ((lo, min(folds), "lowest"), (hi, max(folds), "highest")):
                values.append(
                    {"descriptive_id": key, "analysis_id": None, "metric_id": m,
                     "label": f"{end.capitalize()} {_words(m)} of {treatments[tid]['name']} "
                     f"over its {len(folds)} development {_SPLIT.get('many', 'folds')}",
                     "value": v, "n": None, "unit": "value", "run_ids": [],
                     "basis": f"the {end} of the development {_SPLIT.get('many', 'folds')}"}
                )  # fmt: skip
            keys += [lo, hi]
            said.append(
                f"{_words(m)} {on:.3f}, {'better' if better else 'worse'} than on any of its "
                f"{len(folds)} development {_SPLIT.get('many', 'folds')} ({min(folds):.3f} to "
                f"{max(folds):.3f}, mean {sum(folds) / len(folds):.3f})"
            )
        if not said:
            continue
        seen.add(tid)
        dev_slope = next((float(a["value"]) for a in dev.get("arms") or []
                          if a.get("config") == base and a.get("metric") == "calibration_slope"),
                         None)  # fmt: skip
        sealed_slope = next((float(a["value"]) for a in sealed.get("arms") or []
                             if a.get("config") == base
                             and a.get("metric") == "calibration_slope"), None)  # fmt: skip
        text = (
            f"On the sealed rows {treatments[tid]['name']} scored "
            + "; ".join(said)
            + ". The sealed part, drawn once, read differently from the rows the plan was built "
            "on, by chance or because it differs from them"
            + (
                f"; its calibration slope was {dev_slope:.2f} over the development "
                f"{_SPLIT.get('many', 'folds')} and {sealed_slope:.2f} on the sealed rows, the "
                "mark of a part the model separates more easily than it expected"
                if dev_slope is not None
                and sealed_slope is not None
                and abs(sealed_slope - dev_slope) > 0.2
                else ""
            )
            + ". Results on the sealed rows may not carry over to other applications of the "
            "same population."
        )
        member = labels.get(str(d.get("member")), str(d.get("member")))
        flags.append({"flag_id": "", "affected_ids": [member, *keys], "severity": "warning",
                      "rationale": text, "kind": "sealed_differs"})  # fmt: skip
    return flags, values


#: The items of the question's ethics check whose answer bounds what the paper may say: whether
#: a person can be identified, whether the study could harm a group, whether its conclusions go
#: beyond its evidence (``logos_question`` ethics checklist keys).
#: The ethics answers that limit what the results mean: harm to a group and claims beyond the
#: data. Whether a person can be identified is how the data are handled, not a limit of the
#: findings (an outside review of I05 v3: a paragraph on re-identification stood where the
#: fairness of using sex and nationality as predictors belonged).
ETHICS_LIMITS = ("harm", "overreach")


def _ethics_flags(contents: Json, members: list[str]) -> list[Json]:
    """The researcher's answers to the ethics check of the question, as one limit in their own
    words (an outside review of I05: a credit study using sex and nationality said nothing of
    fairness, while the researcher had answered that it could stigmatise a group)."""
    q = contents.get("question") or {}
    answers = [a for a in q.get("ethics_answers") or [] if a.get("key") in ETHICS_LIMITS]
    if not answers:
        return []
    said = "; ".join(f"{a['question'].rstrip('?')}? {a['answer'].rstrip('.')}" for a in answers)
    return [
        {
            "flag_id": "",
            "affected_ids": members,
            "severity": "warning",
            "rationale": f"The researcher's answers to the ethics check of the question: {said}.",
            "kind": "ethics_answers",
        }
    ]


def _sensitive_flags(contents: Json, members: list[str]) -> list[Json]:
    """The predictors the record marks sensitive (``ColumnFact.sensitive``: a column about a
    person a decision may not lawfully or fairly use), as one limit: the models used them and the
    study assessed no fairness."""
    used = {f for d in contents.get("designs") or [] for f in d.get("features") or []}
    named = sorted(
        str(c.get("name"))
        for c in (contents.get("data") or {}).get("columns") or []
        if c.get("sensitive") and str(c.get("name")) in used
    )
    if not named:
        return []
    return [
        {
            "flag_id": "",
            "affected_ids": members,
            "severity": "warning",
            # in the record's own terms (``ColumnFact.sensitive``), never a domain's: I16 on
            # census incomes printed "a lender may not be allowed to use", words of I05's credit
            "rationale": f"The models used {_join_words(named)}, columns about a person that a "
            "decision about that person may not lawfully or fairly use; the study assessed no "
            "fairness between groups, and its results speak for methods on this table, not for "
            "a model to apply.",
            "kind": "sensitive_columns",
        }
    ]


def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _no_skill(
    res: Json, item: Json, treatments: Json, target: str, control: str, metric: str, part: str,
    member: str,
) -> str | None:  # fmt: skip
    """The limit a comparison of two models that do not predict carries, in the study's own
    numbers (``Result.skill``: each model's primary metric against the constant prediction
    scored on the same rows): the scores, at how many origins each model was better, and what
    that means for the hypothesis."""
    by = {str(x.get("config")): x for x in res.get("skill") or []}
    a, b = by.get(str(item.get("compared"))), by.get(str(item.get("reference")))
    if not a or not b:
        return None

    def said(tid: str, x: Json) -> str:
        over = (
            f" and was better than it at {int(x['better'])} of {int(x['folds'])} "
            + _SPLIT.get("many", "folds")
            if x.get("low") is not None
            else ""
        )
        return f"{treatments[tid]['name']} scored {float(x['value']):.3f}{over}"

    tested = a.get("low") is not None and b.get("low") is not None
    rows = "sealed" if part == "sealed" else "development"
    return (
        f"Neither {treatments[target]['name']} nor {treatments[control]['name']} was shown to "
        f"beat a constant prediction on the {rows} rows. In {_words(metric)}, the constant "
        "prediction (the mean of the outcome of the training rows, which reads no predictor) "
        f"scored {float(a['floor']):.3f}; {said(target, a)}; {said(control, b)}"
        + (
            "; the 95% interval of each model's gain over the constant includes no gain or lies "
            "below it"
            if tested
            else ""
        )
        + ". A difference between two models that do not predict says which fails less, not "
        f"which predicts better, so {member} is not answered on these rows."
    )


def _margin_holds_constant(
    res: Json, item: Json, treatments: Json, control: str, metric: str, sesoi: Any, member: str
) -> str | None:
    """The limit of an equivalence whose margin is wider than the distance between its reference
    model and the constant prediction scored on the same rows (``Result.skill``): the constant
    would be read as equivalent by the same rule, so the finding does not show that the compared
    model predicts (what a trial of equivalence calls assay sensitivity; COIL: a margin of 0.005
    in Brier score, and a constant 0.0018 from the reference)."""
    by = {str(x.get("config")): x for x in res.get("skill") or []}
    b = by.get(str(item.get("reference")))
    if not b or sesoi is None or abs(float(b["gain"])) >= float(sesoi):
        return None
    return (
        f"The margin of {member} ({float(sesoi):g} in {_words(metric)}) is wider than the "
        f"distance between {treatments[control]['name']} ({float(b['value']):.4f}) and a "
        f"constant prediction ({float(b['floor']):.4f}) on the "
        "sealed rows. The same rule would read that constant as "
        "equivalent too, so the equivalence shows that the two models score alike, not that "
        "either predicts better than a constant in this score."
    )


def _power_limit(x: Json, method: Any = None) -> str:
    """The power diagnosis in words: the power the design had at its smallest difference, and
    on what it was estimated (``logos_design.diagnosis``: ``twin_folds`` reads folds of the
    development rows with the outcome shuffled, never the rows the confirmation is read on)."""
    try:
        power = float(x.get("power_at_the_margin"))
    except (TypeError, ValueError):
        return ""
    said = f"{power:.0%}"
    # the design is judged on the lower edge of the band the spread was read as: the upper edge
    # alone would call 95% power too weak (COIL)
    try:
        low = f"{float(x.get('power_at_the_margin_low')):.0%}"
    except (TypeError, ValueError):
        low = said
    if low != said:
        said = f"{low} to {said}"
    kind = _words(x.get("kind")) if x.get("kind") else ""
    where = (
        ", estimated on folds of the development rows with the outcome shuffled"
        if method == "twin_folds"
        else ""
    )
    return (
        f"Before the run, the design had about {said} power to show the smallest "
        "difference that matters" + (f" ({kind})" if kind else "") + where + "."
    )


#: How a printed p-value is written and what it is read against (``logos_execution.decide``: each
#: p twice the one-sided one, passing at 0.05): Table 2 printed 0.032 beside a Methods that named
#: one-sided tests at the 2.5% level, and a reader took the verdict for wrong (run 4d857d45).
P_SCALE = "on the two-sided scale, twice the one-sided value, so a test passes below 0.05"
#: The side of a locked rule's conclusion its adjusted p-value is read for.
P_SIDE = {
    "better_meaningful": ("beyond_margin", "a difference beyond the margin"),
    "equivalent": ("within_margin", "a difference within the margin"),
    "better_size_unclear": ("better", "a difference in favour"),
    "worse": ("worse", "a difference against"),
}


def _result(contents: Json, key: str) -> Json:
    return next((r for r in contents.get("results") or [] if str(r.get("key")) == key), {})


def _adjusted_p(contents: Json, key: str) -> str | None:
    """The adjusted p-value of a confirmatory result for the side its conclusion reads, with
    the adjustment named (``p_adjusted``, ``adjusted_by``); None when the package has none."""
    r = _result(contents, key)
    side = P_SIDE.get(str(r.get("conclusion") or ""))
    value = (r.get("p_adjusted") or {}).get(side[0]) if side else None
    if value is None or not r.get("adjusted_by"):
        return None
    return f"{_p_name(r)} = {float(value):.3g} for {side[1]}"


def _p_name(result: Json) -> str:
    """The p-value with its adjustment: one confirmatory hypothesis alone has none."""
    how = str(result["adjusted_by"])
    return "p" if how == "none" else f"{how.capitalize()}-adjusted p"


def _once(deviations: list[Json]) -> list[Json]:
    """The deviations with one entry for those recorded in the same words on several designs."""
    seen: dict[tuple[str, str], Json] = {}
    for x in deviations:
        seen.setdefault((str(x.get("what")), str(x.get("why"))), x)
    return list(seen.values())


#: What an arm of the ED standard does in the locked code of every design (``logos_design.runfn``),
#: with the setting that code holds: a reader cannot repeat a step known by its name alone (an
#: outside review: the paper on three SMOTE studies gave neither the ratio nor the neighbours).
STEP_SETTINGS = {
    "imbalance:smote": (
        re.compile(r"^SMOTE_NEIGHBOURS = (\d+)", re.M),
        "SMOTE on the training rows alone, which draws each new row of the rarer class between a "
        "row of that class and one of its {} nearest rows of the same class, until both classes "
        "are equally common",
    ),
}


def _step(step: str, code: str = "") -> str:
    """A step the folds learn, in words: an arm of the ED standard with the setting the locked
    ``code`` gives it (``STEP_SETTINGS``), else by its label (``imbalance:smote`` -> "SMOTE
    (inside folds)"), one the design fills in by its own words ("imputation of missing values"),
    any other by its key in words."""
    if step in STEP_SETTINGS:
        setting, words = STEP_SETTINGS[step]
        if held := setting.search(code):
            return words.format(held[1])
    from logos_design.fill import LEARNED_STEPS
    from logos_design.standard import load

    arm = load().arm(step) if ":" in step else None
    return arm.label if arm is not None else LEARNED_STEPS.get(step) or _words(step)


def _bootstrap(ev: Json) -> str:
    """The method of an interval on the sealed rows, with how many resamples it drew: the paper
    says the number (I16's could not, the result file's draws were never counted here)."""
    drawn = len(ev.get("draws") or [])
    return "Paired bootstrap of the difference" + (f", {drawn:,} resamples" if drawn else "")


def _fold_method(ev: Json, spread: bool) -> str:
    """How a difference over the development origins was computed: its mean, with the interval's
    method when the folds were tested (``corrected_resampled_t``) and none when only their
    spread was read."""
    mean = f"Mean of the paired differences over the {_SPLIT.get('many', 'origins')}"
    if spread or not ev.get("method"):
        return mean
    return f"{mean}, with a {_words(ev['method'])} interval"


#: What the locked rule reads a difference as, and why, in the words Methods states the rule in
#: (``logos_design.rules.comparison``): against a margin, and with none.
READ_AS = {
    "better_meaningful": "the first of the pair better by a meaningful amount, the interval "
    "wholly beyond the margin",
    "better_size_unclear": "the first of the pair better with unclear size, the interval "
    "wholly on the better side of zero but not wholly beyond the margin",
    "equivalent": "the two practically equivalent, the interval wholly within the margin",
    "worse": "the first of the pair worse, the interval wholly on the other side of zero and not "
    "wholly within the margin",
    "inconclusive": "inconclusive, the interval holding zero and not wholly within the margin",
}
READ_AS_SIGN = {
    "better_size_unclear": "the first of the pair better, the interval wholly on the better side "
    "of zero",
    "worse": "the first of the pair worse, the interval wholly on the other side of zero",
    "inconclusive": "inconclusive, the interval holding zero",
}


def _reading_of(conclusion: Any, rule: Json, groups: bool = False) -> str | None:
    """What the locked ``rule`` read one comparison as (``READ_AS``), None when it read none.
    Of two groups of rows, the first is higher or lower, never better."""
    read = READ_AS_SIGN if rule.get("smallest_difference") is None else READ_AS
    said = read.get(str(conclusion or ""))
    if said is None or not groups:
        return said
    up, down = ("higher", "lower") if rule.get("higher_is_better", True) else ("lower", "higher")
    return re.sub(r"\bbetter\b", up, re.sub(r"\bworse\b", down, said))


def _lead(read: Json) -> str | None:
    """What the locked rule read of a result of an exploration: a lead, never a verdict."""
    if not read.get("conclusion"):
        return None
    return (
        f"read by the locked rule as {_words(read['conclusion'])}: a lead, the design being an "
        "exploration"
    )


def _adjusted_side(contents: Json, key: str, form: str = "") -> tuple[float, str, str] | None:
    """(the adjusted p-value, the side it is read for, the adjustment's name) of a result: the
    side its conclusion reads, else the side its hypothesis claims (an equivalence: within the
    margin; any other claim: beyond it), so an inconclusive result shows its p too (I05's
    Methods promised Holm-adjusted p-values and its paper printed none). An equivalence always
    shows the p of its own test: a corrected model that was "worse" printed 0.003, the p of a
    difference from zero, beside the verdict "not shown" (Letter Recognition)."""
    r = _result(contents, key)
    side = (
        P_SIDE["equivalent"]
        if form == "equivalence"
        else P_SIDE.get(str(r.get("conclusion") or "")) or P_SIDE["better_meaningful"]
    )
    value = (r.get("p_adjusted") or {}).get(side[0]) if side else None
    if value is None or not r.get("adjusted_by"):
        return None
    return float(value), side[1], _p_name(r)


def _multiplicity(contents: Json, confirmatory: bool) -> str | None:
    """How the confirmatory family was adjusted, from the results that carry the adjustment: one
    basis for every conclusion (the adjusted one-sided tests the locked rule reads,
    ``logos_execution.decide``), the number of comparisons the adjustment counted, and what the
    printed interval is (an outside review of I05: the paper gave the interval rule and the
    adjusted p-values as two bases, and said "across the 2 hypotheses" of an adjustment that
    counted six comparisons)."""
    if not confirmatory:
        return None
    counts = _family_counts(contents)
    if counts is None:
        return None
    how, family, _ = counts
    # the plan's family, as locked: what execution counted, when it differs, is a deviation
    # (``_family_deviation``; an outside review of I05 v3: the locked-plan table said six
    # comparisons where the plan said two hypotheses, and the paper said "no deviation")
    return (
        "every conclusion follows the locked rule read as one-sided tests at the 2.5% level "
        f"(a 95% interval wholly beyond a bound), {how.capitalize()}-adjusted across the "
        f"{family} confirmatory hypotheses; the 95% intervals printed are not adjusted, so an "
        "interval may lie beyond a bound while its adjusted test does not pass; each adjusted "
        f"p-value is printed {P_SCALE}"
    )


def _family_counts(contents: Json) -> tuple[str, int, int] | None:
    """(the adjustment, the confirmatory hypotheses the plan names, the comparisons execution
    adjusted across) of the confirmatory results; None without one adjustment. A pair reported
    beside the family is read alone (``none``) and is no part of it."""
    found = [
        r
        for r in contents.get("results") or []
        if r.get("adjusted_by") not in (None, "", "none") and r.get("level") == "confirmation"
    ]
    adjusted = {str(r.get("adjusted_by")) for r in found}
    if len(adjusted) != 1:
        return None
    family = len({str(d.get("member")) for d in contents.get("designs") or []})
    counted = max((len(r.get("read_with") or []) + 1 for r in found), default=family)
    return adjusted.pop(), family, counted


def _family_deviation(
    contents: Json, deciding: list[tuple[str, str, str, str]]
) -> tuple[Json | None, dict[str, float]]:
    """The deviation of a family execution adjusted across more comparisons than the plan's
    hypotheses, with each hypothesis's adjusted p under both counts and whether a conclusion
    changes; and the planned p by descriptive id (``{aid}-p``) when none does, for the paper to
    print the plan's p. (None, {}) when execution counted the plan's family."""
    from logos_execution.decide import adjust, conclude

    counts = _family_counts(contents)
    if counts is None or len(deciding) != counts[1] or counts[2] <= counts[1]:
        return None, {}
    how, family, counted = counts
    raw = {key: dict(_result(contents, key).get("p") or {}) for *_, key in deciding}
    planned: dict[str, dict[str, float]] = {k: {} for k in raw}
    for name in {n for p in raw.values() for n in p}:
        for k, v in adjust({k: p[name] for k, p in raw.items() if name in p}, how).items():  # type: ignore[arg-type]
            planned[k][name] = v
    said, changed, printed = [], [], {}
    for member, aid, form, key in deciding:
        r = _result(contents, key)
        side = P_SIDE.get(str(r.get("conclusion") or "")) or (
            P_SIDE["equivalent"] if form == "equivalence" else P_SIDE["better_meaningful"]
        )
        ran = (r.get("p_adjusted") or {}).get(side[0])
        plan = planned[key].get(side[0])
        if ran is None or plan is None:
            return None, {}
        said.append(f"{member} ({aid}), {plan:.3g} for {side[1]} ({float(ran):.3g} as run)")
        printed[f"{aid}-p"] = plan
        if conclude(planned[key], float(r.get("alpha") or 0.05)) != r.get("conclusion"):
            changed.append(member)
    text = (
        f"The plan adjusts the tests across the {family} confirmatory hypotheses; execution "
        f"{how.capitalize()}-adjusted them across {counted} comparisons, counting each "
        "hypothesis's pair read both ways and the pairs reported beside it. Under the planned "
        f"family the adjusted p-values are {_join_words(said)}. "
        + (
            "No conclusion changes under either count."
            if not changed
            else f"The conclusion of {_join_words(changed)} differs under the planned family; the "
            "conclusion reported is the one execution read."
        )
    )
    return (
        {
            "kind": "adjustment",
            "description": text,
            "planned": f"{how.capitalize()} across the {family} confirmatory hypotheses",
            "ran": f"{how.capitalize()} across {counted} comparisons",
            "found": "When the results were read",
            "severity": "major" if changed else "minor",
            "affected_run_ids": [],
            "remediation": "An error in how the execution code counted the family; the code now "
            "counts the hypotheses the plan names.",
            "check": None,
        },
        {} if changed else printed,
    )


def _at_bound(interval: Any, control: float | None, metric: str) -> str | None:
    """When an interval's end is the largest difference the metric allows over the control's
    score (a score is at most 1), so the interval is cut there rather than estimated; None
    otherwise (C01: LR minus a constant prediction, [0.490, 0.500], could not exceed 0.5)."""
    if not isinstance(interval, list) or len(interval) != 2 or control is None:
        return None
    top, bottom = 1 - control, 0 - control
    name = _words(metric).upper() if len(metric) <= 8 else _words(metric)
    for end, bound, side in ((interval[1], top, "upper"), (interval[0], bottom, "lower")):
        if end is not None and abs(float(end) - bound) < 1e-9:
            return (
                f"the difference cannot be {'above' if side == 'upper' else 'below'} "
                f"{bound:.3g}, as {name} lies between 0 and 1 and the control scored "
                f"{control:.3g}, so the interval's {side} end is that bound"
            )
    return None


def _run_code(files: Json, design: str) -> Json:
    """The constants of a design's run function as the package stores its code
    (``code/<design>.py``, written by ``logos_design.runfn``): read as literals, never run."""
    import ast

    out: Json = {}
    try:
        tree = ast.parse(files.get(f"code/{design}.py") or "")
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("CONFIGS", "TUNING_BUDGET", "INNER_FOLDS", "INNER_SCORING"):
                try:
                    out[name] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def _grid_of(code: Json, config: str) -> Json:
    c = (code.get("CONFIGS") or {}).get(config) or {}
    if not c.get("tuned"):
        return {}
    return {
        str(k): [v for v in values if isinstance(v, (int, float, str)) and not isinstance(v, bool)]
        for k, values in (c.get("space") or {}).items()
    }


#: What a model scored on the sealed rows learned on: the harness fits it on the rows before the
#: seal, all of them (``logos_design.sandbox.harness``, the scheme "sealed_part").
EVERY_DEVELOPMENT_ROW = "every development row"

#: The questions whose registered method reads the sealed rows alone and fits no model
#: (``logos_execution.plan.run_plan``).
FITS_NOTHING = ("describe", "compare_groups")


def _learned_on(sealed: bool) -> str:
    """The rows a model learns on: the training rows of a fold and, for the one scoring of the
    sealed rows, every development row (the harness's ``sealed_part``). Two reviewers of the
    first paper on three studies asked it of every sealed result: the Methods told the folds
    only."""
    folds = f"the training rows of each {_SPLIT['one']}"
    return (
        f"{folds} and, for the models scored on the sealed rows, {EVERY_DEVELOPMENT_ROW}"
        if sealed
        else folds
    )


def _tuning(design: dict, ran: dict, metric: str, sealed: bool = False) -> dict | str:
    """How the plan chose the hyperparameters: the search the run made, else what the plan names,
    on which rows and by which measure; "none" when the plan tunes nothing (COIL's Methods said
    "Hyperparameters were selected by none on the training rows of each fold")."""
    procedure = _search(ran, metric) or _words((design.get("validation") or {}).get("tuning"))
    if (procedure or "").strip().lower() in ("", "none"):
        return "none"
    scoring = str(ran.get("INNER_SCORING") or metric)
    return {
        "procedure": procedure,
        "data": _learned_on(sealed),
        "selection_metric": _words(scoring.removeprefix("neg_").removesuffix("_score")),
    }


def _chosen_why(design: Json, field: str) -> str | None:
    """The reason the plan gives for the value it chose of ``field``, when a person chose another
    than the standard's; None when it kept the standard's."""
    return next(
        (
            _short(x["why"], 1200)
            for x in design.get("choices") or []
            if x.get("field") == field and x.get("set_by") == "deviation" and x.get("why")
        ),
        None,
    )


def _search(code: Json, metric: str) -> str | None:
    """How the run's code tuned, in words: a random search of at most its budget of settings of
    each model's grid, each scored over its inner folds of the training rows."""
    configs = code.get("CONFIGS") or {}
    if not any(c.get("tuned") for c in configs.values()) or not code.get("TUNING_BUDGET"):
        return None
    folds = code.get("INNER_FOLDS")
    return f"a random search of at most {code['TUNING_BUDGET']} settings of each model's grid" + (
        f", each scored over {folds} inner folds," if folds else ""
    )


def _table(contents: Json, design: str, key: str) -> list[Json]:
    return next(
        (
            list(x.get("rows") or [])
            for x in contents.get("tables") or []
            if str(x.get("design")) == design and x.get("key") == key
        ),
        [],
    )


def _another_question(row: Json, design: Json, crude: set[float]) -> bool:
    """Whether an analysis beside the main one estimates something else: the comparison before
    adjustment or without weights, by whatever name it was planned (it gives the number of the
    one before adjustment, ``crude``). Columns are held equal because the number without that is
    another one (``logos_execution.forks.agrees``): the raw price of filmed stones, smaller ones,
    lay the other way round from the price at equal weight, and it turned no answer. Any other
    analysis asks the same question, and may turn it: one of taxi tips gave 17 dollars for 0."""
    if str(row.get("analysis")) in ("unadjusted", "unweighted"):
        return True
    return bool(design.get("adjust_for")) and any(
        math.isclose(float(row["estimate"]), x, rel_tol=1e-6) for x in crude
    )


def _robustness(
    contents: Json,
    labels: dict[str, str],
    config_treatment: dict[tuple[str, str], str],
    main_aid: dict[tuple[str, str], str],
    ran_in: Callable[[str, str, str], list[str]],
    names: dict[str, str],
) -> tuple[list[Json], list[Json], dict[str, str]]:
    """The planned robustness analyses of each design (its robustness table): each one run is a
    comparison beside the main one (role ``robustness``), with the locked rule's reading; the
    planned ones not run are one deviation, with the reason a request of the package gives. Last,
    what the ids ask when it is not the main question: ``another`` one (``_another_question``), or
    the same with the ``unknown`` values filled.
    """
    meanings = _meanings(contents)
    level_of = {str(r.get("design")): 1 - float(r.get("alpha") or 0.05)
                for r in contents.get("results") or []}  # fmt: skip
    out: list[Json] = []
    asks: dict[str, str] = {}
    not_run: dict[str, str] = {}
    stopped: dict[str, str] = {}
    for d in contents.get("designs") or []:
        design = str(d.get("design"))
        forks = {str(f.get("id")): f for f in d.get("forks") or []}
        crude: dict[str, set[float]] = {}
        for row in _table(contents, design, "robustness"):
            if row.get("analysis") == "unadjusted" and row.get("estimate") is not None:
                part = str(row.get("part") or "sealed")
                crude.setdefault(part, set()).add(float(row["estimate"]))
        for row in _table(contents, design, "robustness"):
            name = str(row.get("analysis") or "")
            fork = forks.get(name) or {}
            part = str(row.get("part") or "sealed")
            # the check of one comparison of the design (its result key), when the design holds
            # several: the pair the other way round has no comparison, and is the same check
            key = str(row.get("result") or "").rpartition("/")[2]
            keyed = any(len(k) == 3 and k[:2] == (design, part) for k in main_aid)
            aid = main_aid.get((design, part, key) if key and keyed else (design, part))
            if name == "main" or aid is None:
                continue
            said = str(row.get("not_carried_out") or "")
            # not run, whatever the words: refused by the plan ("**Not carried out**") or
            # stopped with an error (I16: the rerun without tuning of a declared model stopped,
            # and the paper said nothing of it); one the assistant carried out is a row of its own
            if row.get("kind") in ("same", "none"):
                continue  # the main analysis is this one already, or there is nothing to change
            if said and not said.startswith("Carried out by the assistant"):
                not_run.setdefault(
                    name,
                    _as_method(
                        name, fork, str(row.get("name") or fork.get("name") or name), meanings
                    ),
                )
                if not said.startswith("**Not carried out**"):
                    # a configuration named by its treatment, never by its id in the run
                    stopped.setdefault(
                        name,
                        re.sub(
                            r"\b(C\d+)(?: \([^)]*\))?",
                            lambda m: names.get(
                                config_treatment.get((design, m.group(1)), ""), m.group(0)
                            ).lower(),
                            said,
                        ),
                    )
                continue
            if row.get("estimate") is None or row.get("low") is None or row.get("high") is None:
                continue
            result = str(row.get("result") or "")
            target, _, control = result.rpartition("/")[2].partition("-")
            t = config_treatment.get((design, target))
            c = config_treatment.get((design, control))
            if d.get("groups") and not control and row.get("by") != "assistant":
                # what the platform reruns of a comparison of two groups is that comparison: it
                # names one estimate ("E1") and no pair, and all of them were left out
                t, c = (config_treatment.get((design, side)) for side in ("a", "b"))
            label = _short(row.get("label") or fork.get("name") or name, 120)
            if name.startswith("limit:") and not row.get("label"):
                # a fork of a data limit is named by what it changes, never by the limit's id
                label = _short(_as_method(name, fork, label, meanings), 160)
            if row.get("by") == "assistant" and not (t and c):
                # a planned sensitivity the assistant carried out: its row names what it holds
                t, c = _pair_of(label, config_treatment, design, names)
                # in a comparison of two groups a difference can only be of those two, the way
                # round Execution sets it beside the main analysis's
                if not (t and c) and d.get("groups") and DIFFERENCE.search(label):
                    t, c = (config_treatment.get((design, side)) for side in ("a", "b"))
            if not (t and c):
                continue
            # forks of several data limits that change the same thing give the same rows (I16:
            # three limits on capital_gain each reran the analysis without it): said once
            if any(
                x["analysis_id"] == aid
                and x["method"] == _short(_as_method(name, fork, label, meanings), 300)
                and x["estimate"] == float(row["estimate"])
                for x in out
            ):
                continue
            k = sum(1 for x in out if x["analysis_id"] == aid) + 1
            reading = _words(row.get("conclusion")) if row.get("conclusion") else ""
            if _another_question(row, d, crude.get(part, set())):
                asks[f"{aid}-R{k}"] = "another"
            elif name == "missing_handling_alternatives":
                asks[f"{aid}-R{k}"] = "unknown"
            out.append(
                {
                    "comparison_id": f"{aid}-R{k}",
                    "analysis_id": aid,
                    "role": "robustness",
                    # the id names the analysis already: a table of them needs what changed
                    "label": f"{aid}, {label.removeprefix('the main analysis ')}",
                    "metric_id": str(d.get("metric") or "score"),
                    "target_treatment_id": t,
                    "control_treatment_id": c,
                    "run_ids": list(
                        dict.fromkeys(ran_in(design, t, part) + ran_in(design, c, part))
                    ),
                    **({"n_used": row["n"]} if isinstance(row.get("n"), int) else {}),
                    "excluded": [],
                    "estimate": float(row["estimate"]),
                    "ci_low": float(row["low"]),
                    "ci_high": float(row["high"]),
                    "ci_level": level_of.get(design, 0.95),
                    # a noun phrase the engine's sentences take ("repeated A2 by …", "under the
                    # robustness check (…)")
                    "method": _short(
                        _as_method(name, fork, label, meanings)
                        # one check may hold several alternatives: each says which it is
                        + (
                            f": {_first_lower(label)}"
                            if row.get("by") == "assistant" and d.get("groups")
                            else ""
                        ),
                        300,
                    ),
                    # beside the main analysis's own, so the paper can say what the recheck kept
                    "read_as": _reading_of(row.get("conclusion"), d.get("rule") or {}),
                    "per_seed": None,
                    "note": "; ".join(
                        x
                        for x in [
                            f"read by the locked rule as {reading}" if reading else "",
                            "carried out by the assistant as the plan asked"
                            if row.get("by") == "assistant"
                            else "",
                        ]
                        if x
                    )
                    or None,
                }
            )
    deviations = []
    if not_run:
        why = next(
            (
                _short(str(x.get("text")).split(": ", 1)[1], 300)
                for x in contents.get("limitations") or []
                if x.get("source") == "request"
                and ": " in str(x.get("text"))
                and all(f in str(x.get("text")) for f in not_run)
            ),
            "",
        )
        # the error a rerun stopped with, in the record's words, when no request says why
        errors = list(dict.fromkeys(stopped.values()))
        error = _short(errors[0].split("; ")[-1], 300) if len(errors) == 1 else ""
        n = len(not_run)
        named = list(dict.fromkeys(not_run.values()))
        # a secondary analysis the researcher locked checks no other analysis
        own = sum(x.startswith("planned:") for x in not_run)
        kind = "secondary" if own == n else "sensitivity" if not own else "sensitivity or secondary"
        which = (
            f", {named[0]} and {named[1]},"
            if len(named) == 2
            else f", {named[0]},"
            if n == 1
            else ""
        )
        # a fork the plan could not have run as written is an error of the plan's specification,
        # said as one (an outside review of C01: a fork removing the outcome is a design fault,
        # not only a run left out)
        text = (
            f"{_count(n)} planned {kind} analys{'es' if n > 1 else 'is'}{which} could not be "
            "run, "
            "because the locked plan specified "
            + ("them" if n > 1 else "it")
            + " wrongly"
            + (f": {why.rstrip('.')}" if why else "")
            + "."
            if why
            else f"{_count(n)} planned {kind} analys{'es' if n > 1 else 'is'}{which} "
            f"could not be run: {_first_lower(error.rstrip('.'))}."
            if error
            else f"{_count(n)} planned {kind} analys{'es' if n > 1 else 'is'}{which} "
            f"{'were' if n > 1 else 'was'} not run."
        )
        deviations.append(
            {
                "kind": "adjustment",
                "description": text,
                "planned": "run beside the main analysis",
                "ran": "not run",
                # when it was found, as the engine's sentence reads it ("…, we found deviation")
                "found": "When the results were packaged",
                "severity": "minor",
                "affected_run_ids": [],
                "remediation": None,
                "check": None,
            }
        )
    return out, deviations, asks


def _reads(rule: Json, c: Json) -> tuple[str, str] | None:
    """Where the whole interval of a comparison lies against the locked margin, in words, and what
    that says of the hypothesis: ``yes``, ``no`` or ``open``. None when there is no interval."""
    low, high = c["ci_low"], c["ci_high"]
    if low is None or high is None:
        return None
    size = rule.get("min_effect") or 0.0
    within = size and -size < low and high < size
    lies = (
        f"wholly within ±{size:g}"
        if within
        else f"wholly above {size:g}"
        if low > size
        else f"wholly below {-size:g}"
        if high < -size
        else "across the edge of that range"
        if size
        else "across 0"
    )
    beyond = low > size or high < -size
    if rule.get("claim") == "equivalence":
        return lies, "yes" if within else "no" if beyond else "open"
    if rule.get("direction") == "less":
        low, high = -high, -low
    if rule.get("claim") == "below":
        return lies, "yes" if high < size else "no" if low > size else "open"
    return lies, "yes" if low > size else "no" if high < (size or 0.0) else "open"


def _rests_on(
    comparisons: list[Json], robust: list[Json], analyses: list[Json]
) -> list[tuple[str, str, str, bool]]:
    """(analysis, comparison, sentence, whether it is turned round) for each planned way of doing
    an analysis again whose interval the locked rule reads otherwise: a reader is told at once
    what the verdict rests on (the taxi study: a difference within 0.3 on the known tips, far
    beyond it once the unknown ones are read as 999). One that gives the contrary answer leaves
    the hypothesis open; one that is only less sure is a limitation."""
    plan = {a["analysis_id"]: a for a in analyses if a["analysis_class"] == "confirmatory"}
    main = {
        c["analysis_id"]: _reads(plan[c["analysis_id"]]["decision"], c)
        for c in comparisons
        if c["analysis_id"] in plan
    }
    out = []
    for c in robust:
        aid = c["analysis_id"]
        if main.get(aid) is None or (found := _reads(plan[aid]["decision"], c)) is None:
            continue
        if found[0] == main[aid][0]:
            continue
        h = " and ".join(plan[aid]["hypothesis_ids"])
        contrary = {found[1], main[aid][1]} == {"yes", "no"}
        out.append((aid, c["comparison_id"],
                    f"The answer to {h} rests on a choice of the main analysis: its interval lies "
                    f"{main[aid][0]}, and that of a planned alternative lies {found[0]} "
                    f"({c['method']}). Where the alternative may be the truth, the answer stays "
                    "open.", contrary))  # fmt: skip
    return out


def _planned_tables(contents: Json, main_aid: dict[tuple, str], metric: str) -> list[Json]:
    """The numbers of the tables that came with a planned check the assistant carried out, under
    the comparison they bear on (the mean and the missing values of each group)."""
    out, count = [], {}
    locked = _locked_secondary(contents)
    for a in (contents.get("explorations") or {}).get("analyses") or []:
        where = (str(a.get("design")), str(a.get("part")))
        aid = main_aid.get(where)
        if not a.get("fork") or a.get("failure") or a.get("withdrawn") or aid is None:
            continue
        if (where[0], str(a.get("fork"))) in locked:
            continue  # told by its own analysis (``_explored``)
        for x in _table_values(a.get("tables") or [], metric):
            count[aid] = count.get(aid, 0) + 1
            rows = "sealed" if where[1] == "sealed" else "development"
            out.append({**x, "descriptive_id": f"{aid}-T{count[aid]}", "analysis_id": aid,
                        "basis": f"on the {rows} rows"})  # fmt: skip
    return out


#: A row that gives the quantity the main analysis gives, in a comparison of two groups.
DIFFERENCE = re.compile(r"\b(difference|minus|versus|vs)\b", re.I)


#: How Design words the fork of a data limit (``logos_design.parts.forks``).
LIMIT_FORK = re.compile(r"^Repeat the main analysis (.+?)\.?$")


def _meanings(contents: Json) -> dict[str, str]:
    """What the data dictionary says each column is, by its name."""
    return {
        str(x.get("column") or x.get("name")): said
        for x in (contents.get("data") or {}).get("dictionary") or []
        if (said := " ".join(str(x.get("meaning") or "").split()).rstrip("."))
    }


#: The most characters of a documented meaning set beside a column's name in running text.
MEANING_BESIDE = 60


def _columns(names: list[str], meanings: dict[str, str]) -> str:
    """Columns as a reader of the paper meets them: each by its name in the file with what the
    dictionary says it is, when that is not the name again. COIL's Results gave the difference
    "without mgodrk", and no page said what mgodrk is."""

    def said(name: str) -> str:
        is_ = meanings.get(name, "")
        plain = re.sub(r"\W+", "", is_).lower()
        again = plain == re.sub(r"\W+", "", name).lower()
        return f"{name} (“{is_}”)" if is_ and not again and len(is_) <= MEANING_BESIDE else name

    shown = [said(n) for n in names]
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


def _as_method(name: str, fork: Json, label: str, meanings: dict[str, str]) -> str:
    """A planned check as the method of a result, a noun phrase: the ED standard's own phrase of
    the check, the fork of a data limit as the main analysis repeated without its columns, else
    the check's label."""
    from logos_design.standard import load

    phrase = load().sensitivity_as_method(name)
    if phrase:
        return phrase
    m = LIMIT_FORK.match(str(fork.get("change") or ""))
    if m:
        names = [x.strip() for x in m.group(1).removeprefix("without ").split(",")]
        if m.group(1).startswith("without ") and len(names) > 3:
            return (
                f"the main analysis repeated without {len(names)} columns "
                f"({', '.join(names[:2])} and {len(names) - 2} more)"
            )
        if m.group(1).startswith("without ") and all(re.fullmatch(r"\w+", x) for x in names):
            return f"the main analysis repeated without {_columns(names, meanings)}"
        return f"the main analysis repeated {m.group(1)}"
    return _first_lower(label)


def _first_lower(text: str) -> str:
    """A sentence of the package set inside another: its first word lowered unless it is an
    acronym or a name with a capital after its first letter."""
    head = text.split(" ", 1)[0]
    keep = len(head) > 1 and (head[1:2].isupper() or any(c.isdigit() for c in head))
    return text if keep or not text else text[0].lower() + text[1:]


def _count(n: int) -> str:
    words = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
    return words[n] if n < len(words) else str(n)


def _pair_of(
    label: str, config_treatment: dict[tuple[str, str], str], design: str, names: dict[str, str]
) -> tuple[str | None, str | None]:
    """The two arms a difference row of the assistant names ("Forest minus logistic …"), read by
    the words of the arms' own names, the target first."""
    text = label.lower()
    if " minus " not in f" {text} ":
        return None, None
    arms = {tid for (d, _), tid in config_treatment.items() if d == design}
    first: dict[str, int] = {}
    for tid in arms:
        hits = [
            text.find(w)
            for w in re.findall(r"[a-z][a-z-]{3,}", names.get(tid, "").lower())
            if w in text
        ]
        if hits:
            first[tid] = min(hits)
    named = sorted(first, key=first.get)
    return (named[0], named[1]) if len(named) == 2 else (None, None)


def _secondary(
    results_files: list[Json],
    config_treatment: dict[tuple[str, str], str],
    treatments: dict[str, Json],
    ran_in: Callable[[str, str, str], list[str]],
    metric: str,
) -> list[Json]:
    """The secondary metrics the plan named (Brier score, calibration), each arm's value on each
    part as the results hold it: the mean over the development origins, then the sealed rows."""
    out, seen = [], set()
    for res in results_files:
        design, part = str(res.get("design")), str(res.get("part") or "development")
        for arm in [*(res.get("arms") or []), *(res.get("floor") or [])]:
            m = str(arm.get("metric") or "")
            tid = config_treatment.get((design, str(arm.get("config"))))
            if not tid or m == metric or arm.get("value") is None or (tid, m, part) in seen:
                continue
            sealed = part == "sealed"
            if _direction(m) is None:
                # a metric with no better side (a calibration slope is best at 1) is no metric
                # of the record: it is reported beside each treatment with its best value, and
                # the table of the models shows it (I05: a paper on the accuracy of the
                # probabilities printed no calibration, though every run computed it)
                best = _best_at(m)
                if best is not None:
                    seen.add((tid, m, part))
                    out.append(
                        {
                            "descriptive_id": f"D-{tid}-{m}" + ("-sealed" if sealed else ""),
                            "analysis_id": None,
                            "metric_id": None,
                            "label": f"{_named(m)} of {treatments[tid]['name']}"
                            + (
                                " on the sealed rows"
                                if sealed
                                else f" over the development {_SPLIT.get('many', 'origins')}"
                            )
                            + f" (best at {best:g})",
                            "value": float(arm["value"]),
                            "n": None,
                            "unit": _words(m),
                            "run_ids": ran_in(str(res.get("design")), tid, part),
                            "basis": f"best at {best:g}",
                            "treatment_id": tid,
                            "quantity": _words(m),
                            "best_at": best,
                            "part": part,
                        }
                    )
                continue
            seen.add((tid, m, part))
            out.append(
                {
                    "descriptive_id": f"D-{tid}-{m}" + ("-sealed" if sealed else ""),
                    "analysis_id": None,
                    "metric_id": m,
                    "label": f"{_named(m)} of {treatments[tid]['name']}"
                    + (
                        " on the sealed rows"
                        if sealed
                        else f" over the development {_SPLIT.get('many', 'origins')}"
                    ),
                    "value": float(arm["value"]),
                    "n": 1 if sealed else int(arm.get("folds") or 1),
                    "unit": "sealed part" if sealed else _SPLIT.get("one", "origin"),
                    "run_ids": ran_in(str(res.get("design")), tid, part),
                    "basis": "scored once on the sealed rows"
                    if sealed
                    else f"mean over {arm.get('folds')} {_SPLIT.get('many', 'origins')}",
                }
            )
    return out


def _best_at(metric: str) -> float | None:
    from logos_design.standard import load

    return load().best_at(metric)


def _direction(metric: str) -> str | None:
    from logos_design.standard import load

    better = load().data["metrics"].get("higher_is_better", {}).get(metric)
    if better is None:
        return _SPLIT.get(f"better {metric}", "") or None
    return "higher" if better else "lower"


def _secondary_metrics(descriptives: list[Json], primary: str, origins: int, sealed: int):
    """The record's definition of each secondary metric the descriptives use."""
    used = list(dict.fromkeys(d["metric_id"] for d in descriptives if d["metric_id"] != primary))
    return [
        {
            "metric_id": m,
            "name": _words(m).capitalize() if _words(m)[:1].islower() else _words(m),
            "definition": f"{_words(m)} of the predicted probabilities on rows the model was not "
            "fitted on",
            "unit": "score",
            "direction": _direction(m),
            "aggregation": f"mean over {origins} development {_SPLIT.get('many', 'origins')}"
            + (f"; once on the {_n(sealed)} sealed rows" if sealed else ""),
            "granularity": f"scoring rows of one {_SPLIT.get('one', 'origin')}, or the whole "
            "sealed part",
            "primary": False,
            "valid_min": 0,
            "valid_max": 1,
        }
        for m in used
        if _direction(m)
    ]


def _exploration_ids(
    contents: Json,
) -> tuple[list[tuple[int, Json, str]], dict[int, int], list[Json]]:
    """The added analyses the paper names, each with its id (E1, E2, ...); the earlier tries of
    each (an attempt whose code stopped, when a later analysis of the same design and rows ran,
    is that analysis's first try: said with it, not as an analysis with no result, as C01's
    second package had three "no result"); and the analyses withdrawn after they ran, which the
    paper does not name among its analyses (an outside review of I05 v3: three inspections of
    the platform's files were described in Methods)."""
    # a secondary analysis the researcher locked with the plan is told here too, by its own id
    # (P1, P2, ...): it is no analysis added after the plan, and no other way to run the main one
    locked = _locked_secondary(contents)
    explored = [a for a in (contents.get("explorations") or {}).get("analyses") or []
                if not a.get("fork") or (a.get("design"), a.get("fork")) in locked]  # fmt: skip
    tries: dict[int, int] = {}
    retried: set[int] = set()
    for i, a in enumerate(explored):
        if not a.get("failure"):
            continue
        later = next(
            (j for j in range(i + 1, len(explored))
             if not explored[j].get("failure")
             and explored[j].get("design") == a.get("design")
             and explored[j].get("fork") == a.get("fork")
             and explored[j].get("part") == a.get("part")),
            None,
        )  # fmt: skip
        if later is not None:
            retried.add(i)
            tries[later] = tries.get(later, 0) + 1
    kept = [(i, a) for i, a in enumerate(explored) if i not in retried and not a.get("withdrawn")]
    withdrawn = [a for i, a in enumerate(explored) if i not in retried and a.get("withdrawn")]
    named, count = [], {"E": 0, "P": 0}
    for i, a in kept:
        letter = "P" if a.get("fork") else "E"
        count[letter] += 1
        named.append((i, a, f"{letter}{count[letter]}"))
    return named, tries, withdrawn


def _locked_secondary(contents: Json) -> dict[tuple[str, str], Json]:
    """The secondary analyses the researcher locked with each design's plan, by design and id."""
    return {
        (str(d.get("design")), str(f.get("id"))): f
        for d in contents.get("designs") or []
        for f in d.get("forks") or []
        if f.get("source") == "researcher" and f.get("kept", True)
    }


#: An analysis named by its number in the platform ("analysis 224", "Analysis 141").
ANALYSIS_NUMBER = re.compile(r"\b([Aa])nalys(?:is|es) (\d+)\b")


def _size(item: Json) -> str | None:
    """An item's estimate to four decimals, whatever the side the code subtracted from: "A minus
    B" and "B minus A" of one result are the same result."""
    value = item.get("estimate")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return f"{abs(float(value)):.4f}"


def _withdrawn_results(run: Json, kept: list[Json], main: list[Json], aid: str) -> str:
    """What a withdrawn run of a planned analysis found on the sealed rows, where its estimate is
    neither the kept run's nor one of the study's ``main`` results (a run often prints those again,
    for reference): a reader who is told that a run was set aside is
    shown its numbers, not only that it agreed (an outside review of the joint paper: two upper
    limits past the margin stood alone, without their estimates). "" where the runs agree."""
    if run.get("part") != "sealed" or not run.get("fork") or run.get("failure"):
        return ""
    same = {_size(item) for item in main} | {
        _size(item)
        for a in kept
        if (a.get("design"), a.get("fork")) == (run.get("design"), run.get("fork"))
        for item in a.get("items") or []
    }
    told = [
        f"{' '.join(str(item.get('label') or '').split())}, {float(item['estimate']):.4f} "
        f"[{float(item['low']):.4f}, {float(item['high']):.4f}]"
        for item in run.get("items") or []
        if item.get("low") is not None and item.get("high") is not None
        if (size := _size(item)) is not None and size not in same
    ]
    return f"The withdrawn run of {aid} found: {'; '.join(told)}." if told else ""


def _withdrawn(contents: Json) -> list[Json]:
    """One line for every analysis withdrawn after it ran, with how many and why: the record of
    what was set aside, in the supplement rather than among the analyses or the departures from
    the plan (an outside review of I16: Methods told 17 withdrawn "interface probes" and a refit
    "with unit labels unlike the harness's"). A withdrawn run of a planned analysis on the sealed
    rows also gives what it found where that differs from the run kept. An analysis a why names
    by its platform number is named by its id in the paper, or as a later analysis; whys that
    differ in that id alone are one why."""
    kept, _, withdrawn = _exploration_ids(contents)
    if not withdrawn:
        return []
    ids = {str(a.get("number")): aid for _, a, aid in kept}
    by_fork = {(a.get("design"), a.get("fork")): aid for _, a, aid in kept if a.get("fork")}
    alike: dict[str, list[list[str]]] = {}
    for a in withdrawn:
        why = _short(a["withdrawn"], 2000).rstrip(".")
        named = [ids.get(m.group(2), "a later analysis") for m in ANALYSIS_NUMBER.finditer(why)]
        alike.setdefault(ANALYSIS_NUMBER.sub("\x00", why), []).append(named)
    n = len(withdrawn)
    # each why once, as its own sentence, with how many it was given for when they differ
    reasons = []
    for why, names in alike.items():
        said = why
        for place in zip(*names, strict=True):
            different = list(dict.fromkeys(place))
            said = said.replace("\x00", _join_words(different), 1)
        k = len(names)
        said = said[:1].upper() + said[1:]
        said += f" ({_count(k).lower()} analys{'es' if k > 1 else 'is'})" if len(alike) > 1 else ""
        reasons.append(said + ".")
    found = [
        said
        for a in withdrawn
        if (
            said := _withdrawn_results(
                a,
                [x for _, x, _ in kept],
                contents.get("results") or [],
                by_fork.get((a.get("design"), a.get("fork")), "a planned analysis"),
            )
        )
    ]
    whose = "their" if n > 1 else "its"
    return [
        {
            "kind": "adjustment",
            "description": (
                f"{_count(n)} {'' if any(a.get('fork') for a in withdrawn) else 'added '}"
                f"analys{'es were' if n > 1 else 'is was'} withdrawn after "
                f"{'they' if n > 1 else 'it'} ran, and "
                + (
                    f"no claim rests on {whose} results."
                    if found
                    else f"none of {whose} results is reported."
                )
            ),
            "planned": "not in the plan",
            "ran": WITHDRAWN,
            "found": "When the results were read",
            "severity": "minor",
            "affected_run_ids": [],
            "remediation": " ".join([*reasons, *found]),
            "check": None,
        }
    ]


def _explored(
    contents: Json,
    labels: dict[str, str],
    metric: str,
    at: str,
    files: Json,
    config_treatment: dict[tuple[str, str], str] | None = None,
):
    """The analyses the assistant added after the plan (the package's explorations), each an
    exploratory added analysis with what it found: its items, and the numbers of its tables. A
    planned sensitivity it carried out (``fork``) is in the robustness rows already; a secondary
    analysis the researcher locked with the plan is returned apart, for the plan's own analyses,
    in the plan's words, and is never said to be added. Each is
    dated by its own file (``analyses/<number>.json``), said made before or after the sealed
    rows were read (``after_the_reading``), and one whose code stopped is said to have no result
    (an outside review of the C01 paper: E1-E4 dated by the paper's build, an hour after the
    sealed reading, and E3 "has no supplied result")."""
    added, descriptives, planned = [], [], []
    locked = _locked_secondary(contents)
    kept, tries, _ = _exploration_ids(contents)
    for i, a, aid in kept:
        hid = labels.get(str(a.get("member")), "")
        rows = "sealed" if a.get("part") == "sealed" else "development"
        own = _json(files.get(f"analyses/{a.get('number')}.json")) or {}
        # the assistant names models by their configuration in the sandbox ("prior minus C2");
        # the paper names them by their treatment (I05 read "C2" as the unrecalibrated model)
        named = {
            c: tid
            for (dsg, c), tid in (config_treatment or {}).items()
            if dsg == str(a.get("design"))
        }

        def said(text: Any, named: dict[str, str] = named) -> str:
            return CONFIG_ID.sub(lambda m: named.get(m.group(0), m.group(0)), str(text or ""))

        # "the sealed rows" only where they were opened: an exploration reads none. It is their
        # results that were read then: "added before the sealed rows were read" reads as though
        # an analysis had read them (COIL run 1356f196)
        read_what = (
            "the results on the sealed rows were read"
            if contents.get("seal")
            else "the results were read"
        )
        when = (
            f"after {read_what}"
            if a.get("after_the_reading")
            else f"before {read_what}"
            if "after_the_reading" in a
            else "after the plan"
        )
        stopped = a.get("failure")
        plan = locked.get((str(a.get("design")), str(a.get("fork"))))
        if plan is not None:
            planned.append(
                {
                    "analysis_id": aid,
                    "analysis_class": "exploratory",
                    "secondary": True,
                    # fixed before any sealed outcome was read, and computed on those rows
                    "design_class": "confirmatory" if rows == "sealed" else "exploratory",
                    "analysis_class_reason": "The plan locked this secondary analysis before the "
                    "outcome was read: it is reported whatever it shows, and it decides nothing",
                    "hypothesis_ids": [hid] if hid else [],
                    "metric_id": metric,
                    "estimand": _short(said(plan.get("name")), 300).rstrip("."),
                    "comparison": "None: a secondary description",
                    "method": _short(said(plan.get("change")), 2000).rstrip(".")
                    + ("; its code stopped with an error, so it has no result" if stopped else ""),
                    "interval": None,
                    "unit_of_analysis": "row",
                    "multiplicity": None,
                    "failure_policy": "Reported whatever it shows",
                    "decision": None,
                    "reference": None,
                }
            )
        else:
            added.append(
                {
                    "analysis_id": aid,
                    "analysis_class": "exploratory",
                    "hypothesis_ids": [hid] if hid else [],
                    "metric_id": metric,
                    "estimand": _short(_purpose(a), 300).rstrip("."),
                    "comparison": "None: a description",
                    "method": f"description of the {rows} rows, added {when}"
                    + ("; its code stopped with an error, so it has no result" if stopped else "")
                    + (
                        f"; {_count(tries[i]).lower()} earlier attempt"
                        + ("s" if tries[i] > 1 else "")
                        + " gave no result and the code was run again"
                        if tries.get(i)
                        else ""
                    ),
                    "interval": None,
                    "reference": None,
                    "unit_of_analysis": "row",
                    "multiplicity": None,
                    "failure_policy": "Not in the plan, so exploratory",
                    "decision": None,
                    "added_at": str(own.get("at") or at),
                    "reason": _short(_purpose(a), 300),
                }
            )
        n = 0
        for item in a.get("items") or []:
            if item.get("estimate") is None:
                continue
            n += 1
            descriptives.append(
                {
                    "descriptive_id": f"{aid}-{n}",
                    "analysis_id": aid,
                    # what an exploration describes (a share of errors, a count) is none of the
                    # record's metrics unless it says so (C01's S2 put "roc_auc" on error counts)
                    "metric_id": _metric_named(item.get("label"), metric),
                    "label": _short(said(item.get("label")), 160),
                    "value": float(item["estimate"]),
                    "n": int(item["n"]) if isinstance(item.get("n"), int) else None,
                    # a whole number above one is a count, printed as one (v5: "67.000 rows")
                    "unit": "count"
                    if float(item["estimate"]).is_integer() and abs(float(item["estimate"])) > 1
                    else "share or mean",
                    "run_ids": [],
                    "basis": f"on the {rows} rows",
                    # the 95% interval the analysis computed, when it computed one
                    **(
                        {"ci_low": float(item["low"]), "ci_high": float(item["high"])}
                        if item.get("low") is not None and item.get("high") is not None
                        else {}
                    ),
                }
            )
        for x in _table_values(a.get("tables") or [], metric, said):
            n += 1
            descriptives.append({**x, "descriptive_id": f"{aid}-{n}", "analysis_id": aid,
                                 "basis": f"on the {rows} rows"})  # fmt: skip
    return added, descriptives, planned


#: The columns of a table that count the rows with a value, and those without.
HELD = re.compile(r"\b(?:known|observed|recorded|valid|complete|non.?missing)\b", re.I)
LACKED = re.compile(r"\b(?:missing|unknown|blank)\b", re.I)


def _table_values(tables: list[Json], metric: str, said: Callable[[str], str] = str) -> list[Json]:
    """Each number of the tables of an analysis, named by its row and column."""
    out = []
    for table in tables:
        cols = [c for c in table.get("columns") or [] if c != "n"]
        keys = _row_keys(cols, table.get("rows") or [])
        values = [c for c in cols if c not in keys]
        # columns that name the metric answer for themselves; else the table's title does
        own_words = any(_metric_named(c, metric) for c in values)
        whole = {c for c in values if _counts([r.get(c) for r in table.get("rows") or []])}
        # ``n`` counts every row of the line; where others of its counts say how many held a
        # value, a mean is over those (the taxi study: 3,929 known tips of 4,014 trips)
        held = next((c for c in values if c in whole and HELD.search(c)), None)
        split = held is not None or any(c in whole and LACKED.search(c) for c in values)
        places = {k: _from_zero([r.get(k) for r in table.get("rows") or []]) for k in keys}
        for row in table.get("rows") or []:
            where = ", ".join(
                f"{k.replace('_', ' ')} {_key(row.get(k))}" + places[k].get(_key(row.get(k)), "")
                for k in keys
            )
            for col in values:
                v = row.get(col)
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                out.append(
                    {
                        "metric_id": _metric_named(
                            col if own_words else f"{table.get('title')} {col}", metric
                        ),
                        "label": _short(
                            said(f"{table.get('title')}: {col.replace('_', ' ')}, {where}"), 160
                        ),
                        "value": float(v),
                        "n": next(
                            (
                                int(row[k])
                                for k in ("n" if col in whole or not split else held,)
                                if isinstance(row.get(k), int)
                            ),
                            None,
                        ),
                        # a column of counts prints as counts ("665", never "665.0000")
                        "unit": "count" if col in whole else "value",
                        "run_ids": [],
                    }
                )
    return out


#: A configuration of a design's matrix, as the sandbox names it ("C2").
CONFIG_ID = re.compile(r"\bC\d+\b")


def _counts(column: list[Any]) -> bool:
    """Whether a table's column holds counts: whole numbers alone, one of them above one."""
    held = [v for v in column if v is not None]
    whole = [
        abs(float(v))
        for v in held
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer()
    ]
    return bool(whole) and len(whole) == len(held) and max(whole) > 1


def _key(value: Any) -> Any:
    """What names a table's row, as it reads: "outcome 0", never "outcome 0.0"."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _from_zero(column: list[Any]) -> dict[Any, str]:
    """The place of each group of a table that code numbered from zero: "risk group 4" of five
    is the last one, which a reader of "group 4" cannot know (COIL's Results). Two groups are
    left as they are: 0 and 1 are classes more often than places."""
    held = {_key(v) for v in column if isinstance(v, (int, float)) and not isinstance(v, bool)}
    n = len(held)
    if n < 3 or n != len({str(_key(v)) for v in column}) or held != set(range(n)):
        return {}
    return {v: f" (number {v + 1} of {n})" for v in held}


def _row_keys(cols: list[str], rows: list[Json]) -> list[str]:
    """The leading columns that tell a table's rows apart: the first one, then each next one
    until no two rows share their values (I05's table by repeat and fold printed the fold's
    number as a value: "fold, repeat 3 = 2.0000")."""
    keys: list[str] = []
    for col in cols:
        keys.append(col)
        seen = {tuple(r.get(k) for k in keys) for r in rows}
        if len(seen) == len(rows) or len(keys) == len(cols) - 1:
            break
    return keys


#: A review's point named in an analysis's purpose (Execution's reviews number their points
#: "<record>.<n>"; the analysis names the one it takes up in ``answers``): the Workspace's own
#: process, never a word of the study (I08 printed "To check reviewer point 87.2: …").
REVIEW_POINT = re.compile(r"\b(?:the\s+)?review(?:er)?(?:'s)?\s+point\s+\d[\w.]*\s*[:;,]?\s*", re.I)


def _purpose(analysis: Json) -> str:
    """What an added analysis was for, without the review's point it answered."""
    text = REVIEW_POINT.sub("", str(analysis.get("purpose") or "")).strip()
    return text[:1].upper() + text[1:] if text else text


def _metric_named(label: Any, metric: str) -> str | None:
    """The record's metric a described value is, when its label names it (in the package's
    words, "auc" for ROC AUC); else None. What a label calls something *of* the metric is not
    the metric: "share of the extra Brier score …" was printed as a Brier score of 0.985 (the
    merged paper's S2). What stands before a colon says where the value was read."""
    parts = [p for p in metric.lower().split("_") if len(p) > 2]
    if "difference" in parts and not DIFFERENCE.search(str(label or "")):
        return None  # the mean or the share of one group is not the difference of two
    for clause in str(label or "").lower().split(":"):
        named = next((w for w in re.finditer(r"[a-z0-9]+", clause) if w[0] in parts), None)
        if named:
            # the word "of", not the one in "out-of-fold"
            return None if re.search(r"(?<!-)\bof\b(?!-)", clause[: named.start()]) else metric
    return None


def _named(metric: str) -> str:
    """A metric's name as a heading: the ED standard's name, its first letter a capital."""
    name = _words(metric)
    return name[:1].upper() + name[1:]


def _metric_definition(metric: str, outcome: Json | None, sealed: bool = True) -> str:
    """The metric as a reader needs it: what the models output and what the metric reads of it,
    on which rows (TRIPOD+AI 15 asks what the model outputs)."""
    rows = f"the scoring rows of each development {_SPLIT.get('one', 'origin')}" + (
        ", then the sealed rows" if sealed else ""
    )
    positive = _class_word(outcome)
    if metric == "brier":
        # the standard's own words for it (``metrics.why``): the probabilities themselves
        return (
            f"{_words(metric)}, the mean squared difference between the predicted probability"
            + (f" of {positive}" if positive else "")
            + f" and the outcome, on rows the model was not fitted on: {rows}"
        )
    if metric in ("roc_auc", "average_precision"):
        return (
            f"{_words(metric)} of the predicted probability"
            + (f" of {positive}" if positive else "")
            + f", which reads how well it ranks cases with the outcome above those without, on "
            f"rows the model was not fitted on: {rows}"
        )
    return f"{_words(metric)} on rows the model was not fitted on: {rows}"


def _class_word(outcome: Json | None) -> str:
    """The positive class in the word the data dictionary codes it with ("Diagnosis: 2 benign, 4
    malignant" -> "malignant"), else the class by its code ("class 1"). A code is read as coded
    only where the dictionary sets one word against it: COIL's Methods scored "the predicted
    probability of is", read from "class 1 is counted as positive"."""
    outcome = outcome or {}
    code = str(outcome.get("positive_class") or "").strip()
    if not code:
        return ""
    if code.isalpha():
        return f"“{code}”"  # a class named by a word ("yes") is its own word
    said = outcome.get("meaning")
    found = re.search(
        rf"(?:^|[:;,(]|\b(?:and|or)\b)\s*{re.escape(code)}\s*[=:]?\s*([A-Za-z][\w-]*)"
        r"\s*(?=[:;,.)]|$|\b(?:and|or)\b)",
        str((outcome.get("definition") if said is None else said) or ""),
    )
    return found.group(1).lower() if found else f"class {code}"


def _imbalance(designs: list[Json]) -> str:
    """How the outcome classes were balanced, from the steps and arms of every config against the
    ED standard's imbalance factor (TRIPOD+AI 13 asks for any class-imbalance method)."""
    from logos_design.standard import load

    ways = {
        key.split(":", 1)[1]: _first_lower(str(arm.get("label") or key))
        for key, arm in load().data.get("arms", {}).items()
        if arm.get("factor") == "imbalance" and key != "imbalance:none"
    }
    used = {
        ways[w]
        for d in designs
        for c in d.get("configs") or []
        for w in [*(c.get("steps") or []), str(c.get("arm") or "").split(":")[-1]]
        if w in ways
    }
    plain = any(
        str(c.get("arm") or "") == "imbalance:none" for d in designs for c in d.get("configs") or []
    )
    if used and plain:
        # the study compares the same model with and without it
        return (
            "; only the models whose names say so rebalance the outcome classes "
            f"({', '.join(sorted(used))}), and the others leave them as they are"
        )
    if used:
        return f"; the outcome classes were rebalanced by {', '.join(sorted(used))}"
    return "; no step rebalanced the outcome classes (no class weight and no resampling)"


def _none_removed(data: Json, results_files: list[Json], source_rows: int | None = None) -> str:
    """That no row was removed as invalid, when the clean table holds every row of the source
    file and the runs read every row of the part they were for (REFORMS 4b asks how impossible or
    corrupt records were handled). ``source_rows`` settles the first; without it, only a data
    stage that did nothing but recode cells (``logos_dataset.decisions.RECODING``) is known to
    have kept them all: COIL dropped a column by a step of its own code, its file kept all 9,822
    rows, and its paper was returned for the item in every run. The runs of an exploration read
    the development rows only: I08's record said nothing."""
    from logos_dataset.decisions import RECODING

    rows = int(data.get("rows") or 0)
    sealed = int((data.get("sealed") or {}).get("rows") or 0)
    read = {int(r["rows"]) for r in results_files if isinstance(r.get("rows"), int)}
    kept = (
        source_rows == rows
        if source_rows
        else all(str(x.get("kind")) in RECODING for x in data.get("cleaning") or [])
    )
    if not rows or not read or not kept or not read <= {rows, rows - sealed}:
        return ""
    if rows in read:
        return "; no row was removed as invalid or corrupt: the runs read every row of the file"
    return (
        "; no row was removed as invalid or corrupt: the runs read every development row of the "
        "file, and the sealed rows were not opened"
    )


def _data_facts(contents: Json, features: list[str]) -> dict[str, int]:
    """Counts of the whole file the package holds: the missing values of the columns the models
    read, from the share missing on each part of the characteristics table times the rows of the
    part (the development rows and the sealed rows add up to the file)."""
    data = contents.get("data") or {}
    rows, sealed = int(data.get("rows") or 0), int((data.get("sealed") or {}).get("rows") or 0)
    first = (contents.get("designs") or [{}])[0]
    held = _positive_rows(contents, rows, sealed)
    table = _table(contents, str(first.get("design")), "characteristics_all")
    if not table or not rows:
        return held
    size = {"development": rows - sealed, "sealed": sealed}
    missing = 0.0
    for r in table:
        if r.get("column") in features and isinstance(r.get("missing"), (int, float)):
            missing += float(r["missing"]) * size.get(str(r.get("part")), 0)
    return {"missing_values": round(missing), **held}


def _positive_rows(contents: Json, rows: int, sealed: int) -> dict[str, int | float]:
    """The rows of the file in the positive class, with their share: the development rows by the
    outcome's profile the data stage took, the sealed rows by the share Execution scored beside
    the models once they were opened. Nothing when either part is not known: the share of one part
    is not the file's (COIL's paper gave neither the count nor the 6% its case rests on)."""
    profile = next(
        (
            x
            for x in (contents.get("data") or {}).get("findings") or []
            if x.get("check") == "outcome_profile" and x.get("part") in ("exploration", "all")
        ),
        {},
    )
    said = profile.get("statistics") or {}
    share = said.get("positive_share")
    if share is None:
        # taken before the positive class was named: the profile holds the share of each class
        share = (said.get("shares") or {}).get(
            str((contents.get("data") or {}).get("positive_class"))
        )
    if not rows or not isinstance(share, (int, float)):
        return {}
    unread = sealed if profile["part"] == "exploration" else 0
    count = share * (rows - unread)
    if unread:
        design = str(((contents.get("designs") or [{}])[0]).get("design"))
        read = next(
            (
                r.get("score")
                for r in _table(contents, design, "main_models")
                if r.get("part") == "sealed" and r.get("metric") == "prevalence"
            ),
            None,
        )
        if not isinstance(read, (int, float)):
            return {}
        count += read * sealed
    return {"positive_rows": round(count), "positive_rate": round(count) / rows}


def _claim(claim: Any) -> str:
    return {
        "associational": "association",
        "predictive": "predictive",
        "causal": "causal",
        "descriptive": "descriptive",
        "exploratory": "descriptive",
    }.get(str(claim), "predictive")


def _kind(name: str) -> str:
    if name.startswith("protocols/"):
        return "protocol"
    if name.startswith("figures/"):
        return "figure"
    if name.startswith(("tables/", "results/")):
        return "table"
    if name.startswith("code/"):
        return "config"
    return "other"


def _media(name: str) -> str:
    for ext, media in (
        (".json", "application/json"),
        (".csv", "text/csv"),
        (".md", "text/markdown"),
        (".py", "text/x-python"),
        (".png", "image/png"),
    ):
        if name.endswith(ext):
            return media
    return "text/plain"


def _deviation(i: int, x: Json, at: str) -> Json:
    return {
        "deviation_id": f"D{i}",
        "kind": "adjustment",
        # what differs from the lock, once; when it was found, as the engine's sentence reads it
        # ("…, we found deviation D1: …"); and the researcher's reason as its own sentence
        "description": _short(x.get("what"), 700),
        "planned": AS_LOCKED,
        "ran": AS_DESCRIBED,
        "found": "When the results were read",
        "declared_at": x.get("at") or at,
        "severity": "major" if x.get("changes_test") else "minor",
        "affected_run_ids": [],
        "remediation": _short(x.get("why"), 700) or None,
        "check": None,
    }


def _figures(
    comparisons: list[Json], analyses: list[Json], metrics: list[Json], *, kept_apart: bool
) -> list[Json]:
    """One figure a metric: each planned comparison and its look on the development rows, with
    the interval and the smallest difference that matters, from the comparisons the table
    prints. A study that kept no rows apart (``kept_apart``) has one look, on all its rows."""
    decided = "sealed" if kept_apart else "all_rows"
    plan = {a["analysis_id"]: a for a in analyses}
    units = {m["metric_id"]: m for m in metrics}
    out = []
    for metric in dict.fromkeys(c["metric_id"] for c in comparisons):
        mine = [
            c
            for c in comparisons
            if c["metric_id"] == metric and c["role"] == "primary" and c["ci_low"] is not None
        ]
        if not any(plan[c["analysis_id"]]["analysis_class"] == "confirmatory" for c in mine):
            continue
        unit = units.get(metric) or {}
        level = mine[0].get("ci_level") or 0.95
        out.append(
            {
                "figure_id": "comparisons" + (f"-{metric}" if out else ""),
                "title": f"The planned comparisons in {_first_lower(unit.get('name') or metric)}",
                "chart": "interval",
                "x": {"field": "label", "label": "Comparison", "unit": None},
                "y": {
                    "field": "estimate",
                    # "Mean difference in tip_amount": the outcome it is in the unit of
                    "label": str(
                        plan[mine[0]["analysis_id"]].get("estimand") or unit.get("name")
                    ).split(", ")[0],
                    "unit": "share" if unit.get("unit") == "share" else None,
                },
                "group": None,
                "rows": [
                    {
                        "label": c["label"],
                        "comparison_id": c["comparison_id"],
                        "round": decided
                        if plan[c["analysis_id"]]["analysis_class"] == "confirmatory"
                        else "development",
                        "estimate": c["estimate"],
                        "ci_low": c["ci_low"],
                        "ci_high": c["ci_high"],
                        "n": c.get("n_used"),
                        "margin": (plan[c["analysis_id"]]["decision"] or {}).get("min_effect"),
                    }
                    for c in mine
                ],
                "source_ids": [c["comparison_id"] for c in mine],
                "kind": "estimates",
                "reference": 0.0,
                "interval": f"{100 * level:g}% interval",
            }
        )
    return out


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _called(meaning: str | None, most: int) -> str:
    """What a reader calls a column: the first words of its meaning, of a codebook line
    ("aps | Feature | Continuous | APACHE III score | ...") its description; "" when the record
    says none or only at length."""
    cells = [x.strip() for x in str(meaning or "").split("|")]
    said = re.split(r"[;.(,]", cells[3] if len(cells) > 3 else cells[0])[0].strip()
    return said if len(said) <= most else ""


def _delivered_figures(
    contents: Json, config_treatment: dict[tuple[str, str], str], treatments: Json, outcome: str
) -> list[Json]:
    """What the package's own figures show and no table does: the outcome in each group, the
    balance of the groups, the difference on each fold and the precision-recall curve. Each is
    drawn on the rows the study decides by: the sealed ones where it kept some."""
    out = []
    meanings = _meanings(contents)
    # rows sealed and never opened were kept apart too: what is drawn is not all rows
    kept_apart = bool((contents.get("data") or {}).get("sealed")) or any(
        r.get("part") == "sealed" for r in contents.get("results") or []
    )

    def add(f: Json, kind: str | None, chart: str, title: str, x: str, y: str, rows, *,
            fx: str, fy: str, group: str | None = None):  # fmt: skip
        out.append({
            "figure_id": f"{f['key']}-{len(out) + 1}", "title": title, "chart": chart,
            "x": {"field": fx, "label": x, "unit": None},
            "y": {"field": fy, "label": y, "unit": None},
            "group": group, "rows": rows, "source_ids": [],
            **({"kind": kind} if kind else {}),
        })  # fmt: skip

    for f in contents.get("figures") or []:
        rows = f.get("rows") or []
        if f.get("state") != DELIVERED or not rows:
            continue
        part = "sealed" if any(r.get("part") == "sealed" for r in rows) else "development"
        on = f"on the {part} rows" if kept_apart else "on all rows"
        rows = [r for r in rows if r.get("part") == part]
        design, key = str(f.get("design")), f.get("key")

        def named(r: Json, design: str = design) -> str:
            tid = config_treatment.get((design, str(r.get("config"))))
            return treatments[tid]["name"] if tid in treatments else _words(str(r.get("config")))

        if key == "groups" and "from" in rows[0]:
            add(f, "distribution", "bar", f"{_upper(outcome)} in each group {on}", _upper(outcome),
                "Rows", [{"group": r["group"], "group_label": r["group"], "n": r["n"],
                          "bin_low": r["from"], "bin_high": r["to"],
                          "count": round(r["share"] * r["n"]),
                          "round": part if kept_apart else "all_rows"}
                         for r in rows if r.get("share") is not None],
                fx="bin_low", fy="count", group="group")  # fmt: skip
        elif key == "groups":
            add(f, "proportion", "bar", f"The share of rows with the outcome in each group {on}",
                "", "Share with the outcome", [{"group": r["group"], "n": r["n"], "p": r["share"]}
                                               for r in rows if r.get("share") is not None],
                fx="group", fy="p")  # fmt: skip
        elif key == "balance" and len(rows) > 1:
            add(f, "balance", "bar", f"Balance of the two groups {on}",
                "Absolute standardised difference", "Covariate",
                [{"covariate": r["column"],
                  "label": _called(meanings.get(r["column"]), 45) or _words(r["column"]),
                  "smd": abs(r["standardized_difference"])}
                 for r in rows if r.get("standardized_difference") is not None],
                fx="smd", fy="covariate")  # fmt: skip
        elif key == "folds":
            many = _SPLIT.get("many", "folds")
            add(f, None, "line", f"The difference on each of the {many}, {on}",
                _upper(_SPLIT.get("one", "fold")), f"Difference in {_metric_of(rows[0])}",
                [{"fold": r["fold"], "difference": r["difference"],
                  "comparison": _words(str(r["label"]).split(" in ")[0])} for r in rows],
                fx="fold", fy="difference", group="comparison")  # fmt: skip
        elif key == "pr_curve":
            add(f, None, "line", f"Precision at each recall {on}", "Recall", "Precision",
                [{"recall": r["x"], "precision": r["y"], "model": named(r)}
                 for r in rows if None not in (r.get("x"), r.get("y"))],
                fx="recall", fy="precision", group="model")  # fmt: skip
    return [f for f in out if f["rows"]]


def _metric_of(r: Json) -> str:
    """The metric a fold's label names: "A minus B in average_precision, over 5 origins"."""
    said = str(r["label"]).partition(" in ")[2].split(",")[0]
    return _words(said) if said else "the metric"


def _curves(contents: Json, config_treatment: dict[tuple[str, str], str]) -> list[Json]:
    """The calibration curve of each model on the sealed rows, once (two designs that ran one
    model scored the same rows), as the figure Execution delivered holds it: the mean predicted
    and the observed share of each tenth of the predictions, with its rows."""
    out: dict[str, list[Json]] = {}
    for f in contents.get("figures") or []:
        if f.get("key") != "calibration" or f.get("state") != DELIVERED:
            continue
        mine: dict[str, list[Json]] = {}
        for r in f.get("rows") or []:
            tid = config_treatment.get((str(f.get("design")), str(r.get("config"))))
            if tid and r.get("part") == "sealed" and None not in (r["predicted"], r["observed"]):
                mine.setdefault(tid, []).append(
                    {"predicted": float(r["predicted"]), "observed": float(r["observed"]),
                     "n": int(r["n"])}
                )  # fmt: skip
        for tid, rows in mine.items():
            out.setdefault(tid, rows)
    return [{"treatment_id": tid, "rows": rows} for tid, rows in out.items()]


# ---- the case and the literature ----------------------------------------------------------------


def _case(contents: Json, labels: dict[str, str]) -> Json:
    question = contents.get("question") or {}
    q = (question.get("question") or {}) if question.get("state") == DELIVERED else {}
    first = (contents.get("designs") or [{}])[0]
    data = contents.get("data") or {}
    # the situation the study serves is its recorded purpose (who acts on the answer, and on
    # what); ``why_it_matters`` may only say how the question is judged ("Brier is the primary
    # scientific aim; …"), and COIL's Introduction opened with no word on who needs the answer
    serves = " ".join(f"{v.rstrip('.')}." for v in _serves(question).values())
    refs = [
        {
            "citation": f"{_short(p.get('title'), 300)}. doi:{p['doi']}",
            "note": _short(p.get("why"), 300),
            "role": "literature",
            "by": "agent",
        }
        for p in question.get("papers") or []
        if p.get("kept") and p.get("doi")
    ]
    return {
        "version": 1,
        "status": "settled",
        "intent": {
            "kind": "compare"
            if first.get("question_type") in ("compare_methods", "predict", "compare_groups")
            else "test",
            "text": _short(
                serves or q.get("why_it_matters") or q.get("text") or first.get("question"), 500
            ),
        },
        "problem": {
            "text": _short(q.get("text") or first.get("question"), 600),
            "source": "researcher",
        },
        "context": _short(
            " ".join(
                x
                for x in [
                    serves or q.get("why_it_matters"),
                    f"The data: {_n(data.get('rows'))} rows" if data.get("rows") else None,
                ]
                if x
            ),
            1200,
        ),
        "constraints": [
            _short(c.get("rule"), 200) for c in data.get("constraints") or [] if c.get("rule")
        ][:8],
        "references": refs,
        "domains": [],
    }


INDEXES = {"arxiv": "arXiv", "crossref": "Crossref", "openalex": "OpenAlex",
           "semantic_scholar": "Semantic Scholar", "pubmed": "PubMed"}  # fmt: skip


def _search_said(question: Json) -> str | None:
    """The search for prior work as the Question Workspace counted it, with what it left unread:
    the taxi paper said no search was documented, over a record of 42 papers found."""
    search = question.get("search") or {}
    counts = search.get("counts") or {}
    if not counts.get("identified"):
        return None
    where = [INDEXES.get(str(s), _words(s)) for s in search.get("sources") or []]
    said = [
        f"{_n(counts[k])} {words}"
        for k, words in (
            ("duplicates", "were duplicates"),
            ("screened", "were screened"),
            ("excluded", "were excluded"),
            ("included", "were included"),
            ("not_screened", "were left unscreened"),
        )
        if counts.get(k)
    ]
    failed = int(search.get("sources_failed") or 0)
    return (
        "Prior work was searched for"
        + (f" in {_join_words(where)}" if where else "")
        + f": {_n(counts['identified'])} records were found"
        + (f", of which {_join_words(said)}" if said else "")
        + (f"; {failed} source{'s' if failed > 1 else ''} did not answer" if failed else "")
        + "."
        + ("" if search.get("queries") else " The record does not hold the search terms.")
    )


def _prepared(data: Json) -> str:
    """What the cleaning changed, step by step, with the cells or rows it touched."""
    out = []
    for step in data.get("cleaning") or []:
        columns = _join_words([str(c) for c in step.get("columns") or []])
        cells, rows = int(step.get("cells_changed") or 0), int(step.get("rows_dropped") or 0)
        if not (cells or rows):
            continue
        p = step.get("params") or {}
        where = f" of {columns}" if columns else ""
        if step.get("kind") == "to_missing":
            which = [
                *(["the value " + _join_words([f"{v:g}" if isinstance(v, float) else str(v)
                                               for v in p["values"]])] if p.get("values") else []),
                *([f"a value below {p['below']:g}"] if p.get("below") is not None else []),
                *([f"a value above {p['above']:g}"] if p.get("above") is not None else []),
            ]  # fmt: skip
            out.append(f"{_n(cells)} cells{where} that held {' or '.join(which) or 'a code'} "
                       "were set to missing")  # fmt: skip
        elif rows:
            again = " as duplicates" if step.get("kind") == "drop_duplicates" else ""
            out.append(f"{_n(rows)} rows were removed{again}")
        else:
            done = {"normalize_text": "were put in one spelling", "map_values": "were recoded",
                    "convert_units": "were converted to one unit",
                    "cast": "were read as another type",
                    "code": "were changed by a step written for the study"}  # fmt: skip
            out.append(f"{_n(cells)} cells{where} "
                       + done.get(str(step.get("kind")), "were changed"))  # fmt: skip
    return f"Before the analysis, {_join_words(out)}." if out else ""


#: The works Design names for the platform's own methods, in full, by the short name it gives.
WORKS = {
    "Hernán & Robins 2020, ch. 13": "Hernán and Robins (2020). Causal Inference: What If, "
    "chapter 13. Chapman & Hall/CRC.",
    "Hyndman & Athanasopoulos 2021": "Hyndman and Athanasopoulos (2021). Forecasting: principles "
    "and practice, 3rd edition. OTexts.",
    "Welch 1947": "Welch (1947). The generalization of 'Student's' problem when several different "
    "population variances are involved. Biometrika 34, 28-35. doi:10.1093/biomet/34.1-2.28",
    "Student 1908": "Student (1908). The probable error of a mean. Biometrika 6, 1. "
    "doi:10.2307/2331554",
    "MacKinnon, Nielsen & Webb 2023": "MacKinnon, Nielsen and Webb (2023). Fast and reliable "
    "jackknife and bootstrap methods for cluster-robust inference. Journal of Applied "
    "Econometrics 38, 671-694. doi:10.1002/jae.2969",
    "Long & Ervin 2000": "Long and Ervin (2000). Using heteroscedasticity consistent standard "
    "errors in the linear regression model. The American Statistician 54, 217-224. "
    "doi:10.1080/00031305.2000.10474549",
    "Nadeau & Bengio 2003": "Nadeau and Bengio (2003). Inference for the generalization error. "
    "Machine Learning 52, 239-281. doi:10.1023/A:1024068626366",
    "Agresti & Caffo 2000": "Agresti and Caffo (2000). Simple and effective confidence intervals "
    "for proportions and differences of proportions result from adding two successes and two "
    "failures. The American Statistician 54, 280-288. doi:10.1080/00031305.2000.10474560",
}
#: The one that is used only where rows repeat a unit.
CLUSTERED = "MacKinnon, Nielsen & Webb 2023"


def _method_works(design: Json, clustered: bool) -> str | None:
    """The works a comparison of groups is computed by, as Design names them; None when one of
    them is not known in full, so the authors are asked for it."""
    named = str((design.get("estimator") or {}).get("source") or "").split("; ")
    used = [w for w in named if w and (clustered or w != CLUSTERED)]
    return "; ".join(WORKS[w] for w in used) if used and all(w in WORKS for w in used) else None


def _evidence(contents: Json, labels: dict[str, str]) -> Json:
    question = contents.get("question") or {}
    if question.get("state") != DELIVERED:
        return {"cards": [], "gaps": [], "findings": [], "summary": None}
    hyps = question.get("hypotheses") or []
    cards, findings = [], []
    for p in question.get("papers") or []:
        if not p.get("kept"):
            continue
        cid = f"card-{p.get('label', '').replace(' ', '-')}"
        grounded = [
            f"H{i}"
            for i, h in enumerate(hyps, start=1)
            if p.get("label") in (h.get("grounds") or [])
        ]
        # what the study found is the source's own sentence the Question Workspace checked
        # (``quote``); its ``why`` is the reviewer's note on why the paper was kept, never a
        # finding of the paper, so it is not offered as one
        quote = _short(p.get("quote"), 600) if str(p.get("quote_checked")) == "True" else ""
        cards.append(
            {
                "card_id": cid,
                "title": _short(p.get("title"), 300),
                "doi": p.get("doi"),
                "url": f"https://doi.org/{p['doi']}" if p.get("doi") else None,
                "findings": quote or None,
                "quotes": {"findings": [quote]} if quote else {},
                "hypothesis_ids": grounded,
            }
        )
        if quote:
            findings.append(
                {
                    "finding_id": f"{cid}#1",
                    "card_id": cid,
                    "claim": quote,
                    "quote": quote,
                    "measure": "as the full text states"
                    if p.get("read") == "full_text"
                    else "as the abstract states",
                    "value": None,
                    "direction": str(p.get("stance") or "mixed"),
                }
            )
    gaps = [
        {
            "gap_id": f"G{i}",
            "text": _short(g.get("text"), 800),
            "card_ids": [f"card-{x.replace(' ', '-')}" for x in g.get("papers") or []],
        }
        for i, g in enumerate(question.get("gaps") or [], start=1)
        if g.get("text")
    ]
    return {"cards": cards, "gaps": gaps, "findings": findings, "summary": _search_said(question)}


def _validated(erp: Json, case: Json, evidence: Json) -> None:
    """Each document by the contract the engine reads it with; the package's own checks too."""
    pkg = ExperimentResultPackage.model_validate(erp)
    problems = check_result_package(pkg)
    if problems:
        raise BridgeRefused("The result package fails its own checks: " + "; ".join(problems[:5]))
    ResearchCase.model_validate(case)
    EvidenceArtifact.model_validate(evidence)
