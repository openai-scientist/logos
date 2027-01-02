"""Several studies as the inputs of one paper.

``bridge.build`` turns one research package into the three documents the writing engine reads.
``combine`` takes what it built for two or more studies and gives the same three documents, with
the studies named in them (``ExperimentResultPackage.studies``), so the engine writes one paper.

Nothing is decided or computed here. Every number is copied, every study keeps the plan it
locked, its margins, its family of adjusted tests and its verdicts. No p-value is pooled, no
joint estimate is made and no verdict is given over the studies: no plan locked a rule for one.

What the studies share is found by what they compared, never by their numbering: a hypothesis of
one study is the hypothesis of another when both compare the same two treatments in the same
metric and make the same kind of claim (the ranking hypothesis was H2 in one study and H3 in the
two after it). The shared hypothesis is H1, H2…; in a study it carries the study's letter (H1a),
and so do the analyses, the deviations and every other record of that study (A3a, D1c)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from logos_contract.case import MAX_REFERENCES

from management.workspace.writing import bridge
from management.workspace.writing.bridge import BridgeRefused

Json = dict[str, Any]
#: What the paper's ids tell its studies apart by, and so how many one paper may hold.
LETTERS = "abcdefghijklmnopqrstuvwxyz"
MOST = len(LETTERS)
#: An id made of a letter and a number, with what follows it ("A3-R1", "E6-19").
NUMBERED = re.compile(r"^([A-Z])(\d+)(.*)$", re.DOTALL)
#: The fields that hold ids of records, by the ends of their names in the contract.
ID_FIELDS = ("_id", "_ids", "_refs", "refs")
#: What the studies share is one record of the paper: their treatments, metrics, units, factors.
SHARED = ("treatment_id", "metric_id", "unit_id", "factor_id")


@dataclass
class Study:
    """One study as ``bridge.build`` gave it, with the name the paper calls it by."""

    name: str
    erp: Json
    case: Json
    evidence: Json
    package_sha256: str | None = None
    letter: str = ""
    #: old id -> id in the paper, for every record of the study
    ids: dict[str, str] = field(default_factory=dict)

    @property
    def spec(self) -> Json:
        return self.erp["protocol"]["specification"]


# ---- what the studies share ---------------------------------------------------------------------


def signature(erp: Json, hypothesis_id: str) -> tuple[str, ...] | None:
    """What a hypothesis compares: its metric with the unit, its two treatments and whether it
    claims a difference, one short of its margin or an equivalence; None when no analysis of the
    plan decides it."""
    results = erp["results"]
    decided = next((v for v in results["verdicts"] if v["hypothesis_id"] == hypothesis_id), None)
    if decided is None or not decided["comparison_ids"]:
        return None
    comparison = next(
        c for c in results["comparisons"] if c["comparison_id"] == decided["comparison_ids"][0]
    )
    rule = _rule(erp, comparison["analysis_id"])
    return (
        comparison["metric_id"],
        comparison["target_treatment_id"],
        comparison["control_treatment_id"],
        rule.get("claim") or "difference",
        # a difference of means is of an outcome: dollars and minutes are no one comparison
        next(m["unit"] for m in erp["protocol"]["specification"]["metrics"]
             if m["metric_id"] == comparison["metric_id"]),
    )  # fmt: skip


def _rule(erp: Json, analysis_id: str) -> Json:
    analyses = erp["protocol"]["specification"]["analyses"]
    return next((a.get("decision") or {} for a in analyses if a["analysis_id"] == analysis_id), {})


def families(studies: list[Study]) -> list[Json]:
    """The hypotheses of the paper, each with the hypothesis of every study that tested it. They
    are numbered as the study with the most of them numbers its own (the latest of those that
    have as many), then in the order the other studies bring theirs."""
    lead = max(range(len(studies)), key=lambda i: (len(studies[i].spec["hypotheses"]), i))
    walk = [studies[lead], *(s for i, s in enumerate(studies) if i != lead)]
    found: dict[tuple[str, ...], Json] = {}
    for study in walk:
        for h in study.spec["hypotheses"]:
            own = h["hypothesis_id"]
            compared = signature(study.erp, own)
            # one no analysis decides is a hypothesis of its study alone
            key = compared or (study.letter, own)
            made = found.setdefault(
                key,
                {
                    "family_id": f"H{len(found) + 1}",
                    "metric_id": compared[0] if compared else h["metric_ids"][0],
                    "target_treatment_id": compared[1] if compared else None,
                    "control_treatment_id": compared[2] if compared else None,
                    "claim": compared[3] if compared else None,
                    "members": {},
                },
            )
            if study.letter in made["members"]:
                raise BridgeRefused(
                    f"{study.name} tests one comparison under two hypotheses "
                    f"({made['members'][study.letter]} and {own})"
                )
            made["members"][study.letter] = own
    order = [s.letter for s in studies]
    for made in found.values():
        made["members"] = dict(sorted(made["members"].items(), key=lambda x: order.index(x[0])))
    return list(found.values())


def shared_problems(erps: dict[str, Json]) -> list[str]:
    """Why these studies (name -> experiment result package) make no single paper, in plain
    words; empty when they do. Read before a paper is started, so who chooses the studies is
    told at once."""
    if len(erps) < 2:
        return ["Choose at least two studies"]
    if len(erps) > MOST:
        return [f"One paper holds at most {MOST} studies"]
    out = []
    kinds = {name: e["protocol"]["specification"]["claim_kind"] for name, e in erps.items()}
    if len(set(kinds.values())) > 1:
        said = ", ".join(f"{name}: {kind}" for name, kind in kinds.items())
        out.append(f"The studies ask different kinds of question ({said})")
    compared = {name: _signatures(e) for name, e in erps.items()}
    if not any(
        a & b for i, a in enumerate(compared.values()) for b in list(compared.values())[i + 1 :]
    ):
        out.append(
            "No two of these studies test the same comparison (the same two methods in the same "
            "metric), so there is nothing for one paper to set side by side"
        )
        return out
    for name, mine in compared.items():
        others = set().union(*(s for other, s in compared.items() if other != name))
        if not mine & others:
            out.append(f"{name} tests no comparison that another of these studies tests")
    return out


def _signatures(erp: Json) -> set[tuple[str, ...]]:
    hypotheses = erp["protocol"]["specification"]["hypotheses"]
    return {s for h in hypotheses if (s := signature(erp, h["hypothesis_id"])) is not None}


def same_comparison(one: Json, others: Iterable[Json]) -> bool:
    """Whether a study tests a comparison one of ``others`` tests: an approved study that does,
    and is not chosen, is left out with a reason."""
    mine = _signatures(one)
    return any(mine & _signatures(o) for o in others)


# ---- the ids of each study ----------------------------------------------------------------------


def _record_ids(erp: Json) -> list[str]:
    """Every id the study's records carry and no other study shares."""
    out: list[str] = []

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)
        elif isinstance(node, str) and key.endswith("_id") and not key.endswith(SHARED):
            out.append(node)

    for part in ("protocol", "design", "execution", "results", "artifacts", "figures"):
        walk(erp[part])
    walk(erp["provenance"])
    return list(dict.fromkeys(out))


def _named(old: str, letter: str, hypotheses: dict[str, str]) -> str:
    """An id of a study as the paper gives it: its number with the study's letter (A3 -> A3a),
    a hypothesis by the shared one's number, wherever in the id it stands (W-H2 -> W-H3a)."""
    if m := re.fullmatch(r"(?:([A-Z])-)?(H\d+)(.*)", old, re.DOTALL):
        if m[2] in hypotheses:
            return (f"{m[1]}-" if m[1] else "") + hypotheses[m[2]] + m[3]
    if m := NUMBERED.match(old):
        return f"{m[1]}{m[2]}{letter}{m[3]}"
    return f"{old}-{letter}"


def _visible(erp: Json) -> list[str]:
    """The ids a text of the record may name: its hypotheses, analyses and deviations."""
    spec = erp["protocol"]["specification"]
    return [
        *(h["hypothesis_id"] for h in spec["hypotheses"]),
        *(a["analysis_id"] for a in [*spec["analyses"], *erp["results"]["added_analyses"]]),
        *(d["deviation_id"] for d in erp["protocol"]["deviations"]),
    ]


def _renamed(node: Any, study: Study, words: re.Pattern[str], key: str = "") -> Any:
    if isinstance(node, dict):
        return {k: _renamed(v, study, words, k) for k, v in node.items()}
    if isinstance(node, list):
        return [_renamed(v, study, words, key) for v in node]
    if not isinstance(node, str):
        return node
    if key.endswith(ID_FIELDS) or key in ("affected_ids", "computed_by"):
        return study.ids.get(node, node)
    return words.sub(lambda m: study.ids[m[0]], node)


def _with_ids(study: Study, shared: list[Json]) -> Json:
    """The study's package with every record under the paper's ids, in its fields and in the
    texts that name a hypothesis, an analysis or a deviation."""
    hypotheses = {
        f["members"][study.letter]: f"{f['family_id']}{study.letter}"
        for f in shared
        if study.letter in f["members"]
    }
    study.ids = {old: _named(old, study.letter, hypotheses) for old in _record_ids(study.erp)}
    names = sorted(_visible(study.erp), key=len, reverse=True)
    words = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, names)) + r")(?!\w|\.\d)")
    out = _renamed({k: v for k, v in study.erp.items() if k != "quality"}, study, words)
    quality = copy.deepcopy(study.erp["quality"])
    # an assurance level is written like an analysis ("E3"): only the texts are read for ids
    quality["assurance"]["conditions"] = _renamed(quality["assurance"]["conditions"], study, words)
    quality["validation"] = _renamed(quality["validation"], study, words)
    out["quality"] = quality
    return out


#: The lists of a package whose records are one study's, by where the package holds them.
OF_A_STUDY = (
    ("protocol", "specification", "hypotheses"),
    ("protocol", "specification", "analyses"),
    ("protocol", "specification", "inputs"),
    ("protocol", "deviations"),
    ("protocol", "amendments"),
    ("design", "jobs"),
    ("design", "randomization", "splits"),
    ("execution", "runs"),
    ("execution", "attempts"),
    ("results", "observations"),
    ("results", "descriptives"),
    ("results", "comparisons"),
    ("results", "verdicts"),
    ("results", "checks"),
    ("results", "flags"),
    ("results", "failures"),
    ("results", "added_analyses"),
    ("provenance", "data"),
    ("provenance", "code"),
    ("provenance", "environments"),
)
#: The note a label closes on ("… on the sealed rows (best at 1)").
CLOSING = re.compile(r"\s*\([^()]*\)$")


def _told_apart(study: Study) -> None:
    """Each record of the study says which study it is of (``study_id``), and each value says it
    in its label: three rows named "LR-NONE − LR-CW", or three Brier scores of one model "on the
    sealed rows", could not be told apart."""
    for path in OF_A_STUDY:
        node: Any = study.erp
        for part in path:
            node = (node or {}).get(part)
        for record in node or []:
            record["study_id"] = study.letter
    results = study.erp["results"]
    for c in results["comparisons"]:
        # a recheck's label opens on its analysis, whose id carries the study's letter
        if not c["label"].startswith(f"{c['analysis_id']},"):
            head, comma, rest = c["label"].partition(",")
            c["label"] = f"{head} in {study.name}{comma}{rest}"
    for d in results["descriptives"]:
        end = CLOSING.search(d["label"])
        head, note = (d["label"][: end.start()], end[0]) if end else (d["label"], "")
        d["label"] = f"{head} in {study.name}{note}"


def _calibration(study: Study, shared: list[Json]) -> list[Json]:
    """The calibration figure of the study: the curves on its sealed rows of the methods its
    hypotheses compare."""
    compared = {
        t
        for f in shared
        if study.letter in f["members"]
        for t in (f["target_treatment_id"], f["control_treatment_id"])
    }
    rows = [
        {"treatment_id": c["treatment_id"], **r}
        for c in study.erp.get("calibration") or []
        if c["treatment_id"] in compared
        for r in c["rows"]
    ]
    if not rows:
        return []
    # the numbers that sum up the curves it draws, so that a sentence that prints one can send
    # its reader to the figure
    drawn = {r["treatment_id"] for r in rows}
    summed = [
        d["descriptive_id"]
        for d in study.erp["results"]["descriptives"]
        if d.get("part") == "sealed"
        and d.get("treatment_id") in drawn
        and str(d.get("quantity") or "").startswith("calibration")
    ]
    return [
        {
            "figure_id": f"calibration-{study.letter}",
            "title": study.name,
            "chart": "line",
            "x": {"field": "predicted", "label": "Mean predicted probability", "unit": None},
            "y": {"field": "observed", "label": "Observed share of positive outcomes",
                  "unit": None},
            "group": "treatment_id",
            "rows": rows,
            "source_ids": summed,
            "kind": "calibration",
            "study_id": study.letter,
        }
    ]  # fmt: skip


# ---- the parts of the package -------------------------------------------------------------------


def _same(values: Iterable[Any]) -> bool:
    seen = [json.dumps(v, sort_keys=True, ensure_ascii=False) for v in values]
    return len(set(seen)) == 1


def _of_each(parts: list[tuple[str, str]]) -> str:
    """A text of the record for every study: once when it is the same, else each under the name
    of its study."""
    if _same(text for _, text in parts):
        return parts[0][1]
    return " ".join(f"{name}: {text.rstrip(' ,;.')}." for name, text in parts)


def _treatments(studies: list[Study]) -> list[Json]:
    """The methods compared, each once. One a study tuned over a grid of its own keeps no grid
    here: each study says how it tuned."""
    out: dict[str, Json] = {}
    for s in studies:
        for t in s.spec["treatments"]:
            held = out.get(t["treatment_id"])
            if held is None:
                out[t["treatment_id"]] = {k: v for k, v in t.items() if k != "chosen"}
                continue
            if (held["name"], held["model"]) != (t["name"], t["model"]):
                raise BridgeRefused(
                    f"{t['treatment_id']} is {held['name']} in one study and {t['name']} in "
                    f"{s.name}: the studies do not compare the same methods"
                )
            if held["grid"] != t["grid"]:
                held["grid"] = {}
    inputs = [g["group_id"] for s in studies for g in s.erp["protocol"]["specification"]["inputs"]]
    for t in out.values():
        if t["inputs"]:
            t["inputs"] = inputs
    return list(out.values())


def _metrics(studies: list[Study]) -> list[Json]:
    """The metrics, each once, defined for every study: the class counted as positive is each
    study's own, so the shared definition names none."""
    out: dict[str, Json] = {}
    definitions: dict[str, dict[str, str]] = {}
    for s in studies:
        positive = (s.spec.get("outcome") or {}).get("positive_word")
        for m in s.spec["metrics"]:
            text = m["definition"]
            definitions.setdefault(m["metric_id"], {})[s.name] = (
                text.replace(f" of {positive}", "", 1) if positive else text
            )
            held = out.setdefault(m["metric_id"], dict(m))
            held["primary"] = held["primary"] or m["primary"]
    for key, m in out.items():
        m["definition"] = _of_each(list(definitions[key].items()))
        if str(m["aggregation"]).startswith("one estimate"):  # of two groups: no fold, no model
            m["aggregation"] = "one estimate on each part of a study's rows"
            continue
        m["aggregation"] = "mean over the development folds of a study; once on its sealed rows"
        m["granularity"] = "scoring rows of one fold, or the whole sealed part of a study"
    return list(out.values())


def _margins(studies: list[Study], shared: list[Json]) -> str:
    """The margin each hypothesis is read against, as every plan locked it; a margin the plans
    do not share is given for each study."""
    said = []
    for f in shared:
        held = {}
        for s in studies:
            if s.letter in f["members"] and f["target_treatment_id"]:
                verdict = next(
                    v
                    for v in s.erp["results"]["verdicts"]
                    if v["hypothesis_id"] == f"{f['family_id']}{s.letter}"
                )
                margin = _rule(s.erp, verdict["analysis_ids"][0]).get("min_effect")
                if margin is not None:
                    held[s.name] = margin
        if not held:
            continue
        said.append(
            f"{next(iter(held.values())):g} for {f['family_id']}"
            if len(set(held.values())) == 1
            else bridge._join_words([f"{m:g} in {n}" for n, m in held.items()])
            + f" for {f['family_id']}"
        )
    return "; ".join(said)


def _decision_rule(studies: list[Study], shared: list[Json]) -> str:
    """The rule every plan locked, said once with the margins of the shared hypotheses; where the
    plans word their rule apart, each study's own."""
    rests = [s.spec["decision_rule"].partition(". ")[2] for s in studies]
    margins = _margins(studies, shared)
    if margins and all(rests) and _same(rests):
        return (
            "Each hypothesis is read in each study by the rule that study's plan locked, against "
            f"its margin: {margins}. {rests[0]}"
        )
    return " ".join(f"In {s.name}: {s.spec['decision_rule'].rstrip('.')}." for s in studies)


def _lock(studies: list[Study]) -> tuple[Json, str]:
    """The lock and the first run the paper's own check reads: those of the study whose plan was
    locked closest before its first run (or after it), so one study that ran before its lock is
    never hidden by the others. Each study's own stand in ``studies``."""

    def ahead(s: Study) -> float:
        locked = datetime.fromisoformat(s.erp["protocol"]["lock"]["frozen_at"])
        started = datetime.fromisoformat(s.erp["execution"]["started_at"])
        return (started - locked).total_seconds()

    nearest = min(studies, key=ahead)
    lock = dict(nearest.erp["protocol"]["lock"])
    again = [x for s in studies for x in s.erp["protocol"]["lock"].get("relocked") or []]
    lock.pop("relocked", None)
    if again:
        lock["relocked"] = again
    return lock, nearest.erp["execution"]["started_at"]


def _provenance(studies: list[Study]) -> Json:
    out: Json = {**copy.deepcopy(studies[0].erp["provenance"]), "data": [], "code": []}
    out["environments"] = []
    for s in studies:
        held = s.erp["provenance"]
        out["data"] += held["data"]
        out["code"] += held["code"]
        out["environments"] += held["environments"]
    if out.get("trace_artifact_id"):
        out["trace_artifact_id"] = None  # one trace names one study's records
    return out


GATE_ORDER = ("failed", "pending", "waived", "passed", "not_applicable")


def _quality(studies: list[Study]) -> Json:
    """The quality of the paper's record is that of its weakest study."""
    gates: dict[str, Json] = {}
    for s in studies:
        for g in s.erp["quality"]["gates"]:
            held = gates.get(g["gate_id"])
            place = GATE_ORDER.index(g["status"]) if g["status"] in GATE_ORDER else 0
            if held is None or place < GATE_ORDER.index(held["status"]):
                gates[g["gate_id"]] = dict(g)
    levels = [s.erp["quality"]["assurance"] for s in studies]
    lists = ("missing_items", "checksum_failures", "warnings")
    return {
        "gates": list(gates.values()),
        "assurance": {
            "target": min(x["target"] for x in levels),
            "achieved": min(x["achieved"] for x in levels),
            "unmet": [f"{s.name}: {x}" for s in studies for x in _held(s, "unmet")],
            "conditions": _conditions(studies),
        },
        "validation": {
            k: [x for s in studies for x in s.erp["quality"]["validation"].get(k) or []]
            for k in lists
        },
    }


def _held(s: Study, key: str) -> list[str]:
    return s.erp["quality"]["assurance"].get(key) or []


def _conditions(studies: list[Study]) -> list[str]:
    """Each study's conditions under its name, worded as its flags are, so the paper reads one a
    flag repeats as that flag; a condition every study holds in the same words is said once."""
    shared = set.intersection(*(set(_held(s, "conditions")) for s in studies))
    return [
        x if x in shared else f"{s.name}: {_opened(x)}"
        for s in studies
        for x in _held(s, "conditions")
        if x not in shared or s is studies[0]
    ]


def _opened(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}"


def _part(s: Study) -> Json:
    """The study as the paper tells it from the others."""
    erp, spec = s.erp, s.spec
    splits = erp["design"]["randomization"]["splits"]
    folds = re.match(r"(\d+) development folds(?:, repeated (\d+) times)?",
                     erp["design"]["randomization"]["method"])  # fmt: skip
    return {
        "study_id": s.letter,
        "name": s.name,
        "title": spec["title"],
        "question": spec["question"],
        "population": spec["population"],
        "data_id": erp["provenance"]["data"][0]["data_id"],
        "split": {
            "split_id": splits[0]["split_id"],
            "folds": int(folds[1]) if folds else None,
            "repeats": int(folds[2] or 1) if folds else 1,
            "drawn": erp["design"]["randomization"].get("drawn") or None,
            "fitted_on": erp["design"]["randomization"].get("fitted_on") or None,
        }
        if splits
        else None,
        "assignment": erp["design"]["randomization"].get("assignment"),
        "hypothesis_ids": [h["hypothesis_id"] for h in spec["hypotheses"]],
        "analysis_ids": [
            a["analysis_id"] for a in [*spec["analyses"], *erp["results"]["added_analyses"]]
        ],
        "treatment_ids": [t["treatment_id"] for t in spec["treatments"]],
        "input_ids": [g["group_id"] for g in spec["inputs"]],
        "deviation_ids": [d["deviation_id"] for d in erp["protocol"]["deviations"]],
        "flag_ids": [f["flag_id"] for f in erp["results"]["flags"]],
        "lock": erp["protocol"]["lock"],
        "started_at": erp["execution"]["started_at"],
        "decision_rule": spec["decision_rule"],
        "exclusion_rule": spec["exclusion_rule"],
        "prior_knowledge": spec["prior_knowledge"],
        "outcome": spec.get("outcome"),
        "tuning": spec.get("tuning"),
        "tuning_reason": spec.get("tuning_reason"),
        "preprocessing": spec.get("preprocessing"),
        # what it searched and what the search chose, for the models it tuned
        "tuned": {
            t["treatment_id"]: {"grid": t["grid"], "chosen": t.get("chosen") or {}}
            for t in spec["treatments"]
            if t["grid"]
        },
        "package_sha256": s.package_sha256,
    }


def _preprocessing_of_each(studies: list[Study]) -> list[dict[str, Any]]:
    """Every step that learns from the data, once, with the studies that ran it when not all did.
    The field was left empty when one study had a step of its own, and the editor's check read
    the empty field as a record that does not say how the data were prepared."""
    steps: dict[tuple[str, str], list[str]] = {}
    for s in studies:
        for x in s.spec["preprocessing"]:
            steps.setdefault((x["step"], x["fitted_on"]), []).append(s.name)
    return [
        {
            "step": step if len(names) == len(studies) else f"{step} ({', '.join(names)})",
            "fitted_on": fitted_on,
        }
        for (step, fitted_on), names in steps.items()
    ]


def _tuning_of_each(studies: list[Study]) -> Json:
    """How each study tuned, in the one form a plan states it in: the studies that tuned under
    their names, and those that tuned nothing said to."""
    told = {
        s.name: {"procedure": "no tuning"} if s.spec["tuning"] == "none" else s.spec["tuning"]
        for s in studies
    }
    return {
        k: _of_each([(name, str(t[k])) for name, t in told.items() if t.get(k)])
        for k in ("procedure", "data", "selection_metric")
        if any(t.get(k) for t in told.values())
    }


def _once(records: Iterable[Json], key: str) -> list[Json]:
    out: dict[str, Json] = {}
    for r in records:
        out.setdefault(r[key], r)
    return list(out.values())


def _package(studies: list[Study], shared: list[Json], choice: Json, at: str) -> Json:
    specs = [s.spec for s in studies]
    lock, started = _lock(studies)
    first = specs[0]
    names = [s.name for s in studies]
    digest = hashlib.sha256("".join(str(x.get("sha256")) for x in specs).encode()).hexdigest()

    def all_of(*path: str) -> list[Json]:
        out: list[Json] = []
        for s in studies:
            node: Any = s.erp
            for p in path:
                node = node[p]
            out += node
        return out

    classification = {
        k: list(dict.fromkeys(x for sp in specs for x in sp["classification"][k]))
        if isinstance(v, list)
        else v
        for k, v in first["classification"].items()
    }
    factors: dict[str, Json] = {}
    for f in (f for sp in specs for f in sp["factors"]):
        held = factors.setdefault(f["factor_id"], {**f, "levels": []})
        held["levels"] += [x for x in f["levels"] if x not in held["levels"]]
    inputs = [{**g, "name": f"{g['name']} of {s.name}"} for s in studies for g in s.spec["inputs"]]
    specification = {
        "ees_id": "studies-" + "".join(s.letter for s in studies),
        "version": 1,
        "sha256": digest,
        "document_artifact_id": None,
        "title": choice.get("title") or choice["question"],
        "question": choice["question"],
        "objective": choice["purpose"],
        "objective_as_recorded": True,
        "population": "; ".join(f"{s.name}: {s.spec['population']}" for s in studies),
        "claim_kind": first["claim_kind"],
        "classification": classification,
        "units": _once(sorted((u for sp in specs for u in sp["units"]),
                              key=lambda u: len(u["definition"])), "unit_id"),
        "factors": list(factors.values()),
        "inputs": inputs,
        "treatments": _treatments(studies),
        "metrics": _metrics(studies),
        "hypotheses": [
            next(h for h in s.spec["hypotheses"] if h["hypothesis_id"] == own)
            for f in shared
            for s in studies
            if (own := f"{f['family_id']}{s.letter}") and s.letter in f["members"]
        ],
        "analyses": [a for sp in specs for a in sp["analyses"]],
        "decision_rule": _decision_rule(studies, shared),
        "exclusion_rule": _of_each([(s.name, s.spec["exclusion_rule"]) for s in studies]),
        "prior_knowledge": [f"{s.name}: {x}" for s in studies for x in s.spec["prior_knowledge"]],
    }  # fmt: skip
    for k in ("tuning", "tuning_reason", "preprocessing"):
        if _same(sp.get(k) for sp in specs) and first.get(k) is not None:
            specification[k] = first[k]
    # the paper's Methods tells each study's own (``studies``); what reads the plan as a whole is
    # given every study's under its name
    if "tuning" not in specification and all(sp.get("tuning") for sp in specs):
        specification["tuning"] = _tuning_of_each(studies)
    if "preprocessing" not in specification and all(
        isinstance(sp.get("preprocessing"), list) for sp in specs
    ):
        specification["preprocessing"] = _preprocessing_of_each(studies)
    if all((sp.get("outcome") or {}).get("definition") for sp in specs):
        specification["outcome"] = {
            "kind": first["outcome"].get("kind"),
            "definition": " ".join(
                f"{s.name}: {s.spec['outcome']['definition'].rstrip('.')}." for s in studies
            ),
        }
    flags = [
        {**f, "rationale": f"{s.name}: {_opened(f['rationale'])}"}
        for s in studies
        for f in s.erp["results"]["flags"]
    ]
    return {
        "schema": bridge.SCHEMA,
        "erp_id": "erp-studies",
        "version": 1,
        "supersedes_version": None,
        "status": "complete" if all(s.erp["status"] == "complete" for s in studies) else "partial",
        "generated_at": at,
        "generated_by": "execution workspace research packages",
        "conventions": {
            "timezone": "UTC",
            "notes": list(dict.fromkeys(n for s in studies for n in s.erp["conventions"]["notes"])),
        },
        "protocol": {
            "specification": specification,
            "lock": {
                **lock,
                "ees_version": 1,
                "ees_sha256": digest,
                "matrix_sha256": digest,
            },
            "amendments": all_of("protocol", "amendments"),
            "deviations": all_of("protocol", "deviations"),
        },
        "design": {
            "matrix_id": "studies",
            "ees_version": 1,
            "sha256": digest,
            "generation_mode": first_of(studies, "design", "generation_mode"),
            "jobs": all_of("design", "jobs"),
            "randomization": {
                "method": _of_each(
                    [(s.name, s.erp["design"]["randomization"]["method"]) for s in studies]
                ),
                "seeds": sorted({x for s in studies
                                 for x in s.erp["design"]["randomization"]["seeds"]}),
                "splits": all_of("design", "randomization", "splits"),
            },
        },
        "execution": {
            "started_at": started,
            "runs": all_of("execution", "runs"),
            "attempts": all_of("execution", "attempts"),
            "resource_usage": all_of("execution", "resource_usage"),
        },
        "results": {**{k: all_of("results", k) for k in studies[0].erp["results"]},
                    "flags": flags},
        "artifacts": [
            {**a, "uri": re.sub(r"^package/", f"study-{s.letter}/", a["uri"])}
            for s in studies
            for a in s.erp["artifacts"]
        ],
        # the figures of each study's comparisons repeat the table of the results; the curves of
        # the studies, side by side, are what no table holds
        "figures": [f for s in studies for f in _calibration(s, shared)],
        "provenance": _provenance(studies),
        "quality": _quality(studies),
        "studies": [_part(s) for s in studies],
        "families": [
            {**f, "members": {x: f"{f['family_id']}{x}" for x in f["members"]}} for f in shared
        ],
        "study_choice": {
            "question": choice["question"],
            "reason": choice["reason"],
            "left_out": choice.get("left_out") or [],
        },
        "study_names": names,
    }  # fmt: skip


def first_of(studies: list[Study], *path: str) -> Any:
    node: Any = studies[0].erp
    for p in path:
        node = node[p]
    return node


# ---- the case and the literature ----------------------------------------------------------------


def _doi(card: Json) -> str:
    return str(card.get("doi") or card.get("title") or card["card_id"]).casefold()


def _references(cases: list[Json], evidence: Json) -> list[Json]:
    """The sources of every study's case, each once however its title is written. A case holds
    ``MAX_REFERENCES``: past that, a source the literature also holds as a card is left to its
    card, which the paper looks up the same way (three studies of one question brought 31)."""

    def work(ref: Json) -> str:
        return str(ref["citation"]).rpartition("doi:")[2].strip().casefold()

    held = {_doi(c) for c in evidence["cards"]}
    once: dict[str, Json] = {}
    for ref in (r for c in cases for r in c["references"]):
        once.setdefault(work(ref), ref)
    refs = list(once.values())
    if len(refs) > MAX_REFERENCES:
        refs.sort(key=lambda r: work(r) in held)
    return refs[:MAX_REFERENCES]


def _case(studies: list[Study], choice: Json, evidence: Json) -> Json:
    cases = [s.case for s in studies]
    rows = [
        f"{s.name}, {s.erp['provenance']['data'][0]['rows']:,} rows"
        for s in studies
        if s.erp["provenance"]["data"][0].get("rows")
    ]
    return {
        **cases[0],
        "intent": {**cases[0]["intent"], "text": bridge._short(choice["purpose"], 500)},
        "problem": {**cases[0]["problem"], "text": bridge._short(choice["question"], 600)},
        "context": bridge._short(
            f"{choice['purpose'].rstrip('.')}. The data: {bridge._join_words(rows)}.", 1200
        ),
        "constraints": list(dict.fromkeys(x for c in cases for x in c["constraints"]))[:8],
        "references": _references(cases, evidence),
    }


def _evidence(studies: list[Study]) -> Json:
    """The literature of every study, each source once however many studies read it."""
    cards: dict[str, Json] = {}
    new_id: dict[tuple[str, str], str] = {}
    for s in studies:
        for c in s.evidence["cards"]:
            held = cards.setdefault(
                _doi(c), {**c, "card_id": f"{c['card_id']}-{s.letter}", "hypothesis_ids": []}
            )
            new_id[s.letter, c["card_id"]] = held["card_id"]
            held["hypothesis_ids"] += [
                h for x in c["hypothesis_ids"] if (h := s.ids.get(x)) and h not in
                held["hypothesis_ids"]
            ]  # fmt: skip
            if not held.get("findings") and c.get("findings"):
                held |= {"findings": c["findings"], "quotes": c["quotes"]}
    findings: dict[tuple[str, str], Json] = {}
    for s in studies:
        for f in s.evidence["findings"]:
            card = new_id[s.letter, f["card_id"]]
            findings.setdefault((card, f["quote"]), {
                **f, "card_id": card, "finding_id": f"{card}#{f['finding_id'].rpartition('#')[2]}",
            })  # fmt: skip
    seen: dict[str, int] = {}
    for f in findings.values():  # two quotes of one source keep two ids
        seen[f["card_id"]] = seen.get(f["card_id"], 0) + 1
        f["finding_id"] = f"{f['card_id']}#{seen[f['card_id']]}"
    gaps = [
        {
            **g,
            "gap_id": f"{g['gap_id']}{s.letter}",
            "card_ids": list(dict.fromkeys(new_id[s.letter, c] for c in g["card_ids"]
                                           if (s.letter, c) in new_id)),
        }
        for s in studies
        for g in s.evidence["gaps"]
    ]  # fmt: skip
    summary = "; ".join(f"{s.name}: {s.evidence['summary']}" for s in studies
                        if s.evidence.get("summary"))  # fmt: skip
    return {
        "cards": list(cards.values()),
        "gaps": gaps,
        "findings": list(findings.values()),
        "summary": summary or None,
    }


def combine(
    studies: list[Study], choice: Json, *, generated_at: datetime
) -> tuple[Json, Json, Json]:
    """(experiment result package, research case, evidence) of one paper on ``studies``.
    ``choice``: the question they answer together (``question``), what the answer is for
    (``purpose``), why these studies (``reason``) and the approved studies of the same comparison
    that are not among them (``left_out``: ``name`` and ``reason`` each)."""
    names = [s.name.strip() for s in studies]
    if len({n.casefold() for n in names}) != len(names) or not all(names):
        raise BridgeRefused("Give each study a name of its own")
    if problems := shared_problems({s.name: s.erp for s in studies}):
        raise BridgeRefused("; ".join(problems))
    for need, said in (
        ("question", "Say the question the studies answer together"),
        ("purpose", "Say what the answer is for"),
        ("reason", "Say why these studies belong in one paper"),
    ):
        if not str(choice.get(need) or "").strip():
            raise BridgeRefused(said)
    if any(not str(x.get("reason") or "").strip() for x in choice.get("left_out") or []):
        raise BridgeRefused("Say why each study left out is not in the paper")
    ordered = sorted(
        studies, key=lambda s: datetime.fromisoformat(s.erp["protocol"]["lock"]["frozen_at"])
    )
    made = [
        Study(s.name.strip(), copy.deepcopy(s.erp), s.case, s.evidence, s.package_sha256, letter)
        for s, letter in zip(ordered, LETTERS, strict=False)
    ]
    shared = families(made)
    for s in made:
        s.erp = _with_ids(s, shared)
        _told_apart(s)
    erp = _package(made, shared, choice, generated_at.isoformat())
    evidence = _evidence(made)
    case = _case(made, choice, evidence)
    bridge._validated(erp, case, evidence)
    # each study given learns what the paper calls its records: the plan files are named by it
    for given, told in zip(ordered, made, strict=True):
        given.letter, given.ids = told.letter, told.ids
    return erp, case, evidence
