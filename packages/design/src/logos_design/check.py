"""The dry run read by code: the plan the sandbox runs, the static check of the run function, the
check that what it built is what the Protocol says, the leakage checklist on
the fitted pipeline (Kapoor & Narayanan 2023) and the estimate of Execution's time.

The sandbox runs the platform's harness and scorer (``sandbox/``) on one split of the development
rows with the outcome shuffled, so the dry run sees no result. What comes back is counts, names,
times and booleans (``facts``) and the scorer's output (``scores``); this module turns them into
the ``DryRun`` the design keeps. Pure: no library the run function uses is imported here."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from importlib import resources
from typing import Any

from logos_design import own, survey
from logos_design.model import ConfigRun, DryRun, Finding, LeakItem, Protocol
from logos_design.parts import PREDICTIVE
from logos_design.problems import Problem
from logos_design.runfn import NO_PREPROCESSING, configs, returns, tuned
from logos_design.standard import ALPHA, Standard, standard_of

SANDBOX_FILES = ("harness.py", "score.py")
#: Modules a run function may not import: they reach the disk, the network, the process or the
#: scorer (a run function that reads the table or computes its own metrics).
FORBIDDEN_MODULES = (
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "io",
    "inspect",
    "gc",
    "builtins",
    "importlib",
    "ctypes",
    "pickle",
    "joblib",
    "requests",
    "urllib",
    "http",
    "scipy.stats",
)
FORBIDDEN_NAMES = own.OUTSIDE
FORBIDDEN_ATTRIBUTES = re.compile(
    r"^(read_\w+|to_(csv|parquet|pickle|json|excel)|_getframe|f_back)$"
)
#: Sensitivity analyses that run the models again in Execution (the others reuse the folds).
RERUNS = (
    "other_seeds",
    "unseen_seeds_recheck",
    "no_tuning",
    "other_origins",
    "other_window",
    "other_scaling",
    "other_algorithm",
)
ENCODERS = ("OneHotEncoder", "OrdinalEncoder", "TargetEncoder")
SCALERS = ("StandardScaler", "RobustScaler", "MinMaxScaler", "MaxAbsScaler")


def sandbox_files() -> dict[str, bytes]:
    """The platform's harness and scorer, as sent to the sandbox."""
    folder = resources.files("logos_design").joinpath("sandbox")
    return {name: folder.joinpath(name).read_bytes() for name in SANDBOX_FILES}


def sha256(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _facts(protocol: Protocol) -> dict:
    """The data facts a plan stands on. A look kept to the exploration rows changes nothing of
    the plan, so it leaves the dry run and the critique standing; a look past them does not."""
    facts = protocol.data.model_dump(mode="json")
    facts["looks"] = [x for x in facts["looks"] if x["part"] != "exploration"]
    return facts


def content_hash(protocol: Protocol) -> str:
    """What a reader of the plan reads: every part but the researcher's statement, the dry run's
    result, the critique and the limits its answers add. The agents' reviews and the critic's
    checks hold for this hash, so a fix in a part the dry run does not run (the family, the
    missing-data part, a reading) still counts as a change of the plan."""
    body = protocol.model_dump(mode="json", exclude={"statement", "dry_run", "critique", "limits"})
    body["data"] = _facts(protocol)
    if body.get("strategy"):  # the same looks, in words
        body["strategy"].pop("looks", None)
    return sha256(json.dumps(body, sort_keys=True, separators=(",", ":")))


def plan_hash(protocol: Protocol, run_sha: str) -> str:
    """What a dry run is valid for: what the sandbox is sent (the plan, the columns of the data
    version, the run function) and the few parts its report reads beside them. A decision that
    only says how a result is read or why (the margin, the level, the rule, the reasons, the
    rivals, the forks, the diagnosis) changes no line the dry run runs, so it keeps its dry run;
    the critic still reads every change (``content_hash``)."""
    body = {
        "plan": plan(protocol),
        "columns": columns(protocol),
        "data": _facts(protocol),
        "standard": protocol.standard,
        "outcome": protocol.decisions.outcome,
        "sensitivity": protocol.analysis.sensitivity,
        "external": protocol.question.external,
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str) + run_sha
    return sha256(text)


def needs_dry_run(protocol: Protocol) -> bool:
    return protocol.question_type != "explore"


def splits_total(protocol: Protocol) -> int:
    v = protocol.validation
    if v.scheme == "repeated_kfold":
        return (v.folds or 1) * (v.repeats or 1)
    if v.scheme == "group_kfold":
        return v.folds or 1
    if v.scheme.startswith("rolling"):
        return v.origins or 1
    if v.scheme == "bootstrap_stability":
        return v.resamples or 1
    return 1


#: The question types whose dry run reads one whole repeat of the folds: the diagnosis of the power
#: step reads the noise of the comparison from it.


def twin_splits(protocol: Protocol) -> int:
    """How many splits the dry run runs: one repeat of the folds (or every origin) for a
    comparison of models, else one."""
    if protocol.question_type not in PREDICTIVE or protocol.diagnosis is None:
        return 1
    v = protocol.validation
    return max(1, int(v.folds or v.origins or 1))


def columns(protocol: Protocol) -> list[str]:
    """The columns the sandbox gets: the predictors, the outcome, the keys of the splits, the
    columns that define the groups and the adjustment. Nothing else leaves the data host."""
    found = list(protocol.features)
    if protocol.decisions.outcome or protocol.data.outcome:
        found.append(protocol.decisions.outcome or protocol.data.outcome or "")
    found += protocol.validation.time_by + protocol.validation.group_by
    found += protocol.decisions.exposed
    found += protocol.adjust_for
    found += [g.column for g in protocol.subgroups.subgroups] if protocol.subgroups else []
    if protocol.question_type in survey.METHODS:
        found += survey.columns(protocol.data)
    for written in own.estimators(protocol.decisions):
        found += written.columns
    return list(dict.fromkeys(c for c in found if c))


def blanks(protocol: Protocol) -> dict[str, Any]:
    """What the harness does with a blank cell of a column held equal: nothing said, the rows with
    every value are read. A plan locked before the full rows were counted keeps its own method."""
    m = protocol.missing
    if not protocol.adjust_for or m is None or m.primary == "complete_case":
        return {}
    if m.primary == "multiple_imputation":
        return {"impute": m.draws}
    return {"fill_covariates": True} if m.complete is None else {}


def ahead(protocol: Protocol) -> int:
    """How many steps ahead the plan forecasts; 1 for every other question, whatever was entered."""
    return protocol.decisions.horizon or 1 if protocol.question_type == "forecast" else 1


def plan(protocol: Protocol, standard: Standard | None = None, *, dry: bool = True) -> dict:
    """The plan.json the harness and the scorer read."""
    s = standard or standard_of(protocol)
    v = protocol.validation
    kind = (
        "none"
        if protocol.question_type == "cluster"
        else ("binary" if protocol.data.outcome_kind == "binary" else "continuous")
    )
    metrics = [
        m for m in [protocol.analysis.primary_metric, *protocol.analysis.secondary_metrics] if m
    ]
    groups = None
    if protocol.decisions.groups is not None:
        groups = protocol.decisions.groups.model_dump(mode="json")
    # how alike the rows of one unit are: the twin's shuffle cuts it, so the rehearsal puts it back
    icc = (protocol.diagnosis.inputs or {}).get("icc") if protocol.diagnosis else None
    return {
        "mode": "dry" if dry else "full",
        "question_type": protocol.question_type,
        "returns": returns(protocol),
        "kind": kind,
        "outcome": protocol.decisions.outcome or protocol.data.outcome,
        "positive_class": protocol.data.positive_class,
        "features": list(protocol.features),
        "time_by": list(v.time_by),
        "group_by": list(v.group_by),
        **({"group_together": True} if v.group_together else {}),
        **({"own_methods": sorted(own.names(protocol))} if own.names(protocol) else {}),
        **(
            {"own_metric": {"name": mine.id, "code": mine.code, "lower": mine.lower_is_better}}
            if (mine := own.metrics(protocol.decisions).get(protocol.analysis.primary_metric or ""))
            else {}
        ),
        "scheme": v.scheme,
        "folds": v.folds,
        "repeats": v.repeats,
        "origins": v.origins,
        "resamples": v.resamples,
        "seed_base": int(s.execution["seed_base"]),
        "forecast_lags": int(s.execution["forecast_lags"]),
        **({"horizon": h} if (h := ahead(protocol)) > 1 else {}),
        "limit_splits": twin_splits(protocol) if dry else None,
        "configs": [
            {"id": c.id, "model": c.model, "steps": c.steps, "arm": c.arm}
            | ({"columns": list(c.columns)} if c.columns else {})
            for c in protocol.matrix
            if c.role != "estimate"
        ],
        "metrics": metrics,
        "groups": groups,
        **(
            {"exposure": {"column": amount.column, "step": amount.step or 1}}
            if groups is None and (amount := protocol.decisions.exposure) is not None
            else {}
        ),
        "adjust_for": list(protocol.adjust_for),
        **(
            {"subgroups": [g.column for g in protocol.subgroups.subgroups]}
            if protocol.subgroups and protocol.subgroups.subgroups
            else {}
        ),
        **blanks(protocol),
        "alpha": s.alpha,
        # the size at which the methods written for the study are rehearsed
        **({"sealed_rows": protocol.data.sealed.rows} if dry and protocol.data.sealed else {}),
        **(
            {"own_estimator": own.sent(written)}
            if (written := own.estimator(protocol.decisions)) is not None
            else {}
        ),
        **({"icc": icc} if dry and icc else {}),
        **({"survey": drawn} if protocol.question_type in survey.METHODS
           and (drawn := survey.drawing(protocol.data)) else {}),  # fmt: skip
        **({"few_rows": True} if protocol.estimator and protocol.estimator.few_rows else {}),
        # rehearsed with the main one; Execution runs each as a check of its own
        **({"beside": [own.sent(m) for m in others]}
           if dry and (others := own.beside(protocol.decisions)) else {}),  # fmt: skip
    }


# ---- the run function read as text --------------------------------------------------------------


def static(source: str, *, declared_methods: bool = False) -> list[Problem]:
    """What the text of a run function may not do: read files or the process, import the
    metrics, or lack ``build``."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [
            Problem(
                code="RUN_FUNCTION_MISMATCH",
                field="run_function",
                message=f"The run function is not valid Python (line {error.lineno}).",
            )
        ]
    problems: list[Problem] = []

    def refuse(what: str, line: int) -> None:
        problems.append(
            Problem(
                code="RUN_FUNCTION_MISMATCH",
                field="run_function",
                message=f"Line {line}: the run function may not use {what}. It builds the models "
                "only; the platform reads the data and scores the predictions.",
            )
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _forbidden_module(alias.name):
                    refuse(f"the module {alias.name}", node.lineno)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if _forbidden_module(module):
                refuse(f"the module {module}", node.lineno)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            refuse(f"{node.id}()", node.lineno)
        elif isinstance(node, ast.Attribute) and FORBIDDEN_ATTRIBUTES.match(node.attr):
            refuse(f".{node.attr}", node.lineno)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
        problems.append(
            Problem(
                code="RUN_FUNCTION_MISMATCH",
                field="run_function",
                message="The run function must define build(config_id, seed).",
            )
        )
    if declared_methods or any(isinstance(n, ast.Name) and n.id == "OWN" for n in ast.walk(tree)):
        problems += own.source_problems(tree)
    return problems


def _forbidden_module(name: str) -> bool:
    return any(name == m or name.startswith(m + ".") for m in FORBIDDEN_MODULES)


# ---- what the function built, against the Protocol ----------------------------------------------


def _has(structure: list[dict[str, Any]], pattern: str | tuple[str, ...]) -> bool:
    names = (pattern,) if isinstance(pattern, str) else pattern
    return any(re.search("|".join(names), part["class"]) for part in structure)


def alignment(protocol: Protocol, facts: dict[str, Any], standard: Standard) -> list[Problem]:
    """Each configuration of the matrix against what the run function built for it: the model,
    the steps, the resampling, the class weights, the tuning, the inner splits and the seed."""
    problems: list[Problem] = []
    built = {c["id"]: c for c in facts.get("configs", [])}
    wanted = configs(protocol, standard)

    def wrong(config_id: str, message: str) -> None:
        problems.append(
            Problem(
                code="RUN_FUNCTION_MISMATCH",
                field=f"matrix.{config_id}",
                message=f"{config_id}: {message}",
            )
        )

    for config in protocol.matrix:
        if config.role == "estimate":
            continue
        record = built.get(config.id)
        if record is None:
            wrong(config.id, "the run function did not build this configuration.")
            continue
        if config.columns and record.get("columns") != config.columns:
            wrong(config.id, "the model read other columns than the set the Protocol names.")
        for message in own.runtime_problems(protocol, config, record):
            wrong(config.id, message)
        structure = record.get("structure")
        if structure is None:
            continue  # it failed before it was built: a failed run, not a mismatch
        model = wanted[config.id]["model"]
        steps = config.steps
        own_steps = {
            f"own_{part.removeprefix('own:')}" for part in steps if part.startswith("own:")
        }
        if config.model.startswith("own:"):
            own_steps.add("model")
        built_structure = structure
        structure = [
            part
            for part in structure
            if not own_steps.intersection(part.get("path", "").split("/"))
        ]
        if record.get("unfitted") is False:
            wrong(
                config.id,
                "build() returned an estimator already fitted: it may have learned outside the "
                "training fold.",
            )
        pattern = standard.model_class(model)
        if pattern and not _has(structure, pattern):
            wrong(config.id, f"the model is not {model.replace('_', ' ')}.")
        if model in NO_PREPROCESSING:
            continue
        checks = [
            (
                "impute_missing",
                "SimpleImputer|IterativeImputer|KNNImputer",
                "imputing missing values",
            ),
            ("encode_categories", ENCODERS, "encoding categories"),
        ]
        for step, classes, label in checks:
            if step in steps and not _has(structure, classes):
                wrong(config.id, f"the Protocol has a step for {label}; the pipeline has none.")
        scale = "scale_numeric" in steps or "standard" in steps
        if scale and not _has(structure, SCALERS):
            wrong(config.id, "the Protocol scales the numbers; the pipeline does not.")
        if not scale and _has(structure, SCALERS):
            wrong(config.id, "the pipeline scales the numbers; the Protocol does not.")
        smote = "smote" in steps
        if smote != _has(structure, "SMOTE"):
            wrong(
                config.id,
                "the Protocol resamples with SMOTE inside the folds; the pipeline does not."
                if smote
                else "the pipeline resamples the rows; the Protocol does not.",
            )
        balanced = any(p["params"].get("class_weight") == "balanced" for p in structure)
        if ("class_weight" in steps) != balanced:
            wrong(
                config.id,
                "the Protocol weights the classes; the model does not."
                if "class_weight" in steps
                else "the model weights the classes; the Protocol does not.",
            )
        searched = _has(built_structure, "SearchCV")
        if tuned(protocol, config) != searched:
            wrong(
                config.id,
                "the Protocol tunes this configuration inside its training fold; the pipeline "
                "does not."
                if not searched
                else "the pipeline tunes settings the Protocol leaves at their defaults.",
            )
        if searched:
            inner = next(
                (p["params"].get("cv") for p in built_structure if "cv" in p["params"]), None
            )
            scheme = protocol.validation.scheme
            need = (
                "TimeSeriesSplit"
                if scheme.startswith("rolling")
                else ("GroupKFold" if "group" in scheme else None)
            )
            if need and inner != need:
                wrong(
                    config.id,
                    f"the inner search splits with {inner}; with this data it must split with "
                    f"{need} (level 1).",
                )
        seed = record.get("seed")
        for part in built_structure:
            given = part["params"].get("random_state", "absent")
            if given != "absent" and given != seed:
                wrong(
                    config.id,
                    f"{part['class']} is seeded with {given}, not with the run's seed {seed}.",
                )
                break
    sets = [c for c in protocol.matrix if c.columns]
    for before, after in zip(sets, sets[1:], strict=False):
        if not set(before.columns) < set(after.columns):
            wrong(after.id, f"its columns do not hold {before.id}'s and add to them.")
        if (before.model, before.steps) != (after.model, after.steps):
            wrong(after.id, f"it differs from {before.id} in more than its columns.")
    for c in sets:
        if not set(c.columns) <= set(protocol.features):
            wrong(c.id, "it reads a column that is not among the design's features.")
    return problems


# ---- the leakage checklist ----------------------------------------------------------------------


def leakage(
    protocol: Protocol, facts: dict[str, Any], standard: Standard, mismatch: list[Problem]
) -> list[LeakItem]:
    texts = standard.leakage
    splits = facts.get("splits", [])
    records = facts.get("configs", [])
    items: list[LeakItem] = []

    def add(code: str, status: str, detail: str) -> None:
        items.append(LeakItem(code=code, text=texts[code], status=status, detail=detail))  # type: ignore[arg-type]

    if protocol.question_type in ("compare_groups", "describe"):
        # what a prediction leaves out for its timing says nothing of what a comparison holds
        # equal: reviewers cited L2 to push a severity score out of one
        for code in (c for c in texts if c != "L2"):
            add(
                code,
                "not_applicable",
                "No model is trained to predict here: a comparison that holds columns equal fits "
                "them on the very rows it compares, so nothing can leak into training. The rule "
                "fixed before the result guards the conclusion.",
            )
        return items

    if protocol.question_type == "cluster":
        unfitted = all(r.get("unfitted", True) for r in records)
        for code in texts:
            if code == "L1.2":
                add(
                    code,
                    "pass" if records and unfitted else "fail",
                    "Each clustering came unfitted and was fitted by the platform on each "
                    "resample; scaling is a step of the pipeline."
                    if records and unfitted
                    else "A clustering came already fitted.",
                )
            elif code == "L2":
                add(code, "pass", "The variables clustered on are those the researcher named.")
            else:
                add(
                    code,
                    "not_applicable",
                    "A clustering has no outcome and no scoring rows: it is judged by its "
                    "stability across resamples of the same rows, which overlap by design.",
                )
        return items

    if not splits:
        add("L1.1", "fail", "No split was made: the run did not reach the models.")
    elif all(s["test"] > 0 and s["overlap"] == 0 for s in splits):
        add("L1.1", "pass", f"{splits[0]['test']:,} scoring rows, none of them trained on.")
    else:
        add("L1.1", "fail", "A scoring row was also a training row.")

    learned_outside = [p for p in mismatch if "outside the training fold" in p.message]
    unfitted = all(r.get("unfitted", True) for r in records)
    if records and unfitted and not learned_outside:
        add(
            "L1.2",
            "pass",
            "Every configuration came unfitted and was fitted by the platform on the training "
            "fold alone; its learning steps are steps of the pipeline.",
        )
    else:
        add("L1.2", "fail", "A configuration came already fitted, or learned outside the fold.")
    add(
        "L1.3",
        "pass",
        f"The {len(protocol.features)} variables are fixed in the Protocol before any result; "
        "any selection is a step of the pipeline, fitted on the training fold.",
    )
    copies = sum(s.get("test_rows_copying_train", 0) for s in splits)
    if copies:
        add(
            "L1.4",
            "warn",
            f"{copies:,} of the {sum(s['test'] for s in splits):,} scoring rows have the same "
            "values as a training row. If they are the "
            "same unit measured again, ask the data stage for a unit column so the split keeps "
            "a unit whole; otherwise state it as a limit.",
        )
    else:
        add("L1.4", "pass", "No scoring row copies a training row.")
    bad = [
        c
        for c in protocol.features
        if (found := protocol.data.column(c)) is not None
        and (found.forbidden or found.measured_after_outcome)
    ]
    outcome = protocol.decisions.outcome or protocol.data.outcome
    if bad or (outcome and outcome in facts.get("features", [])):
        add(
            "L2",
            "fail",
            f"Variables that may hold the answer: {', '.join(bad or [outcome or ''])}.",
        )
    elif open_ := [
        c.name
        for c in protocol.data.columns
        if c.timing_open and c.name in protocol.features
    ]:
        add(
            "L2",
            "warn",
            "No forbidden column and no column measured after the outcome among the variables. "
            f"The data handoff does not say for sure when these are known: {', '.join(open_)}.",
        )
    else:
        # a column whose timing is open may be used on the assumption that it is known before the
        # outcome (``fill``): the check says how many, never that none is open
        unsettled = [
            c
            for c in protocol.features
            if (found := protocol.data.column(c)) is not None and found.timing_open
        ]
        add(
            "L2",
            "pass",
            "No forbidden column and no column measured after the outcome among the variables "
            f"(from the data handoff). {len(unsettled):,} of them used on the assumption that "
            "they are known before the outcome, which the data stage did not confirm."
            if unsettled
            else "No forbidden column, no column measured after the outcome, no open timing "
            "question among the variables (from the data handoff).",
        )
    if protocol.validation.time_by:
        ordered = [s.get("train_before_test") for s in splits]
        if ordered and all(o is True for o in ordered):
            add("L3.1", "pass", f"Split by {', '.join(protocol.validation.time_by)}: training "
                "rows all come before the scoring rows.")  # fmt: skip
        else:
            add("L3.1", "fail", "A training row comes after a scoring row." + (
                " The units overlap in time, so no split keeps them whole and in time order: ask "
                "the researcher whether the answer is for units never seen or for later times of "
                "these units, and have the question say it (the second is a forecast)."
                if protocol.validation.scheme == "rolling_origin_grouped" else ""))
    elif protocol.validation.scheme.startswith("rolling"):
        ordered = [s.get("train_before_test") for s in splits]
        add("L3.1", "pass" if ordered and all(o is True for o in ordered) else "fail",
            "No column says the rows are in time order: they keep the file's order, as the data "
            "stage asks, and training rows come before the scoring rows in it. Whether that order "
            "is time is not known.")  # fmt: skip
    else:
        add("L3.1", "not_applicable", "The data stage declared no time order.")
    if protocol.validation.group_by:
        both = sum(s.get("units_on_both_sides", 0) for s in splits)
        apart = sorted({c for s in splits for c in s.get("units_apart") or []})
        if both and protocol.question_type == "forecast":
            add("L3.2", "pass", "Each series is forecast from its own earlier rows: one unit is on "
                "both sides, never at the same time.")  # fmt: skip
        elif both == 0 and apart:
            add("L3.2", "warn", f"Units that cross ({', '.join(protocol.validation.group_by)}) "
                f"cannot all be kept whole: rows of one {' or one '.join(apart)} are on both "
                "sides.")  # fmt: skip
        elif both == 0:
            add("L3.2", "pass", f"Split by {', '.join(protocol.validation.group_by)}: no unit on "
                "both sides.")  # fmt: skip
        else:
            add("L3.2", "fail", f"{both} units are on both sides of a split.")
    else:
        add("L3.2", "not_applicable", "The data stage declared no unit with several rows.")
    add(
        "L3.3",
        "pass" if not protocol.question.external else "warn",
        "The scoring rows are rows of the same table the question is about; whether that table "
        "stands for the population the conclusion names is a limit stated in the Protocol."
        if not protocol.question.external
        else "The question was typed in by hand (not checked by the question stage): whether "
        "the table stands for its population is unchecked.",
    )
    return items


# ---- the report ---------------------------------------------------------------------------------


def report(
    protocol: Protocol,
    facts: dict[str, Any] | None,
    scores: dict[str, Any] | None,
    *,
    run_source: str,
    sent: dict[str, bytes],
    attempt: int,
    standard: Standard | None = None,
    failure: str | None = None,
    twin: bool = True,
) -> DryRun:
    """The dry run the design keeps, from what the sandbox wrote (or the reason it wrote
    nothing). ``twin``: the scores are of the twin, the outcome shuffled (the dry run); a run
    on the real outcome (Execution's) is not held to chance, so declared methods are not
    compared with it there (I16: a prior-corrected model that predicted income was read as a
    leak on the development rows, and the seal could not open)."""
    s = standard or standard_of(protocol)
    run_sha = sha256(run_source)
    base = {
        "plan_hash": plan_hash(protocol, run_sha),
        "run_function_sha256": run_sha,
        "attempt": attempt,
        "budget_seconds": float(s.execution["budget_minutes"]) * 60,
        "splits_total": splits_total(protocol),
    }
    if facts is None:
        return DryRun(
            **base,
            status="failed",
            rows=0,
            problems=[
                Finding(
                    code="DRY_RUN_FAILED",
                    field="dry_run",
                    message=failure or "The sandbox wrote nothing.",
                )
            ],
            note=failure or "",
        )
    problems: list[Problem] = []
    runs: list[ConfigRun] = []
    load_error = facts.get("load_error")
    if load_error:
        where = load_error.get("where") or {}
        problems.append(
            Problem(
                code="DRY_RUN_FAILED",
                field="run_function",
                message=f"The run function did not load: {load_error['error']}"
                + (f" at line {where['line']}" if where.get("line") else "")
                + ".",
            )
        )
    for record in facts.get("configs", []):
        error = record.get("error")
        schema = []
        if not error:
            if not record.get("predictions"):
                schema.append("it returned no prediction")
            if record.get("finite") is False:
                schema.append("some predictions are not numbers")
            if record.get("in_unit_interval") is False:
                schema.append("some probabilities are outside 0 to 1")
        ok = not error and not schema
        runs.append(
            ConfigRun(
                id=record["id"],
                ok=ok,
                folds=int(record.get("folds", 0)),
                seconds=float(record.get("seconds", 0.0)),
                error=(error or {}).get("error") or ("; ".join(schema) if schema else None),
                line=((error or {}).get("where") or {}).get("line"),
                code=((error or {}).get("where") or {}).get("code"),
            )
        )
        if not ok:
            problems.append(
                Problem(
                    code="DRY_RUN_FAILED",
                    field=f"matrix.{record['id']}",
                    message=f"{record['id']} failed in the dry run: "
                    + ((error or {}).get("error") or "; ".join(schema))
                    + ".",
                )
            )
    mismatch = static(run_source, declared_methods=bool(own.names(protocol))) + (
        alignment(protocol, facts, s) if returns(protocol) != "platform_method" else []
    )
    calibration = (facts.get("estimate") or {}).get("calibration") or {}
    noted: list[Finding] = []
    if returns(protocol) == "platform_method":
        est = facts.get("estimate") or {}
        if shared := est.get("in_both_groups"):
            noted.append(_told("GROUPS_OVERLAP", "groups", shared_rows(protocol, shared)))
        answers = any(k.startswith(own.PREFIX) and missed(c) is not None and worst(c) is None
                      for k, c in calibration.items())  # fmt: skip
        if not est.get("finite") and answers:  # the study goes on with the ways beside it
            why = f"The main number is not computed: {est.get('error') or est.get('method')}."
            noted.append(
                _told(
                    "MAIN_NOT_COMPUTED",
                    "own_methods",
                    f"{why} The result will say so, beside what the other ways give.",
                )
            )
        elif not est.get("finite"):
            problems.append(
                Problem(
                    code="DRY_RUN_FAILED",
                    field="own_methods" if est.get("error") else "analysis",
                    message=f"The estimator written for this study failed: {est['error']}."
                    if est.get("error")
                    else f"{est['method']}. Declare an estimator that settles on these rows "
                    f"(design_own_method), as the main method or beside it, or merge rare levels. "
                    f"{NO_CURE}"
                    if str(est.get("method")).startswith("Not computed")
                    else "The method gave no finite estimate on the rows: check that both groups "
                    "have rows with the outcome.",
                )
            )
    leak = leakage(protocol, facts, s, mismatch)
    noted += [
        _told("SHUFFLED_OUTCOME_SCORES", field, message)
        for field, message in own.twin_notes(protocol, scores)
    ]
    if wrong := (scores or {}).get("own_metric"):
        problems.append(
            Problem(
                code="OWN_METHOD_INVALID",
                field="own_methods",
                message=f"The metric {protocol.analysis.primary_metric} does not score yet: "
                f"{wrong}.",
            )
        )
    hashes = (scores or {}).get("hashes", {})
    verified = all(hashes.get(name) == sha256(body) for name, body in sent.items())
    if scores is not None and not verified:
        problems.append(
            Problem(
                code="SCORER_CHANGED",
                field="scorer",
                message="The harness or the scorer in the sandbox is not the platform's.",
            )
        )
    per_split = sum(r.seconds / max(r.folds, 1) for r in runs) + float(
        facts.get("method_seconds", 0.0)
    )
    reruns = 1 + sum(1 for a in protocol.analysis.sensitivity if a in RERUNS)
    estimate = per_split * splits_total(protocol) * reruns + float(facts.get("load_seconds", 0.0))
    if problems:
        status = "failed"
    elif mismatch:
        status = "mismatch"
    elif any(i.status == "fail" for i in leak):
        status = "leak"
    else:
        status = "passed"
    over = estimate > base["budget_seconds"]
    ran = twin_splits(protocol)
    note = (
        f"Run on {facts.get('rows', 0)} development rows with the outcome shuffled: the scores "
        "are not results. "
        + ("One split" if ran == 1 else f"{ran} splits (one repeat, read by the diagnosis)")
        + " per configuration; Execution runs "
        f"{splits_total(protocol)} splits"
        + (f" and {reruns - 1} sensitivity analyses that refit the models" if reruns > 1 else "")
        + "."
    )
    findings = [
        Finding(code=p.code, field=p.field, message=p.message, blocking=p.blocking)
        for p in problems + mismatch
    ] + noted
    findings += calibration_notes(calibration)
    ordered = any(r.kind in ("time_index", "keep_row_order") for r in protocol.data.constraints)
    if not ordered and any("rows_alike" in c for c in calibration.values()):
        findings.append(
            _told(
                "NEIGHBOURS_ALIKE",
                "data",
                "Rows next to each other in the file have more alike outcomes than chance "
                "gives, and no order or repeated unit was declared: ask Data whether the file is "
                "in time order or holds one unit in several rows. The rehearsal tells how often "
                "the interval is then wrong.",
            )
        )
    if over:
        findings.append(
            Finding(
                code="OVER_RUN_BUDGET",
                field="dry_run",
                message=f"Execution is estimated at {estimate / 60:.0f} minutes, over the "
                f"{base['budget_seconds'] / 60:.0f} minutes budget: compare fewer arms, or keep "
                "the plan and allow for the time.",
                blocking=False,
            )
        )
    return DryRun(
        **base,
        status=status,  # type: ignore[arg-type]
        rows=int(facts.get("rows", 0)),
        configs=runs,
        leakage=leak,
        problems=findings,
        estimate_seconds=round(estimate, 2),
        over_budget=over,
        scorer_verified=bool(scores is not None and verified),
        environment=(scores or {}).get("environment", {}),
        note=note,
        twin_folds=_twin_folds(protocol, scores) if ran > 1 else {},
        calibration=calibration,
    )


_OF = {"own": "the estimator written for this study", "platform": "the platform's own method"}


NO_CURE = (
    "Leaving out a column the groups differ on is no cure: its difference then stays in the "
    "number."
)


def too_sure(seen: dict[str, Any] | None) -> bool:
    """Whether one rehearsal shows an interval that misses more often than it may: the share it
    missed, read with the uncertainty of its own draws (Wilson's interval, 99% for a method is
    rehearsed several ways), lies above what its level means. At 5% and 200 draws that is
    9% or more; an exact 10% was let through by a fixed mark."""
    share, n = (seen or {}).get("missed"), (seen or {}).get("draws")
    if share is None or not n:
        return False
    z2 = 2.5758293035489004**2
    middle = share + z2 / (2 * n)
    half = math.sqrt(z2 * (share * (1 - share) / n + z2 / (4 * n * n)))
    return (middle - half) / (1 + z2 / n) > (seen or {}).get("meant", ALPHA)


def worst(found: dict[str, Any]) -> dict[str, Any] | None:
    """Of the rehearsals of one way that show it too sure, the one that missed most, with its
    ``case``; None when none does."""
    cases = [{"case": k, **c} for k, c in found.items() if isinstance(c, dict) and too_sure(c)]
    return max(cases, key=lambda c: c["missed"], default=None)


def missed(found: dict[str, Any]) -> float | None:
    """The largest share of false alarms of one way over its rehearsals; None when none tells."""
    shares = [c["missed"] for c in found.values()
              if isinstance(c, dict) and c.get("missed") is not None]  # fmt: skip
    return max(shares, default=None)


def half_width(found: dict[str, Any]) -> float | None:
    """How wide one way's interval is on these rows, as its rehearsal met it."""
    return (found.get("no_difference") or found.get("drawn_again") or {}).get("half_width")


def _way(found: dict[str, Any]) -> str:
    """What the rehearsals of one way showed, for a person to compare it with the others."""
    share, wide, back = missed(found), half_width(found), found.get("planted_recovered")
    return ", ".join([
        *([] if share is None else [f"left out the right answer in {share:.0%} of tries"]),
        *([] if wide is None else [f"its range reaches {wide:.3g} to each side"]),
        *([] if back is None else [f"found {back:.2f} of the added difference"]),
    ])  # fmt: skip


def calibration_notes(calibration: dict[str, Any]) -> list[Finding]:
    """What the rehearsals with a known answer say against a method: told, never a stop."""
    notes = []
    others = {k: f"the way run beside it ({k.removeprefix(own.PREFIX)})"
              for k in calibration if k.startswith(own.PREFIX)}  # fmt: skip
    labels = {**_OF, **others}
    for who, name in labels.items():
        found = calibration.get(who) or {}
        if who == "platform" and "own" in calibration:
            continue  # it does not answer here
        if error := found.get("error"):
            notes.append((
                "BESIDE_FAILED",
                f"On these rows {name} stopped: {error}. Correct it, or remove it: as it is, it "
                "gives nothing to read beside the main number.",
            ))  # fmt: skip
        size = f", on {found['rows']} rows as the answer will be" if found.get("rows") else ""
        cure = f" {NO_CURE}" if "groups_differ" in found else ""
        alone = (found.get("no_difference") or {}).get("missed")
        sure = too_sure(found.get("no_difference"))
        for key, case in (
            ("no_difference", "labels made up, so with no difference"),
            ("drawn_again", "the outcome drawn again from its own values"),
            ("rows_alike", "no difference and neighbouring rows made alike"),
            ("groups_differ", "no difference, and groups unlike on the columns held equal"),
            ("own_spread", "no relation, and a spread that goes with the amount as in these rows"),
        ):
            share = (found.get(key) or {}).get("missed")
            if lacking := (found.get(key) or {}).get("no_error"):
                notes.append((
                    "NO_STANDARD_ERROR",
                    f"With {case}{size}, {name} gave no standard error in {lacking} rehearsals: "
                    "they do not say how often its interval misses. Return one wherever the rows "
                    "allow an estimate.",
                ))  # fmt: skip
            if key == "groups_differ" and sure and (alone or 0) > (share or 0):
                continue  # too sure already where the groups are alike: the same cause, said once
            if too_sure(found.get(key)):
                notes.append((
                    "INTERVAL_TOO_SURE",
                    f"With {case}{size}, {name} "
                    f"{'left out the answer' if key == 'drawn_again' else 'still found one'} in "
                    f"{share:.0%} of the rehearsals "
                    f"({100 * found[key].get('meant', ALPHA):g}% is meant). "
                    + ("It does not hold those columns equal as the plan says: use them in it."
                       if key == "groups_differ" and who != "platform" else
                       "Widen its standard error, or declare an estimator (design_own_method) "
                       "that fits how these rows depend on each other. A cell that holds one row "
                       "of a side shows no spread: merge such cells, or give them the spread of "
                       f"the others.{cure}"),
                ))  # fmt: skip
    ways = [f"{name}: {told}" for who, name in labels.items()
            if (told := _way(calibration.get(who) or {}))]  # fmt: skip
    if ways and any(k.startswith("own") for k in calibration):
        notes.append((
            "WAYS_TRIED",
            "Each way was tried on rows whose right answer is known. A good one leaves that answer "
            "out in about 5% of tries, and finds all (1.00) of a difference added on purpose. "
            f"{'; '.join(ways)}.",
        ))  # fmt: skip
    return [_told(code, "own_methods", message) for code, message in notes]


def shared_rows(protocol: Protocol, shared: int) -> str:
    """What becomes of the rows both groups name."""
    g = protocol.decisions.groups
    return (
        f"{shared:,} rows are in both groups as they are defined; each is counted in "
        f"{g.a_label} alone, so {g.b_label} is what {g.a_label} leaves of it."  # type: ignore[union-attr]
    )


def _told(code: str, field: str, message: str) -> Finding:
    """What a rehearsal says that stops nothing."""
    return Finding(code=code, field=field, message=message, blocking=False)


def _twin_folds(protocol: Protocol, scores: dict[str, Any] | None) -> dict[str, Any]:
    """The primary metric of every fold the twin ran, by configuration: the noise the diagnosis
    reads (the outcome was shuffled, so these are not results)."""
    metric = protocol.analysis.primary_metric
    if not metric or not scores:
        return {}
    found: dict[str, Any] = {}
    for config, folds in (scores.get("configs") or {}).items():
        if not folds:
            continue
        found[config] = [
            {"repeat": f["repeat"], "fold": f["fold"], metric: f.get(metric)} for f in folds
        ]
    return found
