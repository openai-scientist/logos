"""Resolve and validate methods declared outside the standard's menu."""

import ast
import sys
from statistics import fmean

from logos_design.model import Config, Decisions, OwnMethod, Protocol
from logos_design.problems import Problem
from logos_design.standard import Arm, Standard, load

PREFIX = "own:"
#: how the warning on the shuffled outcomes starts: the report puts it before the number
MIXED_UP = "The outcomes were mixed up, so there was nothing to predict:"


def arm(arms: Decisions, standard: Standard, name: str) -> Arm | None:
    """Resolve a standard or declared arm without adding it to the standard."""
    if name == "own_step:none" and any(m.kind == "step" for m in arms.own_methods):
        return Arm(name, "own_step", "Without the declared step", None, False)
    ident = name.removeprefix("model:").removeprefix("step:")
    if ident.startswith(PREFIX):
        method = next((m for m in arms.own_methods if ident == PREFIX + m.id), None)
        if method and (name == ident or name.startswith(f"{method.kind}:")):
            factor = "model" if method.kind == "model" else "own_step"
            return Arm(name, factor, method.label, None, method.learns)
        return None
    if ident == "constant":
        return Arm(
            "model:constant", "model", "Constant (the share of positives or the mean)", None, False
        )
    # Question names a model arm by the model alone
    return standard.arm(name) or (None if ":" in name else standard.arm(f"model:{name}"))


def config_methods(config: Config) -> tuple[str, ...]:
    """IDs of the declared methods a configuration uses."""
    return tuple(
        x.removeprefix(PREFIX) for x in (config.model, *config.steps) if x.startswith(PREFIX)
    )


def names(protocol: Protocol) -> set[str]:
    return {name for c in protocol.matrix for name in config_methods(c)}


#: names that reach a file, another module or the caller's own names
OUTSIDE = ("open", "eval", "exec", "compile", "__import__", "globals", "locals", "input")
#: what a method written here has no use for: the modules of Python that reach a file, a program
#: or the network, and the platform's own files beside it. Every other library may be used.
PLAIN = {"math", "cmath", "collections", "random", "statistics", "functools", "dataclasses",
         "itertools", "operator", "typing", "abc", "warnings", "copy", "re", "datetime", "enum",
         "numbers", "decimal", "fractions", "heapq", "bisect", "string", "contextlib", "time",
         "calendar", "types", "__future__"}  # fmt: skip
BARRED = (set(sys.stdlib_module_names) - PLAIN) | {"harness", "score", "runfn"}
#: the question types whose number an ``estimator`` can give
ESTIMATED = ("compare_groups", "describe")
#: the question types that fit models, and those of them scored on the outcome's true values
FITTED = ("predict", "compare_methods", "ablation", "forecast", "cluster")
SCORED = FITTED[:-1]
#: what the code of each kind defines, and what it gives back
WRITTEN = {
    "estimator": ("estimate", "estimate(rows, y, group, adjust_for)", "(estimate, se, df)"),
    "metric": ("score", "score(y, prediction)", "one number"),
}


def estimator(decisions: Decisions) -> OwnMethod | None:
    """The estimator written for this study, which the main analysis uses in place of the
    platform's own."""
    return next((m for m in estimators(decisions) if not m.beside), None)


def estimators(decisions: Decisions) -> list[OwnMethod]:
    return [m for m in decisions.own_methods if m.kind == "estimator"]


def metrics(decisions: Decisions) -> dict[str, OwnMethod]:
    """The metrics written for this study, by the name the plan calls them."""
    return {m.id: m for m in decisions.own_methods if m.kind == "metric"}


def beside(decisions: Decisions) -> list[OwnMethod]:
    """The other ways to the same number, run beside the main one and read by the same rule."""
    return [m for m in estimators(decisions) if m.beside]


def rehearsed(protocol: Protocol) -> bool | None:
    """Whether the dry run tried the methods written for this study; None when there is none.
    It runs every estimator, the main one and the ways beside it."""
    if names(protocol) or estimators(protocol.decisions):
        return bool(protocol.dry_run and protocol.dry_run.status == "passed")
    return None  # one declared and used by no arm runs nowhere


def sent(method: OwnMethod) -> dict:
    """An estimator as the harness reads it."""
    return {"id": method.id, "code": method.code, "columns": method.columns}


def plan_problems(decisions: Decisions, qtype: str) -> list[Problem]:
    """Reject declarations the question's analysis cannot use."""
    if not decisions.own_methods:
        return []
    written = estimators(decisions)
    scores = list(metrics(decisions).values())
    fitted = [m for m in decisions.own_methods if m.kind in ("model", "step")]
    known = load().data["metrics"]["higher_is_better"]
    if scores and qtype not in SCORED:
        message = "A metric scores the predictions of models: this question makes none."
    elif taken := next((m.id for m in scores if m.id in known), None):
        message = f"{taken} is a metric the platform has: choose it, or name yours differently."
    elif found := [x for m in scores for x in code_problems(m)]:
        return found
    elif written and qtype not in ESTIMATED:
        message = "An estimator serves a comparison of groups or a description: declare a model."
    elif sum(not m.beside for m in written) > 1:
        message = "One estimator gives the main number: mark the others ``beside``."
    elif found := [x for m in written for x in code_problems(m)]:
        return found
    elif not fitted:
        return []
    elif qtype not in FITTED:
        message = (
            "A comparison of groups fits no declared model or step: declare an estimator, whose "
            "code gives the difference and its standard error."
        )
    elif decisions.feature_sets and sum(m.kind == "model" for m in fitted) > 1:
        message = "A comparison of feature sets must use the same single model on every set."
    else:
        return []
    return [Problem(code="OWN_METHOD_INVALID", field="own_methods", message=message)]


def code_problems(method: OwnMethod) -> list[Problem]:
    """Reject an estimator or a metric that is not its one function or reaches outside its rows."""
    name, call, gives = WRITTEN[method.kind]
    try:
        tree = ast.parse(method.code or "")
    except SyntaxError as error:
        message = f"The {method.kind} is not valid Python (line {error.lineno}: {error.msg})."
        return [Problem(code="OWN_METHOD_INVALID", field="own_methods", message=message)]
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
        message = f"Define {call} and return {gives}."
        return [Problem(code="OWN_METHOD_INVALID", field="own_methods", message=message)]
    return source_problems(tree, folds=False)


def source_problems(tree: ast.Module, *, folds: bool = True) -> list[Problem]:
    """Reject external access in own-method source and, with ``folds``, work outside a fold."""
    problems = []

    def external(name):
        return name in OUTSIDE or name.startswith(("read_", "fetch_", "load_")) or name in {
            "load",
            "save",
            "loadtxt",
            "savetxt",
            "fromfile",
            "tofile",
            "memmap",
            "open_memmap",
            "DataSource",
            "fromregex",
            "genfromtxt",
            "savez",
        }

    def reject(node, what):
        problems.append(
            Problem(
                code="OWN_METHOD_INVALID",
                field="run_function" if folds else "own_methods",
                message=f"Line {node.lineno}: {what}.",
            )
        )

    class Verify(ast.NodeVisitor):
        fitting = False

        def visit_FunctionDef(self, node):
            old = self.fitting
            self.fitting = node.name in ("fit", "fit_transform", "fit_resample", "partial_fit")
            self.generic_visit(node)
            self.fitting = old

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute):
                if folds and node.func.attr.startswith("fit") and not self.fitting:
                    reject(node, "fit only within the pipeline's fold")
                if external(node.func.attr):
                    reject(node, "the run function cannot read or write external files")
            self.generic_visit(node)

        def visit_Import(self, node):
            for alias in node.names:
                self.module(node, alias.name)

        def visit_ImportFrom(self, node):
            self.module(node, node.module or "")
            for alias in node.names:
                if external(alias.name):
                    reject(node, "the run function cannot import external data readers")

        def module(self, node, name):
            if name.split(".")[0] in BARRED:
                reject(node, f"{name} reaches files or programs: a method reads only its rows")

        def visit_Global(self, node):
            reject(node, "a method cannot carry global fitted state between folds")

        visit_Nonlocal = visit_Global

    Verify().visit(tree)
    return problems


def runtime_problems(protocol: Protocol, config: Config, record: dict) -> list[str]:
    """Read the harness checks and verify the columns that it actually fit."""
    ids = config_methods(config)
    if not ids:
        return []
    declared = {m.id: m for m in protocol.decisions.own_methods}
    problems = []
    lags = {c for c in record.get("columns", ()) if c.startswith("lag_")}
    given = {*protocol.features, *(lags if protocol.question_type == "forecast" else ())}
    if not set(record.get("columns", ())) <= given:
        problems.append("a declared method reads a column outside Protocol.features")
    if record.get("unfitted") is not True:
        problems.append("a declared method was already fitted or could not be checked")
    checks = record.get("own") or {}
    for ref in ids:
        expected = "model" if config.model == PREFIX + ref else "step"
        if ref not in declared or declared[ref].kind != expected:
            problems.append(f"declare {ref} as a {expected} before using it")
        elif ref not in checks:
            problems.append(f"no pipeline validation evidence for {ref}")
        else:
            problems.extend(f"{ref}: {issue}" for issue in checks[ref])
    return problems


def twin_notes(protocol: Protocol, scores: dict | None) -> list[tuple[str, str]]:
    """What each own model scored on the shuffled outcomes, beside what guessing gives there."""
    if protocol.data.outcome_kind != "binary":
        return []
    folds, notes = (scores or {}).get("configs", {}), []
    for config in protocol.matrix:
        mine = config_methods(config)
        if not mine:
            continue
        said = []
        for key, name in (("average_precision", "average precision"), ("roc_auc", "ROC AUC")):
            seen = [f for f in folds.get(config.id) or [] if f.get(key) is not None]
            if seen:
                luck = 0.5 if key == "roc_auc" else fmean(f.get("prevalence") or 0 for f in seen)
                at = fmean(f[key] for f in seen)
                said.append(f"{at:.2f} where guessing gives {luck:.2f} ({name})")
        labels = [m.label for m in protocol.decisions.own_methods if m.id in mine]
        notes.append((
            f"matrix.{config.id}",
            f"{MIXED_UP} on them “{', '.join(labels)}” ({config.id}) scored "
            + (" and ".join(said) or "nothing, so this check says nothing of it")
            + ". A score well above guessing would mean it may be reading the answer.",
        ))  # fmt: skip
    return notes
