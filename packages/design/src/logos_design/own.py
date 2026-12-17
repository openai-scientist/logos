"""Resolve and validate methods declared outside the standard's menu."""

import ast
import math

from logos_design.model import Config, Decisions, Protocol
from logos_design.problems import Problem
from logos_design.standard import Arm, Standard

PREFIX = "own:"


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
        return Arm("model:constant", "model", "Constant (the share of positives or the mean)", None, False)
    # Question names a model arm by the model alone
    return standard.arm(name) or (None if ":" in name else standard.arm(f"model:{name}"))


def config_methods(config: Config) -> tuple[str, ...]:
    """IDs of the declared methods a configuration uses."""
    return tuple(
        x.removeprefix(PREFIX) for x in (config.model, *config.steps) if x.startswith(PREFIX)
    )


def names(protocol: Protocol) -> set[str]:
    return {name for c in protocol.matrix for name in config_methods(c)}


def plan_problems(decisions: Decisions, qtype: str) -> list[Problem]:
    """Reject declarations unsupported by the fitted-model protocol."""
    if not decisions.own_methods:
        return []
    if qtype not in ("predict", "compare_methods"):
        message = "Only prediction and method comparisons can fit declared methods."
    elif decisions.feature_sets and sum(m.kind == "model" for m in decisions.own_methods) > 1:
        message = "A comparison of feature sets must use the same single model on every set."
    elif set(decisions.own_method_confirmations) - {m.id for m in decisions.own_methods}:
        message = "Only a declared method can be confirmed."
    else:
        return []
    return [Problem(code="EX-ED-38", field="own_methods", message=message)]


def source_problems(tree: ast.Module) -> list[Problem]:
    """Reject work outside a fold and external access in own-method source."""
    problems = []

    def external(name):
        return name.startswith(("read_", "fetch_", "load_")) or name in {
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
                code="EX-ED-38",
                field="run_function",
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
                if node.func.attr.startswith("fit") and not self.fitting:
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
            scientific = {
                "numpy",
                "pandas",
                "scipy",
                "sklearn",
                "imblearn",
                "math",
                "collections",
                "random",
                "statistics",
                "functools",
                "dataclasses",
                "itertools",
                "operator",
                "typing",
                "abc",
            }
            if name.split(".")[0] not in scientific:
                reject(node, "import only scientific libraries used to build estimators")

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
    if not set(record.get("columns", ())) <= set(protocol.features):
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


def twin_problems(protocol: Protocol, scores: dict | None) -> list[Problem]:
    """Compare own models to chance on the shuffled outcomes of the same folds."""
    if not names(protocol) or protocol.data.outcome_kind != "binary":
        return []
    folds = (scores or {}).get("configs", {})
    problems = []
    for config in protocol.matrix:
        if not config_methods(config):
            continue
        measured = folds.get(config.id) or []
        if not measured or any(f.get("prevalence") is None for f in measured):
            message = "The shuffled outcome check has no class prevalence or score."
        elif any(_too_good(f) for f in measured):
            message = "Performance on shuffled outcomes exceeded the chance tolerance."
        else:
            continue
        problems.append(Problem(code="BR-ED-08", field=f"matrix.{config.id}", message=message))
    return problems


def _too_good(fold: dict) -> bool:
    prevalence = fold["prevalence"]
    ap, auc = fold.get("average_precision"), fold.get("roc_auc")
    n = max(1, fold.get("n", 0))
    if not 0 < prevalence < 1 or (ap is None and auc is None):
        return True
    tolerance = max(0.12, 3 * math.sqrt(prevalence * (1 - prevalence) / n))
    return (ap is not None and ap > prevalence + tolerance) or (
        auc is not None and auc > 0.5 + max(0.12, 1.5 / math.sqrt(n))
    )
