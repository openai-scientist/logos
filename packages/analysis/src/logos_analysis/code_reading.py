"""What the code of an analysis returns, read from its source and never from a model's words.

A node of the Engineer's own code returns whatever its ``analyze`` returns. This reads the
expression that ``analyze`` returns (a name followed through its assignment, a name set to a text
literal read as that literal) and the model formulas of the calls the expression comes from, so a
reader sees the quantity the number is: the lock question shows it before the researcher locks, and
the experiment tree shows it beside each result. The module imports nothing but the standard
library."""

from __future__ import annotations

import ast
from typing import Any

_MAX_EXPRESSION = 200
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_MUTATORS = frozenset(
    {"update", "setdefault", "pop", "popitem", "clear", "append", "extend", "insert", "remove"}
)


def _analyze_of(tree: ast.Module) -> ast.FunctionDef | None:
    return next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "analyze"), None
    )


def _own(function: ast.FunctionDef):
    """The nodes of the function itself, not those of a function or class defined inside it."""
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _NESTED):
            stack.extend(ast.iter_child_nodes(node))


def _line(node: ast.AST) -> int:
    return getattr(node, "lineno", 0)


def _returns(function: ast.FunctionDef) -> list[ast.Return]:
    return sorted((n for n in _own(function) if isinstance(n, ast.Return)), key=_line)


def _last_assigned(function: ast.FunctionDef, name: str, before: int) -> ast.expr | None:
    value = None
    for node in sorted((n for n in _own(function) if isinstance(n, ast.Assign)), key=_line):
        if node.lineno < before and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            value = node.value
    return value


def _changed(function: ast.FunctionDef, name: str, before: int) -> bool:
    """Whether ``name`` is changed in place before line ``before``: set through a subscript or an
    attribute, augmented, deleted or mutated by a method. The assignment that a plain
    ``name = ...`` makes is followed by ``_last_assigned``; these changes it cannot see."""

    def base(target: ast.AST) -> bool:
        while isinstance(target, ast.Subscript | ast.Attribute):
            target = target.value
        return isinstance(target, ast.Name) and target.id == name

    for node in _own(function):
        if _line(node) >= before:
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Subscript | ast.Attribute) and base(t) for t in node.targets
        ):
            return True
        if isinstance(node, ast.AugAssign | ast.AnnAssign) and base(node.target):
            return True
        if isinstance(node, ast.Delete) and any(base(t) for t in node.targets):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATORS
            and base(node.func.value)
        ):
            return True
    return False


def _value_of(mapping: ast.Dict) -> ast.expr | None:
    for key, value in zip(mapping.keys, mapping.values, strict=True):
        if isinstance(key, ast.Constant) and key.value == "value":
            return value
    return None


class _Literals(ast.NodeTransformer):
    """A name that the function sets once to a text literal reads as that literal."""

    def __init__(self, function: ast.FunctionDef, before: int) -> None:
        self.function, self.before = function, before

    def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802
        found = _last_assigned(self.function, node.id, self.before)
        if isinstance(found, ast.Constant) and isinstance(found.value, str):
            return ast.copy_location(ast.Constant(found.value), node)
        return node


def _formulas(function: ast.FunctionDef, expression: ast.expr, before: int) -> list[str]:
    """The model formulas (text with a ``~``) in the expression, in the call that each name of the
    expression was assigned, and in the literals those calls name."""
    def tildes(tree_: ast.AST) -> list[str]:
        return [
            n.value
            for n in ast.walk(tree_)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "~" in n.value
        ]

    found: list[str] = tildes(expression)  # a formula written inside the expression itself
    pending: list[ast.AST] = [expression]
    seen: set[str] = set()
    for _ in range(3):  # a name, the assignment of that name, the names in that assignment
        names = {n.id for tree_ in pending for n in ast.walk(tree_) if isinstance(n, ast.Name)}
        pending = []
        for name in sorted(names - seen):
            seen.add(name)
            if (value := _last_assigned(function, name, before)) is not None:
                pending.append(_Literals(function, before).visit(value))
        for tree_ in pending:
            found += tildes(tree_)
    return list(dict.fromkeys(" ".join(f.split())[:_MAX_EXPRESSION] for f in found))


def read_code(code: str | None) -> dict[str, Any] | None:
    """What the code's ``analyze`` returns as ``value``: ``expression``, the expression under the
    key ``value`` of the dict it returns, and ``formula``, the model formula of the calls the
    expression comes from. None when the code does not parse, has no ``analyze`` that returns, or
    changes the name it returns after assigning it (the assignment no longer shows the value)."""
    try:
        parsed = ast.parse(code or "")
        function = _analyze_of(parsed)
        if function is None or not (returns := _returns(function)):
            return None
        last = returns[-1]
        returned = last.value
        if isinstance(returned, ast.Name):
            if _changed(function, returned.id, last.lineno):
                return None  # a name changed after its assignment is not the value it was given
            returned = _last_assigned(function, returned.id, last.lineno) or returned
        if returned is None:
            return None
        value = _value_of(returned) if isinstance(returned, ast.Dict) else None
        chosen = value if value is not None else returned
        source = None
        if isinstance(chosen, ast.Name):
            if _changed(function, chosen.id, last.lineno):
                return None
            source = _last_assigned(function, chosen.id, last.lineno)
        shown = _Literals(function, last.lineno).visit(source if source is not None else chosen)
        text = ast.unparse(shown)
        if source is not None:
            text = f"{chosen.id} = {text}"  # type: ignore[union-attr]
        formulas = _formulas(function, source if source is not None else chosen, last.lineno)
        return {
            "expression": " ".join(text.split())[:_MAX_EXPRESSION],
            "formula": formulas[0] if formulas else None,
        }
    except Exception:  # noqa: BLE001  # a source the parser or the walk cannot read has no record
        return None
