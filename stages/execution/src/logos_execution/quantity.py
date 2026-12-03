"""Which quantity a result of the experiment tree is: the term or contrast it returns, its reference
group, the rows it was computed on, its unit and the program it belongs to.

A registry node knows its quantity from the program it ran and the metric the family reports. A
node of the Engineer's own code returns whatever its ``analyze`` returns: code reads the expression
that ``analyze`` returns from the code itself (never from a model's words) and keeps beside it what
the Engineer said the value is. A reader of the tree, the researcher who chooses and the reviewer
before the choice then read what each number is, not a summary line. The Engineer's sentence is
recorded as its own: when it is missing, the record says it was not stated.

The p-value of a node is stated with the test it comes from: the registry family's own test or,
for code, the test its ``analyze`` ran (its ``p_value``) or, when it returned none, a normal
approximation from the 95% interval."""

from __future__ import annotations

import ast
from typing import Any

#: Where a p-value comes from. ``registry``: the family's own test; ``interval``: a normal
#: approximation from the 95% interval, the only form open to a node of the Engineer's own code.
P_REGISTRY, P_CODE, P_INTERVAL = "registry_test", "code_test", "normal_from_interval"
OWN_CODE = "own code: "
_MAX_EXPRESSION = 200


def _analyze_of(tree: ast.Module) -> ast.FunctionDef | None:
    return next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "analyze"), None
    )


_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _own(function: ast.FunctionDef):
    """The nodes of the function itself, not those of a function or class defined inside it."""
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _NESTED):
            stack.extend(ast.iter_child_nodes(node))


def _returns(function: ast.FunctionDef) -> list[ast.Return]:
    return sorted((n for n in _own(function) if isinstance(n, ast.Return)), key=lambda r: r.lineno)


def _last_assigned(function: ast.FunctionDef, name: str, before: int) -> ast.expr | None:
    value = None
    for node in sorted((n for n in _own(function) if isinstance(n, ast.Assign)), key=_line):
        if node.lineno < before and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            value = node.value
    return value


def _line(node: ast.AST) -> int:
    return getattr(node, "lineno", 0)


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
    found: list[str] = []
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
            found += [
                n.value
                for n in ast.walk(tree_)
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "~" in n.value
            ]
    return list(dict.fromkeys(" ".join(f.split())[:_MAX_EXPRESSION] for f in found))


def read_code(code: str | None) -> dict[str, Any] | None:
    """What the code's ``analyze`` returns as ``value``, read from the source and never from a
    model's words: ``expression``, the expression under the key ``value`` of the dict it returns
    (a name followed through its assignment, and a name set to a text literal read as that
    literal), and ``formula``, the model formulas of the calls the expression comes from. None when
    the code does not parse or has no ``analyze`` that returns."""
    try:
        parsed = ast.parse(code or "")
        function = _analyze_of(parsed)
        if function is None or not (returns := _returns(function)):
            return None
        last = returns[-1]
        returned = last.value
        if isinstance(returned, ast.Name):
            returned = _last_assigned(function, returned.id, last.lineno) or returned
        if returned is None:
            return None
        value = _value_of(returned) if isinstance(returned, ast.Dict) else None
        chosen = value if value is not None else returned
        source = None
        if isinstance(chosen, ast.Name):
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


def _unit_of(dictionary: list[dict[str, Any]], outcome: list[str]) -> str | None:
    for row in dictionary:
        if outcome and row.get("column") == outcome[0] and row.get("unit"):
            return str(row["unit"])
    return None


def _population(program: dict[str, Any], rows: dict[str, Any]) -> dict[str, Any]:
    part = rows.get("part") or "exploration"
    filters = [
        {"variable": f.get("variable"), **({"levels": f["levels"]} if f.get("levels") else {})}
        for f in program.get("population") or []
        if isinstance(f, dict)
    ]
    return {
        "rows": "all rows" if part == "all" else "exploration rows",
        **({"filters": filters} if filters else {}),
        **({"drops": len(program["drop_rows"])} if program.get("drop_rows") else {}),
    }


def of_node(
    node: dict[str, Any],
    program: dict[str, Any],
    rows: dict[str, Any],
    dictionary: list[dict[str, Any]],
) -> dict[str, Any]:
    """The quantity record of a node that computed an estimate. ``program`` is the program the node
    ran (a registry node) or the plan's program whose frame the code was given."""
    estimate = node.get("estimate") or {}
    registry = node["approach"] == "registry"
    outcome, exposure = list(program.get("outcome") or []), list(program.get("exposure") or [])
    out: dict[str, Any] = {
        "kind": "registry" if registry else "code",
        "outcome": outcome,
        "exposure": exposure,
        "population": _population(program, rows),
        "n": estimate.get("n_used"),
        "program": program.get("experiment_id"),
    }
    if unit := _unit_of(dictionary, outcome):
        out["unit"] = unit
    if registry:
        out["metric"] = estimate.get("metric")
        out["family"] = node.get("family_used") or program.get("family")
        out["adjusted_for"] = list(program.get("covariates") or [])
        if program.get("reference_level") is not None:
            out["reference"] = program["reference_level"]
        if program.get("event_level") is not None:
            out["event_level"] = program["event_level"]
        out["p_basis"] = P_REGISTRY
        if node.get("se_method"):
            out["se_method"] = node["se_method"]
        return out
    read = read_code(node.get("code")) or {}
    expression = read.get("expression")
    out["metric"] = f"{OWN_CODE}{expression or 'the value its analyze returns'}"
    out["returned_expression"] = expression
    out["formula"] = read.get("formula")
    out["stated"] = (node.get("estimand") or "").strip() or None
    out["frame_columns"] = [
        *(program.get("covariates") or []),
        *(node.get("extra_columns") or []),
    ]
    out["code_sha256"] = node.get("code_sha256")
    out["p_basis"] = P_CODE if node.get("p_from_code") else P_INTERVAL
    return out


_WORDS = {
    "en": {
        "of": "{metric} of {outcome} on {exposure}",
        "family": "the family estimate",
        "adjusted": ", adjusted for {covariates}",
        "reference": ", reference {reference}",
        "returns": "returns {what}",
        "no_expression": "a value its code does not show",
        "stated": "; the Engineer states it is: {said}",
        "not_stated": "; the Engineer did not state what it is",
        "formula": " from {formula}",
        "reads": "; reads {columns}",
        "unit": "; unit {unit}",
        "p_registry": "the family's own test",
        "p_code": "the test the code ran",
        "p_interval": "a normal approximation from the 95% interval; the code's own test is "
        "not returned",
    },
    "vi": {
        "of": "{metric} của {outcome} theo {exposure}",
        "family": "ước lượng của họ phân tích",
        "adjusted": ", đã hiệu chỉnh theo {covariates}",
        "reference": ", nhóm tham chiếu {reference}",
        "returns": "trả về {what}",
        "no_expression": "một giá trị mà mã không cho thấy",
        "stated": "; Engineer nêu đó là: {said}",
        "not_stated": "; Engineer không nêu đó là đại lượng nào",
        "formula": " từ {formula}",
        "reads": "; đọc {columns}",
        "unit": "; đơn vị {unit}",
        "p_registry": "phép kiểm của chính họ phân tích",
        "p_code": "phép kiểm mà mã đã chạy",
        "p_interval": "xấp xỉ chuẩn từ khoảng 95%; phép kiểm riêng của mã không được trả về",
    },
}


def words(language: str) -> dict[str, str]:
    return _WORDS["vi" if language == "vi" else "en"]


def p_basis_words(quantity: dict[str, Any] | None, language: str) -> str:
    """The test a node's p-value comes from, in words; empty when none is recorded."""
    key = {P_REGISTRY: "p_registry", P_CODE: "p_code", P_INTERVAL: "p_interval"}.get(
        (quantity or {}).get("p_basis")
    )
    return words(language)[key] if key else ""


def brief(quantity: dict[str, Any] | None, language: str = "en") -> str:
    """The quantity in a few words for a card that must stay short: the metric of a family, or the
    expression a code returns."""
    if not quantity:
        return ""
    w = words(language)
    if quantity.get("kind") == "registry":
        return str(quantity.get("metric") or w["family"])
    return w["returns"].format(
        what=(quantity.get("returned_expression") or w["no_expression"])[:60]
    )


def short(quantity: dict[str, Any] | None, language: str = "en") -> str:
    """The quantity in one plain clause for a line, a card or a reviewer; empty when none is
    recorded."""
    if not quantity:
        return ""
    w = words(language)
    exposure = ", ".join(quantity.get("exposure") or [])
    outcome = ", ".join(quantity.get("outcome") or [])
    if quantity.get("kind") == "registry":
        what = w["of"].format(
            metric=quantity.get("metric") or w["family"], outcome=outcome, exposure=exposure
        )
        if covariates := quantity.get("adjusted_for"):
            what += w["adjusted"].format(covariates=", ".join(covariates))
        if quantity.get("reference") is not None:
            what += w["reference"].format(reference=quantity["reference"])
    else:
        what = w["returns"].format(what=quantity.get("returned_expression") or w["no_expression"])
        if quantity.get("formula"):
            what += w["formula"].format(formula=quantity["formula"])
        said = quantity.get("stated")
        what += w["stated"].format(said=said) if said else w["not_stated"]
        if columns := quantity.get("frame_columns"):
            what += w["reads"].format(columns=", ".join(columns))
    if unit := quantity.get("unit"):
        what += w["unit"].format(unit=unit)
    return what
