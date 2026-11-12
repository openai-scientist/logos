"""The arguments of a tool call checked before the call runs.

A tool whose arguments hold a choice code can list (a column, an open finding) builds its JSON
schema from the workspace (``HarnessTool.schema``) with an ``enum`` for that choice. The model is
sent the schema built when its task starts; the harness checks every call against the schema built
from the workspace as it stands when the call comes, so a value that has gone since is refused
too. The check is a pydantic model built at that moment with a ``Literal`` for every enum, so the
engine needs no JSON-schema library.

A value outside its enum is refused before the action pipeline sees the call: the tool does not
run and no question opens. The refusal names the value, the closest values that exist now and the
rule. A value that differs from exactly one allowed value only in case or in spaces is put right
by code when the stage allows it (``normalize``), and the call says so with ``check=normalized``.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError, create_model

NORMALIZED = "normalized"
RULE = "A value must be one of those the workspace holds now; nothing runs otherwise."
_SHOWN = 40  # allowed values a refusal lists at most
_CLOSEST = 3


@dataclass
class Checked:
    """The arguments to run the call with, the refusal (empty when the call may run) and the
    values code put right, as (argument, given, used)."""

    args: Any
    refusal: str = ""
    fixed: list[tuple[str, Any, Any]] = field(default_factory=list)


def _enums(schema: Mapping[str, Any]) -> dict[str, tuple[list[Any], bool]]:
    """Each property with an enum: its allowed values and whether it is a list of them."""
    found: dict[str, tuple[list[Any], bool]] = {}
    for name, prop in (schema.get("properties") or {}).items():
        if prop.get("enum") is not None:
            found[name] = (list(prop["enum"]), False)
        elif (prop.get("items") or {}).get("enum") is not None:
            found[name] = (list(prop["items"]["enum"]), True)
    return found


def _model(enums: Mapping[str, tuple[list[Any], bool]]) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    for name, (allowed, many) in enums.items():
        choice: Any = Literal[tuple(allowed)] if allowed else Literal[None]  # type: ignore[valid-type]
        fields[name] = (list[choice] if many else choice, None)
    return create_model("Arguments", **fields)  # type: ignore[call-overload]


def _bad(exc: ValidationError) -> dict[str, list[int | None]]:
    """The argument names whose value broke its enum, with the list positions of the bad items
    (``None`` for a plain value)."""
    found: dict[str, list[int | None]] = {}
    for error in exc.errors():
        loc = error["loc"]
        position = loc[1] if len(loc) > 1 and isinstance(loc[1], int) else None
        found.setdefault(str(loc[0]), []).append(position)
    return found


def _same(value: Any) -> Any:
    return " ".join(value.split()).casefold() if isinstance(value, str) else value


def _fixed(value: Any, allowed: list[Any]) -> Any:
    """The one allowed value ``value`` matches but for case and spaces, else ``None``."""
    matches = [a for a in allowed if isinstance(a, str) and _same(a) == _same(value)]
    return matches[0] if len(matches) == 1 else None


def _closest(value: Any, allowed: list[Any]) -> list[str]:
    words = [str(a) for a in allowed]
    return difflib.get_close_matches(str(value), words, n=_CLOSEST, cutoff=0.0)


def _refusal(name: str, value: Any, allowed: list[Any]) -> str:
    shown = ", ".join(map(str, allowed[:_SHOWN])) + (" ..." if len(allowed) > _SHOWN else "")
    closest = ", ".join(_closest(value, allowed))
    return (
        f"{name} {value!r} is not one of the values that exist now; nothing was run. "
        f"Closest: {closest}. Use one of: {shown}. Rule: {RULE}"
    )


def check_arguments(schema: Mapping[str, Any], args: Any, *, normalize: bool = False) -> Checked:
    """``args`` checked against the enums of ``schema`` as it stands now; see the module
    docstring. ``args`` is a dict or a pydantic model; the arguments returned have the same
    type."""
    given = args.model_dump(mode="json") if isinstance(args, BaseModel) else dict(args)
    enums = {n: e for n, e in _enums(schema).items() if n in given and given[n] is not None}
    if not enums:
        return Checked(args)
    model = _model(enums)
    subset = {n: given[n] for n in enums}
    try:
        model.model_validate(subset)
        return Checked(args)
    except ValidationError as exc:
        bad = _bad(exc)
    fixed: list[tuple[str, Any, Any]] = []
    for name, positions in bad.items():
        allowed, many = enums[name]
        for position in positions:
            value = given[name][position] if many and position is not None else given[name]
            if many and not isinstance(given[name], list):
                return Checked(args, _refusal(name, value, allowed))
            right = _fixed(value, allowed) if normalize else None
            if right is None:
                return Checked(args, _refusal(name, value, allowed))
            fixed.append((name, value, right))
            if many and position is not None:
                given[name] = [right if i == position else v for i, v in enumerate(given[name])]
            else:
                given[name] = right
    changed = {name: given[name] for name, _, _ in fixed}
    if isinstance(args, BaseModel):
        return Checked(args.model_copy(update=changed), fixed=fixed)
    return Checked({**dict(args), **changed}, fixed=fixed)
