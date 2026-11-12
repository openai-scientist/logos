"""The record types a stage uses to tie each prompt rule and each published method step to code,
and the one rule concept of the harness.

``HarnessRule`` is a rule as the harness runs it: its words, the function that checks it, how to
fix a violation and its kind. A ``hard`` rule has a check that runs; a ``guidance`` rule is one
code cannot check (a judgment of the model) and has none. The same list builds the description of
a tool or a system prompt (``describe``), checks a subject at run time (``violations``), returns a
violation to the model (``observation``) and feeds a static test that every phrase is in its
prompt and every check exists (``ref``). It takes the place of two older records that live until
every component uses it: ``tool_rules.ToolRule`` (words, check, fix) and ``Rule`` below (a prompt
phrase and the ``module:function`` name of its check).

A stage lists its contract items as ``MethodCard`` with their ``Requirement`` rows, and the control
on each field of its hand-off object as ``Boundary``. Each stage's ``tests/unit`` asserts that its
lists agree with its prompt and its code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

#: The value of ``check`` in the result of a call that broke no rule.
ACCEPTED = "accepted"

RuleKind = Literal["hard", "guidance"]


@dataclass(frozen=True)
class HarnessRule:
    """One rule: its words as the model reads them, the check of a ``hard`` rule (the problem it
    finds in the subject, or ``None`` when the rule holds) and how to put a violation right."""

    text: str
    check: Callable[[Any], str | None] | None = None
    fix: str = ""
    kind: RuleKind = "hard"

    def __post_init__(self) -> None:
        if self.kind == "hard" and self.check is None:
            raise ValueError(f"a hard rule needs a check: {self.text!r}")
        if self.kind == "guidance" and self.check is not None:
            raise ValueError(f"a guidance rule has no check: {self.text!r}")

    @property
    def ref(self) -> str:
        """``module:qualname`` of the check, for a static test that it exists; empty for a
        guidance rule."""
        if self.check is None:
            return ""
        module = getattr(self.check, "__module__", "") or ""
        name = getattr(self.check, "__qualname__", "") or type(self.check).__qualname__
        return f"{module}:{name}"


def describe(summary: str, rules: Sequence[Any], examples: Sequence[str] = ()) -> str:
    """The description of a tool or a prompt: what it does, every rule word for word, and one or
    two examples that pass."""
    listed = "\n".join(f"- {rule.text}" for rule in rules)
    head = "Hard rules, all checked; a broken rule is refused with the rule and the fix:"
    shown = "".join(f"\n\nExample: {example}" for example in examples)
    return f"{summary}\n\n{head}\n{listed}{shown}"


def violations(rules: Sequence[Any], subject: Any) -> list[tuple[Any, str]]:
    """Every rule the subject breaks with the problem it found, in the order of the list. A rule
    with no check (guidance) is never broken by code."""
    found = []
    for rule in rules:
        if rule.check is None:
            continue
        problem = rule.check(subject)
        if problem:
            found.append((rule, problem))
    return found


def observation(found: Sequence[tuple[Any, str]]) -> dict[str, Any]:
    """The result of a refused call: each problem, the rules it broke and how to fix them."""
    return {
        "error": "; ".join(problem for _, problem in found),
        "check": " | ".join(rule.text for rule, _ in found),
        "next": " ".join(dict.fromkeys(rule.fix for rule, _ in found)),
    }


def accepted(**result: Any) -> dict[str, Any]:
    """The result of a call that broke no rule."""
    return {"ok": True, "check": ACCEPTED, **result}


class Rule(NamedTuple):
    phrase: str
    check: str


class Requirement(NamedTuple):
    text: str  # what the standard asks, in our words
    level: str  # "must" | "should"
    status: str  # "check" | "guidance" | "different" | "missing"
    detail: str  # "module:function" for check; the reason for different or missing; "" for guidance
    proof: str = ""  # "path::test" from the repo root: a test with reference value and violation


class MethodCard(NamedTuple):
    step: str  # the contract item
    standard: str
    source: str  # DOI or URL
    requirements: tuple[Requirement, ...]
    roadmap: str = ""  # the step of ROADMAP the contract item serves
    #: Who reads the step's output: "module:function", "wire:<schema id>.<field>" that a later stage
    #: reads, or "report:<section>" of a student report.
    consumers: tuple[str, ...] = ()


class Boundary(NamedTuple):
    """The control on one field of the hand-off object that a model can set or that code sets."""

    field: str  # a field of the hand-off object; "<list>.<field>" for an entry; "a.b" nested
    control: str  # "derive" | "bound" | "check" | "judge"
    detail: str  # "module:function"; for judge, "<reviewer name>: <category it reports>"
