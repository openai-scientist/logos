"""The record types a stage uses to tie each prompt rule and each published method step to code.

A stage lists its hard prompt rules as ``Rule`` (the phrase in the prompt and the function that
enforces it), its contract items as ``MethodCard`` with their ``Requirement`` rows, and the control
on each field of its hand-off object as ``Boundary``. Each stage's ``tests/unit`` asserts that its
lists agree with its prompt and its code.
"""

from typing import NamedTuple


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
