"""The research tree: every direction a run tried on the exploration rows, kept as data.

A node is one try: a first draft, a repair of a draft that failed, an improvement, a direction
the data suggested or a robustness check. A node that failed or was dropped stays in the tree
with its reason. ``estimate`` and ``diagnostics`` are copied from a computed result, never
written by a model; ``line`` is the one plain sentence the researcher reads, in the run language.
``ResearchTree`` is the whole record the result package carries; ``ChosenFinding`` is what one
chosen node hands to the next round, which locks it and tests it on rows no try has touched.
"""

from typing import Any, Literal

from pydantic import Field

from .base import ContractModel

__all__ = ["ChosenFinding", "ResearchTree", "TreeNode"]

RESEARCH_TREE = "logos.research_tree/v1"


class TreeNode(ContractModel):
    """One try of the search. Also the payload of the ``exploration.node_added`` event."""

    node_id: str
    parent_id: str | None = None
    stage: Literal["initial", "tune", "explore", "robust"]
    kind: Literal["draft", "debug", "improve", "direction", "robustness"]
    hypothesis_id: str | None = None
    status: Literal["good", "buggy", "dropped", "open", "chosen"]
    #: Why a node is buggy or dropped, as a word of the stage's closed list.
    reason_code: str | None = None
    #: ``{value, ci_low, ci_high, n_used}`` computed on the exploration rows; absent when the try
    #: computed none.
    estimate: dict[str, Any] | None = None
    #: The raw p-value of the try and the one after Benjamini-Hochberg over every test tried.
    p_raw: float | None = None
    p_bh: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    #: The exception type and phase of a failed try; never a message or a value.
    error: str | None = None
    #: One plain sentence for the researcher, in the run language.
    line: str = ""


class ResearchTree(ContractModel):
    """Every node of a run, the counts by status and the multiplicity the search paid for."""

    schema_id: Literal["logos.research_tree/v1"] = Field(RESEARCH_TREE, alias="schema")
    #: ``{part: "exploration" | "all", n: int}``: the rows the tree was computed on.
    rows: dict[str, Any] = Field(default_factory=dict)
    #: The round of the run the tree was computed in. Absent on a tree saved without it.
    round: int | None = None
    nodes: list[TreeNode] = Field(default_factory=list)
    #: ``{tried, good, buggy, dropped, open, chosen}``.
    counts: dict[str, int] = Field(default_factory=dict)
    #: ``{method: "BH", tests: int}``: how many tests the p-values of the nodes were adjusted for.
    multiplicity: dict[str, Any] = Field(default_factory=dict)


class ChosenFinding(ContractModel):
    """A node the search chose, handed to the next round as the claim to lock and confirm."""

    node_id: str
    hypothesis_id: str
    line: str
