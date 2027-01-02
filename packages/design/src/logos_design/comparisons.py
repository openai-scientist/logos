"""The test that reads a design's result, from how its rows were resampled.

A test must fit the resampling: folds that share training rows make a plain t-test understate
the variance, so a comparison over folds or origins is read with the corrected resampled t. This
is an integrity rule (a claim not above its evidence), so it lives here, in code, and is the one
source Design writes into the protocol and Execution reads from it. How to choose among the
tests that fit is the research-methodology skill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: what a test reads: the differences of folds or origins, the sealed rows scored once, the
#: interval of a registered estimate, the stability of clusters, or a screen of many relations
Reads = Literal["folds", "sealed", "estimate", "stability", "screen"]


@dataclass(frozen=True)
class Test:
    reads: Reads
    why: str


TESTS: dict[str, Test] = {
    "corrected_resampled_t": Test(
        "folds",
        "Folds share training rows, so a plain t-test understates the variance; the corrected "
        "test (Nadeau and Bengio 2003) does not.",
    ),
    "paired_bootstrap_on_sealed": Test(
        "sealed",
        "One scoring of the sealed rows; the bootstrap of the paired difference gives its "
        "interval.",
    ),
    "registered_method_ci": Test(
        "estimate", "The interval of the estimate from the registered method."
    ),
    "design_based_ci": Test(
        "estimate",
        "The interval of the described number. Where the data name weights, strata or clusters, "
        "and the platform's own method answers, it follows them (Lumley 2010).",
    ),
    "bootstrap_stability": Test(
        "stability", "How alike two clusterings of resampled rows are (adjusted Rand index)."
    ),
    "fdr_screen": Test(
        "screen",
        "Many relations are looked at: the false discovery rate is controlled (Benjamini and "
        "Hochberg).",
    ),
}


def reads(question_type: str, sealed: bool) -> Reads:
    """What the result of this question is read from: on the sealed rows when the design
    confirms there, else from the question's kind."""
    if question_type == "compare_groups" or question_type == "describe":
        return "estimate"
    if question_type == "cluster":
        return "stability"
    if question_type == "explore":
        return "screen"
    return "sealed" if sealed else "folds"


def test_for(question_type: str, sealed: bool) -> str:
    """The test of a design: the one that fits what its result is read from."""
    if question_type == "describe":
        return "design_based_ci"
    if question_type == "compare_groups":
        return "registered_method_ci"
    want = reads(question_type, sealed)
    return next(name for name, t in TESTS.items() if t.reads == want)


def misfit(test: str, question_type: str, sealed: bool) -> str | None:
    """Why ``test`` cannot read this design's result, in one sentence that says how to clear
    it; None when it fits."""
    t = TESTS.get(test)
    want = reads(question_type, sealed)
    if t is None or t.reads != want:
        fits = [n for n, x in TESTS.items() if x.reads == want]
        return f"The test {test!r} does not fit this design's resampling: use {' or '.join(fits)}."
    return None
