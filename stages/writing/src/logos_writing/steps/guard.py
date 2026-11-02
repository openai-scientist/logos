"""The guard of every change to the text, built for a run: what it checks the paper against."""

from __future__ import annotations

from logos_engine import RunContext

from logos_writing.edits import Faults, paper_faults
from logos_writing.exhibits import tables
from logos_writing.paper import Frame
from logos_writing.steps.common import glossary, headings, skeletons_of, tree_of
from logos_writing.steps.draft import figure_titles
from logos_writing.verbalize import code_sections


def faults_of(ctx: RunContext, frame: Frame) -> Faults:
    return paper_faults(
        frame,
        tree=tree_of(ctx),
        define=list(glossary(frame.evidence.pkg)["define"]),
        skeletons=skeletons_of(ctx, frame),
        exhibits=[*figure_titles(frame), *tables(frame.evidence)],
        core=code_sections(frame.evidence, frame.sources, headings(frame.profile)),
    )
