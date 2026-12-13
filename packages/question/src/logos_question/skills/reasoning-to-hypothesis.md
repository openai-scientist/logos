---
name: reasoning-to-hypothesis
when: When a question needs a hypothesis (associate, compare, predict, effect); when you propose a theory, a mechanism, a rival or a refutation criterion.
stages: question
phases: [synthesis, hypothesis]
---

# From a theory to a test that could fail

A hypothesis is the last link of a chain: theory (with a source) -> mechanism -> main
prediction and side predictions -> what would refute it. Without the chain or the refutation it
is only a question; leave it as one.

With a data handoff, start from what the data stage computed: its analyses (tests of each column
against the outcome, mined subgroups), findings and patterns, read by topic with `read_input`. A
subgroup it found above noise is a lead even if no pattern was written for it. Propose
exploratory candidates on those leads with their ids as `refs`, then grow the strongest into a
hypothesis with `question_propose_hypothesis` and `candidate_id`: the data item grounds it, code
labels it as stated after looking, and it can only be confirmed on unseen rows. Literature then
gives the theory and the mechanism, or says none was found.

A compare, predict or effect question is not handed on without one hypothesis. An associate or
explore question may end without one only through `question_defer_hypothesis`, after its
strongest candidate was tried and the researcher agreed on the card. On compare and
predict it is often a `performance` claim (model A beats B by at least a stated margin) or an
`equivalence` claim (they differ by less than a stated margin): even "no difference" is a claim
that could fail.

## Theory

Propose one to three theories from checked cards. The researcher chooses one and says, in their
own words, why it applies here; record it as the `theory` decision. If they cannot choose, use
yours with the label "chosen by the agent" (the ceiling drops one step).

Example: time allocation (Becker): a week has fixed hours -> hours of paid work take hours of
study -> less study, lower GPA. Side prediction: the effect is larger for students who study
alone. Refuted if: the adjusted difference in GPA lies within the smallest effect that matters.

## Threats and rivals

For every association, comparison or effect: confounding, reverse order, selection,
measurement. A rival theory must predict something different, or it is no rival (weak students
choose to work: then GPA before the job already differs). Sketch a causal diagram for an effect,
each arrow with a source or "no source yet"; a causal claim needs a person with the expertise to
review it (the `rivals` decision). Record them with `question_name_threats` and draw the graph
with `question_draw_dag` (a source is a kept card id, or null; no cycle), then ask the
researcher at the `rivals` stop.

## Hypotheses

One main hypothesis and at most two rivals per question. Code labels each before or after
looking from the look ledger; never claim a hypothesis was stated before when its columns were
looked at. Propose each with `question_propose_hypothesis` as the last link of its chain: the
theory with its kept cards (`theory_grounds`), the mechanism here, and secondary predictions
nobody looked at. Without the chain it is a question, not a hypothesis.
On a pair of columns give the `prediction` ("> 0", "< 0", "!= 0", "≈ 0") and leave the
refutation to code; without a pair, say in words what result would refute it. Pass the smallest
effect that matters (`sesoi_json`) only when the researcher named it from the decision; never
invent one, the design stage sets it otherwise. A rival says how its prediction differs
(`rival_prediction`). Cite as grounds kept cards with a checked quote, or the data handoff's
analyses, findings and patterns; a theory rests on cards only. An independent critic reads them later
(the critique phase); its objections change nothing until the researcher decides.
