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
subgroup it found above noise is a lead even if no pattern was written for it.

Before leading with one lead, weigh every lead on the same footing: its effect size, not only
its p; on which part of the data; how many comparisons its search made; measurement and timing;
barred columns; and what the researcher could act on under the purpose (who is at risk, not
only who is safe). Compute a missing comparable size on the exploration part. A column no search
took in has no kept group because nobody looked, not because there is nothing there.

For the main question propose 2 to 4 exploratory candidates, from the data and the literature
together, with the ids they rest on as `refs`: the leading answer and its rivals. When the
evidence leaves fewer real rivals, say which rival is weakest and why rather than pad. An
observation that distinguishes rivals must come out differently under each, not just be larger
under one. Then grow them into hypotheses with `question_propose_hypothesis` and
`candidate_id`: the data item grounds it, code labels it as stated after looking, and it can
only be confirmed on unseen rows. The papers are evidence of their own: they give the theory and
the mechanism, and they can overturn a candidate or the question itself; revise it then.

The main question holds 2 to 4 hypotheses: one main and its rivals, in the shape the question
takes (what a description will show, which method does better, which structure holds, an
effect); not one exposure and one outcome by default. On compare and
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

One main hypothesis and one to three rivals for the main question; the other directions go on
without any, because the rows held out are read once. Code labels each before or after
looking from the look ledger; never claim a hypothesis was stated before when its columns were
looked at. Propose each with `question_propose_hypothesis` as the last link of its chain: the
theory with its kept cards (`theory_grounds`), the mechanism here, and secondary predictions
nobody looked at. Without the chain it is a question, not a hypothesis.
On a pair of columns give the `prediction` ("> 0", "< 0", "!= 0", "≈ 0") and leave the
refutation to code; without a pair, say in words what result would refute it. Pass the smallest
effect that matters (`sesoi_json`) only when the researcher named it from the decision; never
invent one, the design stage sets it otherwise. A rival says how its prediction differs
(`rival_prediction`); a rival that only flips the main one's sign is not another explanation.
Cite as grounds kept cards with a checked quote, or the data handoff's analyses, findings and
patterns; a theory rests on cards only.

Give each hypothesis its test plan (`test_json`) as design would run it: what is computed to
judge it, the unit of analysis, which rows test it and whether their split allows it (say so
plainly when it does not, and what data would), what result supports, refutes or leaves it
undecided, and what each result changes for the researcher's purpose.

## The independent challenge

Once the main question and its hypotheses are drafted, ask for the challenge
(`question_request_challenge`): a reviewer on another model points out a stronger lead, a missing
rival, a test that cannot run, or evidence used beyond what it shows, and scores every candidate
and hypothesis 1 to 10 on data, literature, testable, purpose and novelty. Recheck each point on
the data and answer it (`question_answer_challenge`): accepted once the work changed for it, or
rejected with what the recheck found. Show the researcher the score table as the reviewer gave
it when they choose; never score your own work. Ask again after the candidates or hypotheses
changed, so the new versions are scored. The critic of the critique phase reviews the result
later; its objections change nothing until the researcher decides.
