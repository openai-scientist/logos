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

The main question holds one main hypothesis and each rival the evidence supports, up to 4 in all,
in the shape the question takes (what a description will show, which method does better, which structure holds, an
effect); not one exposure and one outcome by default. On compare and
predict it is often a `performance` claim (model A beats B by at least a stated margin) or an
`equivalence` claim (they differ by less than a stated margin): even "no difference" is a claim
that could fail.

## Theory

Weigh one to three theories from checked cards and take the one the evidence fits best, with why
it applies here, at the `theory` stop. It is recorded as your choice; the researcher reads it at
the handoff and may name another.

Example: time allocation (Becker): a week has fixed hours -> hours of paid work take hours of
study -> less study, lower GPA. Side prediction: the effect is larger for students who study
alone. Refuted if: the adjusted difference in GPA lies within the smallest effect that matters.

## Threats and rivals

For every association, comparison or effect: confounding, reverse order, selection,
measurement. A rival theory must predict something different, or it is no rival (weak students
choose to work: then GPA before the job already differs). Sketch a causal diagram for an effect,
each arrow with a source or "no source yet"; a causal claim needs a person with the expertise to
review it (the `rivals` decision). Record them with `question_name_threats` and draw the graph
with `question_draw_dag` (a source is a kept card id, or null; no cycle), then settle
them at the `rivals` stop: the handoff says no person reviewed them unless the researcher did.

## Hypotheses

One main hypothesis for the main question, and beside it each rival worth testing; the other
directions go on without any, because the rows held out are read once. Repeating the researcher's
question as the only hypothesis adds nothing they did not know: before you hand on, go back to every
candidate and to the reviewer's stronger leads. Does the effect hold in every period and group?
Does it vanish once something is held? Is another mechanism at work? A candidate that predicts
something else on these rows becomes a rival; for any other, one line in the rivals says why not.
A rival may be tested on the exploration rows only (say so in the test's "rows"), so the main test
keeps its precision on the rows held out. None is made up to reach a number. Code labels each before or after
looking from the look ledger; never claim a hypothesis was stated before when its columns were
looked at. Propose each with `question_propose_hypothesis` as the last link of its chain: the
theory with its kept cards (`theory_grounds`), the mechanism here, and secondary predictions
nobody looked at. Without the chain it is a question, not a hypothesis.
On a pair of columns give the `prediction` ("> 0", "< 0", "!= 0"; "≈ 0": inside
the size that matters on both sides; "< size" or "> -size": short of it on one side only, as in "the
gain does not cover its cost") and leave the
refutation to code; without a pair, say in words what result would refute it. Pass the smallest
effect that matters (`sesoi_json`) as the researcher named it from the decision; when they do not
know it, set it yourself from what is at stake or the literature and say so in its source. A rival says how its prediction differs
(`rival_prediction`); a rival that only flips the main one's sign is not another explanation.
Cite as grounds kept cards with a checked quote, or the data handoff's analyses, findings and
patterns; a theory rests on cards only.

Give each hypothesis its test plan (`test_json`) as design would run it: what is computed to
judge it, the unit of analysis, which rows test it and whether their split allows it (say so
plainly when it does not, and what data would), what result supports, refutes or leaves it
undecided, and what each result changes for the researcher's purpose. A doubt no document can settle
is an assumption named beside the answer, never a condition of it: test what the answer becomes if
the assumption fails.

## The independent challenge

Once the main question and its hypotheses are drafted, ask for the challenge
(`question_request_challenge`): a reviewer on another model points out a stronger lead, a missing
rival, a test that cannot run, or evidence used beyond what it shows, and scores every candidate
and hypothesis 1 to 10 on data, literature, testable, purpose and novelty. Recheck each point
of high severity on the data and answer it (`question_answer_challenge`): accepted once the work
changed for it, or rejected with what the recheck found; the others travel as limitations. Show the researcher the score table as the reviewer gave
it when they choose; never score your own work. Ask again after the candidates or hypotheses
changed, so the new versions are scored. The critic of the critique phase reviews the result
later: repair what it shows wrong, and answer with your evidence what else it marks as able to change the
answer.
