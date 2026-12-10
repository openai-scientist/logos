---
name: reasoning-to-hypothesis
when: When a question needs a hypothesis (associate, compare, predict, effect); when you propose a theory, a mechanism, a rival or a refutation criterion.
stages: question
phases: [theory, threats, hypotheses]
---

# From a theory to a test that could fail

A hypothesis is the last link of a chain: theory (with a source) -> mechanism -> main
prediction and side predictions -> what would refute it. Without the chain or the refutation it
is only a question; leave it as one.

A compare, predict or effect question is not handed on without one hypothesis. On compare and
predict it is often a `performance` claim (model A beats B by at least a stated margin) or an
`equivalence` claim (they differ by less than a stated margin): even "no difference" is a claim
that could fail.

## Start from the gap

The gap the researcher confirmed is what is new in the study; the theory is what the guess
rests on. Let the gap suggest the theory and the rivals, not decide them: the researcher may
choose another theory and say why.

| Gap | Theory to propose | Rivals and threats to look for |
|---|---|---|
| context | the theory tested elsewhere | what differs in this setting that could make it fail here |
| conflict | one side of the disagreement | the other side, as the rival hypothesis: the data decides |
| method | the theory of the earlier studies | the bias their design left open (a confounder not adjusted) |
| measurement | the theory of the earlier studies | the error of the old measure |
| new | often none yet: keep it an exploratory question | |

The steps loop: if the theory chosen shows the gap was named badly, say so and go back to it.

## Theory

Propose one to three theories from checked cards. The researcher chooses one and says, in their
own words, why it applies here; record it as the `theory` decision. If they cannot choose, use
yours with the label "chosen by the agent" (the ceiling drops one step).

Example: time allocation (Becker): a week has fixed hours -> hours of paid work take hours of
study -> less study, lower GPA. Side prediction: the effect is larger for students who study
alone. Refuted if: the adjusted difference in GPA lies within the smallest effect that matters.

## Threats and rivals

For every association, comparison or effect: confounding, reverse order, selection,
measurement. For a prediction: the answer leaking into the predictors (a column written after
the outcome, the same person in train and test folds), an evaluation tuned on its own test rows,
and new cases unlike these (another hospital, a later year). A rival theory must predict something different, or it is no rival (weak students
choose to work: then GPA before the job already differs). Sketch a causal diagram for an effect,
each arrow with a source or "no source yet"; a causal claim needs a person with the expertise to
review it (the `rivals` decision). Record them with `question_name_threats` and draw the graph
with `question_draw_dag` (a source is a kept card id, or null; no cycle), then ask the
researcher at the `rivals` stop, with the latest question ID as `subject`. Ask only after the
threats and, for an effect question, the graph are written. `approve` is the positive response;
an answer asking for changes leaves review open. If either changes while the researcher is
answering, ask again about the new version.

Every threat and rival names where it comes from in `sources_json`: the column that may confound
(`column:<name>`), the finding of the data stage that shows it (`pattern:<id>`) or the study that
names it (`card:<id>`). One you cannot point to is a guess: leave it out or say so to the
researcher. When you ask at the `gap`, `refine`, `theory` or `rivals` stop, pass the same
`sources` to `ask_researcher` (the gaps, studies or findings the options come from): code
refuses the question without them. The mechanism and your reasons are your inference: say so in
those words, never as a fact of a study.

## Hypotheses

One main hypothesis and at most two rivals per question. Code labels each before or after
looking from the look ledger; never claim a hypothesis was stated before when its columns were
looked at. Propose each with `question_propose_hypothesis` as the last link of its chain: the
theory with its kept cards (`theory_grounds`), the mechanism here, and secondary predictions
nobody looked at. Without the chain it is a question, not a hypothesis, and phase 6 stays open.
On a pair of columns give the `prediction` ("> 0", "< 0", "!= 0", "≈ 0") and leave the
refutation to code; without a pair, say in words what result would refute it. Pass the smallest
effect that matters (`sesoi_json`) only when the researcher named it from the decision; never
invent one, the design stage sets it otherwise. A rival says how its prediction differs
(`rival_prediction`). Cite as grounds only kept cards with a checked quote. An independent critic reads them later
(phase 7); its objections change nothing until the researcher decides.

## Enough rows to test it

Phase 7 counts the rows a test of the hypotheses needs (alpha 0.05, power 0.8) against the rows
the data has: unseen rows only for a hypothesis stated after looking. Ask the researcher for the
smallest effect that matters to their decision, in Cohen's d or a correlation r; without it code
uses Cohen's medium effect and says so. When the rows are too few, do not look for another test
that passes: tell the researcher the study is exploratory, its hypotheses are proposed for a
later study, and how many rows that study needs. A describe or explore question is a valid
result on small data.
