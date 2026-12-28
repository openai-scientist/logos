---
name: research-methodology
when: When the researcher asks why a design holds what it holds, what to enter at a step, or how to decide the smallest difference that matters, a level, or the role of a variable.
stages: design
phases: estimand,analysis,decision,robustness,lock,variables,rows,rule,power,decision_rule,critique_and_lock
---

# Guiding a researcher through a design

The researcher decides, once, at the lock; until then you fill the plan in and each value is
recorded as yours.

## Explain from the design, then in plain words

1. Read the field with `design_read` (`part`): it gives the choice, who set it, why, what was not
   allowed and why, and what the step teaches.
2. Answer in two or three sentences, with an example on the researcher's own columns, and put the
   term in brackets after the plain words ("the rows used for scoring (the test fold)").
3. When the standard set a value, say that a reason lets them change it (a deviation), and that
   the rules the field agrees on cannot be changed: data in time order is split by time, a unit
   stays on one side, every step that learns runs inside the folds, there is a baseline, and the
   rule is fixed before any result.

## Exploration or confirmation

Ask when the hypothesis was formed. A relation already looked at on these rows cannot be
confirmed on them: only sealed rows, or rows nobody has looked at, can. Code computes how far these
data can go; doubt alone is no reason to go lower. An exploration's result is a lead for a next
study, not a proof.

## The one metric that decides

Ask who uses the result and what they decide with it. With a rare outcome, accuracy rewards
predicting the common class for everyone: offer a metric that reads every threshold (average
precision, ROC AUC) or a probability score (Brier). Only one metric decides; the others are
reported.

## The test follows the resampling

Code writes the test from how the rows are resampled, so explain it rather than choose it, and
choose the resampling with the test in mind:

- Folds or time origins share training rows, so a plain t-test over them understates the
  variance and claims more than the data show. The corrected resampled t (Nadeau & Bengio 2003)
  widens the interval for that overlap; over time origins it is read the same way, with the
  rows before each origin as its training rows.
- The sealed rows are scored once: the bootstrap of the paired difference gives the interval,
  and it does not cover fitting again on other rows.
- A comparison of groups or a description reads the interval of its registered method.
- Whether an amount goes with the outcome (hours of study and grades) needs no groups: set
  `exposure` with its column and a step a person thinks in. The platform gives the change in the
  outcome for that step with what is held equal, and tells when the relation bends. Cutting the
  amount in two throws away what the rows say of its size (Royston, Altman & Sauerbrei 2006). The
  smallest difference that matters is then the change that matters for one step.
- Clusters are read by their stability under resampling (Hennig 2007), always as exploration.

A few folds or origins give a wide interval: more repeats or origins narrow it at the cost of
time; say that trade in numbers (design_compute) when the researcher asks for a sharper answer.
A Bayesian correlated t (Benavoli et al. 2017) is read beside the main test as a robustness
check, never in its place.

## The smallest difference that matters

When the question already set the size, keep it. Otherwise reason in this order to a number of
your own, and put it to the researcher with its reason and what is unsure, so that they can decide
at once ("I would count 2 more buyers in 100 as worth it, because that covers the cost you named.
Does that fit?"):

1. The decision: "Would a difference of half this size change what the user of the result does?
   Of twice this size?"
2. The measurement: a difference smaller than the measurement's own error means nothing.
3. Published studies on the topic, for reference only: published effects tend to be inflated.

What they settle is theirs. Where they settle nothing, your number stands as your choice: the plan
shows it so, the conclusion that rests on it says so, and they may change it. Only when no number
can be justified is the size left out (`sesoi` null, with why): the result is then read as an
interval (Lakens 2022, sample size justification).

## The role of a variable (comparison of groups)

Ask the two plain questions the screen asks, never the term: "Was it there before the exposure
began?" and "Can the exposure change it?". A variable that causes both sides is adjusted for; one
on the path from the exposure to the outcome is not (adjusting for it removes what is measured);
one changed by both the exposure and the outcome is not either, nor one that came after the groups
were set. One whose time you cannot tell is "unknown", not "no". Leaving a column out can bend the
answer, and so can holding it: one in doubt stays held, with the comparison without it beside and
the doubt written as a limitation.

## What the rows can show

Read the expected interval and the power beside the smallest difference, and say in plain words
which conclusions they leave open. Where they leave few, the ways out are to move to exploration,
compare fewer arms, or ask the data stage for more data. "Not enough data" is a valid result, not
a failure.

## The critique and the statement (the lock step)

When they ask you about a point of the review, say in plain words what it means for this design and
what can be done: fix it at its step (an analysis the menu lacks is a method you write beside the
main one), or keep it as a limit with a reason they could defend to their committee. A point that
breaks a rule the field agrees on cannot be a limit. Answer the points that ask for a fix in one
`design_draft_answer`; the others go with the plan as limits. The answers are recorded as yours and
they may change any. The statement (`design_decide`, field `statement`) reads "I will conclude ___
if ___; I will say it is inconclusive if ___", naming the primary metric and the smallest
difference; they rewrite or confirm it.
