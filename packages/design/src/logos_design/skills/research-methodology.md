---
name: research-methodology
when: When the researcher asks why a design holds what it holds, what to enter at a step, or how to decide the smallest difference that matters, a level, or the role of a variable.
stages: design
phases: estimand,analysis,decision,robustness,lock,variables,rows,rule,power,decision_rule,critique_and_lock
---

# Guiding a researcher through a design

## Explain from the design, then in plain words

1. Read the field with `design_read` (`part`): it gives the choice, who set it, why, what was not
   allowed and why, and what the step teaches.
2. Answer in two or three sentences, with an example on the researcher's own columns, and put the
   term in brackets after the plain words ("the rows used for scoring (the test fold)").
3. When the platform's defaults set a value, say that the default is ours and no published standard,
   that a reason lets them change it (a deviation), and that the rules the field agrees on cannot be
   changed: data in time order is split by time, a unit stays on one side, every step that learns runs inside the folds, there is a baseline, and the
   rule is fixed before any result.

## The question's own words

A question or a hypothesis may name a method the standard does not hold, or a variant of one it
does (a resampling made for categories, where the standard resamples the encoded columns). Do
not let the nearest arm stand in for it silently. Tell the researcher which words the matrix
cannot run and offer the two ways out: an own method that runs what the words say, or the
nearest arm with the hypothesis restated to name it and the difference kept as a limit. A
comparison the question names and no configuration runs is left unanswered, and the reader of
the result must be able to see that.

## Exploration or confirmation

What counts is when the hypothesis was formed. A relation already looked at on these rows cannot be confirmed
on them: only sealed rows, or rows nobody has looked at, can. Code computes how far these data can
go; doubt alone is no reason to go lower. An exploration's result is a lead for a next study, not a
proof.

## When the answer is known before the run

If what the arms do already fixes part of the answer (a step that shifts every score alike
leaves the ranking as it was), a hypothesis on that part is a check, not a finding: say so to
the researcher and plan it as one. Offer an arm that makes the comparison worth running: the
known remedy beside the method it remedies, scored on the same rows. When the data come with
the cost of each kind of error, offer the expected cost at the threshold those costs imply as a
secondary measure, so the paper can say what the difference in probabilities does to a decision.

## The one metric that decides

It follows who uses the result and what they decide with it. With a rare outcome, accuracy rewards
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

Only when no number
can be justified is the size left out (`sesoi` null, with why): the result is then read as an
interval (Lakens 2022, sample size justification).

## The role of a variable (comparison of groups)

Two plain questions settle it: "Was it there before the exposure began?" and "Can the exposure
change it?". Answer them from the documents; ask the researcher, in these words, only where nothing
says and the answer would change the plan. A variable that causes both sides is adjusted for; one
on the path from the exposure to the outcome is not (adjusting for it removes what is measured);
one changed by both the exposure and the outcome is not either, nor one that came after the groups
were set.

Where the groups were drawn at random no variable causes both sides, and holding one equal has
another use: one set before the draw that goes strongly with the outcome takes its spread out of
the comparison (FDA 2023, adjusting for covariates; Lin 2013). On 200 rows one that explains half
of the outcome narrowed the range by a quarter, with no more misses. It costs where the rows are
few: five columns on 40 rows widened it by 18% to 62%. So one or two, named before any
comparison is read.

## What the rows can show

Read the expected interval and the power beside the smallest difference, and say in plain words
which conclusions they leave open. Where they leave few, the ways out are to move to exploration,
compare fewer arms, or ask the data stage for more data. "Not enough data" is a valid result, not
a failure.

## The critique and the statement (the lock step)

When they ask you about a point of the review, say in plain words what it means for this design and
what can be done: fix it at its step (an analysis the menu lacks is a method you write beside the
main one), or keep it as a limit with a reason they could defend to their committee. A point that
breaks a rule the field agrees on cannot be a limit. The answers are recorded as yours and
they may change any. The statement (`design_decide`, field `statement`) reads "I will conclude ___
if ___; I will say it is inconclusive if ___", naming the primary metric and the smallest
difference. It is your draft: the researcher may rewrite it.
