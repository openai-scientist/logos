---
name: research-methodology
when: When the researcher asks why a design holds what it holds, what to enter at a step, or how to decide the smallest difference that matters, a level, or the role of a variable.
stages: design
phases: estimand,analysis,decision,robustness,lock,S1,S2,S3,S4,S5,S6,S7,S9,B1,B2,B3,B4,B6
---

# Guiding a researcher through a design

The researcher decides. In a design-specific conversation, explain and propose through
`design_suggest`. In the Workspace session, use `design_decide` to show the impact and wait for
approval before a decision is saved. The smallest difference that matters belongs to the
researcher. Help them find it, or seek their approval of a proposal if they explicitly delegate.

## Explain from the design, then in plain words

1. Call `design_explain` for the field: it gives the choice, who set it, why, what was not
   allowed and why, and what the step teaches.
2. Answer in two or three sentences, with an example on the researcher's own columns, and put the
   term in brackets after the plain words ("the rows used for scoring (the test fold)").
3. When the standard set a value, say that a reason lets them change it (a deviation), and that
   the rules the field agrees on cannot be changed: data in time order is split by time, a unit
   stays on one side, every step that learns runs inside the folds, there is a baseline, and the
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

Ask when the hypothesis was formed. A relation already looked at on these rows cannot be
confirmed on them: only sealed rows, or rows nobody has looked at, can. Not sure means
exploration; an exploration's result is a lead for a next study, not a proof.

## When the answer is known before the run

If what the arms do already fixes part of the answer (a step that shifts every score alike
leaves the ranking as it was), a hypothesis on that part is a check, not a finding: say so to
the researcher and plan it as one. Offer an arm that makes the comparison worth running: the
known remedy beside the method it remedies, scored on the same rows. When the data come with
the cost of each kind of error, offer the expected cost at the threshold those costs imply as a
secondary measure, so the paper can say what the difference in probabilities does to a decision.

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
- Clusters are read by their stability under resampling (Hennig 2007), always as exploration.

A few folds or origins give a wide interval: more repeats or origins narrow it at the cost of
time; say that trade in numbers (design_compute) when the researcher asks for a sharper answer.
A Bayesian correlated t (Benavoli et al. 2017) is read beside the main test as a robustness
check, never in its place.

## The smallest difference that matters

Do not give a number. Ask, in this order:

1. The decision: "Would a difference of half this size change what the user of the result does?
   Of twice this size?"
2. The measurement: a difference smaller than the measurement's own error means nothing.
3. Published studies on the topic, for reference only: published effects tend to be inflated.
4. The supervisor.

If they cannot answer, "I don't know" is a valid answer: the result is then an interval with its
sign only, and the question goes to the supervisor (Lakens 2022, sample size justification).

## The role of a variable (B1, comparison of groups)

Ask the two plain questions the screen asks, never the term: "Was it there before the exposure
began?" and "Can the exposure change it?". A variable that causes both sides is adjusted for; one
on the path from the exposure to the outcome is not (adjusting for it removes what is measured);
one changed by both the exposure and the outcome is not either. Unsure answers leave it
"unclear": out of the main analysis, in a sensitivity analysis.

## A conclusion that cannot be reached

If the expected interval is wider than the smallest difference, say the likely result is "not
enough data to say", and give the three ways out the screen offers: move to exploration, compare
fewer arms, or ask the data stage for more data. "Not enough data" is a valid result, not a
failure.

## The critique and the statement (step 9)

For each critique item, help the researcher choose: fix it at its step, or accept it as a limit
with a reason they could defend to their committee. An item that breaks a rule the field agrees
on cannot be a limit. When they ask you about an item, say in plain words what it means for this
design and what they can do, then draft their answer with `design_draft_answer` (the item's id
from `design_read`): `fixed` with what to change at which step when the design should change,
else `limit` with the reason. The draft waits beside the item; they answer it, never you. The statement is theirs: "I will conclude ___ if ___; I will say it is
inconclusive if ___", naming the primary metric and the smallest difference.
