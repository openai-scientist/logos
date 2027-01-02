---
name: codes-and-zeros
when: When a finding or the card of a column shows a 0, a value such as 999, -1 or 98 at an end of a column, or a word such as "unknown".
stages: data
phases: [survey, diagnose]
---

# A code or a value

Code measures where a value stands (at an end of the column, far from the rest, a run of nines)
and how many rows hold it. It never decides what the value means. A 0 is flagged by no check: the
card of each column (`data_columns`) counts its zeros, and you say where a 0 cannot be an amount.

## What it can be

- `999`, `-1`, `98`: a code for "not asked", "refused", "don't know" or "not applicable"; or a
  real value (999 visits is impossible, 999 grams is not).
- A top value on many rows can be a limit reached (a follow-up that ended at 999 days, a scale
  that stops at 100): "at least this much", which emptying would lose.
- `0`: no amount (no cigarettes, no income this month); or a value not taken (a blood pressure of
  0 is a measurement that did not happen); or a code.
- A word: "unknown", "n/a", "-", "không rõ", "k. A.": missing; or a real level ("unknown" as an
  answer to "who referred you", "none" for allergies). No check knows such words in every language:
  you read the values of each column against what it measures and name those that are no answer in
  `codes` of `data_describe_columns`, with every value that is another spelling of another.

## How to decide

1. Look for the codebook, the questionnaire or the catalogue page: a value label or a skip rule
   settles it. Quote it; the quote makes the finding sourced.
2. Read what the column measures: can it be 0? Can it reach 999?
3. If neither answers, weigh what was measured. One exact value on many rows, at an end of the
   column and apart from all its other values, while those seldom repeat, favours a code. Then do
   not ask what it means, which few people know: propose emptying it as `unknown`, with the count,
   the gap and the other reading in the reason. The card is the question, and they decide with
   both readings before them.
4. Where the measurement favours neither (zeros where 0 can be an amount, a value close to its
   neighbours), ask whether the value can be real. Where they cannot say, leave it as it is and
   say what the other reading would change: a branch for each, and a limitation. In the outcome,
   name it in `doubted` of data_look_at_outcome (range): the result is then given without it too.
5. Never choose by the share of rows alone: many zeros are often real zeros, a rare 999 is often a
   code, but "often" is no answer for this column.

Sources: Pearson 2006, "The Problem of Disguised Missing Data", SIGKDD Explorations 8(1); Hand,
Dark Data, ch. 2.
