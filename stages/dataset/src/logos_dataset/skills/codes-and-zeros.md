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
- `0`: no amount (no cigarettes, no income this month); or a value not taken (a blood pressure of
  0 is a measurement that did not happen); or a code.
- A word such as "unknown", "n/a", "-": missing; or a real level ("unknown" as an answer to
  "who referred you").

## How to decide

1. Look for the codebook, the questionnaire or the catalogue page: a value label or a skip rule
   settles it. Quote it; the quote makes the finding sourced.
2. Read what the column measures: can it be 0? Can it reach 999?
3. If neither answers, say which reading you take, why, and what the other would change (a mean
   with 999 read as a number moves toward it).
4. Never choose by the share of rows: many zeros are often real zeros, a rare 999 is often a code,
   but "often" is no answer for this column.

When it stays open, keep both: a branch for each reading, and a limitation.

Sources: Pearson 2006, "The Problem of Disguised Missing Data", SIGKDD Explorations 8(1); Hand,
Dark Data, ch. 2.
