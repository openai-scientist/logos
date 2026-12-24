---
name: missing-mechanisms
when: When a column has empty cells, a missing finding or Little's test result, or before you propose dropping or filling rows.
stages: data
phases: [survey, diagnose, treat]
---

# Why values are missing

Rubin (1976) names three mechanisms:

- MCAR, missing completely at random: whether a cell is empty depends on nothing. Dropping rows
  loses power but does not bias.
- MAR, missing at random: it depends on other observed columns (older people skip the income
  question). Methods that condition on those columns (multiple imputation, models with them)
  can recover unbiased answers.
- MNAR, missing not at random: it depends on the missing value itself (high earners hide their
  income). No method on these data alone removes the bias; only a sensitivity analysis bounds it.

## What the data can and cannot say

- Little's MCAR test (`little_mcar`) can reject MCAR; it can never confirm it. A test that does
  not reject on few rows says little.
- The missingness models (`missing_model`, `co_missing`, `completers`) show which observed
  columns predict a mask: evidence against MCAR, consistent with MAR.
- Nothing in the data separates MAR from MNAR. Say so; ask the researcher or the documents how
  the data were collected (skip logic, drop-out, a device that failed).

## How to write it

- Name the mechanism you think likely, the evidence for it, and the other mechanisms still
  possible. The finding is `unknown` only when what you measured points both ways: a source
  that is silent is no reason for it.
- State the consequence for the question: a complete-case analysis under MAR is biased toward
  the people who answered.
- Write a limitation when the choice rests on an assumption the data cannot check.

Sources: Rubin 1976, Biometrika 63(3); Little 1988, JASA 83(404); van Buuren, Flexible
Imputation of Missing Data, 2nd ed., ch. 1-2.
