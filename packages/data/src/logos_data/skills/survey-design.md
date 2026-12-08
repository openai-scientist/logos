---
name: survey-design
when: When a column may be a sampling weight, a stratum or a cluster; when the rows come from a survey; before you describe a population.
stages: data
phases: [understand, explore]
---

# The design of a survey

A survey seldom draws every person with the same chance. The design that drew the rows travels
with them in three kinds of column:

- a **weight**: how many people of the population one row stands for, often the inverse of its
  chance of being drawn, adjusted for who did not answer;
- a **stratum**: the group the sample was drawn in separately (a region, urban or rural);
- a **cluster** (primary sampling unit): the place drawn first, inside which people were drawn
  (a village, a school, a census block).

## Why it matters

- An estimate that drops the weights describes the sample, not the population: a group drawn
  four times as often counts four times as much, and a mean or a share leans toward it (Kish
  1965; Lohr, Sampling: Design and Analysis, ch. 7).
- Rows of one cluster are alike, so an estimate is less certain than the count of rows says;
  strata make it more certain. A variance that ignores the design is wrong in both directions.
- Kish's effective sample size, (sum of the weights) squared over the sum of their squares, says
  how many unweighted rows the weighted sample is worth: the more the weights vary, the fewer.

## How to find them

- Read the documents first: a codebook names its weight, strata and clusters, and says which
  weight goes with which estimate (cross-section or longitudinal). Quote it.
- A column of positive numbers with a long right tail, whose values repeat within groups of
  another column, may be a weight; a column with few levels that every row holds may be a
  stratum; a code shared by tens of rows may be a cluster. These are leads, not proof.
- Ask the researcher in plain words: "was everyone equally likely to be in this survey, or were
  some groups drawn more often?" and "is there a column that says how many people each answer
  stands for?". Do not ask them to classify columns.

## What the checks say

- `weights` reports the rows that cannot weigh anything (empty, zero, negative), the largest over
  the smallest weight and Kish's effective sample size. A zero may be a row out of scope on
  purpose: the documents say which.
- With the design declared, the weight and design columns leave the checks of far values: a large
  weight is the design, not an outlier.
- The handoff carries `weights` and `survey_design`: every later estimate of the population uses
  them.

Sources: Kish, Survey Sampling (1965); Lohr, Sampling: Design and Analysis (3rd ed.), ch. 6-7;
Lumley, Complex Surveys: A Guide to Analysis Using R (2010), ch. 1-2.
