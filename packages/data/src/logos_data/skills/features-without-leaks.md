---
name: features-without-leaks
when: Before proposing a new column (a ratio, a count, an encoding, a time since, an aggregate per unit), or when the researcher asks what features to build.
stages: data
phases: [treat, explore]
---

# Building features that the next stage can trust

A feature is a new column of the view the next stage receives. It must hold only what was known
at the moment of decision, and it must not carry the confirmation rows into the analysis.

## Row by row is safe

A feature computed from the same row only (a ratio of two columns, a date part, a flag that a
value was missing, a fixed bin from the documents) learns nothing from other rows. It can go
into the view as it is (`data_propose_feature`, kind `ratio` or `frequency`, or a code step).

## Learned from the data is not

- Counts or frequencies of a level, means by group, scalers, encoders: computed over rows, so
  they must be fitted on the training rows of each fold in the next stage. Say so in the
  proposal; the handoff carries it as a "learn in fold" constraint.
- The mean of the outcome by level (target encoding, `data_propose_outcome_feature`): only after
  the seal, learnt on the exploration rows, and always counted as a look at the outcome.

## Time and units

- An aggregate per unit (a patient's earlier visits, a customer's past purchases) may use only
  rows dated before the row it describes. An aggregate over all a unit's rows includes its
  future.
- "Time since" needs the decision time of the study, not the date the file was extracted.
- A column whose timing answer is "after the outcome" or "unknown" is not used to build anything.

## Each proposal

Say the question it serves, the columns it reads, whether it learns from other rows, and how
many cells it leaves empty. One feature that answers the question beats twenty that might.

Sources: Kaufman et al. 2012, "Leakage in data mining", ACM TKDD 6(4); Kuhn and Johnson 2019,
Feature Engineering and Selection, ch. 1 and 3; Kapoor and Narayanan 2023, "Leakage and the
reproducibility crisis in machine-learning-based science", Patterns 4(9).
