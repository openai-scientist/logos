---
name: leakage-and-timing
when: Before a column joins the predictors or a feature is built; when a column is strongly associated with the outcome; when the question is about prediction.
stages: data
phases: [understand, diagnose, treat, explore]
---

# When was each value known

A predictor may only hold what was known at the moment the prediction is made. A column
recorded after the outcome (a discharge code for a mortality model, a refund for a churn model)
predicts it perfectly and means nothing.

## Ask of every column

- When was it measured, relative to the outcome? Before, at the same time, after, unknown.
- Could the outcome have changed it (a treatment given because the patient was getting worse)?
- Was it computed from all the rows (a mean of the outcome by group, a scaler fitted on all the
  data)? Then it carries the confirmation rows into the exploration rows.

## Signs code gives

- A `leakage_signal` says holding no value (an empty cell, or a code such as -1) decides the
  outcome on a group of rows, or the column separates the outcome completely. That is a strong
  sign; still write both readings (a leak, or a real but deterministic relation).
- A strong association is no sign on its own: on many rows almost every column is significant.
  The timing questions come in the order of effect size, the strongest first; answer those from
  the documents before the rest.
- A file sorted by the outcome (`sorted_by_outcome`) makes row order a leak.
- A column the documents call "final", "outcome", "result", "status at end" is a candidate.

## Features built without a leak

- From one row only (a ratio, a date part, a flag that a value was missing): it learns nothing
  from other rows and can go into the view (`data_propose`).
- From other rows (a count of a level, a mean by group, a scaler, an encoder): fitted inside
  each fold of the next stage; the handoff carries it as "learn in fold".
- The mean of the outcome by level (`data_propose`, outcome_mean): after the seal, on the
  exploration rows only, counted as a look.
- An aggregate per unit (a patient's earlier visits) uses only rows dated before the row it
  describes; "time since" needs the decision time, not the extraction date.

## How to write it

Say it once per column with its meaning (`data_describe_columns`), from a document or the
researcher. When neither says, decide: name the moment of prediction the question and the columns
best fit, judge each column against it, and say what would change if the moment is another. A
column whose time is merely not stated is not a leak: forbid one only on a sign that it is
written after that moment (its meaning, a document, a leakage signal). The assumption is a
limitation when it changes the result. A feature learned from the outcome is built on the
exploration rows only.

Sources: Kaufman et al. 2012, "Leakage in data mining", ACM TKDD 6(4); Kapoor and Narayanan 2023,
Patterns 4(9).
