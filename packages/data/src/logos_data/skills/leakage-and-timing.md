---
name: leakage-and-timing
when: Before a column joins the predictors or a feature is built; when a column is strongly associated with the outcome; when the question is about prediction.
stages: data
phases: [understand, diagnose]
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

- An association with the outcome near 1 (`leakage` screening) is a sign, not a proof: write the
  column, the association and both readings (a leak, or a very strong real predictor).
- A file sorted by the outcome (`sorted_by_outcome`) makes row order a leak.
- A column the documents call "final", "outcome", "result", "status at end" is a candidate.

## How to write it

Record the timing answer once per column, from a document or the researcher. Unknown timing is a
limitation, not a guess. A feature learned from the outcome is built on the exploration rows only.

Sources: Kaufman et al. 2012, "Leakage in data mining", ACM TKDD 6(4); Kapoor and Narayanan 2023,
Patterns 4(9).
