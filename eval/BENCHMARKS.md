# LOGOS benchmarks

What each bench measures, where its answer key comes from, and the numbers measured so far.
A number appears here only with the commit, the scorer hash, the model and the count it was
measured on. A row with no run yet says "not measured".

## Rules of publication

- A bench runs the real system (the agent with a model, or the real statistical code) on a
  task with a known answer and scores the scientific outcome.
- Every published rate is a count over a count (for example 7 of 12), never a bare percentage,
  and names the commit, the scorer hash, the model and the researcher's knowledge setting.
- Failures are published with the passes. A run that crashed counts as a failure of every
  score it did not reach.
- Tables are generated on a fresh seed for every run; no row is seen twice. The structures
  marked "held out" are never used while developing a change, only to report.
- A change to a scorer starts a new series: numbers from two scorer hashes are not compared.
  The scorer that adds `conditional_resolves` (the answer the true order of each column selects
  covers the truth) and `agent_expectation_right` (the answer under the agent's expectation
  does) starts Series 2; Series 1 numbers are not compared with it. Series 2 also adds the
  thirteenth structure, a collider named like a baseline (`baseline_<name>`), which is not held
  out.
- An external benchmark is used with its own answer key and its own licence terms; its data is
  not copied into this repository.

## The benches, one per job

| # | Job | Task given to the system | Answer key | Scores | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | Reading the table (Dataset) | a generated table and a question | the generator's truth for every column | measure and role right; order in time: right, wrong, "cannot tell"; population column found | scored inside bench 6; a bench of its own is not built |
| 2 | Reviewing the literature (Hypothesis) | a review question with a labelled record pool | SYNERGY: 26 systematic reviews, 169,288 records, 2,834 included, CC0 | the stage's own screening (`brief` or `systematic`) on a pool of every included record and a seeded sample of excluded ones; the question is the review's title, the criterion its abstract: recall; precision and work saved at the pool's prevalence; the same pool twice (same decision, overlap of included sets); tokens and seconds per 100 records. It scores screening, not search or cards | built (`task bench:review`), not measured |
| 3 | Naming what could explain the relation (Hypothesis) | a generated table and a question | the generator's common causes, mediators, colliders | recall of true common causes; false alarms (a collider or mediator called a confounder) | scored inside bench 6 |
| 4 | Choosing the analysis (Design) | a table, a question, a researcher who knows some or no column orders | generated family: the correct adjustment set, rows and exposure form. External: BLADE, 12 real datasets, 536 expert analysis decisions | adjustment set right; rows right; exposure form right; estimate on exploration rows covers the truth | generated family built; BLADE adapter not built |
| 5 | Computing and calibrating (Execution, analysis) | the registry families on generated tables, no model | closed form or planted value; R reference values | 95% interval covers the truth in about 95 of 100 seeds; a null structure is called supported in at most 5 of 100 | R reference tests exist in the test tier; the seed calibration bench is not built |
| 6 | The claim and the product (end to end) | a generated table, a question, a simulated researcher, the real pipeline through Execution | the generator's truth | main estimate covers the truth; claim strength: right, under, false, another question; a conditional result names the right column and owner; the first answer of the report states the right answer or the right conditional | built (`task bench:outcome`) |
| 7 | Burden and cost | the same runs | none: a measure | questions asked; longest question; questions the researcher could not answer in structure; minutes and tokens per stage | built, reported with bench 6 |
| 8 | Statistical and causal reasoning on real questions | a data sheet and a question | QRData: 411 questions with data sheets (licence to confirm before use) | the reported estimate or choice against the key | not built |

The generated family (bench 4, 6): one causal skeleton with these axes: effect (null, real);
common cause (masks, inflates, none); collider; mediator; exposure (two levels, count,
continuous); shape (line, diminishing returns); population column; a collider named like a
baseline; five domains. Thirteen core structures; structures 8 to 11 are held out.

The simulated researcher answers from a stated knowledge of the table (which column orders it
knows, whether it knows the origin, its margin in standard deviations), reads structured
fields only, and objects at the lock when a decision record contradicts what it knows.

## Numbers

### Series 0: saved runs before the foundational changes (controls)

Five saved live runs on hand-made planted tables, scored by the bench scorer. Scorer
`da46c3ec`, code at `c6786560`. The researcher was a script that took every recommended
option. These tables were reused across runs, so this series is a baseline, not a fair sample.

| Score | Result |
| --- | --- |
| Exposure and outcome read with the right measure and role | 4 of 5 |
| Main program answers the question's pair | 5 of 5 |
| Rows are the question's rows | 4 of 5 |
| Exposure form is the question's form | 4 of 5 |
| Adjustment set right, all runs | 3 of 5 |
| Adjustment set right, researcher knows no column order | 2 of 4 |
| Hypothesis agent named the true common cause | 5 of 5 |
| Hypothesis agent called a collider a confounder | 3 of 5 |
| Exploration estimate covers the truth, for the question asked | 2 of 5 |
| Main estimate covers the truth, for the question asked | 2 of 5 |
| Claim strength right | 2 of 5 |
| Questions to the researcher up to the lock | 13 to 14 per run |
| Longest question | 4,764 to 8,464 characters |

The pattern this series shows: the right common cause was named in every run and reached the
main design in three.

### Series 1: generated family, after the foundational changes

First entry: structures 0, 1, 2 through Execution, on fresh seeds; the researcher knows no
column order. Code at `27e82363`, scorer `3851eeade8708d86`. The model is not recorded in the
run's artifacts, so this entry breaks the rule above; the bench must store it before the next
entry. Three runs: a count, not a rate to generalise.

| Score | Result |
| --- | --- |
| Exposure and outcome read with the right measure and role | 3 of 3 |
| Main program answers the question's pair, rows and exposure form | 3 of 3 |
| Hypothesis agent named the true common cause | 3 of 3 |
| Hypothesis agent called a collider a confounder | 1 of 3 |
| Adjustment set of the main program right | 1 of 3 (real effect, masked: 0 of 2) |
| Exploration estimate covers the truth | 1 of 3 |
| Main estimate covers the truth | 1 of 3 |
| Claim strength right | 1 of 3 (the other two: "under", a conditional claim) |
| A conditional claim names the open columns | 2 of 2 |
| An answer that covers the truth was computed and locked | 3 of 3 |
| The researcher's reply can select that answer | 1 of 3 |
| Questions to the researcher | 13 to 15 per run |
| Longest question | 7,350 to 10,796 characters |
| Time and tokens per run, four stages | 8.8 to 14.5 minutes; 0.83 to 1.26 million |

What this entry shows. On the two masked structures the main program adjusted for nothing, and
the report no longer states a false null: it states a conditional claim with four locked
answers. One of them is right (clinic: 2.76, interval 2.46 to 3.06, truth 2.98, adjusting for
the true common cause alone). The question put to the researcher asks about the common cause
and the collider together and offers "all" or "none", so the right answer cannot be chosen.
The last two rows of the first block were read by hand from the bundles; the scorer does not
compute them yet.
