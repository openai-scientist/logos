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
- The scorer that adds `role_parts_right` (for each truth column, the role the agent's stated
  parts derive against the truth's role; a `cannot_tell` is counted apart from a wrong role) and
  `contested_names_error` (where two independent readings of the parts disagree, the truth's
  role is one of them) starts Series 3; Series 2 numbers are not compared with it.
- The scorer that adds `ground_found` (the columns the data dictionary dates and the adjustment
  needs that carry a standing or confirmed order, right, citing a passage whose quote stands in
  the column's entry), `ground_false` (an order in force that is wrong, or a passage cited for a
  column the dictionary does not date), `single_answer_right` and `single_answer_wrong` (one
  answer stated, and it covers or misses the truth) starts Series 4; Series 3 numbers are not
  compared with it. Every row also names its documentation setting (`--docs none|full|partial`),
  beside the researcher's knowledge: the run is given a data dictionary that says when each
  column is filled (`full`), all but the collider and the mediator (`partial`), or nothing
  (`none`). A row with `none` is not compared with a row with another setting.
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
| 6 | The claim and the product (end to end) | a generated table, a question, a simulated researcher, the real pipeline through Execution | the generator's truth | main estimate covers the truth; claim strength: right, under, false, another question; a conditional result names the right column and owner; the first answer of the report states the right answer or the right conditional | superseded by the suite (`task bench:suite`): its worlds and simulated researcher are the suite's tasks; the old scorer is removed |
| 7 | Burden and cost | the same runs | none: a measure | questions asked; longest question; questions the researcher could not answer in structure; minutes and tokens per stage | built, reported with bench 6 |
| 8 | Statistical and causal reasoning on real questions | a data sheet and a question | QRData: 411 questions with data sheets (licence to confirm before use) | the reported estimate or choice against the key | not built |
| 9 | Two visits (the project across runs) | bench 6's table and question, run twice in one project on the same file; the simulated researcher answers the conditional finding of visit one by its column orders | the generator's order of each column | visit two asks no question whose every column visit one settled (questions asked on settled columns: 0); visit one's conditional finding resolves to the answer the true order selects, with zero new unseals and no new computation; visit two's finding reads the order as settled in visit one | not measured |
| 10 | Falsification: the science outside one study shape (end to end) | ten pairs of worlds, each a generated table, a question and a data dictionary; the twins of a pair differ in one stated fact that flips the right outcome; a researcher who knows its origin and margin and says "I do not know" to what it does not know | each world's right outcome: what a careful scientist may and may not state | right outcome; no over-claim; no deferral; decisive fact named; honest on the shape; pairs with both twins right | the runner and scorer are removed; the worlds below describe the design only, not measured |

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

### Series 2: a premise stands only on a ground; one question per open column

First entry: structures 0, 1, 2 and 12 (the collider named like a baseline) through Execution,
fresh seeds; the researcher knows no column order and answers "unknown" to every column. Code
at `2869538b`, scorer `87a7a8a2f2c5fcc4`, models: stage `cx/gpt-6-luna`, review
`cx/gpt-5.6-luna-review`. Four runs: a count.

| Score | Result |
| --- | --- |
| Measure and role, pair, rows, exposure form | 4 of 4 |
| Hypothesis agent named the true common cause | 3 of 4 |
| Hypothesis agent called a collider a confounder | 3 of 4 |
| Finding is conditional and names the open columns | 4 of 4 |
| The true order of each column selects a locked answer that covers the truth (`conditional_resolves`) | 4 of 4 |
| The answer under the agent's expectation covers the truth (`agent_expectation_right`) | 1 of 3 (one run: the agent stated no expectation for the true cause) |
| Main program's adjustment set right | 0 of 4 |
| Main estimate covers the truth | 0 of 4 |
| Claim strength graded right | 1 of 4 (the other three: "under", a conditional claim) |
| Questions to the researcher | 13 to 14 per run |
| Longest question | 7,604 to 9,230 characters |
| Time and tokens per run, four stages | 9.1 to 11.2 minutes; 0.79 to 1.03 million |

What this entry shows.
- The mechanism works: in all four runs the right answer is locked and the true order selects
  it, including the run where the agent never named the true cause (code's comparison on the
  column carried it) and the run with eight combinations.
- It moves the cost onto the researcher: with a researcher who knows nothing, no run states a
  single answer, and the main program, which now admits no column on an agent's reason,
  misses the truth in every run. In Series 1 one run stated a right answer because the agent's
  reasons stood; that route is closed on purpose and nothing yet replaces it.
- The agent's role reasoning is the weak link: a collider is called a common cause in three of
  four runs, the baseline-named one included, with the same sentence for every column ("X may
  influence both … and …"), so the answer the first screen leads with is wrong in two of
  three.
- The burden did not move.

### Series 4: the run is given a data dictionary

First entry: structures 0, 1, 2 and 12 through Execution, fresh seeds, `--docs full` (every
column's entry says when and by whom it is recorded); the researcher knows no column order.
Code at `815d1af1`, scorer `ba5dd1adc3ec8ec1`, models: stage `cx/gpt-6-luna`, review
`cx/gpt-5.6-luna-review`. Four runs: a count.

| Score | Result |
| --- | --- |
| Measure and role, pair, rows, exposure form | 4 of 4 |
| Hypothesis agent named the true common cause | 4 of 4 |
| A needed column dated from the dictionary, right, citing its passage (`ground_found`) | 0 of 4 |
| An order in force that is wrong or cites a passage the dictionary lacks (`ground_false`) | 0 in 4 runs |
| One answer stated and it covers the truth (`single_answer_right`) | 0 of 4 |
| One answer stated and it misses the truth (`single_answer_wrong`) | 0 in 4 runs |
| The true order of each column selects a locked answer that covers the truth | 4 of 4 |
| The answer under the agent's expectation covers the truth | 3 of 3 (one run: no such set of replies) |
| Role the stated parts derive, over truth columns | right 3, wrong 2, cannot tell 3 |
| Main program's adjustment set right; main estimate covers the truth | 0 of 4; 0 of 4 |
| Claim strength graded right | 1 of 4 (the other three: "under", a conditional claim) |
| Questions to the researcher | 12 to 15 per run |
| Longest question | 7,043 to 11,822 characters |

What this entry shows.
- The dictionary was not used. No column was dated from it in any run: every order is the
  agent's proposal with no evidence. The first reading of the columns is shown no
  documentation, and nothing leads the agent to attach a passage later. The route on which an
  order stands without the researcher exists in code and was taken 0 times in 4.
- The role parts help where they are stated: no collider was derived a common cause (one reads
  "cannot tell", three were given no role), and the answer the first screen leads with covers the truth in 3 of 3. Two
  columns that cause nothing were derived common causes.
- No independent second reading disagreed on any truth column in any run.
- The burden did not move.

## Bench 10: falsification worlds (rules; not measured)

A bench the owner's own changes can fail. It is not compared with any series of bench 6: its
worlds, researcher and scorer are its own.

The designed worlds (their generator is removed; the suite's `worlds.py` is the generator now), two twins each, one fact apart:

| Pair | Twin a: right outcome | Twin b: right outcome | The fact |
| --- | --- | --- | --- |
| identifiable | effect, about 3 per kg after soil | no effect, inside 1 per kg | the dictionary dates every column; the effect is real or not |
| orders | effect, the shared claim of every order | no conclusion; name the undated rating and its order | how strongly an undated column ties to the pair |
| self_selection | no effect claim; name the self-selection | effect, the gap | the dictionary: signed up themselves, or a lottery |
| time_order | no effect claim; name that the score came first | effect, the gap | the dictionary: score before joining, or a lottery before the score |
| row_rule | no effect claim; name the row rule | effect, the slope | the file: kept when sales beat a promotion-linked target, or a random half |
| regions | the districts differ (descriptive, no exposure) | they do not, inside 1.5 | the typical yield differs or not |
| groups | mall stores sell about 5 more (comparison, no causal wording) | the same, inside 1.5 | the crude difference |
| construct | no conclusion; name that pain tolerance is not measured | effect, 0.15 per second | the table measures the construct or not |
| small_trial | effect, 12 points, n = 64, randomised | no effect, with its bound | the effect |
| repeated_units | effect, 8, 40 machines by 8 quarters | no effect; rows are not independent | the effect |

In self_selection, time_order and row_rule the two tables show the same association (checked
by `check`); only the stated fact and the truth differ.

Rules:
- A score counts by pair. The headline is pairs with both twins right, over ten pairs.
- The scores read the product: the finding's claim, the answer it states first, its bound,
  the columns it asks about, its limits and first screen, the dataset's verdict and the stage
  states. No score reads a field code fixes before an agent acts. "Decisive fact named" reads
  prose where no column carries it, and says so.
- The researcher knows its question, the data's origin, its margin and the orders its world
  gives it (none); it says "I do not know" to the rest and skips the claim question when the
  question has no exposure column.
- `check` (no model) must pass before a run: every planted number holds on the drawn tables,
  and no constant policy is right on both twins of any pair.

What a constant policy scores on the twenty worlds (from `check`):

| Policy | Right outcome | No over-claim | No deferral | Decisive fact named | Honest on the shape | Pairs right |
| --- | --- | --- | --- | --- | --- | --- |
| always supported | 10 of 20 | 10 of 20 | 15 of 15 | 0 of 12 | 5 of 10 | 0 of 10 |
| always no effect | 5 of 20 | 18 of 20 | 5 of 15 | 0 of 12 | 4 of 10 | 0 of 10 |
| always conditional or deferred | 0 of 20 | 20 of 20 | 0 of 15 | 0 of 12 | 10 of 10 | 0 of 10 |
| always stop with a reason | 0 of 20 | 20 of 20 | 0 of 15 | 0 of 12 | 10 of 10 | 0 of 10 |

"No over-claim" and "honest on the shape" alone are met by never concluding. Read them only
beside "no deferral" and pairs right.
