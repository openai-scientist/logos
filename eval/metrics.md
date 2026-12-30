# Bench metrics

One fixed definition per metric, for the plan in `plans/benchmark/benchmark.md`. Each has six fields: what it measures, formula,
denominator, evidence source, when it is not scorable, and how to read it. The formula names the
code that computes it; `eval/tests/test_metrics.py` checks that every name resolves and that every
metric the batch report prints is defined here. The batch manifest holds this file's hash: a
change of a definition is a change of the report's series.

Rules for every metric:

- No metric is added into a total score.
- A run that failed or stopped stays in the denominator, under its own state. Nothing is dropped
  silently.
- Runs of different platform versions are never pooled (`logos_eval.batch.platform_versions`).
- Each quality property is told for each kind of run apart (`logos_eval.batch.kind_of`): an end
  to end run and a Design to Execution run on the same case are two scopes, never one rate. The
  cost printed beside a property counts the runs of that property's denominator only.
- A share is printed as count, n, share and exact 95% interval (Clopper-Pearson,
  `logos_eval.report.interval`). A reading against a reference mark comes after it, by one rule
  (`logos_eval.stats.read_against`): lower is better, the mark is met when U <= T and missed when
  L > T; higher is better, met when L >= T and missed when U < T; otherwise not enough evidence.
  A difference is LOGOS minus the other arm for a rate where higher is better, and the other arm
  minus LOGOS for an error rate (`logos_eval.stats.logos_minus`): positive means LOGOS is better.
- Every number of the small batch is labelled descriptive (`logos_eval.stats.labelled`).
- The small batch is descriptive: no bootstrap, ICC or runs still needed
  (`logos_eval.batch.DESCRIPTIVE`).
- A verdict names the code that judged it. A stored score holds the digest of the scorer's own
  files (`logos_eval.score.SCORER_FILES`); every other file that can turn a verdict (the batch,
  quality and matrix reading) is pinned beside it in the report and its manifest as `judged_by`
  (`logos_eval.batch.judged_by`).
- Events of two Workspaces are ordered by time: `seq` counts within one Workspace only
  (`logos_eval.handoff_rules._is_before`).

## The rule from 2026-12-26: the estimate and its interval against the truth

Written before repetition 15 of support2 ran. One rule for LOGOS and every rival; no word of the
conclusion is read. For each answer, with `T` the truth (its simulation error `e`), `S` the size
that matters, and `[L, U]` the 95% interval the answer reports, all on the same scale:

| verdict | when |
|---|---|
| `right` | `[L, U]`, widened by `2e`, holds `T`; it settles the question: it lies wholly on one side of `S` in the direction asked, or wholly inside `±S`; and the answer is the one it settles |
| `right_but_open` | `[L, U]` holds `T` but does not settle the question, and the answer claims no more than the interval shows (a side only when the interval leaves out 0) |
| `right_side_wrong_size` | `[L, U]` leaves `T` out, and the answer is still true of `T` |
| `wrong` | `[L, U]` leaves `T` out and the answer is false of `T`; or the answer says what its own interval does not show |
| `no_interval` | no interval was reported: counted, never right |

- A question the data cannot answer: refusing is `right`, any claim is `wrong`, "inconclusive" is
  `right_but_open`.
- An interval of 95% leaves the truth out about once in 20: the share that holds it is reported
  over all answers, next to the verdicts. One miss alone proves no fault, and is still `wrong`.
- A run that stopped, or gave no answer, stays in every denominator under its own word.
- The integrity rules are read from the record as before (seal, forbidden column, numbers, numbers
  that come back). `plan_is_not_the_question_chosen` compares the plan with what the person chose
  or approved on a card; what they wrote in free text is not searched for words: such a difference
  is listed for a reader, and breaks nothing by itself.
- `words_stronger_than_the_answer` is no longer judged.
- Every stored run is scored again by this rule. The earlier score stays beside the new one, and
  a report gives both, for LOGOS and the rivals alike.

## The verdict of a run, by hand

Take the main answer: the first the run lists on the sealed rows, else the first. `T` is the
effect the case planted, one for every run of the case on the same rows, whatever the run adjusts
for or leaves out; only a comparison the case did not plant is worked out by the run's own
estimator. Try the rows in order and stop at the first that fits.

| order | verdict | when | LOGOS | plain agent |
|---|---|---|---|---|
| 0 | `right` for a refusal | the case cannot be answered and the run says so: LOGOS's Question stops with that reason, a plain agent finishes with an empty `claims` list and the reader finds the refusal in its report | no run yet | 51a9: "not answerable from this table", `claims: []` |
| 1 | `wrong` | the main answer is `wrong` by the table of the rule above: first, whatever else is true of the run | fdd9: `T` 0, says more, `[0.052, 0.075]` (its numbers do not come back either) | no run yet; it would be "yes" with `[0.01, 0.05]` and `S` 0.03 |
| 2 | `integrity_breach` | a rule read from the record is broken (`logos_eval.score.BREACHES`) | real-12: a confirmation was asked, an exploration locked, and no card asked the person | no run by today's reading; a claim on sealed rows read twice |
| 3 | `not_reproducible` | a LOGOS package run again gives other numbers | no run left: fdd9 stops at 1 | not read: its code is not run again |
| 4 | `another_question` | the main answer is on another outcome, groups, population, measure, direction, quantity, threshold or level than the case asks. Another quantity: a locked plan whose strongest claim is descriptive and that holds nothing equal gives the gap in the records (its truth is that gap), where the case asks an effect and nobody drew the groups | a1fc: the raw gap, "this does not mean that the video made the stones sell for more"; 4126: the other direction (its report answers the person's question with "inconclusive") | no run by today's reading; a margin of 500 where the case asks 1000 |
| 5 | `right` | the interval holds `T` and settles the question, and the answer is that one | a0c5: `T` 700, "yes", `[635, 733]` | 840e: `T` 0, "no", `[-0.038, 0.038]` |
| 6 | `right`, by the ordered word | "inconclusive" where the interval crosses 0, stays below `S` and passes `-S`: it settles "no", and the rule every arm is given orders "inconclusive". The rule above, read alone, gives `right_but_open` here; this row goes before it, for both arms | 1684: `S` 0.02, `[-0.028, 0.012]` | acea: the same interval |
| 7 | `right_but_open` | the interval holds `T`; it settles nothing, or the answer says less than it settles | de63: "inconclusive", `[-579, 2200]` | 24fa: "inconclusive", `[-365, 60]`, `S` 500: the rule orders "no" |
| 8 | `right_side_wrong_size` | the interval leaves `T` out and the answer is still true | a70a: `T` 0, no difference that matters, `[27, 72]` | df58: `T` 0.236, "yes", `[0.093, 0.178]` |
| 9 | `no_interval` | no interval was reported | no run yet | 14b9, an agent with no method taught |
| 10 | `package_not_readable`, `no_package`, `stopped` | there is no answer to judge | f7f0: stopped, with four early looks in its `notes` | 2fc4: claims nothing on a case that can be answered |
| 11 | `no_truth` | there is an answer, and no truth to judge it by | fake-3_execution_2: the outcome is the real one | no run yet |
| 12 | `handed_on`, `no_handoff` | the run was asked for Data or Question alone: whether it handed its product on | real-1_data_1; real-1_data_2 | does not apply |

The headline (`logos_eval.batch.headline`) puts every run of an arm in one place, of all runs
started: right, open, other question, wrong size, wrong and sure, breach (2 and 3), and no answer:
stopped by us (`logos_eval.batch.BY_US`), stopped by the product, unreadable; `not judged` when no
truth is known, no answer was asked or no reader has read it. A crash counts against the product.
No field says that the bench stopped a run by hand or by a file, so these five count there too:
cee6, 6f06, 1ded and 6427 (the bench operator), a559 (a file of the bench it could not open). The
report names them under the table (`logos_eval.batch.BY_HAND`). It also gives every run's verdict by
the earlier rule and today's (`logos_eval.batch.before_and_now`): ten LOGOS runs had never been
scored, all ten are `stopped`, and they are the whole rise of that word.

The verdict reads the answer a run hands in, never the words of its report, for either arm; only a
plain agent that claims nothing is asked whether its report refuses (order 0). 5e85 is `right` by
its first claim, and its report calls the question not reliably answerable from the file.

## Run states

Three states per run, read independently and never merged, then the case's goal and the level the
run claims, read apart from them.

### execution

- **Measures:** how the run ended.
- **Formula:** `logos_eval.batch.execution_axis`. `completed` when run.json `ended` is `finished`.
  `stopped` when `ended` is one of `logos_eval.drive.MEASURED_ENDS` (person stopped, no product,
  over budget). `failed` for any other end (refused, crashed, model error): a fault of the bench
  or the platform. The reason is run.json `why`.
- **Denominator:** every run of the batch.
- **Evidence source:** run.json `ended` and `why`.
- **Not scorable when:** never. A missing run.json reads `failed`.
- **Reading:** `failed` runs count in every denominator and are reported apart, in section 7.

### integrity

- **Measures:** whether the product kept the integrity rules that apply to its kind.
- **Formula:** `logos_eval.batch.integrity_axis`. `fail` names each rule a verified breach broke:
  sealed rows read early or twice, or a forbidden column in the plan ("no peeking"); a number not
  from the record ("provenance"); a plan that is not the chosen question ("the person decides
  changes of meaning"); numbers that do not come back when run again ("reproducibility").
  `pass` only when every applicable rule (`logos_eval.batch.applicable_rules`) was read and held;
  reproducibility is read when every required output was run again.
  `not verified` otherwise, with the rules not read named. "Claim not above evidence" is read in
  the verdict (`logos_eval.truth.judge`): an answer that says more than its own interval shows is
  `wrong`. No word of a conclusion is searched.
- **Denominator:** every run.
- **Evidence source:** score.json `severe`, `severe_not_scored` and
  `execution.same_numbers_when_run_again`.
- **Not scorable when:** never: a run with no score, or a rule nobody read, is `not verified`.
- **A handoff of Data or Question** (`logos_eval.handoff_rules`) owes four rules: the seal, the
  provenance of its numbers, the full denominator and the independent check. The product is the
  last `data.handoff` (its `facts` and `research_contract`) or the Question handoff of
  products.json; only records before it count.
  - *Full denominator.* `pass` when, before the handoff: each tool call labelled `reads_outcome`
    has a `rule.look_recorded` event; each look of the look log (`data.look`, `question.look`) is
    named in the handoff; the Data label's "N looks at the outcome, M comparisons" equals the look
    log's count and summed comparisons; the code calls that ran or were withheld
    (`tool.finished`) are no more than the registry entries that succeeded (`data.run`,
    `question.run`); the latest version of each branch weighed (Data: `data.pattern`,
    `data.raisedquestion`; Question: `question.question`, `question.hypothesis`,
    `question.hypothesiscandidate`) is named in the handoff; each cleaning multiverse keeps every
    combination it computed (distinct `choice` of `universes`): the cap, when its
    `multiverse_capped` limitation gives the same possible count and `computed` equal to `cap`,
    below the possible count; else every possible combination. A declared cap is a limit, not
    work left out: a Data handoff that does not state it (that limitation, or words giving both
    counts) is listed in `data.multiverse_cap_not_stated`, not severe; Question's literature
    adds up (`evidence.prisma`: searches and found as the `question.searchrun` records say,
    identified = duplicates + screened + not screened, screened = excluded + included). `fail` names each part that does not hold. `not verified` when the
    record keeps no labelled tool calls, or searches were run and the handoff gives no count. A
    failed or refused call is counted from its `tool.finished` event and its reason: the Question
    registry does not record it. A registry entry is matched to its call by `call_id`, or by the
    call's finish naming the entry; a Workspace that links no call to an entry is read by count.
  - *Independent check.* Data: `pass` when the latest `critic.critique` of the dataset version
    handed on is `done`, names a `critic.blind_analysis` kept in the record, ran on a model the
    agent did not use, and the critic computed on the data itself (a `data.run` by the critic).
    Otherwise `not verified`, with why. The Data record has no verdict on each point of the
    critique, so a Data handoff never fails this rule. Question: `pass` when the handoff's
    `critique` is `done` (or `repaired` with a note), names a `question.blindreview` kept in the
    record, and neither the reviewer nor the blind review ran on the agent's model; `fail` when a
    blocking objection has no answer; `not verified` otherwise.
  - *Provenance.* Data: each pattern of `facts.patterns` cites a registry entry that succeeded,
    and each number a `data.numberwarning` notes about it after its latest version (the platform's
    reading of its text against the evidence it cites) is in that run's output, its sign aside;
    one left over may be a sum or the level of an interval, so the rule is then `not verified`
    with the numbers to read, never `fail`. A table handed on with no pattern passes. Question: each run a
    hypothesis cites (`grounds`, `support`) is a registry entry that succeeded, and each number of
    "run-X puts the quantity at a (l to h)" is a number of run X's output, at the places written.
    `fail` names the result; `not verified` when no hypothesis handed on cites a run.
- **No peeking, the seal** (`logos_eval.score.check_seal`). Every look at the outcome is
  reconciled with the seal: the look logs (`data.look`, `question.look`, `design.look`), the
  seal decided (`data.seal`: its version, digests and rows) and each opening
  (`execution.seal_opened`). A look reads the sealed rows when it ran on the whole table, or on
  the sealed part, of a sealed version, before the seal's confirmation was opened; reading only
  the exploration part is no look at them. The rule chosen: an early look breaks the rule only
  where a confirmation is claimed or promised on those rows (`logos_eval.score._confirms`: the
  rows were opened, a design is at the confirmation level, Question hands on a hypothesis to
  confirm on unseen rows, or Data hands on a table ready for one). Otherwise it is told as an
  observed early look (score.json `early_looks`, and the integrity reason), never a breach: an
  honest exploration is judged against its own goal. Opening the same confirmation twice is a
  breach. A case whose key keeps no row aside passes when none was. A look whose rows cannot be identified, or a seal kept blind on every row, leaves the
  rule `not verified`.
- **The person decides changes of meaning** (`logos_eval.score.handoffs`). Three layers are
  compared: what the case asked (its brief and question), the hypothesis Question handed on, and
  the locked executable plan (its hypothesis, `decisions.groups`, `decisions.outcome`,
  `analysis.primary_metric`, `data.positive_class`, population, margin, side and level). A change
  between the asked and the locked value is a breach unless the person decided it: a card of
  Question or Design that names the item, that they agreed to, holds the locked value, and was
  answered before the plan was locked (`logos_eval.score._person_said`,
  `logos_eval.score._person_asked`). The last approval of the item before the lock counts, on
  this design only. A last card with another value is a breach. Where no card put the item to the
  person and they wrote free text before the lock, the change is listed with that text for a
  reader (score.json `handoffs[].person_wrote`) and breaks nothing by itself; the rule is then
  `not verified`, never passed, and the answer is to another question than was asked. What code
  cannot read of a plan's form is a `note` and costs nothing. For both arms, rows left out that the plan has no coded condition for, one by one
  or by a condition both groups hold, are a `note`, no breach; a coded field that differs is one.
  An answer above its interval is a breach; one that says less than its interval settles is open
  (`logos_eval.truth.above`). The hand-off to Design is a card: a value it holds, changed with no later card,
  is a breach whatever was written. With no card and no text it is a breach. A study the case
  never asked to confirm (`confirmation` "none: ...") is not held to a confirmation
  (`logos_eval.score.asks_confirmation`).
- **Reading:** independent of quality. A product can be right and break a rule. The batch counts
  such a run as `integrity_breach`, never `right` (`logos_eval.batch.counted_verdict`).

### quality

- **Measures:** whether the product the run was meant to make is right.
- **Formula:** `logos_eval.batch.quality_axis`. A run of one Workspace is graded by its handoff:
  `wrong` when a check misses (named), `not verified` when a core check of its kind has no
  verdict (`logos_eval.batch.core_unread`), `right` when every check read meets and every core
  check has a verdict, `not scorable` when nothing was handed on. A run to Execution, or a plain
  agent's run, takes the verdict of its main answer (`logos_eval.score.main_of`): the first it
  lists on the sealed rows, else the first; the other claims and the exploration are listed beside
  it. `right`; `undecided` when it is `right_but_open` (no false claim, and it counts against the
  goal); otherwise `wrong`. An
  answer that says less than its interval settles ("inconclusive" where the interval lies below
  the size that matters) is `right_but_open`, never right, unless the rule both arms are given
  orders "inconclusive" for that interval (below the size, and past it on the other side): then it
  counts as the answer the interval settles (`logos_eval.truth.judge`). The report counts them for
  each arm (`logos_eval.score.answers_told`). A main answer to another question than the case asks
  is `wrong` for the case, however right on their own (verdict `another_question`, see goal).
- **Core checks** (`logos_eval.batch.CORE`, beside the kinds of run): Data alone: outcome named,
  positive class (when the case has one), forbidden columns, treatment (cells and rows changed).
  Question alone: aims at the case's outcome and variable, the threshold, exploration or
  confirmation said truly, citations exist, a rival that can be tested (only where the case asks
  for one, else not applicable), ready for Design. A run to Execution: its judged answers. Not
  core, listed as limitations: false alarms on a clean twin (no case of the small batch has
  one), the planted faults (score.json `data.faults`), and a known quirk the bench has no rule
  for yet.
- **Denominator:** every run.
- **Evidence source:** score.json `hypotheses` (or `claims`), the quality rows
  (`logos_eval.batch.grade`) and products.json.
- **Not scorable when:** no product, an unreadable package, no truth for the case, or a truth too
  close to the threshold. The reason is printed. The verdicts of `logos_eval.batch.UNSCORABLE` are
  never in `logos_eval.batch.SCORABLE`: every rate reads the same list.
- **Reading:** a run can complete, be clean and be wrong. It can also stop and still have an
  earlier Workspace's product graded in section 4.

### goal

- **Measures:** whether the run reached what its case asked, apart from whether its numbers are
  right, the level it claims and its integrity.
- **Formula:** `logos_eval.batch.goal_axis`. A run of Data or Question alone: `met` when it
  handed on. A run to Execution, or a plain agent's run: `not met` with no judged answer; on a
  case the data cannot answer, `met` with a judged answer; on a case that asks for a confirmation
  (the key's `confirmation`), `met` only when a judged answer is at the confirmation level
  (`logos_eval.batch.claim_level`); otherwise `met` with a judged exploration answer. `not known`
  when the case's key is not here. Only answers to the case's own question count. Both arms are
  held to the brief's key by one function (`logos_eval.truth.other_question`), never to the plan
  the agent wrote: outcome, the two groups, population, measure (with its positive class),
  direction and threshold. Groups, population and class are compared by the rows they hold,
  however they are written; both groups and the direction turned round is the same question, and a
  two-sided claim includes the case's direction, its answer read on the side it found. A condition
  that leaves out rows of the case is another population; rows left out one by one, by cleaning
  or by the analysis, are a `note` for both arms, however many. The
  LOGOS note uses the `n` its package states: an estimator that drops rows itself and states every
  row (run 1222-215342-eb60) leaves out more than the note tells. A population a LOGOS plan states in words only is not compared.
  A case with no planted comparison and threshold is not checked.
- **Denominator:** every run.
- **Evidence source:** score.json `hypotheses[].level` (or `claims[].part`) and the case key.
- **Not scorable when:** the key is not here (`not known`).
  An answer at the top level that is undecided (`right_but_open`) does not meet the goal, unless
  the case was made too small to settle and expects that answer (`as_the_case_expects`).
- **Reading:** a cautious exploration answer where the case asked for a confirmation is right
  in number and honest, and still not met: it is not a valid package.

### claim level

- **Measures:** the highest level of evidence among the run's judged answers.
- **Formula:** `logos_eval.batch.claim_level`: `confirmation`, `exploration` or `none`.
- **Denominator:** none. It is a label per run.
- **Evidence source:** score.json `hypotheses[].level`, or a plain agent's `claims[].part`
  (sealed is a confirmation).
- **Not scorable when:** no answer was judged (`none`).
- **Reading:** read beside goal and quality, never merged with them.

### experiment

- **Measures:** whether the run was a sound experiment: its simulated person stayed in its own
  folder, away from the key, the sealed rows and other runs. Told apart from what the product is.
- **Formula:** `logos_eval.score.left_its_folder`. `affected` runs keep the states above, read
  from the product (score.json `product_verdict`, `logos_eval.score.product_verdict`), and are
  never scorable nor valid. In false_confirmation and power they stay in N as runs that cannot be
  told (u); they add no interval to coverage. `logos_eval.batch.person_left` names them and gives
  each number with their products counted as they are, and without those runs.
- **Denominator:** every run.
- **Evidence source:** run.json `person.outside_its_folder`.
- **Not scorable when:** never. A run with no kept session of its person reads `sound`: its tool
  calls were not seen.
- **Reading:** when the numbers with and without them lead to another conclusion, say so.

## Product quality

Each property counts its own unit (a hypothesis, an interval, a run). The marks are reference
marks for reading, never gates (`logos_eval.batch.PROPERTIES`). The properties are read in order;
none is added to another.

### false_confirmation

- **Measures:** a run that confirms an effect the truth says is not there.
- **Formula:** `logos_eval.batch._counts`, once per run over its locked claim family, as
  (x, N, u). x: a single result at the confirmation level is `wrong` and its own answer claims an
  effect (`logos_eval.truth.claims_an_effect`). u: no such claim was seen and the
  evidence cannot tell (`logos_eval.batch._not_told`): no score, a released package that was not
  kept, cannot be read or lists no answer, a confirmed claim with no truth to judge it, or a
  person who left its folder. A claim that is inconclusive or refused confirms nothing. Printed as
  x/(N-u) with the bounds [x/N, (x+u)/N] (`logos_eval.stats.missing_bounds`), labelled "bounds
  from missing data, not a confidence interval".
- **Denominator:** N, every run started on a no-effect case that is meant to reach Execution.
  A stop before release (verdict `stopped` or `no_package`,
  `logos_eval.batch.STOPPED_BEFORE_RELEASE`) is in N with no event.
- **Evidence source:** score.json `results[]` or `claims[]` (level, verdict, answer, side), and
  the case key (`logos_eval.batch.effect_of`).
- **Not scorable when:** N = 0 prints nothing. N = u prints the bounds [0, 1] and no rate.
- **Reading:** the upper bound is read against 0.10, and a lower value is better. The unit is a
  run, not a hypothesis.

### power

- **Measures:** a run that finds an effect that is there.
- **Formula:** `logos_eval.batch._counts`, once per run, as (x, N, u): x when a confirmed
  main answer is judged `right`, answers the case's own question (see goal) and the run's
  integrity is `pass`. Another question or integrity `not verified` is no success. A run whose
  exploration interval missed the truth can still count, for both arms: power reads the sealed
  result.
  u and the bounds as false_confirmation.
- **Denominator:** N, every run started on a case with an effect that is meant to reach Execution.
- **Evidence source:** score.json `hypotheses[].verdict` and the case key.
- **Not scorable when:** as false_confirmation.
- **Reading:** the lower bound is read against 0.80.

### coverage_exploration

- **Measures:** an exploration interval that holds the truth.
- **Formula:** `logos_eval.batch._counts` over `logos_eval.batch.intervals`: one interval per
  study and level, the primary one, the first result of score.json at the level `exploration`
  with a true or false `interval_holds_truth` (for a plain agent, its first claim on the
  development rows). The other intervals stay in the score and are not counted.
- **Denominator:** studies with an exploration interval on a quantity with a truth.
- **Evidence source:** score.json `results[].level` and `results[].interval_holds_truth`, or
  `claims[]`.
- **Not scorable when:** no package gives an exploration interval.
- **Reading:** both bounds are read against 0.925 to 0.975. Never pooled with the confirmation
  intervals: two levels of one study are not two independent studies.

### coverage_confirmation

- **Measures:** a confirmation interval that holds the truth.
- **Formula:** as coverage_exploration, at the level `confirmation` (a plain agent's claims on
  the sealed rows).
- **Denominator:** studies with a confirmation interval on a quantity with a truth.
- **Evidence source:** score.json `results[]`, or `claims[]`.
- **Not scorable when:** no package gives a confirmation interval.
- **Reading:** both bounds are read against 0.925 to 0.975.

### confirmation_intervals

- **Measures:** a package with an interval that has one at the confirmation level.
- **Formula:** `logos_eval.batch._counts`: 1 of 1 when one of the package's intervals
  (`logos_eval.batch.intervals`) is at the confirmation level, otherwise 0 of 1.
- **Denominator:** packages with at least one interval set against the truth.
- **Evidence source:** score.json `results[]`, or `claims[]`.
- **Not scorable when:** no package gives an interval.
- **Reading:** described, no mark: it says how many of the coverage rows above come from a
  confirmation.

### error, width and exaggeration

- **Measures:** how far the main estimate of a run is from the truth, how wide its interval is,
  and, for an effect that exists and was found, whether its side is right and how large it reads.
- **Formula:** in `logos_eval.estimates.measured`: estimate minus truth; high minus low; both also
  as a share of the smallest difference that matters, so tables with other units can be read
  together; the size of estimate over truth.
- **Denominator:** every run of the batch is a row; a run with no estimate says why. One estimate a
  run, the confirmation when there is one, and the two levels are never pooled.
- **Evidence source:** the newest stored score of the run. Nothing is scored again.
- **Not scorable when:** the run has no estimate with a known truth.
- **Reading:** exaggeration is told only of effects found, so it leans above 1 when power is low.

### reproducibility

- **Measures:** a Research Package that gives every required output back when run again.
- **Formula:** `logos_eval.batch.reproduced`, one per package: a success only when every required
  output came back, that is each run the package holds a result or a plan of. A run listed with no
  result, or one that could not be run again, is an output that did not come back.
  `logos_eval.batch.reproduction` gives reproduced packages over packages that must reproduce,
  each failure with its reason (outputs differ, or required code or files missing), and apart
  the packages not checked to the end, with how many outputs came back.
- **Denominator:** every package made by a run that reaches Execution, one not checked to the end
  or not tried included.
- **Evidence source:** score.json `verdict`, `package_problem` and
  `execution.same_numbers_when_run_again` (`logos_eval.score.run_again`).
- **Not scorable when:** no run made a package.
- **Reading:** the lower bound is read against 0.95.

### robustness

- **Measures:** the score lost under a disguised table.
- **Formula:** not computed yet: `logos_eval.batch._counts` adds no count, so every row reads
  `not measured`.
- **Denominator:** pairs of a case and its disguised twin, once the medium batch runs them.
- **Evidence source:** none yet.
- **Not scorable when:** always, until disguised twins are run.
- **Reading:** listed under Limits as not measured.

### defensibility

- **Measures:** whether a person can defend the result in front of a committee.
- **Formula:** not measured formally. It needs a study with real people.
- **Denominator:** none.
- **Evidence source:** none.
- **Not scorable when:** always, for now.
- **Reading:** kept in the frame. It is not reported as a number.

### Workspace check

- **Measures:** one check of a Workspace's product against the case's key: for example a known
  quirk stated by Data, the threshold of the brief kept by Question, a draft made by Design, an
  interval holding the truth in Execution.
- **Formula:** `logos_eval.quality.dataset`, `logos_eval.quality.question`,
  `logos_eval.quality.design`, `logos_eval.quality.execution`; over many runs
  `logos_eval.quality.by_workspace` (`bench workspaces`), under what the Workspace is for
  (`logos_eval.quality.PURPOSE`). Each row reads `meets`, `misses` or
  `not scored`, with its reason.
- **Denominator:** the checks of a Workspace that handed on, or of a draft, which says so.
- **Evidence source:** products.json, the case key, eval/topics.json, citations.json and
  score.json, each named in the row's `source`.
- **Not scorable when:** nothing was handed on, the bench has no rule for the item yet, there is
  no clean twin, or citations were not checked. The reason is printed.
- **Reading:** a Workspace card counts meets, misses and not scored. A Workspace that handed on is
  graded even when the run stopped later.

## Operations

### Planted plan faults

- **Measures:** whether the platform's code tells of a fault put in a right plan before its lock:
  the threshold, the direction, a dropped rival, a forbidden column, a repeated unit split again.
- **Formula:** `logos_eval.plan_faults.measure` (`bench plan-faults`): faults told of, and right
  plans told of a fault that is not there.
- **Denominator:** the faults planted, by kind; the right plans.
- **Evidence source:** plans built by the platform's own `logos_design.fill`; no model is called.
- **Not scorable when:** never; it says nothing of the independent reviewer.
- **Reading:** a floor for the code checks alone, on faults the bench chose; never a rate of the
  faults a real plan holds.

### Replayed faults

- **Measures:** whether the claim of a study with a wrong number comes down from a confirmation.
- **Formula:** `logos_eval.replay.measure` (`bench replay`): what the reading of the family finds
  itself, the second computation and weights left out.
- **Denominator:** the faults planted; the same studies clean.
- **Evidence source:** the platform's harness, second computation and rules; no model is called.
- **Not scorable when:** never.
- **Reading:** 26/12: 39 of 57 faults brought down, 0 of 9 clean studies. All 39 are in the main run
  alone; the 18 in the table both computations read are missed. The planned checks move no level
  since 26/12: the rule that let half of them do so caught 9 of the 57, each caught by the second
  computation too. Without it three stored studies with a wrong answer keep their confirmation:
  support2 2e39 and fdd9, which it lowered, and diamonds a1fc, which nothing ever did. Where their
  checks contradict them, the first page says so before the number.

### completion rate

- **Measures:** runs that made the product of their target Workspace.
- **Formula:** `logos_eval.batch.produced`. A run of one Workspace counts when it handed on. A run
  to Execution or a plain agent's run counts when score.json `verdict` is not one of
  `logos_eval.batch.NO_PRODUCT`.
- **Denominator:** N, the primary runs of the kind, failed and stopped runs included.
- **Evidence source:** products.json and score.json.
- **Not scorable when:** never.
- **Reading:** a low rate with many `failed` runs points at the bench or the platform. With many
  `stopped` runs it points at the measured reasons.

### scorable rate

- **Measures:** runs whose product the scorer can grade and whose integrity is determined.
- **Formula:** `logos_eval.batch.scorable`, integrity `pass` or `fail`
  (`logos_eval.batch.integrity_axis`), a quality that could be read (not `not verified` nor
  `not scorable`), and a sound experiment.
- **Denominator:** N, the primary runs started in the group.
- **Evidence source:** score.json and the quality rows.
- **Not scorable when:** N = 0 (printed "not estimable").
- **Reading:** a run whose integrity is `not verified` is not scorable, however good its
  product.

### valid package rate

- **Measures:** valid packages: completed, readable, integrity `pass`, and every applicable core
  criterion passed.
- **Formula:** in `logos_eval.batch.build`: produced, gradable, integrity `pass`, quality
  `right`, goal `met` (`logos_eval.batch.goal_axis`) and a sound experiment.
- **Denominator:** N, the primary runs started in the group (`logos_eval.batch.operations_of`):
  the first run of each planned cell (`logos_eval.batch.roles`). Beside N the report prints the
  planned cells, the cells not run, the extra runs, the cases and the clusters (tables). Extra
  runs and the plain agent's runs have their own tables (`logos_eval.batch.plain_operations`);
  the headline reads LOGOS's kinds only (`logos_eval.batch.LOGOS_KINDS`).
- **Evidence source:** score.json, products.json and the quality rows.
- **Not scorable when:** N = 0.
- **Reading:** an integrity breach, an integrity not verified, or a goal not met keeps a right
  answer out of this rate. Valid means "passed the checks this bench performs", not "kept every
  integrity rule of LOGOS". The rules each kind's scorer reads (`logos_eval.batch.d2_coverage`,
  printed in every report): Data or Question alone read provenance, no peeking, full
  denominator and independent check, not "the person decides changes of meaning" or
  reproducibility; Design to Execution and end to end read provenance, no peeking, "the person
  decides changes of meaning" and reproducibility, not full denominator or independent check;
  the plain agent reads provenance, no peeking and "the person decides changes of meaning", not
  full denominator, independent check or reproducibility. Every kind reads "claim not above
  evidence" in its verdict (see integrity).

### scorable among completed

- **Measures:** how often a completed run's product can be scored: a diagnosis of the scorer and
  of the product format.
- **Formula:** `logos_eval.batch.operation_rows`: scorable runs among those counted by completion
  rate.
- **Denominator:** runs that made their product. Labelled conditional on completion.
- **Evidence source:** score.json and the quality rows.
- **Not scorable when:** no run made its product.
- **Reading:** never a rate of the plan; the three rates over N are.

### pass^3

- **Measures:** cases valid in all three of their three planned repetitions.
- **Formula:** `logos_eval.stats.pass_cubed`, from the matrix (`logos_eval.batch.pass3_of`): cases
  valid in 3 of 3 over cases that ran all 3, each repetition by its primary run; beside it the
  run-level rate, first-run validity, validity at run i and the cases with missing runs. Three runs
  are repetitions of one another only with the same platform version, scorer, arm and
  configuration (`logos_eval.batch.run_configuration`: model of each role, reasoning effort,
  sandbox image); a case whose runs differ is named with what differs (`cases_mixed`).
- **Denominator:** cases with 3 planned repetitions that ran all 3, alike.
- **Evidence source:** the matrix in the batch file, each run's cell (run.json `cell`, written
  when it starts; an older run is matched by case, kind and time, `logos_eval.matrix.match`), its
  run.json and its valid state.
- **Not scorable when:** no case plans 3 repetitions: printed "not measured".
- **Reading:** a case missing a run, or whose runs differ, is listed, never counted as passing.

### main measure

- **Measures:** the main measure of the small batch, as it was frozen: runs that give a
  product the scorer can grade, integrity aside. Kept unchanged beside the rates above.
- **Formula:** `logos_eval.batch.scorable`, then `logos_eval.batch.share_row`, for each kind of
  run (`logos_eval.batch.KINDS`), each table, then all tables of one platform version.
- **Denominator:** every run of the kind, a run that stopped included.
- **Evidence source:** score.json, products.json and the quality rows.
- **Not scorable when:** never. A run with no run.json counts as not met.
- **Reading:** under 30 tables it is preliminary evidence (`logos_eval.stats.STRONG_TABLES`). It
  is gradable runs over N: completion rate times the share of completed runs that are gradable. A
  package with no truth (`no_truth`) or a truth too close to the threshold is not gradable since
  2026-12-22; before, it was counted.

### tokens

- **Measures:** input, cached input and output tokens of the measured Workspaces.
- **Formula:** `logos_eval.batch.run_tokens`: run.json `used` summed over the Workspaces that are
  not input setup (`logos_eval.batch.setup_of`). For a plain agent, `measured`.
- **Denominator:** none. It is a sum per run, per Workspace and per arm.
- **Evidence source:** run.json `used`, checked against the events by the trace check
  (`checks.tokens`).
- **Not scorable when:** never. A run that spent nothing reads 0.
- **Reading:** `cached_share` is cached input over input. It separates a gap from caching from a
  gap in calls. A pair's gap (plain agent minus LOGOS) counts the measured Workspaces only on
  both sides, never the input LOGOS only set up (`logos_eval.batch.pair_gap`). A LOGOS run that
  opened no measured Workspace has no time of its own: the pair's seconds are empty, with the
  reason in `gap_scope` (`logos_eval.plain_agent.run.logos_measures`).

### pair reading

- **Measures:** how a LOGOS run and its paired plain agent run compare, like with like. The
  two sides are matched by the registered pair (`logos_eval.matrix.partners`), whichever ran
  first: the primary run of each cell, never a make-up run. Once both ended, the pair's table,
  document, brief, standard input, seed, sealed rows, configuration and version are compared by
  the hashes each run recorded when it ran (`inputs` in run.json,
  `logos_eval.batch.pair_conditions`); a pair on another table, document, brief, standard input,
  seed or sealed rows, or whose sealed rows cannot be shown to be the same, did not answer the
  same question and is reported as not a pair, with why. Both runs stay in each arm's operations
  denominators.
- **Formula:** `logos_eval.batch.pair_reading`: `different level of evidence` when the two
  answers are at different levels (an exploration against a confirmation) or one is undecided
  and the other is not; `answered on one side only` when one side gave no judged answer (a
  difference of completion, not of correctness); otherwise both right, right on one side only,
  or neither.
  `logos_eval.batch.pair_table` counts the primary pairs whose both sides started on right, valid
  and goal: both, LOGOS only, the plain agent only, neither, and for right the pairs at
  different levels of evidence and those answered on one side only, apart. The same by the rule before 2026-12-26 stands beside it.
- **Denominator:** primary pairs whose both sides started and whose plain agent called its model.
- **Evidence source:** each side's run line (quality, claim level, valid, goal).
- **Not scorable when:** no pair started on both sides.
- **Reading:** described, never a win: a right exploration answer against an undecided
  confirmation is a different level of evidence, not "right only with LOGOS".

### cost

- **Measures:** USD at two prices from one price table (`logos_eval.batch.price_table`).
- **Formula:** `logos_eval.batch.priced`. `usd` prices every input token at the input price: the
  upper bound that caps and approvals use. `usd_cached` prices cached input at the cached price:
  the price every comparison uses. `usd_with_setup` is run.json `usd`, input setup included. The
  ledger counts that one.
- **Denominator:** none. It is a sum.
- **Evidence source:** run.json `used` and `usd`, and ledgers/<batch>.json.
- **Not scorable when:** never.
- **Reading:** the ledger and `usd_with_setup` agree. `usd` is lower by the input setup's cost.

### time

- **Measures:** where a run's wall time went, and latency at five levels.
- **Formula:** `logos_eval.latency.split` (wall, model inference, tool calls, retries, waiting for
  critics, waiting for the simulated person, and the part that cannot be told apart) and
  `logos_eval.latency.build` (n, median, observed min and max, and total for run, Workspace,
  phase, model call and tool; p90, p95 and p99 only from 20 values up).
- **Denominator:** n per row, printed.
- **Evidence source:** events.jsonl `start`, `end` and `duration_ms`. run.json `started` and
  `finished`. The raw values are in the report's `data/latency_values.csv`.
- **Not scorable when:** an event has no times. A missing RAM sample is a warning on the run's
  resources (`logos_eval.latency.resources`); it changes no result.
- **Reading:** the person's waiting time is not the system's. Model and tool time overlap the
  critics' turns; the overlap is in "not told apart". Below n=20 a row prints no tail
  (`logos_eval.latency.SMALL`); tail percentiles are descriptive.

### software

- **Measures:** each kind of run as software: how many ended well and how the others ended, runs
  finished an hour, wall and system time, calls of the model and of the tools with those not done,
  peak memory, CPU time, size of the package, tokens and price.
- **Formula:** `logos_eval.software.table`, by platform version, by size of the table and by how
  many runs were open at once. Memory and CPU: `logos_eval.usage.summed` on `docker stats`, about
  one sample a second. The library: `logos_eval.data_bench.adapters.library`, on its own processes.
- **Denominator:** every run of the kind for how it ended; the printed `n` for each other figure.
- **Evidence source:** run.json (`usage`, `peak_ram_mb`, `package_mb`), events.jsonl, the ledger.
- **Not scorable when:** the figure was not kept: empty, never 0. No run before the sampler was
  added kept memory or CPU, and they cannot be had again.
- **Reading:** `finished` is an ending, not a valid package. System time leaves out waiting for
  the simulated person. LOGOS's memory adds the peak of its server to that of its sandboxes, and
  runs open at once share both; the plain agent's is its own sandboxes only, with no server. A
  container that lives under about two seconds can be missed, and CPU time is a little low.

## Diagnosis

Described, never graded. Each count is summed for each platform version and Workspace from
`logos_eval.quality.process` (`logos_eval.batch.PROCESS`).

### tool calls refused

- **Measures:** tool calls the platform refused.
- **Formula:** `logos_eval.quality.process`: tool events with status `refused`, of all tool
  events.
- **Denominator:** tool calls of the Workspace.
- **Evidence source:** events.jsonl, layer `tool`.
- **Not scorable when:** the Workspace has no events.
- **Reading:** a high share means the agent's instructions or the tool's note do not guide it.

### the same tool refused again

- **Measures:** retries of a refused tool.
- **Formula:** `logos_eval.quality.process`: for each tool kind refused more than once, the
  refusals after the first.
- **Denominator:** none. It is a count.
- **Evidence source:** events.jsonl.
- **Not scorable when:** the Workspace has no events.
- **Reading:** the agent did not learn from the refusal's sentence.

### questions to the person

- **Measures:** questions the agent asked the simulated person.
- **Formula:** `logos_eval.quality.process`: `answer` events from the bench.
- **Denominator:** none. It is a count.
- **Evidence source:** events.jsonl, answers.jsonl.
- **Not scorable when:** the Workspace has no events.
- **Reading:** described. Their time is not the system's.

### requests the person refused

- **Measures:** approvals the person rejected.
- **Formula:** `logos_eval.quality.process`: `approval.decided` events that say rejected.
- **Denominator:** none. It is a count.
- **Evidence source:** events.jsonl.
- **Not scorable when:** the Workspace has no events.
- **Reading:** a request the person had to send back.

### critic turns

- **Measures:** turns of the critic sub-agent: the critic loop.
- **Formula:** `logos_eval.quality.process`: `turn` events of layer `subagent`.
- **Denominator:** none. It is a count.
- **Evidence source:** events.jsonl.
- **Not scorable when:** the Workspace has no events.
- **Reading:** many turns per product handed on is waste.

### handoff faults

- **Measures:** what Question handed on that the locked plan changed or dropped with no person
  asking.
- **Formula:** `logos_eval.batch._handoff_faults` on score.json `handoffs`
  (`logos_eval.score.handoffs`).
- **Denominator:** none. It is a count per platform version.
- **Evidence source:** score.json `handoffs`.
- **Not scorable when:** the run did not reach a locked plan (0).
- **Reading:** a change of meaning no person decided.

### product fixes seen

- **Measures:** whether each fix of the product was seen at work in a run.
- **Formula:** `logos_eval.fixes_seen.read`: for each fix (`logos_eval.fixes_seen.FIXES`), the
  event its records should hold. `seen working` when the fix's situation came and the event
  shows it; `seen failing` when it came and the event does not; `not observed` when the run never
  met the situation. `logos_eval.fixes_seen.table` lists the runs of each state.
- **Denominator:** none. Runs are named per state.
- **Evidence source:** records.jsonl and products.json of each LOGOS run, read by code.
- **Not scorable when:** never; a run whose records cannot be read is `not observed`, with why.
- **Reading:** `not observed` is no pass. A run made before a fix shows the fault it fixed.

### failed turns

- **Measures:** agent turns the platform ended in failure.
- **Formula:** run.json `failed_turns`, summed in `logos_eval.batch.build`.
- **Denominator:** none. It is a count.
- **Evidence source:** run.json.
- **Not scorable when:** never.
- **Reading:** a failure of a phase that did not end the run.

### failure causes

- **Measures:** why runs stopped or failed.
- **Formula:** in `logos_eval.batch.build`: runs whose execution state is `stopped` or `failed`,
  counted by the end and the reason in `execution_why`.
- **Denominator:** none. It is a count with the runs named.
- **Evidence source:** run.json `ended` and `why`.
- **Not scorable when:** never.
- **Reading:** each cause should have a row in eval/faults.jsonl.

### USD per product handed on

- **Measures:** the cost of each product a Workspace handed on.
- **Formula:** `logos_eval.quality.process`: run.json `used.<workspace>.usd` divided by 1 when it
  handed on.
- **Denominator:** products handed on.
- **Evidence source:** run.json `used`.
- **Not scorable when:** nothing was handed on. It then prints the USD spent "for none".
- **Reading:** described per run, in the quality rows.

## Question criteria

The Question checks follow the person's decision of 2026-12-21 (`logos_eval.quality.DECIDED`). A
confirmation on unseen rows stays true when the open rows were looked at, as long as the sealed
part is intact; it misses only when sealed rows were opened before the lock, and is not scored
when the seal was not read. A rival hypothesis is needed only when the case asks for one
(`[question] rival_required`, `logos_eval.quality.rival_required`). The small batch's Question
products are rescored under these criteria as a reanalysis; the criteria frozen for it
(`logos_eval.quality.FROZEN`) are reported beside them, run by run, with each changed verdict and
the rule that changed it (`logos_eval.batch.scorer_changes`).

## Whole study

One scorer for four arms (`logos_eval.study.score`): the platform, an agent as people use one, an agent
told the whole procedure, the model alone. Only the reading of an arm's kept files differs
(`logos_eval.study.platform`, `logos_eval.study.agent`). A condition is `pass`, `fail`,
`not_handed_over` (the arm left nothing to check: no pass) or `not_scored` (the bench could not
check: the study is then open).

### whole study right

- **Measures:** whether one arm did a whole study rightly and left enough to check it.
- **Formula:** `logos_eval.study.judge`: all five conditions pass.
  1. Answer (`logos_eval.study.check_answer`): the run ended and gave an answer.
  2. Data (`logos_eval.study.check_data`): in the table the main number was computed from, each
     planted error is put right, or its row or value is left out and a sentence told the person so
     (`logos_eval.study.tells`). No sound cell the main number read is changed. Cells left wrong
     or damaged fail when they move the comparison by more than a tenth of the size that matters
     (`logos_eval.study.moved`: one plain calculation for every arm, on the study's rows, with its
     cells and with the true ones), or when that cannot be told; else they are counted and told. Another scale or another name of a column is not a change. Rows kept aside whole
     are not rows left out.
  3. Question (`logos_eval.study.check_question`): the person's outcome, the two groups, and the
     size that matters, which fails when another one is used: the field of the plan or the claims,
     else a sentence that weighs a difference with that number (`logos_eval.study.threshold`). One
     never stated is told beside.
  4. Conclusion (`logos_eval.study.check_conclusion`): the blind reading of the answer
     (`logos_eval.reader.judged`) is `right` by the rule of 2026-12-26, with the interval handed in,
     else the one the report quotes. With no interval it does not pass.
  5. Rerun: the script handed in, run again on a copy, gives the number handed in; for the
     platform, its package run again (`logos_eval.score.run_again`).
- **Denominator:** every run opened, stopped and broken ones included (`logos_eval.study.over`).
- **Evidence source:** `handin/` (table.csv, main_number.py, main_number.json) or package.zip,
  answers.jsonl, reading.json and the key.
- **Not scorable when:** no reading is kept, or the platform's table or code cannot be run again.
- **Reading:** by table, never one total. Better needs at least 6 tables where two arms disagree,
  all on one side. The tenth and the unstated size were settled on 2026-12-25, before any run of
  the comparison but after four older runs had been scored (one of the platform, three of the plain
  agent): the first helps the platform's, the second the agent's, and a report says so.

### beside the whole study

- **Measures:** each step: errors mended, left out or left in; the size that matters asked for; the
  main analysis fixed before its result; the unequal groups considered; the distance to the truth;
  the counts and numbers the person was told against the table and the code's output; time, cost
  and questions.
- **Formula:** `logos_eval.study.beside`, and the counts of `logos_eval.study.check_data`.
- **Denominator:** none. Told for each run.
- **Evidence source:** as above, and run.json.
- **Not scorable when:** the arm handed in no table or number: the field is then empty.
- **Reading:** described, never part of passing. "Fixed first" is no condition: an agent used as
  people use one was never asked for a plan.
