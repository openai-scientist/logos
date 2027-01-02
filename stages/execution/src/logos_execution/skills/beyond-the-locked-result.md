---
name: beyond-the-locked-result
when: When the runs are in and you choose what to analyse beside the plan; when a result is surprising, fragile or inconclusive; when the researcher asks why a result came out as it did.
stages: execution
phases: [run, confirm, read]
---

# What is worth analysing beside the plan

The locked rule already says what was concluded. Your analyses say what the conclusion rests on.
Before you write code, finish this sentence: "if this comes out the other way, the reader should
believe ... instead". An analysis with no such sentence is decoration.

## Ask these of any result

- **What else would give this number?** A leak, a unit counted many times, a group that carries
  the whole effect, a shift between the development and the sealed rows, the choice of metric.
  Take the likeliest one first and build the check that would expose it.
- **Who does it hold for?** An average can hide a group where it reverses. Look where the
  consequence is largest, not through every column: each extra cut finds a pattern by chance.
- **How much does it lean on one choice?** One fold, one unit, one threshold, one feature. Leave
  it out and see. Leaving out a unit matters most when the units are few.
- **Is it large enough to act on?** Turn the estimate into what the user of the answer would
  see: extra cases found per hundred contacted, the error in the unit they measure in.

## When no model beats a constant prediction

Every run is scored beside a constant prediction: the mean of the outcome of the training rows,
predicted for every scoring row. It reads no column. A result's note says so when neither model
of a comparison is shown to beat it. Then the comparison is not a finding about which model is
better, and this comes before every other analysis.

Find the cause before anyone reads the difference. In this order, stop at the first that
explains it:

- **Do the rows and the outcome line up?** Count the outcome by fold and compare with the data
  stage's counts. A shifted or recoded outcome makes every model a guess.
- **Is it the split?** Score the same models on a split that ignores the plan's order or groups
  (an analysis, on the development rows). If they predict there and not on the planned split,
  the rows differ between training and scoring: say what differs. That is a finding about the
  data, and the planned split is still the one the question asked for.
- **Do the scoring rows lie outside what the training rows hold?** For each numeric column,
  compare its range in the training rows of a fold with its range in the scoring rows. A model
  that extrapolates gives confident wrong probabilities: a proper score (Brier, log loss) far
  worse than the constant's is its mark.
- **Does the outcome's share move across the folds?** A constant learned on earlier rows is then
  wrong too, and a model can score worse than it only by being miscalibrated in the same way.
- **Is there anything to learn?** Each column alone against the outcome, on the scoring rows.

Then tell the researcher, in this order: the models do not predict on these rows; what the cause
is, with its numbers; what that means for the question. The choice is theirs. They may take the
design back to Experimental Design, record a deviation, or report that the question could not be
answered on these rows and why. Do not draft a conclusion that reads the difference between the
models as support or as its absence: "not answered here, because the models do not predict" is
the honest reading.

## By the kind of question

- **Comparing methods or predicting.** Where do both models fail, and do they fail on the same
  rows? Is the predicted risk right, or only its order? At the threshold someone would use, what
  is gained and what is paid? Does a simple rule on one or two columns come close?
- **Comparing groups.** Are the groups alike in what else drives the outcome? Does the
  difference stay within levels of the strongest of those? Would a modest unmeasured cause
  explain it?
- **Forecasting.** Is the error steady over time, or does one period carry it? Does the last
  value repeated do as well?
- **Describing, exploring, clustering.** Does it look the same in two random halves of the units?

## Read your own results as strictly as the plan's

- Split and resample by unit (`units`, `interval`), never by row, when a unit has several rows.
- Choose on development rows and look on sealed rows. A cut chosen because it looked good on the
  rows it is reported on will look worse on the next ones.
- "No difference found" is not "no difference": give the interval and say what it excludes.
- Report the analysis that went against the conclusion first. Say how many you tried.
- Stop when one more analysis would not change what you would tell the researcher.
