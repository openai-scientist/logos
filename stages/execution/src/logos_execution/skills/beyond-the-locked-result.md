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
