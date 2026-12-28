---
name: own-methods
when: When the Design agent needs a model, a transformation or an estimator outside the methods menu.
stages: design
phases: analysis,dry_run
---

# Methods outside the menu

Declare the method with `design_own_method`. Explain what it learns, why the current data and
hypothesis need it, and which computation or finding supports the choice. For method comparisons,
refer to it as `own:<id>` in the arms. Compare transformations with `own_step:none`.

Start the run function from `design_read_run_function` and implement the factory in `OWN`.
The factory takes the fold's seed and returns a fresh, unfitted sklearn estimator or transformer.
A transformer belongs in its named Pipeline step. Use `random_state=seed` wherever the method
uses randomness. Keep tuning and every learned transformation inside the training fold.

Work only with the named features the harness passes in. The harness reads rows and the scorer
reads predictions. The run function does neither. Run the twin check and fix any reported
mismatch within the allotted dry-run attempts. The researcher records a reason if they confirm
the method, subject to the other claim-ceiling rules.

## An estimator, for a comparison of groups or a description

The menu's methods are defaults. When they do not fit (rows of one day or one place alike, a
matched design, weights), declare kind `estimator` with its `code`:

```python
import numpy as np
import statsmodels.api as sm

def estimate(rows, y, group, adjust_for):
    X = np.column_stack([group, np.ones(len(y))])
    days = rows["day"].to_numpy()
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": days})
    return fit.params[0], fit.bse[0], len(np.unique(days)) - 1
```

Name in `columns` what it reads beside the columns held equal. It estimates the plan's difference
of means or shares. Read `calibration` after the dry run: `missed` near 5% means the interval
errs as often as it should, `rows_alike` says it with neighbouring rows alike, and
`planted_recovered` near 1 means it measures the planned quantity. First look at how the groups
were set: a draw for each row makes neighbours alike harmless, and the platform's own method
then passes the same rehearsal, so no estimator is needed.

## Other ways beside the main one

One method is one set of assumptions. With `beside=true` an estimator is run next to the main
one, in the dry run and on the sealed rows, and read by the same rule: the report then says
whether the conclusion rests on the choice. A useful one can disagree: it assumes something else
about the shape of a covariate, the overlap of the groups, the tails of the outcome or how rows
depend on each other. For an adjusted comparison, matching on the covariates, weighting by the
chance of being in a group, a forest for the covariates with residuals compared, or a trimmed
sample are other schools' answers. The same regression with one more term seldom teaches much.

The rehearsal gives each `missed` and `half_width` with no difference in the rows; where columns are
held equal, `groups_differ` says whether the way really holds them equal. `finer_pattern` appears
when the groups go up and down with a held column more often than its curve can: compare rows alike
on it in narrow steps. `own_spread` keeps the spread of these rows where it goes with an amount. Among the ways that miss
about 5% in every case and recover a planted difference, the narrower one says more: let it lead,
unless how the data came about speaks for another, and write why. This choice is made before any
result, so it is no search for a favourable number.
