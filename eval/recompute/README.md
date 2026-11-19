# Independent recomputation

`recompute.py` is the command line of `packages/recompute` (`logos_recompute`), which recomputes
every confirmatory estimate of a locked plan from the raw file and compares it with the published
evidence bundle. The package imports no other `logos_*` package (import-linter enforces it) and
shares no code with the pipeline. It reads pandas, numpy, statsmodels, scipy and the standard
library; the command puts the package's folder on the path, so it needs no install. The
Execution stage runs the same package on each main estimate before the post.

```text
uv run --with statsmodels --with pandas --with scipy python eval/recompute/recompute.py \
  --csv <file> --snapshot <dataset_snapshot.json> --plan <analysis_plan.json> \
  --lock <lock.json> --bundle <evidence_bundle.json> --out <report.json>
```

Exit 0 only when every program and every input check is `match`. The report holds aggregates
only: no row and no cell value.

## What a `match` proves

- The file is the one the snapshot names (sha256 and row count).
- The split of the file reproduces the lock's digest and the snapshot's part sizes.
- A second implementation of the filters, transforms, complete-case rule and estimator gives the
  published estimate, interval, p value, row count and smallest cell, within the stated
  tolerance (relative 1e-6; 1e-5 for a logistic fit, which stops at its optimiser's rule).
- So a logic error that the Replicator cannot see, because it reruns the same code, shows here.

## What it does not prove

- That the plan asks the right question, or that the data are valid.
- That the confidence interval method is the right one: the script uses the method it names
  (HC3 for a linear coefficient, or CR1 clustered by the repeated unit when the result names
  `se_method` `cluster_cr1`; Welch for a mean difference; Hanley and McNeil for a rank
  difference). A different published method shows as a `mismatch`.
- Anything about a program it cannot reproduce. That program is `unproven` and the exit is
  nonzero. Not covered: ordinal, multinomial, anova, kruskal, chi-square, Fisher, McNemar,
  survey designs, the `reverse` transform, cleaning steps other than missing codes, text
  normalisation and range checks, and programs that read another source or use a fallback.
  Forks, validation and negative controls are not recomputed.
- Permutation p values and diagnostics.

## Findings

The report lists the facts the objects do not state and the script had to assume: the missing
tokens of the file, how the split is drawn and digested, the rule that merges rare levels of a
categorical column (applied to the rows the release read: a release that logs a `rows` argument
read only the named parts of the split, never the confirmation part, and the script applies the
same rows with its own split code), the rule that reads a nominal or ordinal column of whole
numbers with a short range as a category, and the standard error variants. Each one is a traceability gap in the
objects, not a failure of the script.

## On a saved end-to-end run

The driver saves the objects as `<out>/objects/<schema>.json`, for example
`dataset.snapshot.v1.json`, `experiment_design.plan.v1.json`, `experiment_design.lock.v1.json`
and `execution.bundle.v1.json`. This command maps those names, runs `recompute.py` in a separate
process (`-I`, `--no-project`, only pandas, scipy and statsmodels) and writes
`<out>/recompute_report.json`:

```text
python -m logos_eval.e2e_recompute --out <out> --csv <file>
```

Then `python -m logos_eval.e2e_checks <out> <file>` reads the report into `proof.md`: pass when
`ok` is true, fail on any `mismatch`, unproven otherwise (also when the report is absent).
