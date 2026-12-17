---
name: exploring-and-mining
when: In the exploration phase, before choosing a mining method (groups, dimensions, rules, subgroups or one you write), and before reading or recording a pattern.
stages: data
phases: [explore]
---

# Choosing a mining method, and reading what it says

Code computes and checks every method; what it cannot choose is which question a method
answers, which assumptions hold here, and what a result means. Exploration gives hypotheses,
never results: each pattern is labelled exploratory with the runs and looks it took.

## Which method answers which question

- "Are there kinds of rows?" Groups (`data_mine clusters`). K-means assumes round groups of
  similar size on scaled columns; elongated or nested groups need another method you write
  (a mixture model, density-based clustering) and check with `data_check_pattern`.
- "Do the measured columns move together?" Dimensions (`data_mine components`). It needs
  roughly linear relations; read the loadings, never name a component as a thing.
- "Which levels go together?" Rules (`data_mine rules`). For categorical columns; a numeric
  column enters in quantile bins, which hide its shape.
- "Where does the outcome differ?" Subgroups (`data_mine_subgroups`), only after the seal; every
  group tried counts as a look.
- Anything else (a change over time, an interaction, a ranking of what predicts): write it and
  check it with `data_check_pattern`.

## What the sandbox holds for the methods you write

- Groups of any shape, with rows that belong to none: `sklearn.cluster.HDBSCAN`; its noise
  label is a result, not a failure.
- Groups on numeric and categorical columns together: `kmodes.kprototypes.KPrototypes`, or a
  distance that takes both (`gower.gower_matrix(frame.astype(object), cat_features=mask)`, where
  `mask` holds one True or False per column, True for a categorical one: it does not read pandas'
  string columns) passed to a clustering that reads a distance, such as
  `HDBSCAN(metric="precomputed")`.
  Scaling a code as a number is no answer.
- Levels that go together on many columns: `mlxtend.frequent_patterns.fpgrowth` then
  `association_rules`; report support, confidence and lift, and how many rules were mined.
- What a column adds given the others: `sklearn.inspection.permutation_importance` on held-out
  rows.

The sandbox has a memory and CPU budget: on a large table, run on a sample first and say so.

Do not run every method on every table. Choose from the question and the columns; one method
that answers the question beats four that might.

## Choosing the null for data_check_pattern

The null must remove exactly what the claim says is there:

- A relation between columns (correlation, rule, co-occurrence): `shuffle_columns`, which keeps
  each column and breaks every relation.
- Groups of rows: `gaussian`, one cloud with the same covariance. Shuffled columns keep each
  column's own modes, so they still look grouped and hide real groups.
- A difference in the outcome: `data_mine_subgroups` corrects it for the groups it tried; what
  `data_check_pattern` runs never sees the outcome. Your own code does, once
  `data_load_outcome` has put the exploration rows with their outcome in the sandbox.

## Reading the result

- `null_p` above about 0.05: no evidence of structure. Say so; no structure is a result.
- Stability (share of resamples beyond the null bar, or a cluster's Jaccard) under about 0.6:
  the pattern depends on which rows happened to be drawn. Do not record it as a group.
- A large lift or a strong subgroup on few rows is fragile; read its row count first.
- Many methods tried on one table: later p values pay for all of them. The record counts the
  looks; say how many you tried.

## What carries the outcome, taken together

A screen looks at one or two columns at a time: it shows the loudest group and hides the rest.
Before choosing what to hand on, fit one model with every column known at the time of the
question (leave out identifiers, what is measured after the outcome, and the columns the record
forbids), on `clean_exploration.csv`:

- Score it out of fold against the baseline you settled, with its spread. A model that does not
  beat the baseline says the columns carry little: that is the result.
- Read what each column adds given the others (permutation on the held-out folds, or a fit with
  and without it), not its rank alone: two columns that tell the same thing share the credit.
- Compare a linear fit with a flexible one. A gap says a curve or columns acting together: find
  which, and write it as a ratio, a product or a threshold a person can check.

Record what the model shows as a pattern of its own, on the columns that carry the outcome given the
others, with the run and what each adds: the next stage starts from it, so a column left out here is
a question no one asks, and a column that adds about nothing, listed here, is a false lead: say in
the description that it adds nothing. Then hand on the differences that matter for the question,
each with its own test. Three leads that hold say more than the top line of a screen, and more than
ten untested.

## Trying to break a pattern about the outcome

A subgroup that stands out is where the work starts. Before you record it, ask what else would
give the same numbers, choose the explanation that fits this data best, and test that one:

- Another column carries it: compare within its levels, or fit a model with and without it.
- The order or the period of the rows carries it: look within periods, not across them.
- The cut made it: look at the shape over the whole range, not at one bin.
- A few rows or one group carry it: leave them out and look again.

Run it with your own code on `clean_exploration.csv`, the rows after your approved steps
(`exploration.csv` holds them as uploaded). Report the size of the difference before and after with its interval, not only a
p value. Then write what came out in `challenge` and what is left of the pattern in `stands`. When the
test opens a question (the gap differs between groups, the two explanations never overlap), run
the test that question asks for. A pattern that fell is worth as much to the next stage as one that held. Running the same computation again is
no test.

## Recording

`data_add_pattern` with the run, the columns, the rows and the question it raises (ending with
'?'). It goes to the next stage as a candidate question, never as a finding of fact. Then judge
each pattern with `data_assess_pattern`: `relevant`, `not_relevant`, `unstable`, `duplicate` (of
which), `rejected` or `opportunity` (a direction the data opens for research), each with its
reason and evidence. A pattern left `pending` goes on as one no one judged.

Sources: Hennig 2007, Computational Statistics and Data Analysis 52(1); Liu et al. 2008,
"Statistical significance of clustering for high-dimension, low-sample size data", JASA
103(483); Horn 1965, Psychometrika 30(2); Benjamini and Hochberg 1995, JRSS B 57(1); Lavrač et
al. 2004, "Subgroup discovery with CN2-SD", JMLR 5.
