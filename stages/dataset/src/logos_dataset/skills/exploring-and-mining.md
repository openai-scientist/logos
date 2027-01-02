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
  (a mixture model, density-based clustering) and check with `data_mine code`.
- "Do the measured columns move together?" Dimensions (`data_mine components`). It needs
  roughly linear relations; read the loadings, never name a component as a thing.
- "Which levels go together?" Rules (`data_mine rules`). For categorical columns; a numeric
  column enters in quantile bins, which hide its shape.
- "Where does the outcome differ?" Subgroups (`data_look_at_outcome`); every group tried
  counts as a look.
- Anything else (a change over time, an interaction, a ranking of what predicts): write it and
  check it with `data_mine code`.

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

## Look wide first, then deep

Start from several directions that could each surprise you, and compute them in one script: they
do not wait for each other, and a run takes seconds where a turn of yours takes longer. Which ones
is yours to judge from this table and what the documents say of how it was made. For instance:

- what carries the outcome, straight against flexible, and which columns act together;
- whether a relation turns around or changes size between groups, sizes, places or periods;
- what moves along the order of the file, or jumps at one point of it;
- kinds of rows nobody named, and rows that fit no kind;
- which columns tell the same story, and which one breaks from it;
- what the missing and the odd values go with: how the record was made is a finding too;
- the spread and the extremes, where the average hides them;
- what the field would expect here and these rows do not show.

Print one line for each: its size with an interval, on how many rows. Most say little: name them as
looked at and leave them. Go deep on what is large, unexpected or bears on the purpose, with the
method that fits it, the menu's or your own, and try to break it. The width costs one thing: every
comparison counts, so correct over all you tried, not over those you kept.

## Choosing the null for your own code

The null must remove exactly what the claim says is there:

- A relation between columns (correlation, rule, co-occurrence): `shuffle_columns`, which keeps
  each column and breaks every relation.
- Groups of rows, in numbers that each look like a bell: `gaussian`, one cloud with the same
  covariance. A skewed, bounded or two-level column beats that cloud with no group behind it: use
  `shuffle_columns` there, or the menu's `clusters`, whose cloud holds the table's own columns.
- A difference in the outcome: the subgroups are corrected for the groups tried; what
  `data_mine` runs never sees the outcome. Your own code does, once
  `data_load_outcome` has put the exploration rows with their outcome in the sandbox.

## Reading the result

- `null_p` above about 0.05: no evidence of structure. Say so; no structure is a result.
- Stability (share of resamples beyond the null bar, or a cluster's Jaccard): how little the
  pattern depends on which rows happened to be drawn. Record the pattern with its stability; a low
  one is said beside it, and nothing rests on it alone.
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
each with its own test. Leads of different kinds that held against a test say more than the top line
of a screen, and more than one lead told several ways.

## Trying to break a pattern about the outcome

A subgroup that stands out is where the work starts. Before you record it, ask what else would
give the same numbers, choose the explanation that fits this data best, and test that one:

- Another column carries it: compare within its levels, or fit a model with and without it.
- The order or the period of the rows carries it: look within periods, not across them.
- The cut made it: look at the shape over the whole range, not at one bin.
- A few rows or one group carry it: leave them out and look again.

Run it with your own code on `clean_exploration.csv`. Report the size of the difference before and after
with its interval, not only a p value. Then write what came out in `challenge` and what is left
of the pattern in `stands`. When the test opens a question (the gap differs between groups, the
two explanations never overlap), run the test that question asks for. A pattern that fell is
worth as much to the next stage as one that held. Running the same computation again is no test.

## Recording

A pattern (`data_pattern`) goes to the next stage as a candidate question, never as a finding of
fact; one left `pending` goes on as one no one judged.

Sources: Hennig 2007, Computational Statistics and Data Analysis 52(1); Liu et al. 2008,
"Statistical significance of clustering for high-dimension, low-sample size data", JASA
103(483); Horn 1965, Psychometrika 30(2); Benjamini and Hochberg 1995, JRSS B 57(1); Lavrač et
al. 2004, "Subgroup discovery with CN2-SD", JMLR 5.
