---
name: exploring-and-mining
when: In the exploration phase, before running a clustering, a dimension reduction, a subgroup search, association rules or any search for patterns, and before recording a pattern.
stages: data
phases: [explore]
---

# Exploring without fooling yourself

Exploration finds hypotheses, not results. Every pattern written from it is labelled
exploratory, with the number of runs and looks it took.

## The basic looks, for every dataset

- Each column alone: its shape, its tails, its common values.
- Missing values: which columns are empty together, and whether emptiness follows a group.
- Pairs of columns that are not the outcome: rank correlation, cross tables, mutual information.
- Over time, when a time column exists: trend, seasonality, breaks.
- By group or unit, when rows repeat a unit: between-unit and within-unit variation differ.

## Looking at an outcome

Ask the researcher what they expect first (`data_outcome_chart` requires it). Stratify a
relation by the obvious third variables: a relation can reverse inside every group (Simpson's
paradox). Every look is counted in the record; that count is the denominator of later p values.

## Mining, with what each method needs

- Clustering (k-means, hierarchical, mixtures): scale the columns first, report the stability of
  each cluster under resampling (mean Jaccard of the bootstrap clusters, Hennig 2007), and
  compare with data that has no structure (the gap statistic). A cluster that does not survive
  resampling is not reported as a group.
- Dimension reduction (PCA and kin): report the share of variance each component explains; do
  not name a component as if it were a real thing.
- Subgroup search: a minimum group size, and a correction over every subgroup tried, not only
  the ones shown.
- Association rules: support, confidence and lift, with a correction over the rules tested; a
  high lift on a handful of rows is noise.
- A model fitted to find which columns matter: its importances are a ranking for questions, not
  causes.

## Recording

Run the analysis in the sandbox, then record what it found with `data_add_pattern` (its run, its
columns, the rows it holds, and the question it raises, ending with '?'). When the run printed p
values, `data_correct` corrects them over every test the record counts since the seal. Write the
pattern as an open question, never as a finding of fact.

Sources: Tukey 1977, Exploratory Data Analysis; Hennig 2007, "Cluster-wise assessment of
cluster stability", Computational Statistics and Data Analysis 52(1); Tibshirani, Walther and
Hastie 2001, "Estimating the number of clusters via the gap statistic", JRSS B 63(2); Benjamini
and Hochberg 1995, JRSS B 57(1); Herrera et al. 2011, "An overview on subgroup discovery",
Knowledge and Information Systems 29(3).
