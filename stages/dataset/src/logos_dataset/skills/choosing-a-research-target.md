---
name: choosing-a-research-target
when: When the researcher has not said what they want to learn, when no column is documented as the outcome, or when deciding whether the study needs an outcome at all.
stages: data
phases: [understand, explore]
---

# What the study aims at

Many people open a dataset before they know their question. That is normal, and the data work
does not wait for it: understanding, surveying, diagnosing and cleaning need no outcome. Help the
researcher find the aim; never make them name an outcome to go on.

## Kinds of aim

- Describe: how much, how often, how it is spread (a prevalence, a profile of the rows). No
  outcome; the unit and the population matter most.
- Compare groups: does a measure differ between groups the researcher already has in mind. The
  measure is the outcome, the grouping the exposure.
- Predict: what will happen to a new case, from what is known at the moment of deciding. Needs an
  outcome and a decision time; a seal protects the test.
- Explain: does one thing change another. Needs an outcome, an exposure and the causes of both;
  observational data alone rarely settles it.
- Find structure: are there kinds of rows (groups, profiles, rules). No outcome; the result is a
  hypothesis for later work.

## How to help choose

- Read the documents first: a target named there ("the output variable", "y", "result",
  "status at the end") is the first candidate, quoted.
- Ask in plain words, on a card with options: the candidate columns the documents or the
  researcher's words point to, "no outcome yet, I want to explore", and Other. Never ask for a
  statistical classification.
- Never choose the outcome by which column the others relate to most strongly: that picks the
  question after seeing the answer, and every later p value is wrong (Gelman and Loken 2013).
  Choose from the purpose and the documents, before any look at associations.
- With no outcome, declare it (`data_declare_no_outcome`) and go on: describe and find
  structure. An outcome declared later turns every earlier run on that column into a look,
  and the claim drops to exploration. Say so when it happens.

## What the choice changes

- With an outcome: seal the confirmation rows before looking at it when the aim is to predict
  or to test; looks at the outcome are counted.
- With none: no seal is needed; the patterns found are hypotheses for the next stage, which may
  name an outcome then.

Sources: Leek and Peng 2015, "What is the question?", Science 347(6228); Gelman and Loken 2013,
"The garden of forking paths"; Shmueli 2010, "To explain or to predict?", Statistical Science
25(3).
