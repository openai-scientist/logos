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

- They came with a wish and no question ("I want students to do better"): before you propose an
  aim or show any relation, ask the two things only they know with `ask_researcher`, both in one
  open question with no options: what they have seen themselves that made them wonder, with one
  case they remember; and what they could really do or change next, and what they would give up for
  it. Leave out what they already told you. "Nothing yet" is an answer: go on from the table.
- What they tell is the aim: say it back in a sentence and go on, without a card to approve it.
  Keep each direction they name open; choosing among them belongs to the next stage, which reads
  their words. What they have seen is their guess, not a finding: it chooses what to look at.
- A target named in the documents ("the output variable", "y", "result", "status at the end") is
  the first candidate, quoted.
- Say which outcome you take and why. Ask only when two fit the goal; the others and "no outcome
  yet, I want to explore" are the other options.
- Never choose the outcome by which column the others relate to most strongly: that picks the
  question after seeing the answer, and every later p value is wrong (Gelman and Loken 2013).
  Choose from the purpose and the documents, before any look at associations.
- With no outcome, say so (`data_declare_outcome`) and go on: describe and find
  structure. The next stage may name an outcome then.

Sources: Leek and Peng 2015, "What is the question?", Science 347(6228); Gelman and Loken 2013,
"The garden of forking paths"; Shmueli 2010, "To explain or to predict?", Statistical Science
25(3).
