---
name: unit-of-observation
when: Before you describe the rows, propose a seal, or split the data; whenever a column repeats.
stages: data
phases: [intake, understand]
---

# What one row is

Say, in the data's own words, what a row is: a person, a visit, a person in one wave, a
transaction. The unit of observation decides how the rows depend on each other, and every
later test assumes it.

## How to find it

- Read the unit findings of the profile (`unit_candidate`, `key_candidate`,
  `repeated_configuration`) first: code measured which columns repeat and which other columns
  stay constant within each value. A repeated identifier with constant age and sex is a person
  seen several times.
- Read the documents and the catalogue description: they name the unit more often than the
  columns do. Quote them.
- A column that repeats but fixes nothing else (gender, region) is a grouping, not a unit.
- When two readings fit (a row is a visit, or a row is a patient with a visit column), write
  both and ask the researcher with the question tool. Do not choose by the share of repeats.

## What it changes

- Rows of one unit are not independent: a test that treats them as independent overstates its
  certainty. The intraclass correlation (`cluster_icc`) says how alike the rows of a unit are;
  near zero the dependence matters little, above about 0.1 it matters.
- Seal by group when units repeat: all rows of a unit stay on one side, or the confirmation part
  shares people with the exploration part (Kapoor and Narayanan 2023, leakage through
  non-independence).
- A unit that is a period of time (a month index) is order, not a group: seal by time.

Sources: Kapoor and Narayanan 2023, Patterns 4(9) "Leakage and the reproducibility crisis in
ML-based science"; Snijders and Bosker, Multilevel Analysis, ch. 3.
