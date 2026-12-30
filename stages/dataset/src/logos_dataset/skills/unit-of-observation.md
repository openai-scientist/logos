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
  `repeated_configuration`): code measured which columns repeat and which other columns
  stay constant within each value. A repeated identifier with constant age and sex is a person
  seen several times.
- Read the documents and the catalogue description: they name the unit more often than the
  columns do. Quote them.
- A column that repeats but fixes nothing else (gender, region) is a grouping, not a unit.
- When two readings fit (a row is a visit, or a row is a patient with a visit column), write
  both and say which one you take and why. The share of repeats is no reason.

## What it changes

- Rows of one unit are not independent: a test that treats them as independent overstates its
  certainty. The intraclass correlation (`cluster_icc`) says how alike the rows of a unit are;
  what it costs depends on the size of the units too. With m rows a unit the variance of a mean
  is 1 + (m - 1) * ICC times that of independent rows: 200 rows a unit at 0.05 make it 11 times.
  Read the design effect the finding gives, not the correlation alone.
- Seal by group when units repeat: all rows of a unit stay on one side, or the confirmation part
  shares people with the exploration part (Kapoor and Narayanan 2023, leakage through
  non-independence).
- A unit that is a period of time (a month index) is order, not a group: seal by time.

## Time is a role, not a unit

- A column that says when a row was observed (a date, a year written as a number, a quarter, a
  wave, a month written `yyyymm`) holds the role `time`, not `unit`, however it is written. The
  unit is who or what was observed; the time is when.
- In a panel the unit is the person and the wave is the time: give the identifier the role
  `unit` and the wave the role `time`. The checks then read the gaps between times, the order of
  each unit's times, the units that leave before the last wave, and the attributes that should
  not change inside a unit.
- A wide table whose column names are years holds one time per column: say so to the researcher
  before any reshaping; the years are names, not rows.

Sources: Kapoor and Narayanan 2023, Patterns 4(9) "Leakage and the reproducibility crisis in
ML-based science"; Snijders and Bosker, Multilevel Analysis, ch. 3.
