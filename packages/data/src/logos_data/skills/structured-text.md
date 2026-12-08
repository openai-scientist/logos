---
name: structured-text
when: When a finding names a structured text candidate, or a text column holds an order of words, numbers with a unit, money, percents, bands, durations, lists or several spellings of yes and no.
phases: [survey, diagnose, treat]
---

# Text with a structure

A text column often carries more than a category: "new / mid / old" is an order, "5 kg" is a
number with a unit, "25-34" is a band. Read as plain text, the order is lost; read as numbers,
those cells become empty. Code flags a column that looks structured (a structured text candidate)
and never says which structure: you propose it, with evidence, and the researcher approves it.

## The kinds

| kind | example | spec |
|---|---|---|
| `ordinal` | new, mid, old | `order` (lowest first), `outside` (levels with no place, e.g. "Prefer not to say") |
| `number_with_unit` | 5 kg, 5000 g | `units`: each unit and its factor to one unit, e.g. `{"kg": 1, "g": 0.001}` |
| `currency` | $1,200 | `symbols`, e.g. `["$", "USD"]` |
| `percent` | 45% | `as_fraction` (true gives 0.45) |
| `range` | 25-34, 65+, under 20 | none: the low and high ends, an open end named |
| `duration` | 3 years 2 months | `units` to one unit, e.g. `{"year": 12, "month": 1}` |
| `list` | a;b;c | `separator`; the items come from the data (each held by `min_cell` rows, the rest is "other") |
| `boolean_variants` | Y, yes, TRUE / N, no | `true`, `false`: every spelling of each |
| `date_text` | 03/12/2024 | `format`, e.g. `"%d/%m/%Y"` |

## How to propose

1. Read the levels of the column (those held by at least `min_cell` rows are visible; rarer ones
   are counts). A finding may carry a `hint` from the scale library (source `library`): take it,
   change it or leave it, it is checked like your own proposal.
2. Find the evidence: the level names themselves when they say it ("new < mid < old" in a column
   of product age), a quote of the codebook or questionnaire, or the settled data context.
3. Call `data_propose_text_structure` with the column, the kind, the spec as JSON and the
   evidence. Code checks it: every level of an order is placed or outside, every distinct cell of
   the other kinds is read or listed as unreadable. A refusal names what is missing: fix the spec.
4. The proposal becomes a step the researcher approves. The original column stays; new columns
   are added beside it, with a flag column for the cells that could not be read.

## When the order is not clear

Ask in the terms of the researcher's data, never for a technical label, and only when the
evidence does not settle it:

- Right: "In your data, does 'mid' mean between 'new' and 'old'?"
- Wrong: "Is this column ordinal or nominal?"

If the names say it plainly (low / medium / high), do not ask: propose and cite the names.

## Right and wrong

- Right: `ordinal` with `order` ["new", "mid", "old"] and `outside` ["unknown"], evidence "the
  level names describe the age of the product".
- Wrong: leaving "unknown" out of both lists; the check refuses it, since a level would vanish.
- Right: `number_with_unit` with `{"kg": 1, "g": 0.001}`; "about 5kg" stays text and is flagged.
- Wrong: dropping "about 5kg" or turning it into an empty cell without saying so.
- Wrong: an order chosen by how the levels relate to the outcome: the outcome never chooses a step.
