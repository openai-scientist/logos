---
name: cleaning-decisions
when: When a finding is classified an error and needs a step, before proposing any cleaning step, or when choosing between dropping, flagging and filling values.
stages: data
phases: [treat]
---

# Choosing a cleaning step

A cleaning step answers a finding classified as an error. A signal or an unknown gets no step:
it is kept, and the unknown goes into the multiverse (`data_multiverse`) and the limitations.

## Prefer the step that keeps information

- A code that stands for missing (999, -1, "unknown"): `to_missing`, and keep the fact that it
  was missing (`flag_value`) when the missingness may itself carry meaning. Never treat the code
  as a number.
- Spellings of one category ("Male", "male ", "M"): `normalize_text`, then `map_values` with
  the mapping written out.
- A number stored as text, a date as a string: `cast`; cells that do not convert stay in the
  exception log, they are not made empty silently.
- Mixed units in one column: `convert_units` with the factor and the evidence for which rows
  are in which unit.
- Exact duplicate rows: `drop_duplicates` only when the documents or the unit say one row is
  one case. Repeated units (one patient, many visits) are structure, not duplicates.
- A value outside what is possible (an age of 200, a negative count): an error; set it missing.
  A value that is only rare is not an error: keep it, and say so.
- `clip` at a fixed bound from the domain or the documents, never at a percentile of the data.

## Steps that learn from the data

`fill_mean`, `standardize`, `frequency_encode`, and any filling, scaling or encoding computed
from the rows, learn from the data. Computed on the whole table they carry the confirmation rows
into the analysis. They belong to the analysis, fitted inside each fold of the next stage: state
them as such, do not apply them to the clean version. A step you write as code
(`data_propose_code_step`) is tested for this: if a row's result depends on the other rows, it is
refused from the clean version.

## Each proposal

- Weigh the options first (`data_treatment_options`: keeping it, and the catalogue's treatment,
  each measured; list every finding you are about to decide in the same call), and put them to
  the researcher as one question with your recommendation.
- Say which findings it answers, what it changes (cells, rows) from the preview
  (`data_preview_step`), and one other reasonable step and why not that one. A step the
  researcher rejects stays as a branch: the multiverse weighs it against the one approved.
- Ask the researcher to decide it (`data_approve_step` asks on a card); nothing changes data
  without that.
- Dropping rows changes the population: say who is dropped and what the result then describes.

Sources: Van den Broeck et al. 2005, "Data cleaning: detecting, diagnosing, and editing data
abnormalities", PLoS Medicine 2(10); Kuhn and Johnson 2019, Feature Engineering and Selection,
ch. 8; Steegen et al. 2016, "Increasing transparency through a multiverse analysis",
Perspectives on Psychological Science 11(5).
