# Bench kits

Three kits of outside truth for the bench scorer (`logos_eval.bench`). No data file is in git.

| Kit | Tasks | Truth | Licence |
|---|---|---|---|
| `r1` | 30 scored, 2 pilot (studies 10 and 18) | SCORE label per study (`labels.json`) | Apache-2.0 for the repository; `replication_data` may carry its own terms, so tables stay in the local cache |
| `ml2` | 12 (6 effects, 6 nulls) | pooled effect of the held-out sites, computed at scoring time | CC0 1.0 |
| `lalonde` | 3 | experimental difference, computed at scoring time | CC BY-NC 2.0 (non-commercial) |

Rebuild every kit from its source URLs and check every hash:

    uv run --package logos-eval python eval/kits/kits.py build

The cache is `LOGOS_KIT_CACHE`, else `logos-bench-store/kits` beside the repository. A file whose
hash differs from the pinned one fails the build and is never kept.

Each task in `kit.json` has one frozen claim (`outcome`, `exposure`, `direction`), the source's own
words for it (`claim_text`), and a block list (`block.dois`, `block.titles`) of the sources that hold
the answer. `claim.basis` tells how the columns were chosen: `column` (named in the source's own code
or text), `derived` (built from the listed `source_columns`), `inferred` (chosen by name only),
`codebook` (ML2 codebook). A task with `direction: null` has no direction in the source.

`r1/labels.json` lists all 39 studies. The seven ambiguous rows (2, 5, 6, 15, 17, 26, 32) are
`unconfirmed` until an independent agent confirms them; no person confirms them. Study 5 is not in
the 30 (its table is over the upload limit).
