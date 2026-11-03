# Bench kits

Kits of outside truth for the bench scorer (`logos_eval.bench`). No source data file is in git.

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

Five more kits:

| Kit | Tasks | Truth | Licence |
|---|---|---|---|
| `multi100` | 12 (10 "same", 2 "no effect"); 7 scorable | analyst class, direction and effect range, frozen from the Multi100 files | MIT repository, CC BY 4.0 project; each table has the original authors' terms, so tables stay in the cache |
| `synergy` | 10 reviews | included OpenAlex ids of each review's ids file | CC0 1.0 |
| `retraction` | 200 retracted DOIs, 200 DOIs in no snapshot row (`draw.json`) | Retraction Watch snapshot of 2026-11-02 | not stated; unconfirmed |
| `discoverybench` | 17 | gold sentence per task; numbers checked by code | ODC-By |
| `quotes` | 45 pairs (15 each of supports, partial, no) | the author's label under the stage prompt rules | CC0 1.0 (OpenAlex metadata) |

`multi100` and `discoverybench` tasks the scorer cannot match yet are named, not hidden. A Multi100
task has `scorable: false` and a `claim.note` when its claim has no single outcome and exposure
column pair. A Multi100 estimate is oriented so that positive means the way the original claim goes.
A DiscoveryBench task has no column pair; its claim is the question. The `quotes` pairs are written
for the support judge and were not compared with `eval/fixtures/quote_support/gold.jsonl`.

`r1/labels.json` lists all 39 studies. The seven ambiguous rows (2, 5, 6, 15, 17, 26, 32) are
`unconfirmed` until an independent agent confirms them; no person confirms them. Study 5 is not in
the 30 (its table is over the upload limit).
