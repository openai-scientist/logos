# Dataset bench: frozen keys

Written by `logos_eval.data_bench.run.freeze`; do not edit by hand. Each sha256 below is computed
by code from the artifact. The bench stops when an artifact differs from its line. Changing an
artifact after any system ran on it starts a new series and is recorded under "Changes".

- answers.mvp.json: sha256 `1a6b71b658713f4c3c1ba41d7cbd22b717a136fdeffb6be86e9f9127bda37147`
- planted/answers.json: sha256 `66a3f2f952112989c05959935778d8b4641c9434386cfb03a4ef1c54f3934eb7`
- clean twins: sha256 `0e0ba9105f59f3dcb3ba7ac43bcf383307d018a55058b132c31f8161fcfa1eae`
- mapping: sha256 `f5091294a304751284d181022d7a77ed334fcc8e4ad427ebba78da72b97c2ef5`
- ydata floor: sha256 `7869a3c9c5a76144c25c44fd3d05f3aa184c512ad689ea8159dc529c1d74c10b`

## What each artifact is

- `answers.mvp.json`: 30 items on six real datasets (Breast Cancer Wisconsin, Wine, Bank
  Marketing, Concrete, California Housing, imbalanced-learn's Ecoli and Abalone), built by
  `data_bench/build_key.py` from the 13 raw files as their sources ship them. The sha256 of each
  raw file is inside the key. The files live under `.cache/bench/data_bench/raw`, copied from the
  earlier cache `.cache/bench/s1/raw`; they are not committed.
- `planted/answers.json`: for each public table of `eval/topics.json`, the faults planted by
  `plant.plant_faults` (seed from the table's name), their items counted on the planted file, and
  the sha256 of the planted table and of its clean twin.
- clean twins: the sha256 of the sha256 of every clean twin, by table.
- mapping: the rules that turn a system's words into item ids (`data_bench/mapping.py`).
- ydata floor: the pinned profiler and the script that reads its alerts.

## Limitations

- The person who chose the items of the 30-item key and their levels also designs the system.
- About 21 of the 30 items repeat items of the topics in `eval/topics.json` on the same tables
  (Wine, Bank Marketing, Concrete, California Housing, Ecoli, Abalone). They are not independent
  evidence. Only the items about versions of a dataset are new: Breast Cancer Wisconsin
  `version_ambiguous` and `orig_*`, Bank Marketing `versions`, `doc_contradiction` and the parts
  of `pdays_sentinel` and `duplicates` read on the old bank file.
- The clean twin is a real table, not a table without any fault: it keeps the real quirks of its
  source. Only a finding that maps to a fault planted in its twin counts as a false alarm there.
- The planted faults are of five kinds only: a missing code, a foreign unit, a misspelt label,
  repeated rows, and real zeros that must not be held missing.

## Changes

- 2026-12-14, carried over from the earlier freeze: `bcw/orig_missing_code` moved from
  `must_find` to `should_find`, approved by the user, because the platform's intake turned the 16
  `?` cells into empty cells before the agent worked, so nothing was left to confirm. The truth
  did not change.
- 2026-12-21: restored from commit ff72bfe39 and frozen again with the hashes above. The 31 items
  rebuilt from the raw files are equal to the earlier key. Later scoring notes of the earlier
  freeze are not carried over: they belonged to scoring tools that no longer exist.
- 2026-12-21, after the second input audit, before any run: the public tables were built again
  (`eval/tables/build.py`). bcw_diag, wine, adult, german, mushroom, auto_mpg and yacht take the
  column names of their UCI pages, concrete the names of its page's variables table, and
  creditcard and points_a/b/c changed their documents. `mapping.py` follows the new names
  (bcw_diag `ID`, `Diagnosis`; wine `class`; adult `capital-gain`, `capital-.*`, `income`, `race`,
  `sex`; german `class`; mushroom `veil-type`). New hashes: planted/answers.json
  `123bce7f97455f8af87e0cccc7ba78e9c03133abf75e58e4293fc4b1ae0178bb`, clean twins
  `7cfff6b067ab632e9321e5dbe5faf3cb47f9efc457c57896ac28141ed2c8279f`, mapping
  `df8ae618c9e930f05d6ef23586c175d66b5ab92c07a52e9d0143522cc7ff4919`. answers.mvp.json and the
  ydata floor did not change.
- 2026-12-21, still before any run: the topics took ids that say what they ask
  (`<table>-<short question>`, the old ids in `eval/tables/topic-renames.json`). The `projects` of
  the 31-item key name the new ids, and one claim of Wine names `wine-feature-scaling`; the
  topics of California Housing, Ecoli and Abalone left with their tables, so those datasets back
  no topic now (their items stay: they are read on the raw files). The topics written by rule
  (`logos_eval.topics.RULE`) put every table of the 45 in `eval/topics.json`, so the planted key
  covers all 45; `mapping.py` takes the rules of their items from the topics. The document the
  bench hands on is the source's words only (`plant.as_sent`). The hashes above are the new ones.
- 2026-12-26: `wine/scale_spread` left the key with its rule. The platform gives no verdict on
  how far apart the ranges of columns lie since it shows them as numbers, and no stored result
  names the item. 30 items remain.
- 2026-12-26: `range_spread` left the topics of `eval/topics.json` for the same reason: a must_find
  of wine, wine_quality, bcw_diag and airfoil, a should_find of german. `mapping.py` lost its rule;
  no stored result was scored on it (`quality.py` never had a rule to read it).
