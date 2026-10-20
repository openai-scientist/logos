# Comparative benchmark plan

## Scope and hypotheses

Compare only the approved Pyserini Lucene BM25 and BEIR reference Contriever systems on SciFact, NFCorpus, and TREC-COVID. Claims concern these frozen artifacts, configurations, and corpora, not retrieval systems generally. Preserve three separate claims and their supplied decision rules; do not adjust multiplicity. H1 and H2 are confirmatory effectiveness comparisons; H5 is the confirmatory cross-corpus memory comparison. TREC-COVID effectiveness and all other outcomes are descriptive. The rationales for the directional predictions are indirect and do not establish the predicted advantages; control this evidentiary risk by freezing choices before outcomes, reporting every task and outcome, and applying the rules without relaxation.

- **H1, SciFact:** BM25 minus Contriever mean per-query nDCG@10 is predicted greater than zero. A paired 95% CI wholly at or below zero falsifies the prediction; crossing zero is inconclusive; wholly above zero is consistent with it.
- **H2, NFCorpus:** Same estimand, prediction, and rule, applied separately.
- **H5, memory:** Equal-weight mean across SciFact, NFCorpus, and TREC-COVID of per-corpus BM25-minus-Contriever peak indexing memory in MiB is predicted below zero. A paired 95% CI wholly at or above zero falsifies the prediction; crossing zero is inconclusive; wholly below zero is consistent with it.

A crossing interval is not evidence of equivalence.

## Data, evaluation sets, and integrity

Use only these approved resources (licenses and contamination labels are recorded; labels indicate risk, not demonstrated exposure):

| Task | Corpus (revision) | Official qrels (revision) | License; contamination |
|---|---|---|---|
| SciFact | `dataset:beir-scifact` (`b3b5335604bf5ee3c4447671af975ea25143d4f5`) | `dataset:beir-scifact-qrels` (`2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029`) | cc-by-sa-4.0; medium/high |
| NFCorpus | `dataset:beir-nfcorpus` (`b5026a0e96e8a7ac4f95f482a596389289d46269`) | `dataset:beir-nfcorpus-qrels` (`a451b3b26d3ae1358f259c1a3a4dd61fcea35a65`) | cc-by-sa-4.0; medium/high |
| TREC-COVID | `dataset:beir-trec-covid` (`7e16fde3016c639c7f856e803f4bab92645562c4`) | `dataset:beir-trec-covid-qrels` (`532ac68ee6756ac22c9346eebf65bd3c6a042e10`) | cc-by-sa-4.0; medium/high |

Use each benchmark evaluation set’s queries and documents with its separately named official qrels solely for scoring. These are fixed evaluation sets, not train/validation/test partitions; no training or validation split is used. Do not use queries, judgments, or results for training, tuning, configuration selection, or checkpoint selection. Download exact revisions; retain snapshots; record loader versions; hash files; verify IDs, counts, and corpus-to-qrels mapping. Freeze configurations and analysis before loading target queries/qrels or viewing results.

### Exposure classification

Audit model/checkpoint training, development, tuning, and selection provenance before outcomes; record evidence and dates. Apply the strictest consequence where multiple exposures occur.

| Exposure | Frozen consequence |
|---|---|
| Target query text or query-derived data used in training, tuning, or selection | Disqualify affected model for confirmatory comparisons on that task; descriptive only. |
| Target qrels, relevance judgments, or judgment-derived data used in training, tuning, or selection | Disqualify affected model for confirmatory comparisons on that task; descriptive only. |
| Target corpus text or text-derived data used in training | Disqualify affected model for confirmatory inference on that corpus; descriptive only. |
| Target corpus text used for unsupervised adaptation, index-specific tuning, or selection | Disqualify affected model for confirmatory inference on that corpus; descriptive only. |
| Corpus identity known without text or judgments during general training | Retain confirmatory eligibility; disclose. |
| Corpus identity used for task-specific configuration/checkpoint choice | Disqualify affected model/task; descriptive only. |
| Published benchmark results seen but not used for configuration/checkpoint choice | Retain confirmatory eligibility; disclose. |
| Published results used for configuration/checkpoint choice | Disqualify affected model/task; descriptive only. |
| Provenance unclear or unclassifiable before outcomes | Hold confirmatory analysis; resolve before launch; if unresolved, descriptive only. |

## Systems, controls, and run procedure

Use `baseline:pyserini-lucene-bm25` (Pyserini 2.4.0, Apache-2.0) and `baseline:beir-reference-contriever` (revision `2bd46a25019aeea091fd42d1f0fd4801675cf699`; license unspecified). **Launch gate:** verify and record legal clearance for this exact revision, including evidence artifact and date. If it cannot be cleared, do not launch the paired confirmatory comparison, do not substitute a baseline, and do not claim H1, H2, or H5 were tested.

**Proposal — confirm before launch (system specification):** use the unmodified approved Contriever checkpoint and archive weights, configuration, tokenizer and SHA-256 hashes. Before target access, pin the exact implementation entry point, configuration file/commit, tokenizer, text construction and truncation/max length, pooling, normalization, similarity, indexing/search implementation and parameters, tie handling, batch sizes, precision/device behavior, dependencies, and executable command. The pinned reference implementation must uniquely determine these settings; if it does not, stop rather than select a configuration. Use Pyserini 2.4.0 and its bundled Lucene; record versions, analyzer and field handling. Use BM25 `k1=0.9`, `b=0.4`; construct document input as title then text separated by one space, preserving Unicode and each system’s frozen preprocessing. Retrieve top 100; log malformed/excluded records by ID and reason.

Record commands, dependencies, hashes, configuration manifest, OS, CPU, RAM, accelerator, Java, Python, Lucene, CUDA/driver if applicable, container digest, and lockfile. Hash manifest before target query/qrel access.

The caps are **frozen protocol values**, not adjustable after target access: indexing 24 hours per system per corpus; effectiveness 2 hours per system per corpus per seed. Before target access, test feasibility using corpus counts/bytes from the frozen snapshots, available hardware, and a non-target or synthetic pilot; archive throughput, resource utilization, hardware and a 20% time reserve. The approved materials do not supply the hardware or pilot measurements, so feasibility cannot be asserted here. If the pre-access feasibility check fails, redesign or do not launch; never revise caps after target access. Run serially on the same dedicated machine without competing workload and identical CPU-core, RAM, and accelerator allocation (or none if neither requires one). Record utilization, elapsed time, and cap/OOM termination; give no extra compute after failure. Failed/capped runs are not completed paired comparisons; equal limits do not imply equal computational work.

Use effectiveness seeds 17, 29, and 43 and average scores within system/query. These are reproducibility runs, not memory replicates. Cache only immutable downloads and raw data; clear generated indexes and process state for memory builds. Save rankings and per-query nDCG@10 and Recall@100 against official qrels, evaluator version, complete run files, raw query latency and run-level summaries. Indexing time runs from ingestion/construction through successful flush/close and required serialization, excluding downloads/model loading; record model-loading time separately. Index size is completed index-directory bytes including metadata/index files, excluding logs, weights and raw inputs; retain file manifest.

**Proposal — confirm before launch (latency):** concurrency and batch size one; warm up once with every query, then time each once using a monotonic request-to-ranked-result clock. Fix query order per corpus, identical across systems; clear application result caches and record OS cache policy. Report mean, median and paired-query summaries; descriptive percentile bootstrap intervals use 10,000 resamples and seed 20250301.

## H5 builds and measurements

**Proposal — confirm before launch:** schedule 30 paired blocks per corpus, one build per system per block. Randomize order using the frozen seed under Assumptions; prohibit concurrent workloads. Reboot before each block. Log reboot time/identifier, block/order, hardware state, raw sampler traces and failures. Before either build, mechanically check and log: expected hardware/software inventory matches manifest; no prior indexing process remains; host is idle without competing workload; new build process tree is empty. Any failed check invalidates the block before execution; retain its record and do not count it as a replicate. Once started, preserve both outcomes/statuses; no reruns or replacements, including failures, caps, OOM or incomplete builds. No optional stopping.

A valid paired block requires successful completion of both builds under cap and passing reset checks. Run the confirmatory H5 bootstrap only if at least 24 valid paired blocks remain in every corpus. Otherwise report all scheduled blocks and failures, but H5 is inconclusive/descriptive only and no bootstrap decision is issued. Preserve every scheduled status; failures are not treated as missing at random or silently omitted. Report cap/OOM events as threshold exceedances in a separate descriptive sensitivity table where a bound is available; do not impute point values in the confirmatory bootstrap or infer a comparative effect from failure alone.

For valid pairs calculate raw CPU-RSS MiB differences (BM25 minus Contriever) per block/corpus. Estimate corpus means and their equal-weight mean. Independently resample matched block differences within each corpus, 10,000 bootstrap replicates with seed 20250301; recompute the equal-weight mean and use the 2.5th and 97.5th percentiles. Report estimates, intervals, all blocks, statuses, and failures; apply H5’s stated rule only if the gate passes. Accelerator memory is descriptive and does not establish total operating cost.

The confirmatory peak-memory outcome is maximum sampled process-tree CPU RSS at 100 ms resolution, from process start through successful index completion, with the same OS sampler and synchronized boundaries. Retain sampler/version, timestamps, PIDs and raw samples. Sampling can miss brief peaks; process-tree accounting may differ for Java and dense stacks. Report accelerator peaks separately by vendor telemetry. Before confirmatory builds, conduct an instrumentation dry run on non-target/synthetic inputs using the best available higher-frequency sampling or OS high-water mark for both stacks; record comparison with the frozen 100 ms procedure. This validates instrumentation only and cannot change the metric after outcomes.

## Confirmatory analyses and reporting

For H1 and H2 separately, average seed scores within system/query; compute paired query-level BM25-minus-Contriever nDCG@10 differences and their mean. Use two-sided paired query-bootstrap 95% CIs, resampling queries as paired units, 10,000 resamples, seed 20250301. Apply each hypothesis’s distinct zero-boundary rule above. Report estimate, interval, query count, differences and seed results. Recall@100 and other metrics are descriptive. Report every corpus and chartered outcome, including descriptive TREC-COVID effectiveness.

**Proposal — confirm before launch (evaluation implementation):** pin an evaluator package and immutable version/commit, exact commands/options, qrels/run formats, query inclusion, duplicate and missing-run handling, gain/discount convention, cutoff, tie handling, and score precision; archive evaluator artifact and hashes. Resource records do not specify verified evaluator revisions. Do not use target outcomes until these details are frozen. If no uniquely specified evaluator is available before access, do not launch confirmatory analysis.

Report missing queries, contamination disqualification, technical failures, incomplete indexes, cap/OOM terminations, invalid reset blocks, and license status with counts, causes, and affected outcomes. No confirmatory conclusion for an affected component unless the frozen protocol is rerun without configuration changes; H5 scheduled blocks are not rerun. Archive snapshots, hashes, rankings, per-query results, memory traces, build logs, order schedule, commands, manifest, environment, evaluator and analysis script. Conclusions do not generalize beyond these artifacts, settings and tasks.

## Assumptions

- Two-sided 95% intervals preserve the supplied paired-95% rules.
- Bootstrap replication count 10,000 and seed 20250301 are fixed reproducibility choices.
- Effectiveness seeds 17, 29 and 43 are fixed reproducibility choices.
- System-order randomization seed: 314159; archive schedule before builds.
- Thirty scheduled blocks and the 24-valid-pair-per-corpus H5 gate are fixed before outcomes. The gate avoids confirmatory decisions on severely incomplete, potentially outcome-dependent availability.
- The 100 ms RSS measurement is the frozen outcome; dry run cannot change it.
- No multiplicity adjustment is applied because that would alter the supplied rules.
- The 20% feasibility reserve is a fixed pre-outcome operational margin to buffer run-time variability; it does not change caps.

## Objection dispositions

- **F2-1:** Caps are now fixed protocol values with a required pre-access, non-target feasibility assessment and explicit no-launch/redesign consequence if infeasible; feasibility is not claimed without hardware/pilot evidence.
- **F2-2:** Added an exact specification checklist and a unique pinned-configuration requirement; because the supplied records do not identify these settings, these remain pre-launch implementation requirements rather than invented verified facts. If the approved revision does not uniquely determine them, stop.
- **F2-3:** Added the required frozen evaluator specification checklist and archive requirement. Evaluator revisions are not supplied, so this remains a launch prerequisite, not a claim of a verified evaluator.
- **F2-4 through F2-9:** The evaluation mapping explicitly states there is no train/validation/test partition: benchmark evaluation queries/documents and separately identified official qrels are used only for scoring, with no tuning, selection, or training. This accurately resolves the split concern without inventing held-out data.
- **F2-10:** Restored the original distinct hypotheses and boundaries without multiplicity adjustment; the separate rules remain unchanged.

## Open findings

The independent review was not satisfied when this plan was accepted.
- F3-1 (MINOR): [for execution] The wall-clock caps are now numerically frozen, but their feasibility is still deferred to a future hardware/pilot check and explicitly cannot be asserted from the plan. Consequence: The experiment is not yet shown executable within its frozen limits; a failed pre-access pilot would require redesign, so the present plan still lacks the requested feasibility justification from corpus/model sizes and actual hardware. Suggestion: Before acceptance, add the available hardware specification and a quantitative, outcome-independent feasibility argument based on frozen snapshot sizes/counts and benchmarked or conservatively bounded throughput. Retain the existing no-launch/redesign rule if the documented check fails.
- F3-2 (MAJOR): The Contriever execution specification remains a pre-launch proposal and checklist rather than an exact pinned pipeline. Consequence: The downstream agent still cannot execute the approved dense baseline without resolving implementation choices, and different choices can materially change effectiveness, memory, and comparison fairness. Suggestion: Pin in the plan the exact implementation entry point and commit, configuration, tokenizer and truncation, text construction, pooling, normalization, similarity, index/search method and parameters, tie handling, batch sizes, precision/device behavior, dependencies, and executable command. If the approved artifact does not uniquely support one pipeline, stop as stated rather than launch.
- F3-3 (MAJOR): The evaluator and metric procedure remain a pre-launch proposal rather than a pinned executable specification. Consequence: The primary and secondary effectiveness results can vary with evaluator semantics, so the downstream agent must still choose analysis-critical behavior and an independent rerun is not yet fully specified. Suggestion: Name and pin the evaluator package and immutable version/commit in the plan, and state exact executable commands/options plus qrels/run formats, query inclusion, duplicate and missing-run handling, gain and discount convention, cutoff, tie behavior, and score precision.
- F3-4 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
- F3-5 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
- F3-6 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
- F3-7 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
- F3-8 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
- F3-9 (MINOR): The dataset declares no test split. Consequence: The declared design leaves a material validity or reproducibility gap. Suggestion: State the splits: which data the evaluation uses (a test split, separate relevance judgments or held-out data) and how it is kept apart from tuning.
