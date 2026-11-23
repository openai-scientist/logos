"""Run settings of the execution engine. The Platform sends them with each run (admin API)."""

from pydantic import BaseModel, Field


class ExecutionSettings(BaseModel):
    min_cell: int = Field(5, ge=1)  # a count below it is never shown
    permutation_k: int = Field(100, ge=1)  # permutations behind the permutation p of a program
    drift_tolerance: float = Field(0.2, ge=0)  # share by which the rows may differ from the plan
    differential_missing_flag: float = Field(0.10, ge=0, le=1)  # gap in missing shares that flags
    # returns to the design stage that a run may make after it ended before the unseal; once they
    # are spent the locked plan runs as it is and the problem is a named gap. At 0 a run never ends
    # for an unclean rehearsal, an if-then tree that sends back or a program that does not build:
    # the Platform's send-back (researcher or PI) is the way to return to design
    blind_end_returns: int = Field(0, ge=0)
    # share of incomplete rows on a program's variables above which the missing-data sensitivity
    # analysis runs
    missing_data_sensitivity_at: float = Field(0.05, ge=0, le=1)
    sensitivity_imputations: int = Field(20, ge=2)  # imputed tables behind the sensitivity pool
    # shifts of the imputed outcome, in standard deviations of the observed outcome
    sensitivity_deltas: list[float] = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    explore_max_procedures: int = Field(12, ge=1)  # most procedures of the exploration
    explore_permutations: int = Field(100, ge=1)  # outcome permutations behind a noise bar
    explore_max_failed_share: float = Field(0.2, ge=0, le=1)  # failed permuted fits that void a bar
    explore_noise_streak: int = Field(3, ge=1)  # procedures in a row under their bar end it
    explore_max_candidates: int = Field(5, ge=0)  # most candidate cards of a run
    explore_max_modifiers: int = Field(8, ge=1)  # most modifiers of one procedure
    scan_fdr: float = Field(0.05, gt=0, lt=1)  # false discovery rate of the exposure screen
    # a screened pair is a candidate only above this effect, in standard deviations of the outcome
    scan_margin: float = Field(0.2, ge=0)
    scan_min_rows: int = Field(30, ge=5)  # complete rows a screened test needs
    # redesigns of a main analysis that a run may test on the reserve rows; the e-Bonferroni family
    # of the reserve rows counts them in advance (a starting value until calibration)
    redesigns_on_reserve: int = Field(1, ge=0)
    # Whether the blind investigation of the confirmation rows is part of the run: off, the item is
    # not applicable, no coverage line is written and the Engineer is not told to investigate.
    investigation_on: bool = Field(
        False,
        description="Off by default: the investigation item is not applicable and the Engineer is "
        "not asked to run blind checks. On, each main hypothesis is looked at before the unseal.",
    )
    # blind checks the Engineer may run on the confirmation rows before the unseal; once spent, no
    # new check runs, the findings of the checks that ran are still recorded and the unseal goes on
    investigation_max_checks: int = Field(12, ge=0)
    # model checks (residuals, influence, spread, form) the Engineer may run on the exploration
    # rows before the unseal, apart from the blind checks above; once spent no new one runs
    diagnostic_max_checks: int = Field(12, ge=0)
    # how long a blind check of a table held on the researcher's machine may wait for its runner
    table_job_timeout_seconds: int = Field(1800, ge=1)
    # the stage ends its repairs at its time limit (``engine.BUDGETS``): past it no task starts and
    # the items still red are open gaps of the stage, never a silent stop
    enforce_budgets: bool = True
    # The approach search: the most approaches the Engineer may try on the exploration rows (a
    # busy sandbox does not count), the debug tries one lineage gets after its code failed, the
    # folds that score an approach, the exploration rows below which none is scored, the longest
    # one approach may run, and the bounds an approach must meet to be committed. At 0 nodes the
    # search is off and only the locked programs run.
    search_max_nodes: int = Field(
        0,
        ge=0,
        description="Off by default: at 0 only the locked programs run. Above 0 the search is on, "
        "with a fallback: a search step that raises, a commit or confirm that is not settled at "
        "the unseal, or a refused unseal that names search entries stops the search and the "
        "unseal names the locked programs alone.",
    )
    search_max_debug: int = Field(2, ge=0)
    search_folds: int = Field(5, ge=2, le=10)
    search_min_rows: int = Field(60, ge=10)
    search_job_seconds: int = Field(300, ge=1)
    search_max_overlap_outside: float = Field(0.10, ge=0, le=1)  # held-out exposure odds outside
    search_max_smd: float = Field(0.25, ge=0)  # weighted covariate imbalance
    # a loss within this share of the best counts as a tie, which the earliest approach wins
    search_loss_tolerance: float = Field(0.01, ge=0, le=1)
    # The experiment tree of an explore round (exploration rows only, nothing is unsealed). Each
    # stage has a hard cap of nodes that beats every other check, so each stage ends: initial
    # drafts the approaches of each hypothesis, tune improves the best node, explore follows
    # directions (modifiers, subgroups, other outcomes), robust forks the best nodes for
    # sensitivity. A debug try counts as a node of its stage. At 0 a stage runs no node.
    tree_initial_max_nodes: int = Field(9, ge=0)
    tree_tune_max_nodes: int = Field(6, ge=0)
    tree_explore_max_nodes: int = Field(8, ge=0)
    tree_robust_max_nodes: int = Field(4, ge=0)
    # approaches drafted for each hypothesis before the initial stage may end on one good node
    tree_drafts_per_hypothesis: int = Field(3, ge=1)
    # the chance that a step debugs a buggy leaf instead of growing the tree, and how many debug
    # tries in a row one lineage gets
    tree_debug_probability: float = Field(0.5, ge=0, le=1)
    tree_max_debug_depth: int = Field(3, ge=0)
    # an explore node is kept only when its Benjamini-Hochberg p over the whole tree is under this
    tree_keep_fdr: float = Field(0.05, gt=0, lt=1)
    # the seed of the coin that picks a debug step, so a rerun of the stage follows the same path
    tree_seed: int = Field(0, ge=0)
