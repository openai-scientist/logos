"""Run settings of the execution engine. The Platform sends them with each run (admin API)."""

from pydantic import BaseModel, Field


class ExecutionSettings(BaseModel):
    # the agent may put a question of its own to the researcher (ask_researcher) and writes its
    # own account at the stage review
    outcome_tasks: bool = False
    min_cell: int = Field(5, ge=1)  # a count below it is never shown
    # prototype: the explore round is an investigation objective (what bears on the claim, which
    # experiments carry information) instead of a tree to grow, and the findings offered are
    # distinct inquiries; off, the round runs as before
    outcome_tasks: bool = False
    permutation_k: int = Field(100, ge=1)  # permutations behind the permutation p of a program
    # permutations of the Freedman-Lane test: at 999 the Monte Carlo error of a p near 0.05 is
    # 0.007 and the smallest p is 0.001 (at 100 they were 0.022 and 0.0099); the test is one
    # vectorized pass, about 40 ms for 316 rows
    freedman_lane_k: int = Field(999, ge=1)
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
    explore_max_candidates: int = Field(5, ge=0)  # most candidate cards of a run
    # redesigns of a main analysis that a run may test on the reserve rows; the e-Bonferroni family
    # of the reserve rows counts them in advance (a starting value until calibration)
    redesigns_on_reserve: int = Field(1, ge=0)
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
    # seconds the engine waits for a job beyond its own time limit (claim, upload, result) before
    # it counts the job as not answered
    search_job_margin_seconds: int = Field(120, ge=0)
    # the longest a tree job waits in the queue behind other researchers' jobs while a runner is
    # online; the job's own wait starts when a runner claims it
    search_queue_seconds: int = Field(1800, ge=1)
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
    # the most nodes one grow_tree call makes: the Engineer reads the tree between calls and steers
    # the next one, so a call stays short
    tree_nodes_per_call: int = Field(3, ge=1)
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
