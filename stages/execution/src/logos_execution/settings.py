"""Run settings of the execution engine. The Platform sends them with each run (admin API)."""

from logos_contract.disclosure import DEFAULT_MIN_CELL
from pydantic import BaseModel, Field


class ExecutionSettings(BaseModel):
    min_cell: int = Field(DEFAULT_MIN_CELL, ge=1)  # a count below it is never shown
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
    # The session of the agent ends by its own budget, never by a count of steps: the tokens of the
    # stage (``stage_max_tokens``), these seconds of active time (a wait for the researcher does not
    # count) and the turns it spends with no progress.
    session_max_seconds: float = Field(7200, gt=0)
    # The context window of the stage model, in tokens: the session folds its old turns into a
    # summary when the prompt passes ``compact_at`` of it.
    context_window_tokens: int | None = Field(200_000, ge=1)
    # The approach analyses of the agent on the exploration rows: the folds that score one, the
    # exploration rows below which none is scored, the longest one may run, and the bounds an
    # approach is shown against.
    search_folds: int = Field(5, ge=2, le=10)
    search_min_rows: int = Field(60, ge=10)
    search_job_seconds: int = Field(300, ge=1)
    # seconds the engine waits for a job beyond its own time limit (claim, upload, result) before
    # it counts the job as not answered
    search_job_margin_seconds: int = Field(120, ge=0)
    # the longest a tree job waits in the queue behind other researchers' jobs while a runner is
    # online; the job's own wait starts when a runner claims it
    search_queue_seconds: int = Field(1800, ge=1)
    # The second computation of an approach committed to the confirmation rows: another agent
    # rewrites the analysis from the locked specification alone. Its turns and tokens, and the
    # relative gap within which the two estimates and their intervals count as the same number.
    second_agent_max_turns: int = Field(16, ge=1)
    second_agent_max_tokens: int = Field(120_000, ge=1)
    # the least the stage budget must hold to start it; with less, the first computation stands
    # as computed once
    second_agent_min_tokens: int = Field(20_000, ge=1)
    second_agent_tolerance: float = Field(1e-3, gt=0, lt=1)
    search_max_overlap_outside: float = Field(0.10, ge=0, le=1)  # held-out exposure odds outside
    search_max_smd: float = Field(0.25, ge=0)  # weighted covariate imbalance
    # a loss within this share of the best counts as a tie, which the earliest approach wins
    search_loss_tolerance: float = Field(0.01, ge=0, le=1)
    # an explore node is kept only when its Benjamini-Hochberg p over the whole tree is under this
    tree_keep_fdr: float = Field(0.05, gt=0, lt=1)
