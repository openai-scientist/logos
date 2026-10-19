"""Names shared by the steps and the engine declaration."""

# Activity types the workspace and the steps emit (Platform activity feed). The engine adds
# its own `experiment_design.assumption` and `experiment_design.step_retry`.
ACTIVITY_TYPES: tuple[str, ...] = (
    "experiment_design.agent.started",
    "experiment_design.agent.accepted",
    "experiment_design.calculation.computed",
    "experiment_design.route.decided",
    "experiment_design.review.reframed",
    "experiment_design.revision.started",
    "experiment_design.researcher.responded",
    "experiment_design.profile.inferred",
    "experiment_design.resources.surveyed",
    "experiment_design.resources.selected",
    "experiment_design.resources.acquired",
    "experiment_design.resources.validated",
    "experiment_design.index.checked",
    "experiment_design.usage.assumed",
)

# Roles that run on the review model; every other role uses the stage model.
REVIEW_ROLES = frozenset(
    {"methodologist", "skeptic", "methodologist_rejoinder", "skeptic_rejoinder", "final_check"}
)

INTEGRATIONS: tuple[str, ...] = ("typesafe",)
OPTIONAL_INTEGRATIONS: tuple[str, ...] = ("huggingface",)
PROFILES: tuple[dict[str, str | None], ...] = (
    {},
    {"domain": "ml"},
    {"domain": "se"},
    {"research_type": "comparative_benchmark"},
    {"research_type": "controlled_experiment"},
    {"research_type": "ablation"},
)
