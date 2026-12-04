"""The agent tools of the experiment design engine and the action types it declares."""

from logos_engine.harness import HarnessTool

from logos_experiment_design.tools.aside import SET_ASIDE, aside_tools
from logos_experiment_design.tools.bank_design import (
    CHOOSE_DESIGN,
    READ_THREAT,
    bank_design_tools,
)
from logos_experiment_design.tools.comparison import ASK_COMPARISON, comparison_tools
from logos_experiment_design.tools.dag import SET_DAG, dag_tools
from logos_experiment_design.tools.derive import DERIVE_VARIABLE, derive_tools
from logos_experiment_design.tools.design_choices import (
    SET_FORK,
    SET_FORKS,
    SET_NEGATIVE_CONTROL,
    SET_POPULATION,
    design_choice_tools,
)
from logos_experiment_design.tools.diagnosis import RUN_DIAGNOSIS, diagnosis_tools
from logos_experiment_design.tools.family import (
    CHANGE_FAMILY,
    SET_ADJUSTMENT,
    SET_COMPARISON,
    TRY_ADJUSTMENT,
    family_tools,
)
from logos_experiment_design.tools.levels import SHOW_LEVELS, VARIABLE_ROWS, levels_tools
from logos_experiment_design.tools.lock import REOPEN, lock_tools
from logos_experiment_design.tools.margin import (
    ASK_MARGIN,
    MEASURE_POWER,
    SET_MARGIN,
    margin_tools,
)
from logos_experiment_design.tools.own_question import (
    ASK_RESEARCHER,
    KEEP_DESIGN,
    own_question_tools,
)
from logos_experiment_design.tools.prior import RECORD_PRIOR_KNOWLEDGE, prior_tools
from logos_experiment_design.tools.rival import ADD_RIVAL, rival_tools
from logos_experiment_design.tools.student_forecast import (
    RECORD_STUDENT_FORECASTS,
    student_forecast_tools,
)
from logos_experiment_design.tools.timing import CONFIRM_TIMING, timing_tools
from logos_experiment_design.tools.validation import SET_EXTERNAL_VALIDATION, validation_tools

#: The actions the engine declares; lock_plan is pinned in the catalogue, reopen_lock is pinned
#: here.
ACTIONS = {
    a.name: a
    for a in (
        SET_DAG,
        SET_ASIDE,
        SHOW_LEVELS,
        VARIABLE_ROWS,
        SET_EXTERNAL_VALIDATION,
        RUN_DIAGNOSIS,
        RECORD_PRIOR_KNOWLEDGE,
        RECORD_STUDENT_FORECASTS,
        ADD_RIVAL,
        CONFIRM_TIMING,
        ASK_COMPARISON,
        CHANGE_FAMILY,
        ASK_MARGIN,
        SET_MARGIN,
        MEASURE_POWER,
        TRY_ADJUSTMENT,
        SET_ADJUSTMENT,
        SET_COMPARISON,
        DERIVE_VARIABLE,
        SET_POPULATION,
        SET_NEGATIVE_CONTROL,
        SET_FORK,
        SET_FORKS,
        ASK_RESEARCHER,
        KEEP_DESIGN,
        REOPEN,
        CHOOSE_DESIGN,
        READ_THREAT,
    )
}


def agent_tools() -> list[HarnessTool]:
    """The tools the agent is offered: every tool but ``set_dag`` and ``ask_margin``. The smallest
    effect that matters is an expert decision: the agent proposes it with ``set_margin`` for every
    hypothesis at once and the researcher changes it at the lock, so no question of its own opens
    for each. Code draws the causal diagram
    whole from the hypothesis and the choices on record, and draws it again on every rebuild, so a
    diagram typed whole by the agent would be lost; the agent states the part it chooses
    (change_family, set_adjustment, set_comparison, set_population, set_negative_control,
    set_fork) and code fills the rest."""
    return [t for t in design_tools() if t.action not in (SET_DAG.name, ASK_MARGIN.name)]


def design_tools() -> list[HarnessTool]:
    return [
        *comparison_tools(),
        *dag_tools(),
        *levels_tools(),
        *aside_tools(),
        *validation_tools(),
        *diagnosis_tools(),
        *timing_tools(),
        *prior_tools(),
        *student_forecast_tools(),
        *rival_tools(),
        *family_tools(),
        *derive_tools(),
        *design_choice_tools(),
        *margin_tools(),
        *own_question_tools(),
        *bank_design_tools(),
        *lock_tools(),
    ]
