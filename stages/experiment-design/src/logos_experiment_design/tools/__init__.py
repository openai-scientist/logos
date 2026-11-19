"""The agent tools of the experiment design engine and the action types it declares."""

from logos_engine.harness import HarnessTool

from logos_experiment_design.tools.aside import SET_ASIDE, aside_tools
from logos_experiment_design.tools.challenges import ANSWER_CHALLENGE, challenge_tools
from logos_experiment_design.tools.comparison import ASK_COMPARISON, comparison_tools
from logos_experiment_design.tools.dag import SET_DAG, dag_tools
from logos_experiment_design.tools.decision import SET_DECISION_RULE, decision_tools
from logos_experiment_design.tools.design_choices import (
    SET_FORK,
    SET_NEGATIVE_CONTROL,
    SET_POPULATION,
    design_choice_tools,
)
from logos_experiment_design.tools.diagnosis import RUN_DIAGNOSIS, diagnosis_tools
from logos_experiment_design.tools.estimands import estimand_tools
from logos_experiment_design.tools.family import (
    CHANGE_FAMILY,
    SET_ADJUSTMENT,
    SET_COMPARISON,
    TRY_ADJUSTMENT,
    family_tools,
)
from logos_experiment_design.tools.forecast import RECORD_FORECASTS, forecast_tools
from logos_experiment_design.tools.implication import TEST_IMPLICATION, implication_tools
from logos_experiment_design.tools.levels import SHOW_LEVELS, VARIABLE_ROWS, levels_tools
from logos_experiment_design.tools.lock import lock_tools
from logos_experiment_design.tools.margin import ASK_MARGIN, MEASURE_POWER, margin_tools
from logos_experiment_design.tools.own_question import (
    ASK_RESEARCHER,
    KEEP_DESIGN,
    own_question_tools,
)
from logos_experiment_design.tools.premortem import RECORD_PREMORTEM, premortem_tools
from logos_experiment_design.tools.prior import RECORD_PRIOR_KNOWLEDGE, prior_tools
from logos_experiment_design.tools.program import SET_PROGRAM, program_tools
from logos_experiment_design.tools.protocol import SET_PROTOCOL, protocol_tools
from logos_experiment_design.tools.robustness import SET_ROBUSTNESS, robustness_tools
from logos_experiment_design.tools.student_forecast import (
    RECORD_STUDENT_FORECASTS,
    student_forecast_tools,
)
from logos_experiment_design.tools.tiers import (
    CHOOSE_MODEL_FORM,
    LOCK_COVARIATES,
    REHEARSE,
    tier_tools,
)
from logos_experiment_design.tools.timing import CONFIRM_TIMING, timing_tools
from logos_experiment_design.tools.validation import SET_EXTERNAL_VALIDATION, validation_tools

#: The actions the engine declares; define_estimand and lock_plan are pinned in the catalogue.
ACTIONS = {
    a.name: a
    for a in (
        SET_PROTOCOL,
        SET_DAG,
        SET_PROGRAM,
        SET_ASIDE,
        SHOW_LEVELS,
        VARIABLE_ROWS,
        SET_DECISION_RULE,
        SET_ROBUSTNESS,
        SET_EXTERNAL_VALIDATION,
        RUN_DIAGNOSIS,
        RECORD_FORECASTS,
        RECORD_PRIOR_KNOWLEDGE,
        RECORD_STUDENT_FORECASTS,
        RECORD_PREMORTEM,
        CONFIRM_TIMING,
        ASK_COMPARISON,
        LOCK_COVARIATES,
        REHEARSE,
        CHOOSE_MODEL_FORM,
        CHANGE_FAMILY,
        ASK_MARGIN,
        MEASURE_POWER,
        TRY_ADJUSTMENT,
        SET_ADJUSTMENT,
        SET_COMPARISON,
        SET_POPULATION,
        SET_NEGATIVE_CONTROL,
        SET_FORK,
        ASK_RESEARCHER,
        KEEP_DESIGN,
        ANSWER_CHALLENGE,
        TEST_IMPLICATION,
    )
}


def design_tools() -> list[HarnessTool]:
    return [
        *comparison_tools(),
        *estimand_tools(),
        *protocol_tools(),
        *dag_tools(),
        *levels_tools(),
        *program_tools(),
        *aside_tools(),
        *decision_tools(),
        *robustness_tools(),
        *validation_tools(),
        *diagnosis_tools(),
        *forecast_tools(),
        *timing_tools(),
        *prior_tools(),
        *student_forecast_tools(),
        *premortem_tools(),
        *tier_tools(),
        *family_tools(),
        *design_choice_tools(),
        *margin_tools(),
        *own_question_tools(),
        *lock_tools(),
        *challenge_tools(),
        *implication_tools(),
    ]
