"""The agent tools of the experiment design engine and the action types it declares."""

from logos_engine.harness import HarnessTool
from logos_engine.narrate import add as add_sentences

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

#: What each tool of the stage did, as the researcher reads it in the run's activity: one plain
#: sentence per tool, with no slot, so no number a model wrote reaches the summary. A tool not
#: listed reads as the engine's sentence for any finished action.
_TOOL_DONE = {
    "en": {
        "set_margin": "Proposed the smallest effect that matters.",
        "measure_power": "Measured how likely each test is to find the effect.",
        "run_diagnosis": "Rehearsed the tests on simulated copies of the data.",
        "set_adjustment": "Chose what a test adjusts for.",
        "try_adjustment": "Tried another set of adjustment columns on the exploration rows.",
        "change_family": "Changed the method of a test.",
        "set_comparison": "Changed whom a test compares with whom.",
        "ask_comparison": "Asked you whom to compare with whom.",
        "set_population": "Changed which rows a test reads.",
        "set_fork": "Planned an extra analysis run beside the main test.",
        "set_forks": "Planned the extra analyses run beside the main tests.",
        "set_negative_control": "Planned a check on an outcome the exposure should not change.",
        "add_rival": "Added a rival explanation the plan must answer.",
        "confirm_timing": "Asked you when some columns were measured.",
        "record_prior_knowledge": "Asked you what you have already seen of this data.",
        "record_student_forecasts": "Asked you to forecast each result before the lock.",
        "derive_variable": "Derived a new column from existing ones.",
        "set_external_validation": "Paired the plan with an outside source to check against.",
        "set_aside": "Set a hypothesis aside, with the reason.",
        "keep_design": "Kept a part of the design as code built it, with the reason.",
        "choose_design": "Chose the study design that fits how the data were gathered.",
        "read_threat": "Weighed a threat to the validity of the chosen design.",
        "show_levels": "Looked up the category labels of some columns.",
        "variable_rows": "Read the dictionary rows of some columns.",
        "ask_researcher": "Asked you a question.",
        "answer_request": "Built in one of your requests.",
        "lock_plan": "Asked you to lock the plan.",
        "reopen_lock": "Asked you to reopen the locked plan.",
        "read_object": "Read part of the plan.",
        "contract_status": "Checked what the plan still needs.",
        "project_brief": "Read the brief of the project.",
        "project_records": "Read records of earlier work in this project.",
        "project_request": "Sent a request to another part of the project.",
        "project_request_settle": "Closed a request another stage raised.",
        "cannot_repair": "Stated what the tools cannot put right.",
        "finish": "Finished this part of the design.",
    },
    "vi": {
        "set_margin": "Đã đề xuất mức hiệu ứng nhỏ nhất có ý nghĩa.",
        "measure_power": "Đã đo khả năng mỗi kiểm định tìm ra hiệu ứng.",
        "run_diagnosis": "Đã chạy thử các kiểm định trên bản sao mô phỏng của dữ liệu.",
        "set_adjustment": "Đã chọn các biến kiểm định cần hiệu chỉnh.",
        "try_adjustment": "Đã thử một bộ biến hiệu chỉnh khác trên phần dữ liệu khám phá.",
        "change_family": "Đã đổi phương pháp của một kiểm định.",
        "set_comparison": "Đã đổi nhóm được so sánh trong một kiểm định.",
        "ask_comparison": "Đã hỏi bạn muốn so sánh nhóm nào với nhóm nào.",
        "set_population": "Đã đổi các dòng mà một kiểm định đọc.",
        "set_fork": "Đã lên một phân tích phụ chạy bên cạnh kiểm định chính.",
        "set_forks": "Đã lên các phân tích phụ chạy bên cạnh các kiểm định chính.",
        "set_negative_control": "Đã lên một kiểm tra trên biến kết quả mà phơi nhiễm không "
        "được làm thay đổi.",
        "add_rival": "Đã thêm một giải thích cạnh tranh mà kế hoạch phải trả lời.",
        "confirm_timing": "Đã hỏi bạn thời điểm đo của một số cột.",
        "record_prior_knowledge": "Đã hỏi bạn đã xem gì của dữ liệu này.",
        "record_student_forecasts": "Đã nhờ bạn dự đoán từng kết quả trước khi khóa.",
        "derive_variable": "Đã tạo một cột mới từ các cột có sẵn.",
        "set_external_validation": "Đã gắn kế hoạch với một nguồn bên ngoài để đối chiếu.",
        "set_aside": "Đã gác một giả thuyết sang bên, kèm lý do.",
        "keep_design": "Đã giữ một phần thiết kế như code dựng, kèm lý do.",
        "choose_design": "Đã chọn thiết kế nghiên cứu hợp với cách dữ liệu được thu.",
        "read_threat": "Đã cân nhắc một mối đe dọa đến tính hợp lệ của thiết kế.",
        "show_levels": "Đã xem nhãn nhóm của một số cột.",
        "variable_rows": "Đã đọc mô tả của một số cột trong từ điển dữ liệu.",
        "ask_researcher": "Đã hỏi bạn một câu.",
        "answer_request": "Đã đưa một yêu cầu của bạn vào kế hoạch.",
        "lock_plan": "Đã đề nghị bạn khóa kế hoạch.",
        "reopen_lock": "Đã đề nghị bạn mở lại kế hoạch đã khóa.",
        "read_object": "Đã đọc một phần kế hoạch.",
        "contract_status": "Đã kiểm tra những gì kế hoạch còn thiếu.",
        "project_brief": "Đã đọc tóm tắt của dự án.",
        "project_records": "Đã đọc hồ sơ các lần làm trước trong dự án.",
        "project_request": "Đã gửi một yêu cầu tới phần khác của dự án.",
        "project_request_settle": "Đã đóng một yêu cầu do giai đoạn khác gửi tới.",
        "cannot_repair": "Đã nêu những gì công cụ không sửa được.",
        "finish": "Đã xong phần thiết kế này.",
    },
}
#: The names of the agent's tools: words a researcher's document leaves out.
TOOL_NAMES = frozenset(_TOOL_DONE["en"])
add_sentences(
    {
        language: {f"agent.tool.{tool}": text for tool, text in sentences.items()}
        for language, sentences in _TOOL_DONE.items()
    }
)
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
