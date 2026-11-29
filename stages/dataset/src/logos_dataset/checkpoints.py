"""The words of each question the researcher meets in the dataset stage."""

from dataclasses import replace

from logos_engine.harness import Checkpoint
from logos_engine.harness.checkpoint import done_by_labels, worded
from logos_engine.i18n import add_words

_WORDS: dict[str, Checkpoint] = {
    "dataset.describe_columns": Checkpoint(
        decides="Let a model write what the columns of your data mean.",
        why="A clear meaning for each column keeps later steps from misreading the data.",
        if_approved=(
            "A model reads the column names, labels and value counts, never a data row, and "
            "writes a meaning for each column that has none."
        ),
        risk="The model can guess a wrong meaning, and a wrong meaning can mislead later steps.",
    ),
    "dataset.set_dictionary_row": Checkpoint(
        decides="Change what one column means or how it is used.",
        why="The meaning, type, unit and role of a column decide how the analysis treats it.",
        if_approved=(
            "The change is saved in the data dictionary. A rule you add, such as a valid range, "
            "is run on the table at once as a data check."
        ),
        risk="A wrong role or type can make a later analysis use the column in the wrong way.",
    ),
    "dataset.confirm_key_meaning": Checkpoint(
        decides="Confirm what a model said a key column means.",
        why="A key column identifies rows or links two sources, so a wrong meaning can join the "
        "wrong rows.",
        if_approved="The meaning is marked as confirmed by you and kept.",
        risk="If the meaning is wrong, joins and counts built on this key are wrong with no "
        "warning.",
    ),
    "dataset.set_source_attributes": Checkpoint(
        idea=(
            "External validity is how far a result reaches beyond the people measured. It "
            "depends on how the data was collected and who the sample stands for (Shadish, "
            "Cook and Campbell, 2002)."
        ),
        decides="State how your data was collected and what larger group it comes from.",
        why="Whether the data comes from self-report, an instrument or records changes how far "
        "its results can be trusted, and the larger group says who the results can speak for.",
        if_approved="The statement is saved. The verdict on whether the data fits your question "
        "reads it.",
        risk="A statement that is too favourable makes the data look fitter than it is.",
    ),
    "dataset.set_survey_design": Checkpoint(
        decides="Say whether a column is a weight, a cluster or a stratum of your survey.",
        why="Some columns look like a survey weight, a sampling cluster (such as a school) or a "
        "stratum. Only you know how the sample was drawn. Results that ignore the design can be "
        "too precise or biased.",
        if_approved="The column is saved as that part of the survey design on the data card, "
        "and later analyses use it. Answer none if it is not part of the design.",
        risk="A wrong answer makes every later analysis weight or group the rows wrongly. "
        "Without an answer, analyses do not use this column as part of the design and the data "
        "card says so.",
        yours=True,
    ),
    "dataset.set_provenance": Checkpoint(
        decides="Confirm or correct where your data came from: who collected it, when, where and "
        "how; how the people were sampled; what one row is; the licence and how to cite it, if "
        "any; and how each group of columns was measured. What the documents say is filled in "
        "for you to check. Answer only what you know.",
        why="A methods section needs these, and only you know them, so the assistant must not "
        "guess. Every part is optional and nothing waits on it.",
        if_approved="Your answers are saved and printed on the data card and in the dataset "
        "snapshot, and the statements about the source shown with them are confirmed. A part you "
        "leave out is recorded as not stated by you and is listed as a limit of the data.",
        risk="A wrong answer puts a false statement about the origin of the data on the card.",
        yours=True,
    ),
    "dataset.state_blank_meaning": Checkpoint(
        decides="Say what an empty cell of a column means, from a sentence of your documents.",
        why="A survey may leave a cell empty on purpose, for example when an empty answer means "
        "zero. The sentence quoted from the document is the reason.",
        if_approved="The meaning and its quote go on the data card as an open point. No cell is "
        "filled.",
        risk="A meaning read wrongly points you to the wrong reading of those empty cells.",
    ),
    "dataset.confirm_sensitive": Checkpoint(
        decides="Say whether a column holds a sensitive attribute of a person.",
        why="Code marked this column from its name or values as sex or gender, ethnicity or "
        "race, income, health or religion. Only you know whether it is one.",
        if_approved="The mark is confirmed on the data card. Answer no to remove the mark. "
        "A difference found between the groups of a marked column is then worded as an observed "
        "difference between groups, not a property of the group.",
        risk="A wrong answer leaves a sensitive column unmarked, or marks a harmless column. "
        "Without an answer, the code's mark stays and the card says it is not confirmed.",
        yours=True,
    ),
    "dataset.propose_check": Checkpoint(
        decides="Add a check that the data must pass.",
        why="Checks find values that cannot be right, such as impossible or missing values.",
        if_approved=(
            "Code runs the check on the table at once. Rows that fail are recorded as an anomaly. "
            "The data itself is not changed."
        ),
        risk="A badly chosen check can flag good values or miss bad ones.",
    ),
    "dataset.replace_check": Checkpoint(
        decides="Replace a check the assistant proposed by a corrected one.",
        why="A check whose rule is wrong flags good values, and most rows then fail it.",
        if_approved=(
            "Code runs the new check on the table at once and the old check stops counting. A "
            "cleaning step that set values to missing under the old check is taken back."
        ),
        risk="A corrected rule that is too loose can miss values that are wrong.",
    ),
    "dataset.record_no_rule": Checkpoint(
        decides="Record that a numeric column has no valid range or no unit.",
        why="Each numeric column needs a unit, and each numeric covariate a range, or a stated "
        "reason that it has none; an exposure or outcome always needs a range.",
        if_approved="The reason is saved and the missing range or unit is accepted as intended.",
        risk="If a range or unit does exist, skipping it lets wrong values pass unchecked.",
    ),
    "dataset.write_recipe_step": Checkpoint(
        decides="Change one step of the cleaning recipe: add it or take it back, as shown.",
        why="Cleaning fixes values that are plainly wrong, and each step answers an anomaly found "
        "in the data.",
        if_approved="A step added joins the recipe, a step taken back leaves it, and the cleaned "
        "table of every later stage follows. No step ever selects rows.",
        risk="A step that fixes a value that was in fact correct changes your results, and "
        "taking back a step that fixed a wrong value leaves that value wrong.",
    ),
    "dataset.record_requirement": Checkpoint(
        decides="Tell the analysis plan that a stated rule rules out some values of a column.",
        why="Cleaning does not cut values the plan depends on, so the plan has to deal with them.",
        if_approved="The analysis plan must handle these values. No value changes now.",
        risk="A requirement based on a wrong rule makes the plan treat correct values as wrong.",
    ),
    "dataset.answer_word": Checkpoint(
        decides="Say what this word means in the columns that hold it.",
        why="The file reader read the word as an empty cell, but in these columns it may be a real "
        "answer. One answer covers every column named.",
        if_approved="As no answer: the cells stay empty and nothing changes. As a real answer: it "
        "becomes an answer in those columns in every later stage.",
        risk="If the word is read the wrong way, real answers are lost or empty cells are counted "
        "as answers.",
    ),
    "dataset.confirm_rule": Checkpoint(
        decides="Say whether a rule about the values of a column is true of your data.",
        why="Only a rule you confirm can set a value to missing.",
        if_approved="The rule counts as yours, and values that break it may be set to missing.",
        risk="If the rule is wrong, correct values can be set to missing.",
    ),
    "dataset.propose_questions": Checkpoint(
        decides="Let a model suggest research questions for your data.",
        why="Good questions match what the columns can answer.",
        if_approved=(
            "A model reads the data card and suggests questions that use real column names. "
            "Code counts the complete rows for each. You still choose the question."
        ),
        risk="A suggested question can look sound but rest on columns that are weak or incomplete.",
    ),
    "dataset.map_question": Checkpoint(
        decides="Link your question to the columns that answer it.",
        why="Each part of the question, such as the exposure and the outcome, needs a column "
        "that measures it, exactly or only as a stand-in.",
        if_approved="The links are saved and the columns take their roles from them.",
        risk="A stand-in column that measures something else can change what the question means.",
    ),
    "dataset.confirm_roles": Checkpoint(
        decides="Confirm which column is the exposure of your question.",
        why="Every later number is about this column and the outcome. A column that only looks "
        "like the right one makes the whole study answer another question. The outcome is "
        "confirmed when you approve it in the next question.",
        if_approved="The exposure is marked as confirmed by you, and the data card stops saying "
        "that nobody confirmed it.",
        risk="A wrong exposure is carried into the hypothesis and the design with your name on it.",
        otherwise="Type which column is wrong; the agent maps the question again.",
    ),
    "dataset.explain_finding": Checkpoint(
        decides="Put the reason a finding of the screening holds into words.",
        why="Empty cells that follow the structure of the questionnaire mean something other than "
        "missing answers.",
        if_approved="The sentence is kept beside the finding as a reading of the file and goes "
        "into the limits of the question. It is never taken as a fact.",
        risk="A reading that sounds right can be wrong about why the people were not asked.",
    ),
    "dataset.quote_method": Checkpoint(
        decides="Note what the documentation says of how the data came to be.",
        why="How people were recruited, when the data were collected and how a column is measured "
        "decide whom a result can speak for.",
        if_approved="The sentence and its passage go on the data card as a reading of the "
        "documents. No limit is removed.",
        risk="A passage can be read too widely, so a limit of the data may seem to be lifted.",
    ),
    "dataset.add_card_line": Checkpoint(
        decides="Put a limit or a note you asked for on the data card.",
        why="A request of your note can ask the card to say something no check computes.",
        if_approved="The line goes on the data card as your own words, with the request that "
        "asked for it; a limit also joins the limits of the table.",
        risk="A line states what you said, not what the data show.",
    ),
    "dataset.group_labels": Checkpoint(
        decides="Propose groups for the many labels of a column.",
        why="Many labels with few people each are too thin to compare; grouping them by "
        "meaning makes a comparison possible.",
        if_approved="The groups go on the data card as a proposal. No column is made and the "
        "data do not change.",
        risk="A grouping can hide a difference between the labels that matters to your question.",
    ),
    "dataset.propose_variant": Checkpoint(
        decides="Offer variants of your question that more rows can answer.",
        why="Most rows leave a column of your question empty, so few rows can answer it.",
        if_approved="The variants go on the data card as options. Your question is not "
        "changed and nothing is applied.",
        risk="A stand-in column can measure something other than what your question means.",
    ),
    "dataset.record_leads": Checkpoint(
        decides="Note what the data show that bears on your question.",
        why="A difference between the groups of your question, or a column that may change an "
        "effect, is worth knowing before hypotheses are formed.",
        if_approved="Code computes each relation on the exploration rows only, and the leads go "
        "to the hypothesis stage as exploratory notes. Your question is not changed.",
        risk="A relation can come from chance or from how the people were chosen; a lead is "
        "never a finding.",
    ),
    "dataset.scan_relations": Checkpoint(
        decides="See how the columns of your question relate to the others.",
        why="A difference between groups or a column that repeats another is worth knowing "
        "before leads and questions are chosen.",
        if_approved="Code computes the relations on the exploration rows only; nothing is "
        "recorded and your question is not changed.",
        risk="A relation on exploration rows can come from chance; it is read as a hint, never "
        "as a finding.",
    ),
    "dataset.read_sample": Checkpoint(
        decides="Look at a few rows of public data to see how the cells are written.",
        why="Only public data that are already on the platform may be read this way; any "
        "other data stay aggregate only.",
        if_approved="The rows are read for this run and never copied into a published file.",
        risk="A row can hold something personal even in public data, so identifiers and "
        "free text are never read.",
    ),
    "dataset.encode_order": Checkpoint(
        decides="Code the ordered text labels of a column as numbers.",
        why="A column such as years of experience written as words cannot be read as a number "
        "until each label has one.",
        if_approved="The coding goes on the data card as a proposal for you to confirm. The "
        "values of the column do not change.",
        risk="The number of an open label such as 'more than fifty years' is only a floor, so a "
        "mean can come out too low.",
    ),
    "dataset.undo_kind_fix": Checkpoint(
        decides="Undo a change code made to the values of a column.",
        why="Code set to missing the few values that lie outside the limits of the column's "
        "kind, such as an age above any person's; you may know they are right.",
        if_approved="The values come back. The check stays, and the values that fail it are a "
        "finding on the data card.",
        risk="A value that really is wrong stays in the table and can pull a result.",
    ),
    "dataset.ask_population": Checkpoint(
        decides="Say who your question is about.",
        why="The result speaks only for the people you choose, so this choice sets whom every "
        "later stage can make a claim about.",
        if_approved="The people you choose become the population of your question. The table "
        "keeps every row, and code counts the rows of that population.",
        risk="A column that only looks like the right one can narrow the question to the wrong "
        "people.",
        otherwise="Take the first option, and the run records that you did not confirm it.",
        yours=True,
    ),
    "dataset.confirm_timing": Checkpoint(
        decides="Say when each column was recorded, relative to your exposure.",
        why="Whether a column came before, with or after the exposure decides whether it can be "
        "adjusted for or is itself a result of the exposure, and only you may know it.",
        if_approved="The times you accept become your confirmed record and later stages do not "
        "ask them again.",
        risk="A wrong time can make a later stage adjust for a column the exposure changed.",
        otherwise="The times stay proposals from the documentation and a limit of the data card.",
        yours=True,
    ),
    "dataset.confirm_floor": Checkpoint(
        decides="Say whether the 0s of your outcome are real scores or missing values.",
        why="A 0 may be the lowest score or a measure that was never taken, and only you know "
        "which.",
        if_approved="Your reading is kept with the file. The values never change.",
        risk="Reading real scores as missing, or the reverse, shifts what the outcome means.",
        otherwise="The 0s stay real 0s, with their limit, and a later stage also analyses "
        "without them.",
        yours=True,
    ),
    "dataset.confirm_codes": Checkpoint(
        decides="Say whether a recorded value such as 0 stands for a missing answer or is real.",
        why="A value far from the rest of a column may be a code for a measure nobody took, and "
        "only you know which.",
        if_approved="Your reading is kept with the file and a later run does not ask again. The "
        "values never change.",
        risk="Reading a real value as missing, or the reverse, shifts what the column means.",
        otherwise="The values stay, with their limit, and a later stage also analyses without "
        "them.",
        yours=True,
    ),
    "dataset.confirm_provenance": Checkpoint(
        decides="Confirm where your data came from, as read from your documents and notes.",
        why="Only you know where the data came from, so the assistant must not guess it.",
        if_approved="Your answers are saved on the data card and the statements about the source "
        "shown with them are confirmed.",
        risk="A wrong answer puts a false statement about the origin of the data on the card.",
        otherwise="The data card says the origin is not stated by you.",
        yours=True,
    ),
    "dataset.define_outcome": Checkpoint(
        idea=(
            "A study answers one question about one outcome, so you name it before you see "
            "results. If you pick the outcome after looking, a chance pattern can pass for a "
            "finding (Gelman and Loken, 2013)."
        ),
        decides="Choose the outcome column of your study.",
        why="The outcome is the result you want to explain. Every later stage builds on it.",
        if_approved=(
            "The column is fixed as the outcome. Code then flags columns that predict it almost "
            "perfectly."
        ),
        risk="A wrong outcome means the whole study answers the wrong question.",
    ),
    "dataset.join_public_data": Checkpoint(
        decides="Join your data to a second source on a shared key.",
        why="A join adds columns your data lacks, but it can also drop or duplicate rows.",
        if_approved="The join is recorded. Code computes how many rows match and how many do not.",
        risk="A key that does not mean the same in both sources joins the wrong rows.",
    ),
    "dataset.harmonise_pair": Checkpoint(
        decides="Pair a column of your data with the matching column of the validation source.",
        why="The validation source can check a result only if both columns measure the same thing "
        "in the same way.",
        if_approved="The pairing and its mapping of values are saved. Nothing is joined.",
        risk="A pair that measures different things makes the check look better or worse than "
        "it is.",
    ),
    "dataset.accept_fitness": Checkpoint(
        decides="Accept the verdict on whether your data fits your question.",
        why="Code computed the verdict from the question map, the split and how the data was "
        "collected.",
        if_approved="The verdict is recorded as accepted.",
        risk="A verdict can hide limits that matter, and the data may not answer your question "
        "well. Read the limits first.",
    ),
    "dataset.read_document": Checkpoint(
        decides="Read the documentation that came with your dataset.",
        why="A rule stated there can correct a wrong value, and only a passage that really stands "
        "there counts.",
        if_approved="The assistant reads the text. Nothing in your data changes.",
        risk="A scanned or partly unreadable document gives less to quote, so more rules stay "
        "findings.",
    ),
    "dataset.search_public_data": Checkpoint(
        decides="Search public data repositories for datasets.",
        why="Another dataset can replace missing data, fill a gap in your question or show whether "
        "your sample is typical.",
        if_approved="Code searches repository descriptions only and ranks the results. Nothing "
        "is downloaded.",
        risk="A search can miss a good dataset, and a top-ranked one can still fit your question "
        "badly.",
    ),
    "dataset.import_public_data": Checkpoint(
        decides="Import a public dataset as the main data of this run.",
        why="This run has no data yet, so a public dataset can stand in for it.",
        if_approved=(
            "The dataset is downloaded and used as your main source. It stays tentative until you "
            "accept the fitness verdict."
        ),
        risk="A dataset you did not collect may not match your population or may use a licence you "
        "cannot use.",
    ),
}

#: The topic label of each question, at most 12 characters: with it the question has the full frame
#: (a label, a description for each option, the approval first and marked).
HEADERS: dict[str, str] = {
    "dataset.describe_columns": "Meanings",
    "dataset.set_dictionary_row": "Column",
    "dataset.confirm_key_meaning": "Key column",
    "dataset.set_source_attributes": "Source",
    "dataset.set_survey_design": "Survey",
    "dataset.set_provenance": "Provenance",
    "dataset.state_blank_meaning": "Blank cells",
    "dataset.confirm_sensitive": "Sensitive",
    "dataset.propose_check": "Data check",
    "dataset.replace_check": "Data check",
    "dataset.record_no_rule": "No rule",
    "dataset.write_recipe_step": "Cleaning",
    "dataset.record_requirement": "Requirement",
    "dataset.answer_word": "Word",
    "dataset.confirm_rule": "Rule",
    "dataset.propose_questions": "Questions",
    "dataset.map_question": "Question",
    "dataset.confirm_roles": "Roles",
    "dataset.explain_finding": "Finding",
    "dataset.quote_method": "Method",
    "dataset.add_card_line": "Card line",
    "dataset.group_labels": "Groups",
    "dataset.propose_variant": "Variants",
    "dataset.record_leads": "Leads",
    "dataset.scan_relations": "Relations",
    "dataset.read_sample": "Sample",
    "dataset.undo_kind_fix": "Undo",
    "dataset.encode_order": "Order",
    "dataset.ask_population": "Audience",
    "dataset.confirm_timing": "Timing",
    "dataset.confirm_floor": "Zeros",
    "dataset.confirm_codes": "Codes",
    "dataset.confirm_provenance": "Provenance",
    "dataset.define_outcome": "Outcome",
    "dataset.join_public_data": "Join",
    "dataset.harmonise_pair": "Pairing",
    "dataset.accept_fitness": "Verdict",
    "dataset.read_document": "Document",
    "dataset.search_public_data": "Search",
    "dataset.import_public_data": "Import",
}
#: The topic label of the question at the end of the stage.
STAGE_REVIEW_HEADER = "Stage review"

#: The topic label of the question at the end of the stage, in Vietnamese.
STAGE_REVIEW_HEADER_VI = "Rà soát bước"

#: The topic label of each question in Vietnamese, at most 12 characters.
_HEADERS_VI: dict[str, str] = {
    "dataset.describe_columns": "Ý nghĩa cột",
    "dataset.set_dictionary_row": "Cột",
    "dataset.confirm_key_meaning": "Cột khóa",
    "dataset.set_source_attributes": "Nguồn",
    "dataset.set_survey_design": "Khảo sát",
    "dataset.set_provenance": "Nguồn gốc",
    "dataset.state_blank_meaning": "Ô trống",
    "dataset.confirm_sensitive": "Nhạy cảm",
    "dataset.propose_check": "Kiểm tra",
    "dataset.replace_check": "Kiểm tra",
    "dataset.record_no_rule": "Không quy tắc",
    "dataset.write_recipe_step": "Làm sạch",
    "dataset.record_requirement": "Yêu cầu",
    "dataset.answer_word": "Từ",
    "dataset.confirm_rule": "Quy tắc",
    "dataset.propose_questions": "Câu hỏi",
    "dataset.map_question": "Câu hỏi",
    "dataset.confirm_roles": "Vai trò",
    "dataset.explain_finding": "Phát hiện",
    "dataset.quote_method": "Phương pháp",
    "dataset.add_card_line": "Dòng thẻ",
    "dataset.group_labels": "Nhóm nhãn",
    "dataset.propose_variant": "Biến thể",
    "dataset.record_leads": "Gợi ý",
    "dataset.scan_relations": "Quan hệ",
    "dataset.read_sample": "Dòng mẫu",
    "dataset.undo_kind_fix": "Hoàn tác",
    "dataset.encode_order": "Thứ tự",
    "dataset.ask_population": "Đối tượng",
    "dataset.confirm_timing": "Thời điểm",
    "dataset.confirm_floor": "Số 0",
    "dataset.confirm_codes": "Mã",
    "dataset.confirm_provenance": "Nguồn gốc",
    "dataset.define_outcome": "Kết quả",
    "dataset.join_public_data": "Nối dữ liệu",
    "dataset.harmonise_pair": "Ghép cặp",
    "dataset.accept_fitness": "Kết luận",
    "dataset.read_document": "Tài liệu",
    "dataset.search_public_data": "Tìm kiếm",
    "dataset.import_public_data": "Nhập dữ liệu",
}

#: What each checkpoint's request is done by, as a phrase after "đã xong bởi".
_LABELS_VI = {
    "dataset.describe_columns": "việc mô hình viết ý nghĩa của các cột",
    "dataset.set_dictionary_row": "đổi ý nghĩa hoặc cách dùng của một cột",
    "dataset.confirm_key_meaning": "xác nhận ý nghĩa mô hình nêu cho một cột khóa",
    "dataset.set_source_attributes": "nêu cách thu thập dữ liệu và nhóm lớn hơn nó thuộc về",
    "dataset.set_survey_design": "nói một cột là trọng số, cụm hay tầng của khảo sát",
    "dataset.set_provenance": "xác nhận hoặc sửa nguồn gốc của dữ liệu",
    "dataset.state_blank_meaning": "nói một ô trống của cột có nghĩa gì",
    "dataset.confirm_sensitive": "nói một cột có chứa thuộc tính nhạy cảm của một người không",
    "dataset.propose_check": "thêm một kiểm tra mà dữ liệu phải qua",
    "dataset.replace_check": "thay một kiểm tra đề xuất bằng bản đã sửa",
    "dataset.record_no_rule": "ghi rằng một cột số không có khoảng hợp lệ hoặc đơn vị",
    "dataset.write_recipe_step": "đổi một bước của công thức làm sạch",
    "dataset.record_requirement": "báo cho kế hoạch phân tích một quy tắc loại một số giá trị",
    "dataset.answer_word": "nói một từ có nghĩa gì trong các cột chứa nó",
    "dataset.confirm_rule": "nói một quy tắc về giá trị của cột có đúng với dữ liệu không",
    "dataset.propose_questions": "việc mô hình gợi ý câu hỏi nghiên cứu",
    "dataset.map_question": "nối câu hỏi của bạn với các cột trả lời nó",
    "dataset.confirm_roles": "xác nhận cột nào là yếu tố nghiên cứu của câu hỏi",
    "dataset.explain_finding": "diễn giải lý do một phát hiện của bước sàng lọc đúng",
    "dataset.quote_method": "ghi lại tài liệu nói gì về cách dữ liệu hình thành",
    "dataset.add_card_line": "đưa một giới hạn hoặc ghi chú bạn yêu cầu lên thẻ dữ liệu",
    "dataset.group_labels": "đề xuất nhóm cho nhiều nhãn của một cột",
    "dataset.propose_variant": "đưa ra các biến thể câu hỏi mà nhiều dòng hơn trả lời được",
    "dataset.record_leads": "ghi lại những gì dữ liệu cho thấy có liên quan đến câu hỏi của bạn",
    "dataset.scan_relations": "xem các cột liên quan với nhau ra sao trên các dòng khám phá",
    "dataset.read_sample": "xem vài dòng dữ liệu công khai để biết các ô được viết ra sao",
    "dataset.encode_order": "mã hóa các nhãn chữ có thứ tự của một cột thành số",
    "dataset.undo_kind_fix": "hoàn tác một thay đổi mã đã làm trên giá trị của một cột",
    "dataset.ask_population": "nói câu hỏi của bạn nói về ai",
    "dataset.confirm_timing": "nói từng cột được ghi lại khi nào so với yếu tố nghiên cứu",
    "dataset.confirm_floor": "nói các số 0 của kết quả là điểm thật hay giá trị thiếu",
    "dataset.confirm_codes": "nói một giá trị đã ghi như 0 là câu trả lời thiếu hay giá trị thật",
    "dataset.confirm_provenance": "xác nhận dữ liệu đến từ đâu",
    "dataset.define_outcome": "chọn cột kết quả của nghiên cứu",
    "dataset.join_public_data": "nối dữ liệu của bạn với nguồn thứ hai qua khóa chung",
    "dataset.harmonise_pair": "ghép một cột của bạn với cột tương ứng của nguồn kiểm chứng",
    "dataset.accept_fitness": "chấp nhận kết luận dữ liệu có hợp với câu hỏi không",
    "dataset.read_document": "đọc tài liệu đi kèm bộ dữ liệu",
    "dataset.search_public_data": "tìm bộ dữ liệu ở các kho dữ liệu công khai",
    "dataset.import_public_data": "nhập một bộ dữ liệu công khai làm dữ liệu chính của lượt chạy",
}

#: What each checkpoint says in Vietnamese: decision, why, what approving does, risk, and the
#: idea and what follows a refusal where the English frame has them.
_FRAMES_VI: dict[str, dict[str, str]] = {
    "dataset.describe_columns": {
        "decides": "Để một mô hình viết ý nghĩa các cột của dữ liệu bạn.",
        "why": "Ý nghĩa rõ ràng của mỗi cột giúp các bước sau không đọc sai dữ liệu.",
        "if_approved": "Mô hình đọc tên cột, nhãn và số lần xuất hiện của giá trị, không bao giờ "
        "đọc một dòng dữ liệu, và viết ý nghĩa cho mỗi cột chưa có.",
        "risk": "Mô hình có thể đoán sai ý nghĩa, và ý nghĩa sai có thể dẫn các bước sau đi lạc.",
    },
    "dataset.set_dictionary_row": {
        "decides": "Đổi ý nghĩa hoặc cách dùng của một cột.",
        "why": "Ý nghĩa, kiểu, đơn vị và vai trò của một cột quyết định phân tích đối xử với nó "
        "thế nào.",
        "if_approved": "Thay đổi được lưu vào từ điển dữ liệu. Một quy tắc bạn thêm, như khoảng "
        "hợp lệ, được chạy ngay trên bảng như một kiểm tra dữ liệu.",
        "risk": "Một vai trò hay kiểu sai có thể khiến phân tích sau dùng cột theo cách sai.",
    },
    "dataset.confirm_key_meaning": {
        "decides": "Xác nhận ý nghĩa mô hình nêu cho một cột khóa.",
        "why": "Một cột khóa xác định các dòng hoặc nối hai nguồn, nên ý nghĩa sai có thể nối sai "
        "dòng.",
        "if_approved": "Ý nghĩa được đánh dấu là bạn đã xác nhận và được giữ.",
        "risk": "Nếu ý nghĩa sai, các phép nối và số đếm xây trên khóa này sai mà không có cảnh "
        "báo.",
    },
    "dataset.set_source_attributes": {
        "idea": "Tính giá trị ngoài mẫu là kết quả đi xa đến đâu ngoài những người được đo. Nó "
        "phụ thuộc vào cách thu thập dữ liệu và mẫu đại diện cho ai (Shadish, Cook và "
        "Campbell, 2002).",
        "decides": "Nêu dữ liệu của bạn được thu thập thế nào và thuộc về nhóm lớn hơn nào.",
        "why": "Dữ liệu đến từ tự báo cáo, một dụng cụ hay hồ sơ làm đổi mức đáng tin của kết "
        "quả, và nhóm lớn hơn cho biết kết quả nói thay cho ai.",
        "if_approved": "Phần nêu được lưu. Kết luận về việc dữ liệu có hợp với câu hỏi của bạn "
        "đọc nó.",
        "risk": "Một phần nêu quá thuận lợi làm dữ liệu trông hợp hơn thực tế.",
    },
    "dataset.set_survey_design": {
        "decides": "Nói một cột là trọng số, cụm hay tầng của khảo sát của bạn.",
        "why": "Một số cột trông như trọng số khảo sát, cụm chọn mẫu (như một trường học) hoặc "
        "tầng. Chỉ bạn biết mẫu được chọn thế nào. Kết quả bỏ qua thiết kế có thể quá chính xác "
        "hoặc lệch.",
        "if_approved": "Cột được lưu là phần đó của thiết kế khảo sát trên thẻ dữ liệu, và các "
        "phân tích sau dùng nó. Trả lời không nếu nó không thuộc thiết kế.",
        "risk": "Một câu trả lời sai khiến mọi phân tích sau gán trọng số hoặc nhóm các dòng "
        "sai. Không có câu trả lời, các phân tích không dùng cột này như một phần của thiết kế "
        "và thẻ dữ liệu nói rõ điều đó.",
    },
    "dataset.set_provenance": {
        "decides": "Xác nhận hoặc sửa nguồn gốc dữ liệu của bạn: ai thu thập, khi nào, ở đâu và "
        "thế nào; cách chọn người tham gia; một dòng là gì; giấy phép và cách trích dẫn nếu có; "
        "và từng nhóm cột được đo ra sao. Điều tài liệu nói đã được điền sẵn để bạn kiểm tra. "
        "Chỉ trả lời điều bạn biết.",
        "why": "Phần phương pháp cần những điều này, và chỉ bạn biết chúng, nên trợ lý không được "
        "đoán. Mỗi phần đều tùy chọn và không gì chờ nó.",
        "if_approved": "Câu trả lời của bạn được lưu và in trên thẻ dữ liệu và trong bản chụp "
        "dữ liệu, và các câu nêu về nguồn đi kèm được xác nhận. Phần bạn bỏ trống được ghi là "
        "bạn không nêu và được liệt kê như một giới hạn của dữ liệu.",
        "risk": "Một câu trả lời sai đặt một câu nêu sai về nguồn gốc dữ liệu lên thẻ.",
    },
    "dataset.state_blank_meaning": {
        "decides": "Nói một ô trống của một cột có nghĩa gì, dựa trên một câu trong tài liệu của "
        "bạn.",
        "why": "Một khảo sát có thể cố ý để trống một ô, ví dụ khi câu trả lời trống nghĩa là "
        "không. Câu trích từ tài liệu là lý do.",
        "if_approved": "Ý nghĩa và đoạn trích được ghi lên thẻ dữ liệu như một điểm còn mở. Không "
        "ô nào được điền.",
        "risk": "Một ý nghĩa đọc sai dẫn bạn đến cách đọc sai các ô trống đó.",
    },
    "dataset.confirm_sensitive": {
        "decides": "Nói một cột có chứa thuộc tính nhạy cảm của một người không.",
        "why": "Code đã đánh dấu cột này từ tên hoặc giá trị là giới tính, dân tộc hay chủng "
        "tộc, thu nhập, sức khỏe hoặc tôn giáo. Chỉ bạn biết nó có phải vậy không.",
        "if_approved": "Dấu được xác nhận trên thẻ dữ liệu. Trả lời không để bỏ dấu. Một khác "
        "biệt tìm thấy giữa các nhóm của một cột được đánh dấu sẽ được viết là khác biệt quan "
        "sát giữa các nhóm, không phải đặc tính của nhóm.",
        "risk": "Một câu trả lời sai để một cột nhạy cảm không được đánh dấu, hoặc đánh dấu một "
        "cột vô hại. Không có câu trả lời, dấu của code giữ nguyên và thẻ nói nó chưa được xác "
        "nhận.",
    },
    "dataset.propose_check": {
        "decides": "Thêm một kiểm tra mà dữ liệu phải qua.",
        "why": "Các kiểm tra tìm giá trị không thể đúng, như giá trị bất khả hoặc thiếu.",
        "if_approved": "Code chạy kiểm tra ngay trên bảng. Các dòng không qua được ghi là một "
        "bất thường. Bản thân dữ liệu không đổi.",
        "risk": "Một kiểm tra chọn kém có thể đánh dấu giá trị tốt hoặc bỏ sót giá trị xấu.",
    },
    "dataset.replace_check": {
        "decides": "Thay một kiểm tra trợ lý đề xuất bằng bản đã sửa.",
        "why": "Một kiểm tra có quy tắc sai đánh dấu giá trị tốt, và hầu hết các dòng không qua "
        "nó.",
        "if_approved": "Code chạy kiểm tra mới ngay trên bảng và kiểm tra cũ thôi được tính. Một "
        "bước làm sạch đã đặt giá trị thành thiếu theo kiểm tra cũ được hoàn lại.",
        "risk": "Một quy tắc đã sửa mà quá lỏng có thể bỏ sót giá trị sai.",
    },
    "dataset.record_no_rule": {
        "decides": "Ghi rằng một cột số không có khoảng hợp lệ hoặc không có đơn vị.",
        "why": "Mỗi cột số cần một đơn vị, và mỗi biến số đồng biến cần một khoảng, hoặc một lý "
        "do nêu rõ là không có; yếu tố hoặc kết quả luôn cần một khoảng.",
        "if_approved": "Lý do được lưu và khoảng hoặc đơn vị còn thiếu được chấp nhận là chủ ý.",
        "risk": "Nếu khoảng hoặc đơn vị có tồn tại, bỏ qua nó để giá trị sai lọt qua không bị "
        "kiểm.",
    },
    "dataset.write_recipe_step": {
        "decides": "Đổi một bước của công thức làm sạch: thêm hoặc hoàn lại, như được nêu.",
        "why": "Làm sạch sửa các giá trị rõ ràng sai, và mỗi bước trả lời một bất thường tìm "
        "thấy trong dữ liệu.",
        "if_approved": "Một bước thêm vào nhập công thức, một bước hoàn lại rời khỏi nó, và bảng "
        "đã làm sạch của mọi bước sau theo đó. Không bước nào chọn dòng.",
        "risk": "Một bước sửa một giá trị thật ra đúng làm đổi kết quả của bạn, và hoàn lại một "
        "bước đã sửa giá trị sai để giá trị đó sai.",
    },
    "dataset.record_requirement": {
        "decides": "Báo cho kế hoạch phân tích rằng một quy tắc đã nêu loại một số giá trị của "
        "một cột.",
        "why": "Làm sạch không cắt các giá trị mà kế hoạch dựa vào, nên kế hoạch phải xử lý chúng.",
        "if_approved": "Kế hoạch phân tích phải xử lý các giá trị này. Không giá trị nào đổi "
        "bây giờ.",
        "risk": "Một yêu cầu dựa trên quy tắc sai khiến kế hoạch coi giá trị đúng là sai.",
    },
    "dataset.answer_word": {
        "decides": "Nói từ này có nghĩa gì trong các cột chứa nó.",
        "why": "Bộ đọc tệp đọc từ này là một ô trống, nhưng trong các cột này nó có thể là một "
        "câu trả lời thật. Một câu trả lời áp cho mọi cột được nêu.",
        "if_approved": "Là không có câu trả lời: các ô vẫn trống và không gì đổi. Là một câu "
        "trả lời thật: nó thành một câu trả lời trong các cột đó ở mọi bước sau.",
        "risk": "Nếu từ bị đọc sai chiều, câu trả lời thật bị mất hoặc ô trống bị tính là câu "
        "trả lời.",
    },
    "dataset.confirm_rule": {
        "decides": "Nói một quy tắc về giá trị của một cột có đúng với dữ liệu của bạn không.",
        "why": "Chỉ một quy tắc bạn xác nhận mới có thể đặt một giá trị thành thiếu.",
        "if_approved": "Quy tắc được tính là của bạn, và các giá trị vi phạm nó có thể bị đặt "
        "thành thiếu.",
        "risk": "Nếu quy tắc sai, giá trị đúng có thể bị đặt thành thiếu.",
    },
    "dataset.propose_questions": {
        "decides": "Để một mô hình gợi ý câu hỏi nghiên cứu cho dữ liệu của bạn.",
        "why": "Câu hỏi tốt khớp với điều các cột trả lời được.",
        "if_approved": "Một mô hình đọc thẻ dữ liệu và gợi ý các câu hỏi dùng tên cột thật. Code "
        "đếm các dòng đầy đủ cho từng câu. Bạn vẫn là người chọn câu hỏi.",
        "risk": "Một câu hỏi gợi ý có thể trông chắc nhưng dựa trên các cột yếu hoặc thiếu.",
    },
    "dataset.map_question": {
        "decides": "Nối câu hỏi của bạn với các cột trả lời nó.",
        "why": "Mỗi phần của câu hỏi, như yếu tố và kết quả, cần một cột đo nó, chính xác hoặc "
        "chỉ như một cột thay thế.",
        "if_approved": "Các liên kết được lưu và các cột nhận vai trò từ đó.",
        "risk": "Một cột thay thế đo thứ khác có thể làm đổi ý nghĩa của câu hỏi.",
    },
    "dataset.confirm_roles": {
        "decides": "Xác nhận cột nào là yếu tố nghiên cứu của câu hỏi bạn.",
        "why": "Mọi con số sau đều nói về cột này và kết quả. Một cột chỉ trông như đúng khiến cả "
        "nghiên cứu trả lời một câu hỏi khác. Kết quả được xác nhận khi bạn chấp thuận nó ở "
        "câu hỏi kế tiếp.",
        "if_approved": "Yếu tố được đánh dấu là bạn đã xác nhận, và thẻ dữ liệu thôi nói rằng "
        "không ai xác nhận nó.",
        "risk": "Một yếu tố sai được mang vào giả thuyết và thiết kế với tên bạn trên đó.",
        "otherwise": "Gõ cột nào sai; agent sẽ nối lại câu hỏi.",
    },
    "dataset.explain_finding": {
        "decides": "Nêu bằng lời lý do một phát hiện của bước sàng lọc đúng.",
        "why": "Các ô trống theo cấu trúc của bảng hỏi có nghĩa khác với câu trả lời thiếu.",
        "if_approved": "Câu được giữ bên cạnh phát hiện như một cách đọc tệp và đi vào các giới "
        "hạn của câu hỏi. Nó không bao giờ được coi là một sự thật.",
        "risk": "Một cách đọc nghe đúng có thể sai về lý do người ta không được hỏi.",
    },
    "dataset.quote_method": {
        "decides": "Ghi lại tài liệu nói gì về cách dữ liệu hình thành.",
        "why": "Cách tuyển người, thời điểm thu thập và cách đo một cột quyết định kết quả nói "
        "thay cho ai.",
        "if_approved": "Câu và đoạn trích được ghi lên thẻ dữ liệu như một cách đọc tài liệu. "
        "Không giới hạn nào bị gỡ.",
        "risk": "Một đoạn có thể bị đọc quá rộng, khiến một giới hạn của dữ liệu tưởng như được "
        "gỡ.",
    },
    "dataset.add_card_line": {
        "decides": "Đưa một giới hạn hoặc ghi chú bạn yêu cầu lên thẻ dữ liệu.",
        "why": "Một yêu cầu trong ghi chú của bạn có thể đòi thẻ nói điều mà không kiểm tra nào "
        "tính ra.",
        "if_approved": "Dòng được đưa lên thẻ dữ liệu bằng lời của chính bạn, kèm yêu cầu đã đòi "
        "nó; một giới hạn cũng nhập vào các giới hạn của bảng.",
        "risk": "Một dòng nêu điều bạn nói, không phải điều dữ liệu cho thấy.",
    },
    "dataset.group_labels": {
        "decides": "Đề xuất nhóm cho nhiều nhãn của một cột.",
        "why": "Nhiều nhãn mỗi nhãn ít người thì quá mỏng để so sánh; gom chúng theo nghĩa làm "
        "cho việc so sánh có thể.",
        "if_approved": "Các nhóm được đưa lên thẻ dữ liệu như một đề xuất. Không cột nào được "
        "tạo và dữ liệu không đổi.",
        "risk": "Một cách gom có thể che một khác biệt giữa các nhãn mà câu hỏi của bạn quan tâm.",
    },
    "dataset.propose_variant": {
        "decides": "Đưa ra các biến thể câu hỏi của bạn mà nhiều dòng hơn trả lời được.",
        "why": "Phần lớn các dòng để trống một cột của câu hỏi, nên ít dòng trả lời được nó.",
        "if_approved": "Các biến thể được đưa lên thẻ dữ liệu như các lựa chọn. Câu hỏi của bạn "
        "không đổi và không gì được áp dụng.",
        "risk": "Một cột thay thế có thể đo thứ khác với điều câu hỏi của bạn muốn nói.",
    },
    "dataset.record_leads": {
        "decides": "Ghi lại những gì dữ liệu cho thấy có liên quan đến câu hỏi của bạn.",
        "why": "Một khác biệt giữa các nhóm của câu hỏi, hoặc một cột có thể làm đổi tác động, "
        "đáng biết trước khi lập giả thuyết.",
        "if_approved": "Code tính từng quan hệ chỉ trên các dòng khám phá, và các gợi ý đi sang "
        "bước giả thuyết như ghi chú khám phá. Câu hỏi của bạn không đổi.",
        "risk": "Một quan hệ có thể do ngẫu nhiên hoặc do cách chọn người; một gợi ý không bao "
        "giờ là một phát hiện.",
    },
    "dataset.scan_relations": {
        "decides": "Xem các cột của câu hỏi bạn liên quan với các cột khác ra sao.",
        "why": "Một khác biệt giữa các nhóm hoặc một cột lặp lại cột khác đáng biết trước khi "
        "chọn gợi ý và câu hỏi.",
        "if_approved": "Code tính các quan hệ chỉ trên các dòng khám phá; không gì được ghi và "
        "câu hỏi của bạn không đổi.",
        "risk": "Một quan hệ trên các dòng khám phá có thể do ngẫu nhiên; nó được đọc như một "
        "gợi ý, không bao giờ là một phát hiện.",
    },
    "dataset.read_sample": {
        "decides": "Xem vài dòng dữ liệu công khai để biết các ô được viết ra sao.",
        "why": "Chỉ dữ liệu công khai đã có trên nền tảng mới được đọc theo cách này; mọi dữ "
        "liệu khác chỉ ở dạng tổng hợp.",
        "if_approved": "Các dòng được đọc cho lượt chạy này và không bao giờ được chép vào tệp "
        "công bố.",
        "risk": "Một dòng có thể chứa điều cá nhân ngay cả trong dữ liệu công khai, nên mã định "
        "danh và văn bản tự do không bao giờ được đọc.",
    },
    "dataset.encode_order": {
        "decides": "Mã hóa các nhãn chữ có thứ tự của một cột thành số.",
        "why": "Một cột như số năm kinh nghiệm viết bằng chữ không đọc như số được cho đến khi "
        "mỗi nhãn có một số.",
        "if_approved": "Cách mã hóa được đưa lên thẻ dữ liệu như một đề xuất để bạn xác nhận. "
        "Giá trị của cột không đổi.",
        "risk": "Số của một nhãn mở như 'hơn năm mươi năm' chỉ là một mức sàn, nên trung bình có "
        "thể ra quá thấp.",
    },
    "dataset.undo_kind_fix": {
        "decides": "Hoàn tác một thay đổi code đã làm trên giá trị của một cột.",
        "why": "Code đặt thành thiếu vài giá trị nằm ngoài giới hạn của loại cột, như tuổi vượt "
        "quá mọi người; bạn có thể biết chúng đúng.",
        "if_approved": "Các giá trị trở lại. Kiểm tra vẫn còn, và các giá trị không qua nó là "
        "một phát hiện trên thẻ dữ liệu.",
        "risk": "Một giá trị thật sự sai ở lại trong bảng và có thể kéo lệch một kết quả.",
    },
    "dataset.ask_population": {
        "decides": "Nói câu hỏi của bạn nói về ai.",
        "why": "Kết quả chỉ nói thay cho những người bạn chọn, nên lựa chọn này quyết định mọi "
        "bước sau có thể đưa ra khẳng định về ai.",
        "if_approved": "Những người bạn chọn thành tổng thể của câu hỏi. Bảng giữ mọi dòng, và "
        "code đếm các dòng của tổng thể đó.",
        "risk": "Một cột chỉ trông như đúng có thể thu hẹp câu hỏi vào nhầm người.",
        "otherwise": "Lấy lựa chọn đầu tiên, và lượt chạy ghi rằng bạn chưa xác nhận.",
    },
    "dataset.confirm_timing": {
        "decides": "Nói từng cột được ghi lại khi nào so với yếu tố nghiên cứu của bạn.",
        "why": "Một cột đến trước, cùng lúc hay sau yếu tố quyết định nó có thể được điều chỉnh "
        "hay chính nó là kết quả của yếu tố, và chỉ bạn có thể biết.",
        "if_approved": "Các thời điểm bạn chấp nhận thành bản ghi đã xác nhận của bạn và các "
        "bước sau không hỏi lại.",
        "risk": "Một thời điểm sai có thể khiến một bước sau điều chỉnh theo một cột mà yếu tố "
        "đã làm đổi.",
        "otherwise": "Các thời điểm vẫn là đề xuất từ tài liệu và là một giới hạn của thẻ dữ liệu.",
    },
    "dataset.confirm_floor": {
        "decides": "Nói các số 0 của kết quả là điểm thật hay giá trị thiếu.",
        "why": "Một số 0 có thể là điểm thấp nhất hoặc một phép đo chưa bao giờ được thực hiện, "
        "và chỉ bạn biết là cái nào.",
        "if_approved": "Cách đọc của bạn được giữ cùng tệp. Các giá trị không bao giờ đổi.",
        "risk": "Đọc điểm thật là thiếu, hoặc ngược lại, làm dịch ý nghĩa của kết quả.",
        "otherwise": "Các số 0 vẫn là số 0 thật, kèm giới hạn của chúng, và một bước sau cũng "
        "phân tích khi không có chúng.",
    },
    "dataset.confirm_codes": {
        "decides": "Nói một giá trị đã ghi như 0 là câu trả lời thiếu hay là giá trị thật.",
        "why": "Một giá trị lệch xa phần còn lại của cột có thể là mã của một phép đo chưa ai "
        "thực hiện, và chỉ bạn biết là cái nào.",
        "if_approved": "Cách đọc của bạn được giữ cùng tệp và lần chạy sau không hỏi lại. Các "
        "giá trị không bao giờ đổi.",
        "risk": "Đọc giá trị thật là thiếu, hoặc ngược lại, làm dịch ý nghĩa của cột.",
        "otherwise": "Các giá trị vẫn ở lại, kèm giới hạn của chúng, và một bước sau cũng phân "
        "tích khi không có chúng.",
    },
    "dataset.confirm_provenance": {
        "decides": "Xác nhận dữ liệu của bạn đến từ đâu, như đọc từ tài liệu và ghi chú của bạn.",
        "why": "Chỉ bạn biết dữ liệu đến từ đâu, nên trợ lý không được đoán.",
        "if_approved": "Câu trả lời của bạn được lưu trên thẻ dữ liệu và các câu nêu về nguồn đi "
        "kèm được xác nhận.",
        "risk": "Một câu trả lời sai đặt một câu nêu sai về nguồn gốc dữ liệu lên thẻ.",
        "otherwise": "Thẻ dữ liệu nói rằng nguồn gốc không do bạn nêu.",
    },
    "dataset.define_outcome": {
        "idea": "Một nghiên cứu trả lời một câu hỏi về một kết quả, nên bạn nêu tên nó trước khi "
        "thấy kết quả. Nếu chọn kết quả sau khi nhìn, một mẫu hình ngẫu nhiên có thể bị tưởng "
        "là phát hiện (Gelman và Loken, 2013).",
        "decides": "Chọn cột kết quả của nghiên cứu bạn.",
        "why": "Kết quả là điều bạn muốn giải thích. Mọi bước sau đều xây trên nó.",
        "if_approved": "Cột được cố định làm kết quả. Code sau đó đánh dấu các cột dự đoán nó gần "
        "như hoàn hảo.",
        "risk": "Một kết quả sai nghĩa là cả nghiên cứu trả lời nhầm câu hỏi.",
    },
    "dataset.join_public_data": {
        "decides": "Nối dữ liệu của bạn với một nguồn thứ hai qua khóa chung.",
        "why": "Phép nối thêm các cột dữ liệu của bạn thiếu, nhưng cũng có thể làm mất hoặc nhân "
        "đôi dòng.",
        "if_approved": "Phép nối được ghi lại. Code tính có bao nhiêu dòng khớp và bao nhiêu "
        "không.",
        "risk": "Một khóa không có cùng nghĩa ở hai nguồn nối nhầm dòng.",
    },
    "dataset.harmonise_pair": {
        "decides": "Ghép một cột của dữ liệu bạn với cột tương ứng của nguồn kiểm chứng.",
        "why": "Nguồn kiểm chứng chỉ kiểm được một kết quả khi hai cột đo cùng một thứ theo cùng "
        "một cách.",
        "if_approved": "Cặp và cách ánh xạ giá trị được lưu. Không gì được nối.",
        "risk": "Một cặp đo những thứ khác nhau làm phép kiểm trông tốt hơn hoặc tệ hơn thực tế.",
    },
    "dataset.accept_fitness": {
        "decides": "Chấp nhận kết luận dữ liệu có hợp với câu hỏi của bạn không.",
        "why": "Code tính kết luận từ bản đồ câu hỏi, cách chia dòng và cách dữ liệu được thu "
        "thập.",
        "if_approved": "Kết luận được ghi là đã chấp nhận.",
        "risk": "Một kết luận có thể che các giới hạn quan trọng, và dữ liệu có thể không trả lời "
        "tốt câu hỏi của bạn. Hãy đọc các giới hạn trước.",
    },
    "dataset.read_document": {
        "decides": "Đọc tài liệu đi kèm bộ dữ liệu của bạn.",
        "why": "Một quy tắc nêu ở đó có thể sửa một giá trị sai, và chỉ một đoạn thật sự có ở "
        "đó mới được tính.",
        "if_approved": "Trợ lý đọc văn bản. Không gì trong dữ liệu của bạn đổi.",
        "risk": "Một tài liệu quét hoặc đọc được một phần cho ít điều để trích hơn, nên nhiều quy "
        "tắc vẫn chỉ là phát hiện.",
    },
    "dataset.search_public_data": {
        "decides": "Tìm bộ dữ liệu ở các kho dữ liệu công khai.",
        "why": "Một bộ dữ liệu khác có thể thay dữ liệu thiếu, lấp một khoảng trống của câu hỏi "
        "bạn hoặc cho thấy mẫu của bạn có điển hình không.",
        "if_approved": "Code chỉ tìm trong mô tả của các kho và xếp hạng kết quả. Không gì được "
        "tải về.",
        "risk": "Một lần tìm có thể bỏ sót một bộ dữ liệu tốt, và một bộ xếp hạng cao vẫn có thể "
        "hợp kém với câu hỏi của bạn.",
    },
    "dataset.import_public_data": {
        "decides": "Nhập một bộ dữ liệu công khai làm dữ liệu chính của lượt chạy này.",
        "why": "Lượt chạy này chưa có dữ liệu, nên một bộ dữ liệu công khai có thể thay vào.",
        "if_approved": "Bộ dữ liệu được tải về và dùng làm nguồn chính của bạn. Nó còn tạm thời "
        "cho đến khi bạn chấp nhận kết luận về độ phù hợp.",
        "risk": "Một bộ dữ liệu bạn không thu thập có thể không khớp tổng thể của bạn hoặc dùng "
        "giấy phép bạn không dùng được.",
    },
}


def _vietnamese(name: str, english: Checkpoint) -> Checkpoint:
    frame = _FRAMES_VI[name]
    return Checkpoint(
        decides=frame["decides"],
        why=frame["why"],
        if_approved=frame["if_approved"],
        risk=frame["risk"],
        idea=frame.get("idea", ""),
        otherwise=frame.get("otherwise", ""),
        header=_HEADERS_VI[name],
        yours=english.yours,
        done_by=_LABELS_VI[name],
    )


CHECKPOINTS: dict[str, Checkpoint] = {
    name: worded(replace(words, header=HEADERS[name]), vi=_vietnamese(name, words))
    for name, words in _WORDS.items()
}
add_words("vi", labels=done_by_labels(CHECKPOINTS, "vi"))
