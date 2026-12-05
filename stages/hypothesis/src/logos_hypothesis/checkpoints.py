"""The words of each question the researcher meets in the hypothesis stage."""

from logos_engine.harness import Checkpoint
from logos_engine.harness.checkpoint import done_by_labels, worded
from logos_engine.i18n import add_words

_EN: dict[str, Checkpoint] = {
    "hypothesis.draft_protocol": Checkpoint(
        decides="Write the plan for the literature review: the question, what counts as a match "
        "and where to search.",
        why="A written plan keeps the search honest. You can show later why a paper was kept or "
        "left out.",
        if_approved="The plan is saved as a new version. You can change it until it is locked.",
        risk="Criteria that are too narrow or too wide leave out useful papers or let in weak "
        "ones.",
    ),
    "hypothesis.accept_protocol": Checkpoint(
        decides="Lock the plan for the literature review.",
        why="The search and the screening start only from a locked plan, so the plan cannot be "
        "bent to fit the papers found.",
        if_approved="The latest version is locked and the search can start. A later change is "
        "recorded as an amendment.",
        risk="If the plan has a weakness, every search and screening step that follows "
        "inherits it.",
        header="Protocol",
    ),
    "hypothesis.review_round": Checkpoint(
        decides="Run one round of the literature review: search with strings of the locked plan, "
        "screen the new papers, fill an evidence card for each included one and rate the cards.",
        why="The papers it finds, keeps and reads are the evidence the hypotheses are built on. "
        "A card holds what a paper found, in a quote you can check.",
        if_approved="New papers are added as records, each marked as included or as excluded with "
        "a reason, and each included paper gets a card and a rating. Code keeps the counts and "
        "checks that each quote is in the abstract.",
        risk="The strings can miss relevant papers, a paper wrongly excluded is lost from the "
        "evidence, and a card or a rating from an abstract can miss details of the full paper.",
    ),
    "hypothesis.build_map": Checkpoint(
        decides="Build the map of the evidence.",
        why="The map shows which exposures and outcomes have studies and where there are gaps.",
        if_approved="Code counts the cards by topic and finds the gaps. It can be run again.",
        risk="A map built on few or weak cards can show a gap that is only a gap in your search.",
    ),
    "hypothesis.write_brief": Checkpoint(
        decides="Write what the studies say about each pair: the third factors that drive both, "
        "the expected direction and the cards to cite.",
        why="The table cannot tell which other columns cause both the exposure and the outcome. "
        "The studies can, and the design stage reads this as its starting point.",
        if_approved="Each factor and direction is recorded with the studies it rests on. Code "
        "adds the size of the effect when a study reports one it can convert.",
        risk="A factor read wrongly from a study can lead the design to adjust for the wrong "
        "column. You can overrule each one.",
    ),
    "hypothesis.synthesise_effects": Checkpoint(
        decides="Decide whether the effect sizes of the studies of one pair can be pooled into "
        "one average, and say why.",
        why="Studies that ask the same question of similar people can be averaged; others "
        "cannot. How much they differ is shown beside the average and is part of the result.",
        if_approved="Code puts each effect on one scale, says which it could not and why, and "
        "pools the rest. Pooling is recorded with its spread between studies; a refusal to pool "
        "is recorded with its reason.",
        risk="Studies that are not alike give an average that describes none of them. Read the "
        "spread before you rely on it.",
    ),
    "hypothesis.record_ideas": Checkpoint(
        decides="Write the studies worth doing next, from the gaps, rivals and conflicts this "
        "run leaves open.",
        why="A review that finds what it did not settle gives the next study a starting point.",
        if_approved="Each idea is saved with what it comes from and travels with the hypotheses. "
        "It changes no hypothesis and no result.",
        risk="An idea is a suggestion, not a finding; it rests on what the review could read.",
    ),
    "hypothesis.dictionary_columns": Checkpoint(
        decides="List the columns of the data dictionary.",
        why="The names, types, time axes and roles of the columns guide which exposures and "
        "outcomes a hypothesis names.",
        if_approved="The list is read from the data dictionary. Nothing is changed.",
        risk="None beyond the cost of reading; no data row is shown.",
    ),
    "hypothesis.state_claim": Checkpoint(
        decides="State the claim you want tested, or skip and let the review propose the claims.",
        why="A claim you fix before the review is a confirmatory test. The review adds the claims "
        "it finds in the literature beside yours.",
        if_approved="Your claim, or the claim the review proposes and you approve, joins the "
        "review as the first hypothesis. It is marked as yours only when you stated it. No step "
        "removes it.",
        risk="A column that is a key, is measured after the outcome or repeats the outcome makes "
        "a weak claim. The checks show this, and the claim stays until you choose otherwise.",
        otherwise="Skip: the review proposes the claims itself and records that you stated none.",
        yours=True,
    ),
    "hypothesis.record_claim": Checkpoint(
        decides="Store the claim you stated as a hypothesis.",
        why="The claim enters the review with the same fields as every hypothesis, written by "
        "code from your answer.",
        if_approved="The claim is saved as the first hypothesis. Code checks it like any other "
        "and lists each check it fails as a known gap.",
        risk="A claim with no supporting paper fails the checks that need one. It is kept and "
        "the gap is shown.",
    ),
    "hypothesis.select_gaps": Checkpoint(
        decides="Choose which gaps in the literature the hypotheses will address.",
        why="Hypotheses are proposed only for the gaps you choose, so this choice sets what the "
        "study can say.",
        if_approved="The gaps you name are kept, and each one is explained in six sentences. A "
        "claim you stated and an outcome you approved always have their own gap.",
        risk="A gap that looks open only because the search was narrow can lead to a study that "
        "repeats known work.",
        otherwise="Take every gap your question asks about, or the top-ranked gap when it names "
        "none, and the run records that you did not confirm it.",
    ),
    "hypothesis.record_gaps": Checkpoint(
        decides="Store the gaps you chose and explain each one.",
        why="The explanation of a gap shows what is known, what is missing and what a result "
        "would mean, so a claim can be traced back to it.",
        if_approved="Code stores your choice. A model writes the explanation, and code checks "
        "its citations, its columns and its results.",
        risk="An explanation that fails a check is kept and shown as a known gap of the stage.",
    ),
    "hypothesis.record_dispositions": Checkpoint(
        decides="Record what was done with each candidate the run found: proposed as a "
        "hypothesis, merged with a repeat, left with a reason, or needing data the table lacks.",
        why="A candidate that is left unsaid is lost. A recorded word shows what was weighed and "
        "why it went no further.",
        if_approved="Each word is saved with its candidate and travels with the hypotheses. It "
        "changes no hypothesis and no result.",
        risk="A reason is the agent's judgement; the facts of the candidate stay beside it.",
    ),
    "hypothesis.propose": Checkpoint(
        decides="Propose a hypothesis on one cell of the evidence map.",
        why="A hypothesis is a claim that your data can test. It must rest on the cards.",
        if_approved="The hypothesis is saved. Code sets its id, its type and the range of "
        "effect that earlier studies suggest.",
        risk="A hypothesis can sound plausible but rest on thin evidence or on columns that "
        "measure something else.",
    ),
    "hypothesis.check_prior_art": Checkpoint(
        decides="Search for a paper that already tests this hypothesis.",
        why="If a paper already tests it in the same population, your study is a replication.",
        if_approved="Code searches the literature. A paper that is confirmed marks the hypothesis "
        "as a replication. The hypothesis stays.",
        risk="The search can miss a paper, or find one that does not really test the same thing.",
    ),
    "hypothesis.judge_prior_support": Checkpoint(
        decides="Say whether the earlier studies of a hypothesis support it, citing cards.",
        why="Code counts the studies, their certainty, their population and their direction; "
        "whether that adds up to support is a judgement of quality and relevance.",
        if_approved="The judgement and its reason are saved with the hypothesis, and the prior "
        "support shows the facts beside it.",
        risk="A judgement can lean on a study that does not fit your population; the facts stay "
        "beside it so you can see that.",
    ),
    "hypothesis.ask_again": Checkpoint(
        decides="Ask you again a question this run answered with your answer from an earlier run.",
        why="Your earlier answer was used so you were not asked twice; you said to change it.",
        if_approved="Code forgets the earlier answer and asks you, showing what you said before.",
        risk="A changed claim or choice of gaps can change the hypotheses the agent proposed.",
    ),
    "hypothesis.confirm_covariate_roles": Checkpoint(
        decides="Say what each third column is to the exposure and the outcome.",
        why="The design adjusts for a column only on a role you stand behind. A role nobody "
        "confirmed is a proposal, and a conflict between readings is yours to settle.",
        if_approved="Each role you confirm or state is recorded as yours, with its sources. A "
        "role you leave stays a proposal.",
        risk="A column called a common cause that is a step between the two hides part of the "
        "effect when the design adjusts for it.",
    ),
    "hypothesis.add_rival": Checkpoint(
        decides="Add a rival explanation of a hypothesis, in the words it was given.",
        why="A rival named before the results are seen can be tested fairly against them later. "
        "A rival you typed is recorded as yours; one the agent adds is recorded as the agent's.",
        if_approved="The rival is recorded with who wrote it, travels with the hypotheses and "
        "joins the rivals of the plan.",
        risk="A rival that names no column of the table stays a stated limit; the table cannot "
        "tell it from the hypothesis.",
    ),
    "hypothesis.select_set": Checkpoint(
        idea=(
            "A claim fixed in advance is a confirmatory test; a claim found while looking at "
            "the data is exploratory and counts for less (Wagenmakers et al., 2012)."
        ),
        decides="Choose which hypotheses go on to experiment design, and which one is primary.",
        why="Only the chosen hypotheses are designed and tested. The primary one carries the "
        "main claim of the study.",
        if_approved="The set is handed to the next stage. A claim you stated or approved is "
        "always in it, even when it fails a check that the question shows.",
        risk="A choice made because a result looks promising, or one that is too wide, weakens "
        "what the study can claim.",
        header="Hypotheses",
    ),
}

#: The same frames written in Vietnamese; the researcher of a Vietnamese run reads these.
_VI: dict[str, Checkpoint] = {
    "hypothesis.draft_protocol": Checkpoint(
        decides="Viết kế hoạch cho phần tổng quan tài liệu: câu hỏi, điều gì được tính là phù "
        "hợp và tìm ở đâu.",
        why="Một kế hoạch bằng văn bản giữ cho việc tìm kiếm trung thực. Sau này bạn có thể cho "
        "thấy vì sao một bài được giữ hay bị loại.",
        if_approved="Kế hoạch được lưu thành một phiên bản mới. Bạn có thể đổi nó cho đến khi "
        "khóa.",
        risk="Tiêu chí quá hẹp hoặc quá rộng sẽ bỏ sót bài hữu ích hoặc cho lọt bài yếu.",
        done_by="viết kế hoạch tổng quan tài liệu",
    ),
    "hypothesis.accept_protocol": Checkpoint(
        decides="Khóa kế hoạch cho phần tổng quan tài liệu.",
        why="Việc tìm và sàng chỉ bắt đầu từ một kế hoạch đã khóa, nên kế hoạch không thể bị "
        "bẻ theo các bài tìm được.",
        if_approved="Phiên bản mới nhất được khóa và việc tìm kiếm có thể bắt đầu. Một thay đổi "
        "về sau được ghi như một bản sửa đổi.",
        risk="Nếu kế hoạch có điểm yếu, mọi bước tìm và sàng sau đó đều thừa hưởng nó.",
        header="Kế hoạch",
        done_by="khóa kế hoạch tổng quan tài liệu",
    ),
    "hypothesis.review_round": Checkpoint(
        decides="Chạy một vòng tổng quan tài liệu: tìm bằng các chuỗi của kế hoạch đã khóa, sàng "
        "các bài mới, điền một thẻ bằng chứng cho mỗi bài được giữ và đánh giá các thẻ.",
        why="Các bài nó tìm thấy, giữ lại và đọc là bằng chứng mà các giả thuyết dựa vào. Một "
        "thẻ ghi điều một bài tìm thấy, trong một trích dẫn bạn kiểm tra được.",
        if_approved="Các bài mới được thêm thành bản ghi, mỗi bài được đánh dấu là giữ hoặc loại "
        "kèm lý do, và mỗi bài được giữ có một thẻ và một đánh giá. Code giữ các số đếm và kiểm "
        "tra mỗi trích dẫn có trong bản tóm tắt.",
        risk="Các chuỗi tìm có thể bỏ sót bài liên quan, một bài bị loại nhầm sẽ mất khỏi bằng "
        "chứng, và một thẻ hay đánh giá từ bản tóm tắt có thể thiếu chi tiết của bài đầy đủ.",
        done_by="chạy một vòng tổng quan: tìm bài, sàng, điền thẻ bằng chứng và đánh giá chất "
        "lượng",
    ),
    "hypothesis.build_map": Checkpoint(
        decides="Dựng bản đồ bằng chứng.",
        why="Bản đồ cho thấy yếu tố và kết quả nào đã có nghiên cứu và đâu còn khoảng trống.",
        if_approved="Code đếm các thẻ theo chủ đề và tìm các khoảng trống. Có thể chạy lại.",
        risk="Một bản đồ dựng trên ít thẻ hoặc thẻ yếu có thể cho thấy một khoảng trống chỉ là "
        "khoảng trống của việc tìm kiếm của bạn.",
        done_by="dựng bản đồ bằng chứng",
    ),
    "hypothesis.write_brief": Checkpoint(
        decides="Viết điều các nghiên cứu nói về từng cặp biến: các yếu tố thứ ba tác động lên "
        "cả hai, chiều hướng dự kiến và các thẻ để trích.",
        why="Bảng dữ liệu không cho biết những cột nào khác là nguyên nhân của cả yếu tố lẫn kết "
        "quả. Các nghiên cứu thì cho biết, và bước thiết kế đọc phần này làm điểm xuất phát.",
        if_approved="Mỗi yếu tố và chiều hướng được ghi cùng các nghiên cứu nó dựa vào. Code "
        "thêm độ lớn của tác động khi một nghiên cứu báo cáo số nó quy đổi được.",
        risk="Một yếu tố đọc sai từ một nghiên cứu có thể khiến thiết kế điều chỉnh nhầm cột. "
        "Bạn có thể bác từng mục.",
        done_by="viết điều các nghiên cứu nói về từng cặp biến",
    ),
    "hypothesis.synthesise_effects": Checkpoint(
        decides="Quyết định xem độ lớn tác động của các nghiên cứu về một cặp biến có gộp được "
        "thành một giá trị trung bình hay không, và nói vì sao.",
        why="Các nghiên cứu hỏi cùng một câu hỏi trên những người tương tự có thể lấy trung "
        "bình; các nghiên cứu khác thì không. Mức chúng khác nhau được hiện cạnh giá trị trung "
        "bình và là một phần của kết quả.",
        if_approved="Code đưa từng tác động về một thang, nói cái nào không đưa được và vì sao, "
        "rồi gộp phần còn lại. Việc gộp được ghi kèm độ phân tán giữa các nghiên cứu; quyết định "
        "không gộp được ghi kèm lý do.",
        risk="Các nghiên cứu không giống nhau cho một giá trị trung bình không mô tả nghiên cứu "
        "nào. Hãy đọc độ phân tán trước khi dựa vào nó.",
        done_by="quyết định có gộp độ lớn tác động của các nghiên cứu hay không",
    ),
    "hypothesis.record_ideas": Checkpoint(
        decides="Viết các nghiên cứu đáng làm tiếp, từ những khoảng trống, giải thích đối lập "
        "và mâu thuẫn mà lần chạy này còn bỏ ngỏ.",
        why="Một tổng quan chỉ ra điều nó chưa giải quyết được sẽ cho nghiên cứu sau một điểm "
        "xuất phát.",
        if_approved="Mỗi ý tưởng được lưu kèm nguồn của nó và đi cùng các giả thuyết. Nó không "
        "đổi giả thuyết hay kết quả nào.",
        risk="Một ý tưởng là gợi ý, không phải phát hiện; nó dựa vào điều tổng quan đọc được.",
        done_by="viết các nghiên cứu đáng làm tiếp",
    ),
    "hypothesis.dictionary_columns": Checkpoint(
        decides="Liệt kê các cột của từ điển dữ liệu.",
        why="Tên, kiểu, trục thời gian và vai trò của các cột định hướng yếu tố và kết quả mà "
        "một giả thuyết nêu.",
        if_approved="Danh sách được đọc từ từ điển dữ liệu. Không có gì bị đổi.",
        risk="Không có gì ngoài chi phí đọc; không dòng dữ liệu nào được hiển thị.",
        done_by="liệt kê các cột của từ điển dữ liệu",
    ),
    "hypothesis.state_claim": Checkpoint(
        decides="Nêu điều khẳng định bạn muốn kiểm định, hoặc bỏ qua và để phần tổng quan đề "
        "xuất các điều khẳng định.",
        why="Một điều khẳng định bạn cố định trước phần tổng quan là một phép kiểm định xác "
        "nhận. Phần tổng quan thêm các điều khẳng định nó tìm thấy trong tài liệu bên cạnh của "
        "bạn.",
        if_approved="Điều khẳng định của bạn, hoặc điều phần tổng quan đề xuất và bạn chấp "
        "thuận, được đưa vào phần tổng quan làm giả thuyết đầu tiên. Nó chỉ được đánh dấu là "
        "của bạn khi chính bạn nêu. Không bước nào gỡ nó đi.",
        risk="Một cột là khóa, được đo sau kết quả hoặc lặp lại kết quả làm điều khẳng định yếu. "
        "Các kiểm tra cho thấy điều này, và điều khẳng định vẫn ở lại cho đến khi bạn chọn khác.",
        otherwise="Bỏ qua: phần tổng quan tự đề xuất các điều khẳng định và ghi rằng bạn không "
        "nêu điều nào.",
        yours=True,
        done_by="ghi lại điều khẳng định bạn muốn kiểm định",
    ),
    "hypothesis.record_claim": Checkpoint(
        decides="Lưu điều khẳng định bạn nêu thành một giả thuyết.",
        why="Điều khẳng định vào phần tổng quan với các trường như mọi giả thuyết, do code viết "
        "từ câu trả lời của bạn.",
        if_approved="Điều khẳng định được lưu làm giả thuyết đầu tiên. Code kiểm tra nó như mọi "
        "giả thuyết khác và liệt kê mỗi kiểm tra nó không qua như một khoảng trống đã biết.",
        risk="Một điều khẳng định không có bài nào hỗ trợ sẽ không qua các kiểm tra cần bài. Nó "
        "được giữ và khoảng trống được nêu.",
        done_by="lưu điều khẳng định bạn nêu thành một giả thuyết",
    ),
    "hypothesis.select_gaps": Checkpoint(
        decides="Chọn khoảng trống tài liệu mà các giả thuyết sẽ giải quyết.",
        why="Giả thuyết chỉ được đề xuất cho các khoảng trống bạn chọn, nên lựa chọn này quyết "
        "định nghiên cứu có thể nói gì.",
        if_approved="Các khoảng trống bạn nêu được giữ, và mỗi khoảng trống được giải thích "
        "trong sáu câu. Điều khẳng định bạn nêu và kết quả bạn chấp thuận luôn có khoảng trống "
        "riêng.",
        risk="Một khoảng trống chỉ có vẻ còn mở vì việc tìm kiếm hẹp có thể dẫn đến một nghiên "
        "cứu lặp lại công trình đã biết.",
        otherwise="Lấy mọi khoảng trống câu hỏi của bạn nhắc tới, hoặc khoảng trống xếp hạng "
        "cao nhất khi nó không nêu khoảng trống nào, và lượt chạy ghi rằng bạn chưa xác nhận.",
        done_by="chọn khoảng trống tài liệu mà các giả thuyết sẽ giải quyết",
    ),
    "hypothesis.record_gaps": Checkpoint(
        decides="Lưu các khoảng trống bạn đã chọn và giải thích từng khoảng trống.",
        why="Lời giải thích của một khoảng trống cho thấy điều đã biết, điều còn thiếu và một "
        "kết quả sẽ có nghĩa gì, để một điều khẳng định truy ngược được về nó.",
        if_approved="Code lưu lựa chọn của bạn. Một mô hình viết lời giải thích, và code kiểm "
        "tra các trích dẫn, các cột và các kết quả của nó.",
        risk="Một lời giải thích không qua kiểm tra vẫn được giữ và nêu như một khoảng trống đã "
        "biết của bước này.",
        done_by="lưu và giải thích các khoảng trống bạn đã chọn",
    ),
    "hypothesis.record_dispositions": Checkpoint(
        decides="Ghi điều đã làm với từng ứng viên mà lượt chạy tìm thấy: đề xuất thành giả "
        "thuyết, gộp với ứng viên trùng, để lại kèm lý do, hoặc cần dữ liệu mà bảng không có.",
        why="Một ứng viên không được nói tới sẽ mất. Một lời ghi lại cho thấy điều đã được cân "
        "nhắc và vì sao nó dừng ở đó.",
        if_approved="Mỗi lời được lưu cùng ứng viên và đi cùng các giả thuyết. Nó không đổi giả "
        "thuyết hay kết quả nào.",
        risk="Lý do là phán đoán của agent; các dữ kiện của ứng viên vẫn nằm bên cạnh.",
        done_by="ghi điều đã làm với từng ứng viên giả thuyết",
    ),
    "hypothesis.propose": Checkpoint(
        decides="Đề xuất một giả thuyết trên một ô của bản đồ bằng chứng.",
        why="Giả thuyết là một điều khẳng định mà dữ liệu của bạn có thể kiểm định. Nó phải dựa "
        "trên các thẻ.",
        if_approved="Giả thuyết được lưu. Code đặt mã, loại và khoảng tác động mà các nghiên "
        "cứu trước gợi ý.",
        risk="Một giả thuyết có thể nghe hợp lý nhưng dựa trên bằng chứng mỏng hoặc trên các cột "
        "đo thứ khác.",
        done_by="đề xuất một giả thuyết trên một ô của bản đồ bằng chứng",
    ),
    "hypothesis.check_prior_art": Checkpoint(
        decides="Tìm một bài đã kiểm định giả thuyết này.",
        why="Nếu một bài đã kiểm định nó trên cùng tổng thể, nghiên cứu của bạn là một lần lặp "
        "lại.",
        if_approved="Code tìm trong tài liệu. Một bài được xác nhận sẽ đánh dấu giả thuyết là "
        "lặp lại. Giả thuyết vẫn ở lại.",
        risk="Việc tìm có thể bỏ sót một bài, hoặc thấy một bài không thật sự kiểm định cùng "
        "điều đó.",
        done_by="tìm bài đã kiểm định giả thuyết này",
    ),
    "hypothesis.judge_prior_support": Checkpoint(
        decides="Nói các nghiên cứu trước của một giả thuyết có ủng hộ nó không, trích các thẻ.",
        why="Code đếm các nghiên cứu, độ chắc chắn, tổng thể và chiều hướng của chúng; việc tất "
        "cả cộng lại có phải là ủng hộ hay không là một phán đoán về chất lượng và độ liên "
        "quan.",
        if_approved="Phán đoán và lý do được lưu cùng giả thuyết, và phần ủng hộ trước đó nêu "
        "các dữ kiện bên cạnh.",
        risk="Một phán đoán có thể dựa vào một nghiên cứu không hợp với tổng thể của bạn; các "
        "dữ kiện ở ngay bên cạnh để bạn thấy điều đó.",
        done_by="nói các nghiên cứu trước có ủng hộ giả thuyết không",
    ),
    "hypothesis.ask_again": Checkpoint(
        decides="Hỏi lại bạn một câu mà lượt chạy này đã trả lời bằng câu trả lời của bạn từ "
        "lượt chạy trước.",
        why="Câu trả lời trước của bạn đã được dùng để bạn không bị hỏi hai lần; bạn nói muốn "
        "đổi nó.",
        if_approved="Code quên câu trả lời trước và hỏi bạn, kèm điều bạn đã nói.",
        risk="Một điều khẳng định hoặc lựa chọn khoảng trống đã đổi có thể đổi các giả thuyết "
        "agent đã đề xuất.",
        done_by="hỏi lại bạn một câu đã trả lời ở lần chạy trước",
    ),
    "hypothesis.confirm_covariate_roles": Checkpoint(
        decides="Nói mỗi cột thứ ba là gì đối với yếu tố và kết quả.",
        why="Thiết kế chỉ điều chỉnh một cột theo vai trò bạn đứng sau. Một vai trò chưa ai xác "
        "nhận là một đề xuất, và một xung đột giữa các cách đọc là việc của bạn xử lý.",
        if_approved="Mỗi vai trò bạn xác nhận hoặc nêu được ghi là của bạn, kèm nguồn. Vai trò "
        "bạn bỏ lại vẫn là đề xuất.",
        risk="Một cột gọi là nguyên nhân chung nhưng thật ra là bước trung gian giữa hai biến sẽ "
        "che một phần tác động khi thiết kế điều chỉnh theo nó.",
        done_by="nói mỗi cột thứ ba là gì với yếu tố và kết quả",
    ),
    "hypothesis.add_rival": Checkpoint(
        decides="Thêm một giải thích đối lập của một giả thuyết, bằng lời đã được đưa ra.",
        why="Một giải thích đối lập nêu trước khi thấy kết quả có thể được kiểm công bằng với "
        "kết quả sau này. Giải thích bạn gõ được ghi là của bạn; giải thích agent thêm được ghi "
        "là của agent.",
        if_approved="Giải thích đối lập được ghi kèm người viết, đi cùng các giả thuyết và nhập "
        "vào các giải thích đối lập của kế hoạch.",
        risk="Một giải thích đối lập không nêu cột nào của bảng vẫn là một giới hạn đã nêu; bảng "
        "không phân biệt được nó với giả thuyết.",
        done_by="thêm một giải thích đối lập của giả thuyết",
    ),
    "hypothesis.select_set": Checkpoint(
        idea=(
            "Một điều khẳng định cố định từ trước là phép kiểm định xác nhận; điều tìm thấy khi "
            "nhìn dữ liệu là khám phá và có giá trị thấp hơn (Wagenmakers và cs., 2012)."
        ),
        decides="Chọn các giả thuyết đi tiếp sang thiết kế thí nghiệm, và giả thuyết nào là chính.",
        why="Chỉ các giả thuyết được chọn mới được thiết kế và kiểm định. Giả thuyết chính mang "
        "điều khẳng định chính của nghiên cứu.",
        if_approved="Bộ được chuyển sang bước sau. Một điều khẳng định bạn nêu hoặc chấp thuận "
        "luôn ở trong đó, kể cả khi nó không qua một kiểm tra mà câu hỏi nêu.",
        risk="Một lựa chọn vì kết quả trông hứa hẹn, hoặc quá rộng, làm yếu điều nghiên cứu có "
        "thể khẳng định.",
        header="Giả thuyết",
        done_by="chọn các giả thuyết đi tiếp sang thiết kế thí nghiệm",
    ),
}

CHECKPOINTS: dict[str, Checkpoint] = {name: worded(en, vi=_VI[name]) for name, en in _EN.items()}
add_words("vi", labels=done_by_labels(CHECKPOINTS, "vi"))
