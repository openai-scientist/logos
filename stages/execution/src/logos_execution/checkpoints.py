"""The words of each question the researcher meets in the execution stage."""

from logos_engine.harness import Checkpoint
from logos_engine.harness.checkpoint import done_by_labels, worded
from logos_engine.i18n import add_words

_EN: dict[str, Checkpoint] = {
    "execution.unseal": Checkpoint(
        idea=(
            "Analysis comes before seeing the results, so the choices cannot bend toward a "
            "wanted answer. This is called blind analysis (MacCoun and Perlmutter, 2015)."
        ),
        decides="Code opens the results of the locked analysis once every confirmatory result is "
        "posted and named; the tool asks you first and opens nothing without your approval.",
        why="Code has already computed every result from the locked plan and kept them sealed, so "
        "no one chose the analysis after seeing a number. Opening them is your decision.",
        if_approved="Code judges each hypothesis by the rules of the plan, grades it and runs the "
        "check on the validation source.",
        risk="Once the results are open, you cannot go back to not having seen them.",
    ),
    "execution.rerun": Checkpoint(
        decides="Compute again an analysis that failed before the results were opened.",
        why="A program that failed has no result, and the plan expects one.",
        if_approved="Code runs the program again from the locked plan and posts the result.",
        risk="A program that fails again leaves a gap. A result that was already posted is never "
        "replaced.",
    ),
    "execution.post_hoc": Checkpoint(
        decides="Run a variant of a main analysis after the results are open.",
        why="You may want to see how the result changes with other covariates or another "
        "population.",
        if_approved="Code runs the variant on the confirmation rows. It is labelled post hoc, "
        "which means chosen after seeing results, and it never changes a verdict.",
        risk="A variant picked after seeing the results can be bent toward a wanted answer. Read "
        "it as a lead only.",
    ),
    "execution.interpret": Checkpoint(
        decides="Write the competing explanations of each main result.",
        why="A result can have several explanations besides the one you hoped for. Naming them, "
        "with the test that tells them apart, shows what to check before you believe it.",
        if_approved="One model call writes the explanations, and code checks that each one cites "
        "records of the run and holds no number of its own. If a check still fails after one "
        "retry, the failure is kept as a finding and no explanation is stored.",
        risk="The explanations are the model's reading, not a result. They change no verdict, "
        "grade or next step.",
    ),
    "execution.redesign": Checkpoint(
        decides="Test a changed design of a main analysis on the rows kept in reserve.",
        why="After the results are open you may see a better way to ask the same question. The "
        "reserve rows are the only rows no one has looked at.",
        if_approved="Code runs the changed design once on the reserve rows and corrects the "
        "result for every test that the reserve rows may see. It gets a tier like a candidate. "
        "It is a lead, never a confirmatory verdict.",
        risk="The reserve rows are used up by this test, and the run may redesign only as often "
        "as the settings allow. A weak design cannot be tried again on fresh rows.",
    ),
    "execution.accept_claim": Checkpoint(
        decides="Accept the final claim of a hypothesis, in a sentence of your own.",
        why="The result is open and read. Only you can say that you understand what it shows and "
        "what it does not, so the claim is not final until you accept it.",
        if_approved="Type, in your own words, what the result shows and does not show, at the same "
        "time as you approve. Code stores your sentence beside the claim, with your name as the "
        "one who accepted it. It changes no verdict, grade or assessment.",
        risk="A claim you accept is recorded as yours. If you reject it, the agent may propose "
        "it again after your note; a claim you never accept stays open in the report, and the "
        "run still ends.",
        header="Final claim",
        yours=True,
    ),
    "execution.deviate": Checkpoint(
        decides="Record a departure from the locked plan.",
        why="A plan that changes silently cannot be trusted. A recorded departure keeps the "
        "study honest.",
        if_approved="The departure and its reason are recorded and kept with the results.",
        risk="A departure made after the results are open can favour a wanted answer.",
    ),
}

#: The same frames written in Vietnamese; the researcher of a Vietnamese run reads these.
_VI: dict[str, Checkpoint] = {
    "execution.unseal": Checkpoint(
        idea=(
            "Phân tích được định trước khi thấy kết quả, nên các lựa chọn không thể bẻ theo câu "
            "trả lời mong muốn. Đây gọi là phân tích mù (MacCoun và Perlmutter, 2015)."
        ),
        decides="Code mở kết quả của phân tích đã khóa khi mọi kết quả xác nhận đã được đăng và "
        "đặt tên; công cụ hỏi bạn trước và không mở gì khi chưa có sự đồng ý của bạn.",
        why="Code đã tính mọi kết quả từ kế hoạch đã khóa và giữ chúng niêm phong, nên không ai "
        "chọn phân tích sau khi thấy một con số. Mở chúng là quyết định của bạn.",
        if_approved="Code đánh giá từng giả thuyết theo quy tắc của kế hoạch, xếp hạng nó và "
        "chạy phép kiểm tra trên nguồn đối chiếu.",
        risk="Khi kết quả đã mở, bạn không thể quay lại trạng thái chưa thấy chúng.",
        done_by="việc mở kết quả của phân tích đã khóa",
    ),
    "execution.rerun": Checkpoint(
        decides="Tính lại một phân tích đã lỗi trước khi kết quả được mở.",
        why="Một chương trình đã lỗi thì không có kết quả, mà kế hoạch thì cần một kết quả.",
        if_approved="Code chạy lại chương trình từ kế hoạch đã khóa và đăng kết quả.",
        risk="Một chương trình lỗi lần nữa để lại một khoảng trống. Một kết quả đã được đăng "
        "không bao giờ bị thay.",
        done_by="việc tính lại một phân tích đã lỗi",
    ),
    "execution.post_hoc": Checkpoint(
        decides="Chạy một biến thể của phân tích chính sau khi kết quả đã mở.",
        why="Bạn có thể muốn xem kết quả đổi thế nào với các biến điều chỉnh khác hoặc tổng thể "
        "khác.",
        if_approved="Code chạy biến thể trên các dòng xác nhận. Nó được gắn nhãn hậu nghiệm, "
        "nghĩa là chọn sau khi thấy kết quả, và không bao giờ đổi một kết luận.",
        risk="Một biến thể chọn sau khi thấy kết quả có thể bị bẻ theo câu trả lời mong muốn. "
        "Chỉ đọc nó như một gợi ý.",
        done_by="việc chạy một biến thể sau khi kết quả đã mở",
    ),
    "execution.interpret": Checkpoint(
        decides="Viết các cách giải thích cạnh tranh của từng kết quả chính.",
        why="Một kết quả có thể có nhiều cách giải thích ngoài điều bạn mong đợi. Nêu chúng, kèm "
        "phép kiểm phân biệt chúng, cho thấy cần kiểm tra gì trước khi tin nó.",
        if_approved="Một lần gọi mô hình viết các cách giải thích, và code kiểm tra mỗi cách đều "
        "trích bản ghi của lượt chạy và không chứa con số riêng. Nếu một kiểm tra vẫn lỗi sau "
        "một lần thử lại, lỗi được giữ như một phát hiện và không lưu cách giải thích nào.",
        risk="Các cách giải thích là cách đọc của mô hình, không phải kết quả. Chúng không đổi "
        "kết luận, hạng hay bước tiếp theo nào.",
        done_by="việc viết các cách giải thích cạnh tranh của từng kết quả chính",
    ),
    "execution.redesign": Checkpoint(
        decides="Kiểm một thiết kế đã đổi của phân tích chính trên các dòng giữ dự trữ.",
        why="Sau khi kết quả mở, bạn có thể thấy cách tốt hơn để hỏi cùng câu hỏi. Các dòng dự "
        "trữ là những dòng duy nhất chưa ai nhìn.",
        if_approved="Code chạy thiết kế đã đổi một lần trên các dòng dự trữ và hiệu chỉnh kết "
        "quả cho mọi phép kiểm mà các dòng dự trữ có thể thấy. Nó được xếp hạng như một ứng "
        "viên. Nó chỉ là gợi ý, không bao giờ là kết luận xác nhận.",
        risk="Phép kiểm này dùng hết các dòng dự trữ, và lượt chạy chỉ được thiết kế lại theo số "
        "lần cài đặt cho phép. Một thiết kế yếu không thể thử lại trên các dòng mới.",
        done_by="việc kiểm một thiết kế đã đổi trên các dòng dự trữ",
    ),
    "execution.accept_claim": Checkpoint(
        decides="Chấp nhận kết luận cuối của một giả thuyết, bằng một câu của chính bạn.",
        why="Kết quả đã mở và đã đọc. Chỉ bạn nói được rằng bạn hiểu nó cho thấy gì và không "
        "cho thấy gì, nên kết luận chưa là cuối cùng cho đến khi bạn chấp nhận.",
        if_approved="Gõ bằng lời của bạn điều kết quả cho thấy và không cho thấy, cùng lúc với "
        "khi chấp nhận. Code lưu câu của bạn bên cạnh kết luận, kèm tên bạn là người chấp nhận. "
        "Nó không đổi kết luận, hạng hay đánh giá nào.",
        risk="Một kết luận bạn chấp nhận được ghi là của bạn. Nếu bạn từ chối, agent có thể đề "
        "xuất lại sau ghi chú của bạn; một kết luận bạn không bao giờ chấp nhận vẫn mở trong "
        "báo cáo, và lượt chạy vẫn kết thúc.",
        header="Kết luận cuối",
        yours=True,
        done_by="việc chấp nhận kết luận cuối của một giả thuyết",
    ),
    "execution.deviate": Checkpoint(
        decides="Ghi một sai lệch so với kế hoạch đã khóa.",
        why="Một kế hoạch đổi trong im lặng thì không đáng tin. Một sai lệch được ghi lại giữ "
        "cho nghiên cứu trung thực.",
        if_approved="Sai lệch và lý do được ghi và giữ cùng các kết quả.",
        risk="Một sai lệch làm sau khi kết quả mở có thể thiên về câu trả lời mong muốn.",
        done_by="việc ghi một sai lệch so với kế hoạch đã khóa",
    ),
}

CHECKPOINTS: dict[str, Checkpoint] = {name: worded(en, vi=_VI[name]) for name, en in _EN.items()}
add_words("vi", labels=done_by_labels(CHECKPOINTS, "vi"))
