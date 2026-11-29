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
}

CHECKPOINTS: dict[str, Checkpoint] = {name: worded(en, vi=_VI[name]) for name, en in _EN.items()}
add_words("vi", labels=done_by_labels(CHECKPOINTS, "vi"))
