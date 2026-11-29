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
    "execution.redesign": Checkpoint(
        decides="Test a changed design of a main analysis on the reserve rows. A design chosen "
        "after the lock is a new lock, so it needs you.",
        why="The reserve rows can test a design the plan did not lock, once and only if you allow "
        "it. Without your answer nothing new is computed on them.",
        if_approved="Code tests the changed design on the reserve rows and reports it as a "
        "candidate with a tier from code, never as a verdict.",
        risk="Each design tried on the reserve rows uses them up for the next one.",
        header="New design",
        yours=True,
    ),
    "execution.deviate": Checkpoint(
        decides="Record a departure from the locked plan that changes what was confirmed.",
        why="A change to the locked analysis is a new lock, and a new lock is yours to make.",
        if_approved="The departure is recorded and stated in the package; it is the agent's "
        "record, approved by you.",
        risk="If you do not approve it, the departure is recorded as not approved and nothing "
        "new is computed from it.",
        header="Departure",
        yours=True,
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
    "execution.redesign": Checkpoint(
        decides="Kiểm một thiết kế đã đổi của phân tích chính trên các hàng dự trữ. Thiết kế chọn "
        "sau khi khóa là một lần khóa mới, nên cần bạn.",
        why="Các hàng dự trữ có thể kiểm một thiết kế kế hoạch chưa khóa, một lần và chỉ khi bạn "
        "cho phép. Không có câu trả lời của bạn thì không tính gì mới trên chúng.",
        if_approved="Code kiểm thiết kế đã đổi trên các hàng dự trữ và báo cáo nó như một ứng "
        "viên có hạng từ code, không bao giờ là kết luận.",
        risk="Mỗi thiết kế thử trên các hàng dự trữ làm chúng cạn dần cho thiết kế sau.",
        header="Thiết kế mới",
        yours=True,
        done_by="việc kiểm một thiết kế mới trên các hàng dự trữ",
    ),
    "execution.deviate": Checkpoint(
        decides="Ghi một sai lệch khỏi kế hoạch đã khóa làm đổi điều đã xác nhận.",
        why="Đổi phân tích đã khóa là một lần khóa mới, và khóa mới là việc của bạn.",
        if_approved="Sai lệch được ghi và nêu trong gói; đó là bản ghi của agent, được bạn đồng ý.",
        risk="Nếu bạn không đồng ý, sai lệch được ghi là chưa được duyệt và không tính gì mới "
        "từ nó.",
        header="Sai lệch",
        yours=True,
        done_by="việc ghi một sai lệch khỏi kế hoạch đã khóa",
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
