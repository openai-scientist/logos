"""The words of the checkpoint questions of this stage, in Vietnamese.

Each entry is keyed by the English the checkpoint holds, so the gate shows the Vietnamese through
``CATALOGS["vi"].text`` when no rewrite of the gate passes. Importing the module registers them."""

from __future__ import annotations

from logos_engine.i18n import add_words

from logos_execution.checkpoints import CHECKPOINTS


def _checkpoint(key: str, **fields: str) -> dict[str, str]:
    found = CHECKPOINTS[key]
    return {getattr(found, name): said for name, said in fields.items()}


_WORDS: dict[str, str] = {
    **_checkpoint(
        "execution.unseal",
        idea="Phân tích được định trước khi thấy kết quả, nên các lựa chọn không thể bẻ theo câu "
        "trả lời mong muốn. Đây gọi là phân tích mù (MacCoun và Perlmutter, 2015).",
        decides="Code mở kết quả của phân tích đã khóa khi mọi kết quả xác nhận đã được đăng và "
        "đặt tên; không có cú nhấp nào của nhà nghiên cứu ở giữa.",
        why="Code đã tính mọi kết quả từ kế hoạch đã khóa và giữ chúng niêm phong, nên không ai "
        "chọn phân tích sau khi thấy một con số. Phép khóa chính là quyết định.",
        if_approved="Code đánh giá từng giả thuyết theo quy tắc của kế hoạch, xếp hạng nó và "
        "chạy phép kiểm tra trên nguồn đối chiếu.",
        risk="Khi kết quả đã mở, bạn không thể quay lại trạng thái chưa thấy chúng.",
    ),
    **_checkpoint(
        "execution.rerun",
        decides="Tính lại một phân tích đã lỗi trước khi kết quả được mở.",
        why="Một chương trình đã lỗi thì không có kết quả, mà kế hoạch thì cần một kết quả.",
        if_approved="Code chạy lại chương trình từ kế hoạch đã khóa và đăng kết quả.",
        risk="Một chương trình lỗi lần nữa để lại một khoảng trống. Một kết quả đã được đăng "
        "không bao giờ bị thay.",
    ),
    **_checkpoint(
        "execution.post_hoc",
        decides="Chạy một biến thể của phân tích chính sau khi kết quả đã mở.",
        why="Bạn có thể muốn xem kết quả đổi thế nào với các biến điều chỉnh khác hoặc tổng thể "
        "khác.",
        if_approved="Code chạy biến thể trên các dòng xác nhận. Nó được gắn nhãn hậu nghiệm, "
        "nghĩa là chọn sau khi thấy kết quả, và không bao giờ đổi một kết luận.",
        risk="Một biến thể chọn sau khi thấy kết quả có thể bị bẻ theo câu trả lời mong muốn. "
        "Chỉ đọc nó như một gợi ý.",
    ),
    **_checkpoint(
        "execution.interpret",
        decides="Viết các cách giải thích cạnh tranh của từng kết quả chính.",
        why="Một kết quả có thể có nhiều cách giải thích ngoài điều bạn mong đợi. Nêu chúng, kèm "
        "phép kiểm phân biệt chúng, cho thấy cần kiểm tra gì trước khi tin nó.",
        if_approved="Một lần gọi mô hình viết các cách giải thích, và code kiểm tra mỗi cách đều "
        "trích bản ghi của lượt chạy và không chứa con số riêng. Nếu một kiểm tra vẫn lỗi sau "
        "một lần thử lại, lỗi được giữ như một phát hiện và không lưu cách giải thích nào.",
        risk="Các cách giải thích là cách đọc của mô hình, không phải kết quả. Chúng không đổi "
        "kết luận, hạng hay bước tiếp theo nào.",
    ),
    **_checkpoint(
        "execution.redesign",
        decides="Kiểm một thiết kế đã đổi của phân tích chính trên các dòng giữ dự trữ.",
        why="Sau khi kết quả mở, bạn có thể thấy cách tốt hơn để hỏi cùng câu hỏi. Các dòng dự "
        "trữ là những dòng duy nhất chưa ai nhìn.",
        if_approved="Code chạy thiết kế đã đổi một lần trên các dòng dự trữ và hiệu chỉnh kết "
        "quả cho mọi phép kiểm mà các dòng dự trữ có thể thấy. Nó được xếp hạng như một ứng "
        "viên. Nó chỉ là gợi ý, không bao giờ là kết luận xác nhận.",
        risk="Phép kiểm này dùng hết các dòng dự trữ, và lượt chạy chỉ được thiết kế lại theo số "
        "lần cài đặt cho phép. Một thiết kế yếu không thể thử lại trên các dòng mới.",
    ),
    **_checkpoint(
        "execution.accept_claim",
        decides="Chấp nhận kết luận cuối của một giả thuyết, bằng một câu của chính bạn.",
        why="Kết quả đã mở và đã đọc. Chỉ bạn nói được rằng bạn hiểu nó cho thấy gì và không "
        "cho thấy gì, nên kết luận chưa là cuối cùng cho đến khi bạn chấp nhận.",
        if_approved="Gõ bằng lời của bạn điều kết quả cho thấy và không cho thấy, cùng lúc với "
        "khi chấp nhận. Code lưu câu của bạn bên cạnh kết luận, kèm tên bạn là người chấp nhận. "
        "Nó không đổi kết luận, hạng hay đánh giá nào.",
        risk="Một kết luận bạn chấp nhận được ghi là của bạn. Nếu bạn từ chối, agent có thể đề "
        "xuất lại sau ghi chú của bạn; một kết luận bạn không bao giờ chấp nhận vẫn mở trong "
        "báo cáo, và lượt chạy vẫn kết thúc.",
    ),
    **_checkpoint(
        "execution.deviate",
        decides="Ghi một sai lệch so với kế hoạch đã khóa.",
        why="Một kế hoạch đổi trong im lặng thì không đáng tin. Một sai lệch được ghi lại giữ "
        "cho nghiên cứu trung thực.",
        if_approved="Sai lệch và lý do được ghi và giữ cùng các kết quả.",
        risk="Một sai lệch làm sau khi kết quả mở có thể thiên về câu trả lời mong muốn.",
    ),
}
add_words("vi", phrases=_WORDS, headers={"Final claim": "Kết luận cuối"})
