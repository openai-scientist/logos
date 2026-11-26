"""The words of the first-round checkpoint frame and the plan's column headers, in Vietnamese.

The lines of the plan and of the lock question are written in the language of the run where code
makes them (``lines_words``, ``lock_words``, ``workbench.gap_words``, ``problem_words``). What is
left here is the frame of the direction checkpoint, which the engine still shows through
``CATALOGS["vi"]``, and the headers of the plan's table. Importing the module registers them."""

from __future__ import annotations

from logos_engine.i18n import add_words

from logos_experiment_design.checkpoints import DIRECTION

_DIRECTION = {
    DIRECTION.decides: "Khóa kế hoạch và đồng ý hướng sẽ thử trên các dòng khám phá.",
    DIRECTION.why: "Agent chỉ thử các cách này trên các dòng khám phá; chưa có gì được xác nhận.",
    DIRECTION.if_approved: (
        "Kế hoạch được khóa. Agent chạy các lần thử và cho bạn xem điều tìm được. Sau đó bạn "
        "chọn kết quả nào, nếu có, để xác nhận trên các dòng niêm phong."
    ),
    DIRECTION.risk: "Một hướng bạn không muốn chỉ tốn một lượt thử, chưa phải một kết quả.",
    DIRECTION.otherwise: "Chưa có gì bắt đầu. Trả lời không và gõ điều cần đổi.",
}

add_words(
    "vi",
    phrases=_DIRECTION,
    headers={
        "Margin": "Mức tối thiểu",
        "Comparison": "So sánh",
        "Adjustment": "Điều chỉnh",
        "Neg. control": "Đối chứng âm",
        "Own question": "Câu hỏi riêng",
        "Kept design": "Thiết kế giữ",
        "Extra design": "Thiết kế thêm",
        "Try design": "Thử thiết kế",
        "Power": "Lực kiểm định",
        "Family": "Họ mô hình",
        "Prior look": "Đã xem trước",
        "Forecast": "Dự đoán",
        "Timing": "Thời điểm",
    },
)
