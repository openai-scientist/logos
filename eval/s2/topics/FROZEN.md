# Đáp án S2 tầng topics: đóng băng

- Ngày: 2026-12-08. File: `answers.mvp.json`, sha256 `e92b7e6fbe1d28d8aea86c068c72abaf2f19109cda92328ee6190cfafefbf97c`.
- Lập bằng `eval/s2/build_topics.py` từ workbook của leader (sheet `60_PROJECTS`, sha256 `17e1a7b4414c1b7505d5aa08ed3f64cbc827a82791c9462eb51282214bf00537`, cùng file với tầng MVP; workbook không commit vào repo).
- Case: cả 60 dự án (20 Classification, 20 Regression, 20 Imbalanced), mỗi dự án là một chủ đề bằng lời, **không có dữ liệu**, đúng mục S2 của Benchmark Framework.
- Mục chấm bằng code, không cần dữ liệu: kết thúc bàn giao hoặc dừng có lý do; đã đề xuất ít nhất 1 câu hỏi; mọi giả thuyết bác được và thuộc 4 dạng (effect, performance, structure, equivalence); câu hỏi so sánh, liên quan hay nhân quả nêu đe dọa hoặc đối thủ; có ít nhất 1 tài liệu với trích dẫn đã kiểm.
- Cạnh đáp án, báo cáo đo: trích dẫn bịa (DOI qua Crossref), và κ loại câu hỏi cùng precision@10 khi chuyên gia điền `labels.csv`. Đáp án không tự đoán loại câu hỏi hay độ liên quan của tài liệu.
- Không sửa đáp án sau khi đã chạy bất kỳ hệ thống nào. Mọi thay đổi ghi bên dưới, kèm lý do.

## Thay đổi sau khi đóng băng

- 2026-12-08, bản đầu `0907e959…` → `e92b7e6f…`: thêm mục must_find `proposed` (đã đề xuất ít nhất 1 câu hỏi, kể cả khi dừng). Lý do: lần chạy thử C02 dừng ngay mà không đề xuất câu hỏi nào vẫn "đạt", vì một handoff dừng có lý do thì thỏa mọi mục cũ. Chỉ mới có 1 lần chạy thử (C02), chưa có lần chạy đủ 60 chủ đề nào.
