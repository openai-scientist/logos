# Đáp án S2 bậc MVP: đóng băng

- Ngày: 2026-12-08. File: `answers.mvp.json`, sha256 `8924b4fdbd7241c3a9ed52b28d6cc672c90d134cdc97c47f40690c89431857cb`.
- Lập bằng `eval/s2/build_key.py` từ workbook của leader (sheet `60_PROJECTS`, sha256 `17e1a7b4414c1b7505d5aa08ed3f64cbc827a82791c9462eb51282214bf00537`; workbook không commit vào repo) và các bảng của S1 (đáp án S1 sha256 trong `built_from`).
- Case: 21 dự án có dataset đã có đáp án S1. Mọi `truth` do code tính; mẫu từ khóa của các mục chữ là một phần của đáp án và bị đóng băng cùng nó.
- Lỗi đã sửa **trước** khi chạy hệ thống thật (chỉ mới chạy baseline `sheet`): mẫu `unit_is_mix` có "group"/"nhóm" quá rộng, khớp "ablation từng nhóm" trong thiết kế R14; thu hẹp về "mẻ trộn"/"same mix".
- Không sửa đáp án sau khi đã chạy bất kỳ hệ thống nào. Mọi thay đổi phải ghi bên dưới, kèm lý do.
- **Giới hạn:** người chọn mục và mức cũng là người xây stage câu hỏi. Cần một người khác rà lại các mức trước khi dùng để quyết định. Các mục chữ (`words`) dựa vào cách diễn đạt, có thể bỏ sót câu đúng mà viết khác.

## Thay đổi sau khi đóng băng

(chưa có)
