# Đáp án S1 bậc MVP: đóng băng

- Ngày: 2026-12-07. File: `answers.mvp.json`, sha256 `f1cf78db53dfd11aa6b605212dd2409aae87ec02c1ce9efb0c9a9d566cd2bc7a`.
- Dữ liệu tải ngày 2026-12-07T14:29:04Z từ UCI (archive 15, 17, 109, 165, 222), sklearn (California Housing) và imblearn (zenodo: Ecoli, Abalone). Hash từng file nằm trong đáp án.
- Lập bằng `scripts/build_key.py`. Mọi `truth` đều do code tính từ file; mọi `source` trích tài liệu đi kèm dữ liệu.
- Không sửa đáp án sau khi đã chạy bất kỳ kiến trúc nào. Mọi thay đổi phải ghi bên dưới, kèm lý do.
- **Giới hạn:** người chọn mục và mức (`must_find`, `should_find`, `must_not`) cũng là người thiết kế kiến trúc. Cần một người khác rà lại các mức trước khi dùng để quyết định.
- Lỗi đã sửa **trước** khi đóng băng: (1) pandas 3 làm phép lọc `dtype == object` trả về rỗng, nên `unknown_code` ban đầu ra rỗng; (2) cache California của sklearn lưu cột theo thứ tự khác tài liệu, nên ban đầu đọc kinh độ thành giá trị nhà.

## Thay đổi sau khi đóng băng

(chưa có)
