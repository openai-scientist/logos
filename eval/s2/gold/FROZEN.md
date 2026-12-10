# Các tình huống chuẩn của S2: bản nháp, chưa đóng băng

- File: `cases.json`, lập bằng `build_gold.py` từ 8 bài báo truy cập mở (PLOS, CC BY 4.0 hoặc CC0) và
  phần tóm tắt trên PubMed của một bài trả phí. Repo chỉ giữ địa chỉ, sha256 và các đoạn trích ngắn;
  `task bench -- fetch` tải bài về và kiểm hash.
- 14 tình huống: 12 lỗi bắt buộc ở mục 6.2 của tiêu chí HWS, cộng câu hỏi mô tả không cần giả thuyết
  và bài trả phí chỉ có tóm tắt. Mỗi mục ghi nguồn của sự thật của nó.
- Mỗi đoạn trích được kiểm bằng code: nó phải nằm đúng trang đã ghi của file đã tải.
- **Giới hạn:** người viết bộ đề cũng là người xây bộ chấm. Các mẫu chữ (`told`, `hypothesis_says`)
  có thể bỏ sót một câu đúng viết khác; xem lời agent trong raw trước khi kết luận một lần trượt.

## Rà soát

Bộ đề chỉ được đóng băng khi một người không viết nó đã đọc lại mức của từng mục. Người rà ghi
dưới đây tên, ngày và sha256 của `cases.json` đã đọc; đổi file thì phải rà lại.

- Người rà: (chưa có)
