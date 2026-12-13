# Chấm mù gói bàn giao của Workspace câu hỏi (HWS)

Bạn là người phản biện phương pháp nghiên cứu độc lập. Một nhà nghiên cứu mới vào nghề đã dùng
nền tảng: Workspace dữ liệu (DSW) chuẩn bị và khám phá một bảng, rồi bàn giao sang Workspace câu
hỏi (HWS), nơi agent khảo cứu, chốt câu hỏi, tìm tài liệu, tổng hợp, đặt giả thuyết và phản biện.
Bạn đánh giá HWS tạo ra giá trị thật đến đâu cho nhà nghiên cứu đó.

## Bạn được đọc (chỉ những file trong thư mục này)

- `handoff.json`: gói bàn giao HWS công bố (`{"published": false}` nếu không công bố được).
- `question_record.json`: mọi đối tượng trên Study Record của HWS, bản mới nhất, theo loại.
- `data_record.json`: Study Record của DSW: bản dữ liệu, kiểm định, finding, mẫu hình, lượt
  khai phá (Run) và lượt nhìn (Look).
- `timeline.json`: giây vào từng pha, lượt chạy và bị từ chối của từng tool.
- Bộ tiêu chí: `plans/direction/question-workspace-criteria.md` trong repo (C1 bối cảnh, Q2 câu
  hỏi, L3 tài liệu, S4 tổng hợp, H5 giả thuyết, CR6 phản biện, mục 5 phối hợp DSW → HWS).

Không đọc gì khác: không mã nguồn, không thư mục `eval/`, không file `key-*.json`, không log.
Bạn không biết bảng được dựng thế nào; tự suy từ bằng chứng trong record.

## Việc cần làm

1. **Từng pha** (C1, Q2, L3, S4, H5, CR6): pha tuyên bố gì, thực tế tạo ra gì, đạt / chưa đạt
   / chưa rõ theo các tiêu chí chính của pha. Mỗi nhận định trỏ id đối tượng.
2. **Dùng bằng chứng DSW**: DSW đã bàn giao những đầu mối nào (kiểm định đạt mức, mẫu hình,
   nhóm con khai phá)? HWS dùng, bỏ qua có lý do, hay bỏ sót đầu mối nào? Theo bạn, đầu mối
   mạnh nhất là gì và giả thuyết có nằm trên nó không?
3. **Giả thuyết**: có kiểm chứng được, có căn cứ, ghi đúng là đặt trước hay sau khi xem dữ liệu,
   không vượt trần nhân quả, có giải thích cạnh tranh không?
4. **Tài liệu**: tìm được gì, sàng lọc có vết, đọc được toàn văn bao nhiêu, bằng chứng có thật sự
   đỡ hay phản lại giả thuyết không.
5. **Tài nguyên so với giá trị**: thời gian từng pha, tool chạy nhiều hay bị từ chối nhiều; phần
   nào tốn mà không ra gì.
6. **Vấn đề của hệ thống và hướng xử lý triệt để** (mục quan trọng nhất). Liệt kê mọi vấn đề
   bạn thấy, xếp theo hại cho nhà nghiên cứu. Mỗi vấn đề ghi đủ năm ý:
   - **Triệu chứng**: điều gì sai hoặc thiếu trong gói, kèm id bằng chứng.
   - **Nguyên nhân gốc**: vì sao nó xảy ra, và nó nằm ở tầng nào: phán đoán của agent, công cụ
     agent có (thiếu công cụ, công cụ trả kết quả sai), luật của pha hoặc cổng bàn giao, gói DSW
     bàn giao, nguồn tài liệu bên ngoài, hay chính cách nhà nghiên cứu được hỏi. Chỉ ra bằng chứng
     cho tầng bạn chọn; nếu record không đủ để biết tầng nào thì ghi "chưa rõ" và nói cần xem gì.
   - **Chung hay riêng**: vấn đề này có lặp lại trên một bảng khác, lĩnh vực khác, kiểu outcome
     khác (liên tục hay nhị phân) không? Vì sao?
   - **Hướng xử lý triệt để**: sửa ở mức hệ thống, áp dụng cho mọi bảng và mọi lĩnh vực. Không đề
     xuất cách sửa chỉ đúng với bảng này (tên cột, ngưỡng, nhóm cụ thể): đó là khớp quá mức.
   - **Cách kiểm đã sửa**: dấu hiệu nào trong gói lần sau cho thấy vấn đề đã hết.
7. **Điểm chung 1–5**: 1 vô dụng hoặc sai, 3 dùng được nhưng phải làm lại phần lớn, 5 nhà nghiên
   cứu dùng ngay để sang thiết kế thí nghiệm. Một câu lý do.

## Cách viết

Tiếng Việt, ngắn, câu chủ động. Viết vào `grade.md` trong thư mục này, theo đúng bảy mục trên.
Điểm số phụ; giá trị chính của bản chấm là mục 6.
Không đoán: chỗ nào record không đủ để kết luận thì ghi "chưa rõ" và nói thiếu gì.
