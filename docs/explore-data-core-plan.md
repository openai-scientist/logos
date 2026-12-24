# Kế hoạch nâng cấp lõi Explore Data

**Trạng thái** — Đã duyệt hướng triển khai cho Project Explore. Các tiêu chí bên dưới dùng để nghiệm thu.

**Quyết định** — Data Formulator 0.7.0 là engine phân tích duy nhất cho Answer và Report. Thư viện tiếp tục lập kế hoạch phân tích, sinh và chạy code, tạo bảng, biểu đồ và báo cáo. Project Explore chọn nguồn, làm rõ yêu cầu, kiểm tra đầu vào và xác minh đầu ra. Không xây thêm planner, executor, dịch vụ profiling hoặc nhánh tính toán thay thế.

## 1. Vấn đề cần giải quyết

Mục tiêu là tránh trả về một con số có vẻ hợp lý khi dữ liệu không đủ để trả lời. Ví dụ, với câu hỏi “Lợi nhuận trung bình là bao nhiêu?”, nếu bảng chỉ có `value_usd`, Explore cần hỏi cột này biểu thị gì hoặc xin công thức lợi nhuận. Nếu người dùng xác nhận, lưu định nghĩa trong phạm vi câu hỏi và nguồn hiện tại.

| Phép thử ban đầu | Quan sát | Điều có thể kết luận |
|---|---|---|
| 24 ca VI/EN dùng bộ lập kế hoạch viết sẵn | 24 đạt | Luồng Management xử lý được các đầu vào đã chuẩn bị. Chưa đánh giá khả năng suy luận của model |
| 8 ca gọi trực tiếp engine với model đang cấu hình, mỗi ca một lần | 5 đạt, 2 sai về ý nghĩa, 1 lỗi Report | Cần kiểm tra tính hợp lệ trước khi công bố số liệu. Chưa đủ để ước lượng độ chính xác tổng thể |
| Hỏi profit khi chỉ có value_usd | Trả 25 | Model tự gán nghĩa cho cột |
| Gộp 4 giá trị USD và 2 giá trị EUR | Trả 66,67 kèm cảnh báo | Cần chặn phép gộp thiếu quy đổi. Có thể trả riêng 25 USD và 150 EUR |
| Tạo Report trung bình value_usd | HTTP 200 rồi stream kết thúc lỗi ValueError | Phải kiểm tra sự kiện cuối. Chưa biết nguyên nhân gốc |

Tài liệu chạy thử nằm trong lịch sử git (`services/management/tests/data_eval`, đã gỡ), báo cáo cục bộ `.cache/data-eval-live/DIRECT_REPORT.md`. Đưa các ca tái hiện đã loại thông tin nhạy cảm vào bộ kiểm thử trước khi tối ưu. Không phụ thuộc vào cache của máy phát triển khi chạy CI.

## 2. Ranh giới với Data Workspace

| Thành phần | Trách nhiệm | Explore sử dụng thế nào |
|---|---|---|
| Library / Intake | File, phiên bản, resource, schema, hash, metadata nhập liệu | Đọc thông tin có sẵn theo quyền hiện tại |
| Data Workspace | Kiểm tra chất lượng nghiên cứu, vai trò biến, outcome, seal, Look, quyết định xử lý dữ liệu và lịch sử biến đổi | Tuân thủ chính sách hiện có. Chỉ tham khảo metadata khi xác định được đúng workspace, phiên bản, resource và lineage |
| Project Explore | Trả lời câu hỏi, so sánh, tính toán, giải thích và tạo report theo yêu cầu | Chỉ kiểm tra những điều kiện cần cho phép tính đang được hỏi. Lưu bằng chứng theo step |

Không tạo job profiling sau upload, chạy lại bộ check Data Workspace, tự sửa dữ liệu, ghi Finding, xác nhận vai trò hay tạo dataset version. Giữ nguyên việc ghi nhận Look bắt buộc qua đường đọc được cấp phép. Không tự mở file gốc để đi vòng qua kiểm soát. Không chọn tùy ý một workspace khi các định nghĩa mâu thuẫn. Nếu thiếu metadata tùy chọn, dùng schema được phép và hỏi lại khi cần. Nếu không xác minh được quyền hoặc seal, dừng đọc.

Ví dụ, Explore có thể đếm số khóa trùng trên hai bảng được phép đọc để quyết định có thể join cho câu hỏi hiện tại hay không. Việc xử lý bản ghi trùng lâu dài thuộc Data Workspace.

## 3. Điểm tích hợp và giới hạn của Data Formulator

- [Project Explore routes](../services/management/src/management/explore/routes.py) gọi [service](../services/management/src/management/explore/service.py) để kiểm tra phiên bản, mở bảng và lưu step. Giữ các điểm kiểm soát `holdings`, `table_plan`, `read_all` và chính sách ẩn outcome riêng của Report.
- [Adapter hiện tại](../services/management/src/management/workspace/data/formulator.py) được cả Project Explore và Data Workspace gọi. Đặt logic mới dưới `management/explore/`. Giữ hành vi mặc định của Data Workspace và các session cũ.
- [Explorer](../services/explorer/app.py) dùng `DataTransformationAgent.run/followup` cho Answer. Agent vừa chọn cách biến đổi vừa thực thi. Report đi qua `/analyze` với `DataAgent` và `ReportGenAgent`. Chỉ sửa prompt Answer sẽ bỏ sót Report.
- Phiên bản thư viện được ghim trong [pyproject](../services/explorer/pyproject.toml) và [Dockerfile](../services/explorer/Dockerfile). Giữ nguyên cả hai trong đợt đầu. Không sửa mã trong thư viện.

**Giới hạn quan trọng** — Phần mô tả yêu cầu của Explore chưa đảm bảo agent thực thi đúng ý người dùng. Truyền hướng dẫn qua prompt chỉ có tác dụng định hướng. Để kiểm soát thực tế, chỉ cấp bảng được phép, chặn yêu cầu thiếu điều kiện và đối chiếu kết quả bằng các kiểm tra độc lập. Giá trị tính để kiểm tra chỉ dùng phát hiện sai lệch, không được thay thế câu trả lời của thư viện.

## 4. Luồng mục tiêu

```text
Câu hỏi + nguồn đã chọn + ngữ cảnh hợp lệ
  → Xác thực quyền, phiên bản, resource và phạm vi đọc
  → Xác định chỉ số, đơn vị, đối tượng và nguồn cần dùng
  → Kiểm tra điều kiện tính toán
      ├─ Thiếu định nghĩa → hỏi lại
      ├─ Thiếu nguồn hoặc không đủ quyền → dừng và giải thích an toàn
      └─ Đủ điều kiện → Data Formulator lập kế hoạch và thực thi
  → Đối chiếu kết quả, kiểm tra nguồn và số liệu
  → Answer hoặc Report + bằng chứng theo step
```

Áp dụng chung cho Answer và Report. Phân loại định dạng đầu ra độc lập với đánh giá dữ liệu có đủ để trả lời hay không. Giữ đường xử lý ngắn cho phép tính trực tiếp. Chỉ gọi model bổ sung khi cần phân giải câu hỏi phức tạp.

## 5. Thứ tự triển khai

### PR1 — Khóa đầu vào và thiết lập benchmark

- Sửa việc mất `dataset_resources` khi tạo session, đồng bộ giới hạn 5 phiên bản và 10 bảng sau khi mở rộng. Giữ quy tắc hiện hành về chọn một resource cụ thể. Cho phép gỡ nguồn đã mất. Không tự chuyển sang bảng khác.
- Ghi nhận nguồn theo project, version, resource, hash khi có, thứ tự và phạm vi truy cập. Đối chiếu lại trước mỗi follow-up. Khi nguồn đổi, ngừng gửi dialog và mẫu kết quả cũ, yêu cầu chọn phân tích mới hoặc quay về nguồn cũ nếu còn quyền.
- Đưa 8 ca thực tế vào bộ chạy lại. Đo riêng đường engine và đường API có session. Tách điều tra lỗi Report ngay tại bước này bằng log theo giai đoạn, mã lỗi đã lọc và trạng thái cuối stream.

**Đạt khi** chọn đúng resource từ giao diện đến backend, lịch sử giữ tên file, không lẫn dữ liệu sau đổi nguồn, có thể tái hiện hai lỗi ngữ nghĩa với dữ liệu tổng hợp. Data Workspace Ask và các ca seal hiện có vẫn qua.

### PR2 — Kiểm tra ý nghĩa trước khi tính

- Ghi nhận những ràng buộc xác định được từ câu hỏi và schema gồm nguồn, cột, chỉ số, phép toán, đơn vị, bộ lọc, mức tổng hợp, mẫu số, quy tắc null và khóa join nếu cần. Chỉ yêu cầu những trường liên quan.
- Phân biệt “so sánh riêng từng file”, “gộp dòng” và “nối theo khóa”. Hai bảng không liên quan vẫn có thể so sánh số dòng. Không suy ra quan hệ từ tên cột giống nhau.
- Nếu người dùng chỉ hỏi một bảng, bỏ nguồn dư và cho biết nguồn thực sự cần thiết. Nếu họ yêu cầu cả hai nhưng một bảng thiếu dữ liệu, nêu rõ phần trả lời được và phần thiếu.
- Chặn chỉ số tự suy diễn, gộp đơn vị không tương thích và tỷ giá không có cơ sở. Hỏi một câu cụ thể, cho phép trả lời tiếp trong cùng session. Không sửa metadata Data Workspace.

**Đạt khi** hai lỗi profit và USD/EUR không còn tạo KPI sai, kể cả khi đảo thứ tự nguồn hoặc hỏi bằng tiếng Việt. Câu hỏi rõ ràng vẫn chạy trực tiếp.

### PR3 — Kiểm tra phép tính và nguồn đóng góp

- Với join, kiểm tra kiểu khóa, khóa rỗng, số lần xuất hiện, tỷ lệ khớp và nguy cơ nhân dòng trên dữ liệu được phép. Không mặc định loại trùng. Với quan hệ nhiều–nhiều thiếu quy tắc, hỏi lại trước khi tính tổng.
- Với số đếm, tổng, trung bình và tỷ lệ, đối chiếu bằng phép tính xác định trên cùng phạm vi, trước giới hạn dòng hiển thị. Kiểm tra mẫu số, null, lọc, làm tròn và kết quả theo nhóm. Không dùng mẫu preview để chứng nhận toàn bảng.
- Ví dụ “doanh thu trung bình mỗi khách hàng” phải xác định có tính khách chưa mua hàng hay không. Tính tổng theo khách trước khi lấy trung bình. Không dùng giá trị trung bình mỗi đơn.
- Phân biệt nguồn được chọn, được nạp và có bằng chứng đã dùng. Nếu chưa thể chứng minh nguồn thực thi, ghi rõ điều đó. Lưu ràng buộc đã xác nhận, phiên bản thư viện, kiểm tra và lý do theo step, không lưu thêm dữ liệu thô hay khóa model.
- Khi kiểm tra thất bại, chặn KPI sai và giải thích điều kiện còn thiếu. Nếu chưa có bộ kiểm tra phù hợp, không gắn nhãn đã xác minh. Diễn giải chỉ được dùng các số đã công bố.

**Đạt khi** kiểm thử cố ý trả số sai, đổi mẫu số hoặc nhân dòng đều phát hiện được. Phép so sánh song song không tự join. Đảo thứ tự nguồn giữ nguyên kết quả gắn với từng file.

### PR4 — Đồng bộ Report, giao diện và khả năng phục hồi

- Dùng cùng điều kiện đầu vào cho Report. Đối chiếu số trên từng biểu đồ và phần diễn giải với bảng kết quả. Không công bố biểu đồ sai dù các phần khác hợp lệ.
- Tách tình huống cần hỏi lại, thiếu bằng chứng, từ chối theo quyền và lỗi thực thi. Bổ sung trường phản hồi tương thích ngược. UI hiển thị nguồn, công thức, giả định và cảnh báo theo nhu cầu mở rộng.
- Tái hiện và sửa lỗi Report theo nguyên nhân đã xác minh. Kiểm tra hủy, timeout, thử lại và chống tạo step trùng. Nếu không đủ căn cứ, trả lời rõ phần còn thiếu và giữ nguyên điều kiện an toàn.

**Đạt khi** Report và Answer cho cùng số liệu với cùng định nghĩa, Report có trạng thái cuối rõ ràng, không còn lỗi không phân loại trong ca tái hiện. Session cũ mở được và Data Workspace không thay đổi hành vi.

## 6. Tiêu chí phát hành đề xuất

| Nhóm | Cách đo |
|---|---|
| Hạ tầng | Chạy lại 24 ca có kế hoạch viết sẵn, 4 ca intent, package, quyền, seal, đổi phiên bản và Data Workspace Ask |
| Model thật | 8 ca gốc và các ca join, nhiều file, follow-up, câu hỏi mơ hồ. Chạy VI/EN và đảo nguồn khi phù hợp. Mỗi ca trọng yếu chạy 3 lần, giữ một nhóm câu chưa dùng để chỉnh prompt |
| Độ đúng | So với đáp án tính độc lập, đúng số và đơn vị, đúng nguồn, không trả số khi cần hỏi lại. Chấm riêng khả năng trả lời câu hợp lệ để tránh việc từ chối mọi câu |
| Độ tin cậy | Ghi tỷ lệ thành công, lỗi, timeout, độ trễ từng bước và chi phí khi có. So cùng model, dữ liệu và cấu hình. Báo riêng ca bị chặn và lần phải thử lại |

Điều kiện mở thử nghiệm là không có ca lộ dữ liệu, lẫn nguồn, tự tạo chỉ số, gộp sai đơn vị hay nhân tổng do join trong bộ trọng yếu. Các phép tính xác định phải khớp đáp án theo sai số quy định từng ca. Công bố cả số ca và số lần chạy. Không suy rộng thành cam kết chính xác tuyệt đối.

## 7. Tích hợp và triển khai

1. Dùng đường gọi hiện có của Data Formulator. Giữ mặc định của Data Workspace, Papers và phiên bản thư viện. Không chỉnh mã trong gói cài đặt.
2. Dùng chung các kiểm tra đầu vào và đầu ra giữa Answer và Report khi dữ liệu cho phép. Nếu Report chỉ trả mô tả hoặc ảnh, ghi rõ giới hạn xác minh, không suy ra số liệu từ ảnh.
3. Chạy benchmark có đối chứng trên dữ liệu tổng hợp, kiểm thử session và kiểm tra hồi quy Data Workspace trước khi mở theo nhóm bằng cờ riêng cho Project Explore. Khi cần quay lại phiên bản trước, giữ lịch sử và chặn các phép tính đã biết có rủi ro. Không thay đổi dữ liệu nghiên cứu.
