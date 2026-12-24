# Kế hoạch nâng chất lượng RAG trong Explore Papers

**Trạng thái** · Đang triển khai, chưa nghiệm thu. Mốc đối chiếu là backend `d201c6c6d`; kết quả truy xuất của `3c9b47c4c` trên 11 câu gốc và giới hạn đo được ghi trong lịch sử git (`services/management/tests/papers_eval`, đã gỡ).

**Điểm kết thúc** · Người dùng chọn paper, hỏi bằng tiếng Việt hoặc tiếng Anh, nhận câu trả lời đúng trọng tâm trong Explore và bấm citation để kiểm tra đoạn PDF. Câu hỏi tiếp theo vẫn hiểu đúng đối tượng và phạm vi nguồn.

Chỉ triển khai hỏi đáp và tổng hợp theo yêu cầu trong chat. Giữ cơ chế phiên, phân quyền, xác nhận evidence và huỷ yêu cầu hiện có. Ngoài phạm vi gồm Notebook, trình sửa artifact, kho ghi chú, xuất gói tri thức, Question Workspace, Data Workspace và Explore Data.

## 1. Mốc đối chiếu và ca hồi quy đầu tiên

11 truy vấn trên BERT và Attention Is All You Need chỉ đo bước tìm đoạn. Chưa thể suy ra tỷ lệ đúng của câu trả lời cuối. Giữ nguyên hai PDF theo hash, câu hỏi, thứ tự chọn nguồn và phiên bản index để chạy lại.

| Ca | Quan sát trên bản đang chạy | Điều kiện cần chứng minh sau sửa |
|---|---|---|
| So sánh ngắn và dài | Ngắn lấy 3 đoạn mỗi bài. Dài lấy 6 BERT và 0 Transformer | Cả hai cách hỏi đều có bằng chứng chính từ mỗi bài. Đảo thứ tự chọn vẫn đúng nguồn |
| Lập bảng phương pháp | 3/6 đoạn là References | Mỗi ô có nhận định trỏ về phương pháp đúng bài |
| Sơ đồ tri thức | 5/6 đoạn là References | Mỗi quan hệ có bằng chứng hoặc được lược bỏ |
| Câu hỏi giả định và giới hạn | Lẫn tên tác giả, phụ lục và References | Tách phát biểu của tác giả, suy luận và phần chưa đủ bằng chứng |
| Nội dung ngoài bài | Vẫn lấy đủ 6 đoạn | Đánh giá cả phản hồi cuối. Trả về ứng viên gần nhất chưa đồng nghĩa hệ thống đã bịa đáp án |
| Kiểm tra phủ định và bảng | Hai câu trái nghĩa nhận nhãn strong. Ô 99% không có nguồn vẫn qua bộ lọc | Loại kết luận trái nguồn và nhận định thiếu citation ngay tại ô |
| Yêu cầu dài | Provider trả 524 sau khoảng 125 giây cả khi bật streaming | Đo thời gian đến phản hồi đầu và kết quả cuối. Phân biệt lỗi provider với thiếu bằng chứng |

**Ca chuẩn bắt buộc** · Chạy lại câu so sánh dài của người dùng về mục tiêu, đóng góp, kiến trúc, phương pháp, kết quả và quan hệ giữa BERT và Transformer. Người chấm đánh dấu trước đoạn gốc cho từng ý. Kiểm tra đặc biệt việc phân biệt encoder với kiến trúc encoder–decoder, tách ablation khỏi đóng góp chính và tránh so trực tiếp các điểm số khác tác vụ. Nếu người dùng yêu cầu ba điểm giống mà chỉ có hai điểm được chứng minh, trả hai và nêu giới hạn.

## 2. Hành vi mong muốn theo yêu cầu

| Người dùng hỏi | Cách lấy bằng chứng | Đầu ra trong chat |
|---|---|---|
| Paper này nói gì? | Ưu tiên Abstract, Introduction, Conclusion và kết quả chính | Mục tiêu, cách làm, phát hiện, giới hạn |
| Phương pháp này giả định gì? | Xác định phương pháp từ câu trước, tìm Methods, định nghĩa và điều kiện áp dụng | Tách giả định được nêu rõ và suy luận có căn cứ |
| Tác giả chưa giải quyết gì? | Tìm Discussion, Limitations, Future Work và giới hạn thực nghiệm | Chỉ quy cho tác giả điều có nguồn. Ghi rõ khoảng trống do Agent suy luận |
| Hai bài khác nhau ở đâu? | Chia theo bài và tiêu chí, kiểm tra phần thiếu | Kết luận chính, bảng đối chiếu và lý do khác biệt có ý nghĩa |
| Tổng hợp một chủ đề | Gom bằng chứng theo ý, giữ nguồn đồng thuận và ngoại lệ | Tổng hợp theo chủ đề, nêu phạm vi đồng thuận |
| Lập bảng methodology | Tìm phương pháp, dữ liệu, thiết kế, metric theo từng bài | Bảng Markdown có nguồn từng ô, ô thiếu ghi rõ |
| Tìm kết quả trái chiều | Đối chiếu cùng giả thuyết, quần thể, dữ liệu, metric và điều kiện | Phân biệt mâu thuẫn trực tiếp, khác bối cảnh và chưa so được |
| Xây dựng knowledge map | Tìm khái niệm và đoạn chứng minh từng quan hệ | Bảng khái niệm A → quan hệ → B kèm citation trong chat |
| Còn bài thứ hai thì sao? | Giải tham chiếu theo lượt trước và nguồn hiện được chọn | Hỏi lại nếu mơ hồ. Không dùng lại số citation của lượt trước |

## 3. Thứ tự triển khai

### PR 1 · Khóa bộ đánh giá và đo bản gốc

- [ ] Tạo bộ ca trong `services/management/tests` và công cụ chạy độc lập hai chế độ. Chế độ retrieval ghi các ứng viên và đoạn cuối được gửi cho model. Chế độ end-to-end chấm cả câu trả lời, citation và lỗi.
- [ ] Mỗi ca lưu câu hỏi, ngôn ngữ, nguồn theo hash, ngữ cảnh trước, tiêu chí bắt buộc, đoạn chuẩn theo trang và văn bản, nguồn thay thế hợp lệ, điều cấm khẳng định và trường hợp cần từ chối. Dùng đoạn văn bản để vẫn chấm được khi cách chia chunk thay đổi.
- [ ] Bắt đầu bằng 11 câu đã thử, thêm câu phủ định, bảng thiếu nguồn, đổi lựa chọn giữa hai lượt, index thay đổi và nguồn ngoài project. Chạy cùng cấu hình model, lưu phiên bản prompt, index, độ trễ và số token khi có.
- [ ] Mở rộng đến ít nhất 100 câu trên nhiều nhóm paper, gồm bài ngắn, dài, nhiều bảng, không có heading chuẩn và nghiên cứu ngoài NLP. Tách 60 câu phát triển và 40 câu kiểm tra mù theo nhóm tài liệu, tránh đưa hai bản dịch của cùng câu vào hai tập.

**Xong khi** có báo cáo tái hiện lỗi cũ, phân biệt lỗi parse, truy xuất, tổng hợp, trích dẫn và timeout. Bộ kiểm tra mù giữ riêng đến lúc nghiệm thu.

### PR 2 · Truy xuất đúng bài và đúng đoạn

- [ ] Kiểm tra đoạn chuẩn có trong index và định vị được trên PDF trước khi điều chỉnh xếp hạng. Nếu mất nội dung bảng hoặc sai heading, bổ sung fixture cho parser.
- [ ] Trong Management, nhận diện loại yêu cầu, nguồn và tiêu chí từ câu hỏi. Cho phép nhiều mục tiêu trong một câu. Dùng ngữ cảnh hợp lệ để viết lại câu hỏi nối tiếp trước khi tìm. Dùng Research Profile cùng hash để gợi ý từ khóa, mọi citation vẫn phải trỏ về văn bản PDF.
- [ ] Trong Papers, giữ tìm kiếm vector và toàn văn. Đo riêng truy vấn tiếng Việt trên PDF tiếng Anh. So sánh bản gốc với truy vấn bổ sung bằng tiếng Anh giữ nguyên thuật ngữ, số và tên riêng. Chỉ thử thay embedding nếu kết quả chưa đạt và có kế hoạch lập lại index tương thích.
- [ ] Tìm riêng theo từng bài cho câu so sánh. Gom các tiêu chí gần nhau để giới hạn số lần gọi, ưu tiên phần phù hợp, giảm hạng References và đoạn lặp. Vẫn cho phép phụ lục, bảng và ablation khi câu hỏi cần chúng.
- [ ] Lập ma trận bài × tiêu chí với đoạn ứng viên và mức đủ bằng chứng. Chọn đoạn theo độ liên quan, độ đa dạng và ngân sách context. Tìm bổ sung có mục tiêu tối đa một vòng cho ô còn thiếu. Đừng tự bỏ bớt nguồn khi vượt ngân sách, hãy đề nghị thu hẹp nếu không thể bao phủ.
- [ ] Ghi lại số ứng viên, số đoạn được dùng theo bài và tiêu chí, lý do thiếu. Đo lợi ích từng thay đổi trước khi thêm model reranker.

**Xong khi** cả hai bài đều có bằng chứng liên quan trong ca chuẩn, câu hỏi đơn không giảm chất lượng và truy vấn hẹp không bị ép lấy đủ mọi phần của paper.

### PR 3 · Tổng hợp và kiểm chứng từng nhận định

- [ ] Tạo liên kết nội bộ từ mỗi nhận định tới nguồn, đoạn trích chính xác và vị trí. Chỉ cấp số citation sau khi hoàn thành lựa chọn evidence. Lấy đoạn chứa bằng chứng thay vì luôn cắt 500 ký tự đầu.
- [ ] Tạo câu trả lời theo định dạng người dùng yêu cầu. So sánh mặc định có kết luận ngắn, bảng theo tiêu chí và bằng chứng chi tiết. Nêu ý nghĩa của khác biệt. Quan hệ giữa hai bài cần nguồn phù hợp từ cả hai.
- [ ] Kiểm tra ID, hash, phiên bản index, trích đoạn, số liệu, đơn vị và từng ô bảng. Tách kiểm tra ngữ nghĩa thành ba kết quả gồm được hỗ trợ, bị phản bác, chưa đủ căn cứ. Kiểm thử bằng cặp phủ định và số liệu đảo chiều. Không dùng tỷ lệ trùng từ làm chứng nhận đúng.
- [ ] Với nhận định chưa đủ căn cứ, dùng lượt tìm bổ sung nếu còn ngân sách, sau đó sửa hoặc loại nhận định. Giữ phần trả lời có nguồn. Chỉ trả không tìm thấy khi toàn bộ câu hỏi thiếu căn cứ. Phân biệt suy luận của Agent với phát biểu trực tiếp.
- [ ] Trả citation đã gom trùng theo đúng phạm vi nhận định. Kiểm tra mở đúng file, trang, vùng đánh dấu và đọc lại phiên trên giao diện hiện có.

**Xong khi** ca phủ định, bảng thiếu nguồn, trích nhầm bài, số liệu sai và nội dung ngoài nguồn đều được xử lý đúng. Người chấm mở được đoạn chứng minh cho từng ý quan trọng.

### PR 4 · Độ ổn định và hiển thị ngay trong Explore

Có thể bắt đầu đo timeout cùng PR 1. Hoàn tất kiểm tra tải với logic của PR 2 và PR 3 trước khi phát hành.

- [ ] Đo riêng thời gian tìm kiếm, xếp hạng, chờ provider, tạo câu trả lời và kiểm chứng. Đặt ngân sách thời gian chung và token theo kết quả đo. Giới hạn số truy vấn song song và số lần tìm lại.
- [ ] Thử lại có giới hạn khi lỗi tạm thời, còn đủ thời gian và chưa có kết quả đã lưu. Chặn trùng lượt trả lời. Không mặc định streaming giải quyết được 524. Khi người dùng huỷ, dừng cả tìm bổ sung và gọi model.
- [ ] Giữ hợp đồng ask và SSE hiện tại. Phân biệt lỗi dịch vụ, thiếu bằng chứng và câu hỏi cần làm rõ. Không lưu câu trả lời bị ngắt như câu trả lời hoàn tất. Log mã yêu cầu, thời gian và mã lỗi, tránh ghi nội dung paper và khóa truy cập.
- [ ] Kiểm tra frontend hiển thị bảng, citation, bằng chứng, trạng thái chờ và lỗi. Chỉ chỉnh các phần thiếu để đọc và kiểm tra câu trả lời trong chat.

**Xong khi** tái chạy câu hỏi dài thành công nhiều lần trên provider đang dùng, đo được tỷ lệ thành công và p95. Ca mô phỏng 524, rớt kết nối và hủy có kết quả phân biệt được, không tạo bản ghi trùng.

## 4. Tiêu chí nghiệm thu đề xuất

Các ngưỡng dưới đây là mục tiêu ban đầu. Báo cáo số đạt trên tổng số, tách tiếng Việt, tiếng Anh, một bài, nhiều bài và từng loại câu hỏi. Không gộp lỗi provider vào nhóm từ chối đúng.

| Chỉ số | Cách chấm | Mục tiêu |
|---|---|---|
| Recall@K | Tỷ lệ ý chuẩn có ít nhất một đoạn phù hợp trong K đoạn được chọn. Báo cả K=6 và cùng ngân sách token | ≥ 90% |
| Bao phủ nguồn | Số bài có đoạn đúng trên số bài có bằng chứng chuẩn trong câu so sánh | 100% |
| Độ chính xác của evidence | Đoạn hữu ích trên tổng đoạn gửi vào tổng hợp | ≥ 85% |
| Citation đúng | Liên kết nhận định–nguồn thực sự hỗ trợ nhận định trên tổng liên kết | ≥ 95% |
| Citation đầy đủ | Nhận định cần nguồn có đủ liên kết trên tổng nhận định cần nguồn, tính riêng từng ô | ≥ 95% |
| Faithfulness | Nhận định đúng theo bằng chứng trên tổng nhận định thực tế | ≥ 95% |
| Từ chối đúng | Câu thiếu bằng chứng được từ chối đúng trên tổng câu thiếu bằng chứng | ≥ 90% |
| Sai nguồn hoặc vượt quyền | Lần mở sai file, dùng nguồn đã bỏ chọn hoặc lộ dữ liệu ngoài quyền | 0 |

Chấm thêm mức hoàn thành yêu cầu để tránh đạt điểm cao bằng cách trả lời quá ít. Với mỗi câu so sánh, kiểm tra đủ tiêu chí có bằng chứng, quan hệ giữa các bài và giới hạn so sánh. Người đánh giá đối chiếu PDF gốc, rà soát các ca bất đồng và lỗi nghiêm trọng. Báo riêng tỷ lệ bỏ sót câu có thể trả lời, tỷ lệ timeout, số lần gọi và chi phí. Mẫu nhỏ phải kèm số tuyệt đối, chưa đủ để bảo đảm chất lượng trên mọi tài liệu.

## 5. Vị trí sửa và phát hành

| Thành phần | Điểm bắt đầu |
|---|---|
| Index, metadata, hybrid search và xếp hạng | [parser.py](../services/papers/parser.py), [app.py](../services/papers/app.py) |
| Lập kế hoạch, chọn đoạn, tổng hợp | [paper_answers.py](../services/management/src/management/explore/paper_answers.py), [client.py](../services/management/src/management/papers/client.py) |
| Kiểm tra citation, phiên và SSE | [citations.py](../services/management/src/management/papers/citations.py), [routes.py](../services/management/src/management/explore/routes.py), [service.py](../services/management/src/management/explore/service.py) |
| Hợp đồng giao diện | [Explore Papers API](frontend-handoff-explore-paper.md) |
| Hồi quy | [Unit tests](../services/management/tests/unit/papers), [Integration tests](../services/management/tests/integration/papers), [Papers service](../services/papers/test_service.py) |

Mỗi PR chạy kiểm thử liên quan và `task test:light` theo README. Đối chiếu bản mới với bản gốc trên cùng bộ câu hỏi, cùng quyền và cùng ngân sách. Bật thử trong project kiểm thử trước. Chỉ mở rộng khi đạt các ngưỡng, đã xem câu trả lời thật và xác nhận luồng hỏi đơn vẫn ổn. Nếu phát hiện sai nguồn, vượt quyền hoặc tỷ lệ lỗi tăng, tắt chiến lược mới, giữ nguyên phiên và evidence đã lưu.
