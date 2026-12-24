# Hypothesis Workspace — phương pháp và quy trình sáu pha

Question Workspace chuyển tài liệu và bằng chứng thành câu hỏi nghiên cứu có căn cứ, thiết kế sơ bộ và, khi phù hợp, giả thuyết có thể kiểm chứng. Người dùng chọn Project Documents ngay từ đầu, gồm tài liệu trả phí mà họ có quyền sử dụng. Agent đọc tập được chọn, mở rộng bằng nguồn public phù hợp và lưu những phần đã tiếp cận, đã kiểm và còn thiếu. Question Workspace có thể kết thúc bằng một câu hỏi mở hoặc một kết quả dừng có lý do.

## 1. Nền phương pháp

| Mục đích | Phương pháp và cách áp dụng | Đầu ra và người xác nhận |
|---|---|---|
| Làm rõ mục tiêu và phạm vi | Research Canvas, logic model khi cần mô tả cơ chế hoặc đường tác động. FINER hỗ trợ đánh giá câu hỏi, PICO/PICOT, PECO, SPIDER hoặc PCC giúp cấu trúc theo mục đích. | Agent đề xuất khung và giải thích lựa chọn. Người dùng xác nhận mục tiêu, mức khả thi, ý nghĩa và câu hỏi chính. |
| Tìm kiếm và sàng lọc | Cochrane hoặc JBI hướng dẫn phương pháp phù hợp với loại tổng quan. Tìm theo cơ sở dữ liệu chuyên ngành, truy vết trích dẫn và ghi lý do sàng lọc. | Code lưu truy vấn và trạng thái. Agent đề xuất quyết định có căn cứ. Người rà soát xử lý trường hợp mơ hồ. |
| Báo cáo tổng quan | PRISMA 2020 cho systematic review, PRISMA-ScR cho scoping review, PRISMA-S cho phần báo cáo tìm kiếm khi phù hợp. SWiM hướng dẫn báo cáo tổng hợp định lượng không gộp ước lượng hiệu ứng trong phạm vi áp dụng. | Checklist và flow có thể dựng từ hồ sơ. Người rà soát xác nhận nội dung báo cáo và các giới hạn. |
| Đánh giá nghiên cứu | RoB 2 cho kết quả cụ thể của thử nghiệm ngẫu nhiên. ROBINS-I cho kết quả của nghiên cứu can thiệp không ngẫu nhiên trong phạm vi phiên bản dùng. QUADAS-3 cho ước lượng độ chính xác của xét nghiệm. JBI hoặc MMAT khi phù hợp thiết kế. | Lưu đối tượng đánh giá, phiên bản công cụ, phán đoán từng miền, nguồn và người xác nhận. Hồ sơ cũ giữ công cụ đã dùng. Ghi rõ ROBINS-I V2 tháng 11/2025 là bản draft nếu chọn dùng. |
| Tổng hợp và đánh giá độ chắc chắn | Meta-analysis khi đại lượng, thiết kế và dữ liệu đủ tương thích. Khi không gộp, chọn phương pháp tổng hợp có căn cứ. Thematic hoặc framework synthesis khi phù hợp dữ liệu định tính. GRADE theo outcome, GRADE-CERQual theo từng finding tổng hợp định tính. | Agent đề xuất nhóm kết quả và phương pháp. Người rà soát xác nhận phán đoán và giới hạn như khác biệt phép đo, độ bất định, sự phụ thuộc hoặc bằng chứng thiếu. |
| Xây dựng và kiểm chứng giả thuyết | Thao tác hóa, dự đoán phân biệt các giải thích cạnh tranh, điều kiện phản bác, preregistration khi phù hợp. TOST là một phương án kiểm định tương đương khi thiết kế và giả định cho phép. | Người dùng xác nhận điều kiện kiểm chứng và giới hạn. Design hoàn thiện thiết kế. |

OpenAlex, Crossref, Semantic Scholar, arXiv và nguồn chuyên ngành phục vụ tìm metadata hoặc báo cáo. GROBID, PyMuPDF, OCRmyPDF và Tesseract hỗ trợ đọc tài liệu. ASReview hoặc Rayyan hỗ trợ ưu tiên sàng lọc. R `meta` hoặc `metafor` hỗ trợ tính toán khi gộp được. Danh mục là các lựa chọn của đặc tả. Khả năng chạy, phạm vi connector, quyền truy cập và độ chính xác của từng lựa chọn phải có kết quả kiểm riêng trước khi công bố hỗ trợ.

Nguồn phương pháp chính. [PRISMA](https://www.prisma-statement.org/prisma-2020) · [PRISMA-S](https://www.prisma-statement.org/prisma-search) · [PRISMA-ScR](https://www.prisma-statement.org/scoping) · [JBI](https://jbi-global.atlassian.net/wiki/spaces/MANUAL) · [Cochrane, tìm và chọn nghiên cứu](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-04) · [SWiM](https://www.bmj.com/content/368/bmj.l6890) · [QUADAS-3](https://www.bristol.ac.uk/population-health-sciences/projects/quadas/quadas-3/) · [ROBINS-I V2](https://www.riskofbias.info/welcome/robins-i-v2) · [GRADE](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-14) · [GRADE-CERQual](https://pmc.ncbi.nlm.nih.gov/articles/PMC5791047/) · [TOST](https://journals.sagepub.com/doi/10.1177/1948550617697177).

## 2. Hai lộ trình qua sáu pha

| Pha | Bước con | Câu hỏi trước | Tài liệu trước | Lớp phân tích |
|---|---|---|---|---|
| 1 · Định hướng | Chọn tài liệu → xác định mục đích → ghi phạm vi và điều chưa biết | Ghi câu hỏi tạm và quyết định mà câu trả lời sẽ thay đổi | Ghi mục tiêu, bối cảnh và chủ đề quan tâm | R0 |
| 2 · Hiểu tài liệu | Mở tài liệu → trích dẫn → liên kết báo cáo, study và kết quả → so sánh khái niệm | Tìm tài liệu trả lời hoặc làm thay đổi câu hỏi tạm | Khám phá khái niệm, cách đo và kết quả trong tài liệu đã chọn | R0–R3 |
| 3 · Tìm kiếm | Chọn loại tổng quan → lập chiến lược → tìm → sàng lọc → chốt phiên bản corpus | Tìm theo câu hỏi và lưu các lần đổi phạm vi | Mở rộng các chủ đề đã phát hiện và tìm bằng chứng đối lập | R0–R3 |
| 4 · Tổng hợp | Đánh giá → đối chiếu → tổng hợp → ghi độ chắc chắn và giới hạn | Tổng hợp theo câu hỏi, outcome hoặc finding | Tổng hợp theo chủ đề, bối cảnh, phương pháp hoặc kết quả | R3–R4 |
| 5 · Khoảng trống và câu hỏi | Kiểm tra gap → đánh giá ứng viên → chọn, chỉnh hoặc dừng | Giữ hoặc sửa câu hỏi tạm khi có căn cứ | Người dùng chọn câu hỏi được hình thành từ tổng hợp hoặc nhu cầu nghiên cứu | R4–R6 |
| 6 · Thiết kế và phản biện | Thiết kế sơ bộ → hypothesis nếu phù hợp → phản biện → quyết định gửi hoặc dừng | Kiểm tra tính khả thi và claim ceiling của câu hỏi đã chọn | Thiết kế phù hợp cho câu hỏi mở hoặc cho giả thuyết nếu có | R6 |

Các tiêu chí của mỗi pha có `pass`, `fail`, `unknown` hoặc `na`, kèm lý do, bằng chứng, người quyết định và phiên bản đầu vào. Một giới hạn có thể được mang sang pha sau nếu phạm vi sử dụng được ghi rõ. Tiêu chí toàn vẹn chưa đạt chặn công bố khi ảnh hưởng gói bàn giao. Readiness để chuyển pha, độ vững của kết luận và readiness để bàn giao được đánh giá riêng.

### Pha 1 · Định hướng

- **Code** ghi lựa chọn tài liệu, phiên bản, hash hoặc định danh nguồn, trạng thái truy cập và phần chưa đọc. Nếu nghiên cứu dựa trên Data Workspace, ghim phiên bản `data.handoff` và hiện các ràng buộc đi kèm.
- **Agent** đọc metadata và nội dung có thể truy cập, đề xuất cách nhóm tài liệu, phạm vi và các câu hỏi cần làm rõ.
- **Người dùng** xác nhận mục đích, lộ trình, tài liệu ưu tiên và bối cảnh đạo đức hoặc nhạy cảm khi có liên quan.
- **Người mới thấy** Canvas v0, hồ sơ tài liệu đã chọn và lý do một tài liệu chưa thể dùng.
- **Xong khi** mục đích, phạm vi và lựa chọn đầu vào đã ghi. Tài liệu đã chọn có trạng thái đọc hoặc lý do chưa đọc. Dữ liệu Data Workspace được ghim khi là căn cứ nghiên cứu.

### Pha 2 · Hiểu tài liệu

- **Code** lưu tài liệu và phiên bản, trang hoặc section, thông tin OCR, đoạn trích và kết quả đối chiếu đoạn. Giữ bản ghi tìm kiếm, báo cáo, nghiên cứu và kết quả ở đúng đơn vị.
- **Agent** trích mục tiêu, câu hỏi, lý thuyết, population, thiết kế, phép đo, phương pháp, kết quả và giới hạn khi tài liệu có báo cáo. Phân biệt lời tác giả, kết quả được báo cáo và suy luận của Agent. Đề xuất các báo cáo có thể cùng study.
- **Người dùng** phân xử khái niệm khác nghĩa hoặc liên kết study có ảnh hưởng lớn khi thông tin chưa đủ.
- **Người mới thấy** Paper Cards, bản đồ khái niệm và bảng đối chiếu, kèm phạm vi đọc toàn văn, abstract hoặc một phần.
- **Xong khi** nhận định dùng tiếp truy được về đúng phiên bản và vị trí. Mục chưa báo cáo, trang lỗi và liên kết study chưa giải quyết có trạng thái rõ. Quote khớp chỉ xác nhận đoạn trích, còn việc đoạn đó hỗ trợ claim được đánh giá riêng.

### Pha 3 · Tìm kiếm và sàng lọc

- **Code** lưu nguồn và nền tảng, truy vấn thực tế, thời điểm, bộ lọc, số kết quả, giới hạn và lỗi. Phân biệt bản ghi trùng với báo cáo khác nhau của cùng study. Ghi trạng thái đang chờ đọc, chưa lấy được toàn văn, giữ hoặc loại theo tiêu chí. Xuất flow khi áp dụng.
- **Agent** chọn nguồn theo chuyên ngành, mở rộng từ khóa, truy vết trích dẫn và tìm kết quả trái chiều. Với systematic review, áp dụng protocol có trước khi sàng lọc và ghi mọi thay đổi cùng lý do. Với scoping review, ghi mục đích, tiêu chí và quyết định appraisal. Với exploratory hoặc narrative review, lưu nhật ký và giới hạn tìm kiếm.
- **Người dùng hoặc người rà soát** xác nhận tiêu chí, phân xử ca mơ hồ và ghi lý do đổi phạm vi khi có thay đổi.
- **Người mới thấy** Search Strategy, lịch sử sàng lọc, corpus có phiên bản và các nguồn chưa truy cập.
- **Xong khi** có thể dựng lại phạm vi đã tìm và lý do các mục được giữ, loại hoặc để mở. Kết luận về mức đầy đủ phản ánh giới hạn nguồn truy cập và truy vấn.

### Pha 4 · Đánh giá và tổng hợp

- **Code** liên kết từng kết quả với nguồn, appraisal và kết luận sử dụng kết quả đó. Chạy phép tính tổng hợp đã chọn khi đầu vào đáp ứng điều kiện.
- **Agent** kiểm tra khả năng so sánh, hướng và độ lớn hiệu ứng, độ bất định, các study phụ thuộc, bằng chứng trái chiều và giới hạn. Chọn đơn vị và công cụ appraisal theo thiết kế. Xác định độ chắc chắn khi phương pháp áp dụng được.
- **Người dùng hoặc người rà soát** xác nhận phán đoán có ảnh hưởng lớn, như có gộp kết quả hay cách giải thích bất đồng giữa các nghiên cứu.
- **Người mới thấy** Evidence Matrix, bản đồ bằng chứng trái chiều, bản tổng hợp và độ chắc chắn theo outcome hoặc finding khi áp dụng.
- **Xong khi** mỗi kết luận chính truy được tới kết quả đóng góp, căn cứ appraisal khi áp dụng, bằng chứng đối lập và giới hạn. Đánh giá chưa thực hiện có lý do và phạm vi ảnh hưởng.

### Pha 5 · Khoảng trống và câu hỏi

- **Code** giữ các ứng viên, bản tổng hợp và snapshot tìm kiếm mà ứng viên dựa vào. Ghi người chọn, lý do và lịch sử thay đổi.
- **Agent** kiểm tra gap thực nghiệm, population hoặc context, phương pháp, lý thuyết, phép đo, kết quả mâu thuẫn hoặc triển khai. Với mỗi gap, ghi bằng chứng ủng hộ, bằng chứng đối lập, giới hạn và thời điểm tìm. Phân biệt chưa tìm thấy, chưa có toàn văn và đã có nghiên cứu nhưng chưa đủ trực tiếp hoặc đáng tin. Đề xuất câu hỏi, đánh giá theo FINER và ghi mức khẳng định tối đa phù hợp với bằng chứng và dữ liệu.
- **Người dùng** chọn, sửa hoặc dừng, có lý do. Replication, kiểm tra khả năng khái quát và câu hỏi phục vụ quyết định thực tiễn có thể có giá trị ngay cả khi không tuyên bố gap mới.
- **Người mới thấy** bản đồ gap, các câu hỏi ứng viên, điều kiện trả lời và giới hạn từng câu hỏi.
- **Xong khi** câu hỏi chính có loại, mục đích, tiêu chí trả lời, mức khẳng định tối đa và căn cứ, hoặc người dùng đã ghi lý do dừng và điều kiện để mở lại.

### Pha 6 · Thiết kế và phản biện

- **Code** ghi phiên bản câu hỏi, thiết kế, exposure, hypothesis nếu có và snapshot được phản biện. Khi đề xuất thử nghiệm tương đương, lưu hai biên, đơn vị, lý do và thời điểm chốt. Với dữ liệu đã xem, ghi ai đã xem gì và phần nào được dùng cho xác nhận.
- **Agent** đề xuất đơn vị, population, construct, cách đo, thiết kế, các mối đe dọa và giới hạn. Nếu có hypothesis dạng effect, performance, structure hoặc equivalence, ghi dự đoán, giải thích cạnh tranh, điều kiện phản bác và bộ dữ liệu có thể kiểm chứng. Một hypothesis có thể được hình thành sau khi xem dữ liệu khám phá rồi đặt trước đối với tập xác nhận chưa xem.
- **Critic** rà đúng snapshot, kể cả trên lộ trình không có hypothesis. Lưu người hoặc model phản biện, mức độc lập, các phản đối, căn cứ và cách xử lý. Critic cũ hoặc thiếu mức độc lập đã quy định ảnh hưởng readiness.
- **Người dùng** xác nhận lựa chọn nghiên cứu, xử lý phản đối và quyết định gửi gói hoặc dừng có lý do.
- **Người mới thấy** bản thiết kế sơ bộ, hypothesis khi có, báo cáo phản biện và tình trạng sẵn sàng bàn giao.
- **Xong khi** thiết kế và phản biện đạt mức cần cho mục đích bàn giao, hoặc đã ghi kết quả dừng. Các giới hạn được chấp nhận có lý do và hệ quả. Thay đổi trọng yếu làm các kết quả phụ thuộc cần được rà lại.

## 3. Research Canvas và Research Evidence Analysis

Canvas tích lũy mục tiêu, scope, nguồn, khái niệm, tổng hợp, gap, câu hỏi, hypothesis tùy chọn, thiết kế, đóng góp dự kiến, giới hạn và quyết định nghiên cứu. Mỗi lần cập nhật truy được về nguồn, phiên bản trước và người hoặc bước tạo thay đổi.

| Lớp | Câu hỏi phân tích | Đầu ra |
|---|---|---|
| R0 · Document | Nguồn và phiên bản nào thực sự đã đọc được? | Registry, hash, DOI, mức truy cập, trang lỗi |
| R1 · Paper | Mỗi báo cáo nói về study, phép đo và kết quả nào? | Paper Card và liên kết báo cáo–study |
| R2 · Claims | Đoạn nào hỗ trợ hoặc hạn chế mỗi claim? | Claim, locator, mức truy cập và kết quả kiểm ngữ cảnh |
| R3 · Cross-study | Những kết quả nào có thể so sánh và có độc lập không? | Ma trận khác biệt, quan hệ giữa study và evidence đối lập |
| R4 · Synthesis | Corpus hỗ trợ kết luận đến mức nào? | Synthesis có nguồn, độ chắc chắn và giới hạn |
| R5 · Gap | Khoảng trống còn đứng vững trong phạm vi đã tìm không? | Gap có snapshot corpus và kết quả rà bằng chứng đối lập |
| R6 · Inference | Câu hỏi, thiết kế hoặc giả thuyết nào phù hợp? | Câu hỏi, claim ceiling, dự đoán và phản biện khi áp dụng |

Khi có báo cáo mới bác một gap, quay lại R3–R5 và đánh dấu câu hỏi hoặc thiết kế phụ thuộc cần xem xét. Khi sửa locator ở trang không được viện dẫn, cập nhật các artifact có phụ thuộc vào vị trí đó. Quy tắc phụ thuộc dựa trên nguồn và phiên bản, không dựa riêng trên ID câu hỏi.

## 4. Ánh xạ với Question Workspace hiện tại

| Khóa hiện tại | Vị trí trong đặc tả | Hợp đồng cần kiểm tra khi triển khai |
|---|---|---|
| `context` | Pha 1 và phần nhập tài liệu của pha 2 | Intake, file đã chọn, trạng thái đọc, ethics và pin Data Workspace khi sử dụng |
| `question` | Câu hỏi tạm ở lộ trình câu hỏi trước, câu hỏi chính tại pha 5 | Tránh ép lộ trình tài liệu trước phải có câu hỏi chính sớm. Giữ claim ceiling và quyết định của người dùng. |
| `literature` | Pha 2 và 3 | Hỗ trợ đọc tài liệu đã chọn, protocol theo loại tổng quan và liên kết giữa các báo cáo |
| `synthesis` | Pha 4 và phần gap của pha 5 | Làm rõ lúc gap đủ căn cứ, lúc không áp dụng và cách mở lại theo phiên bản corpus |
| `hypothesis` | Nhánh tùy chọn trong pha 6 | Phân biệt `na` của hypothesis với readiness của thiết kế và phản biện |
| `critique` | Pha 6 sau thiết kế sơ bộ | Phản biện đúng snapshot, quyết định xử lý và điều kiện chặn |
| `handoff` | Trạng thái công bố và tiếp nhận sau pha 6 | Kiểm tra nơi lưu nội dung, hash, PM duyệt và cách Design đọc đúng gói |

Bảng ánh xạ là đặc tả nghiệp vụ. API pha, `MINIMUM`, quyền gọi tool theo pha, lịch sử Study Record, frontend và eval là các bên cần kiểm tra nếu đổi phase key hoặc ý nghĩa của chúng. [Khai báo pha trong mã](../packages/question/src/logos_question/phases.py) · [Hợp đồng frontend](question-stage-frontend-handoff.md).

## 5. Hợp đồng bàn giao và các kịch bản nghiệm thu

Gói bàn giao chứa câu hỏi chính hoặc kết quả dừng, hypothesis `0..n`, thiết kế sơ bộ khi áp dụng, căn cứ và bằng chứng đối lập, exposure, phương án đã cân nhắc, ràng buộc Data Workspace khi có, mức khẳng định tối đa, ethics, phản biện và giới hạn. Nội dung có schema version, snapshot bất biến, hash và lineage.

Gói Question Workspace dùng [hợp đồng bàn giao chung](workspace-handoff-contract.md) để ghim nguồn, ghi phê duyệt và tiếp nhận. Đầu vào tác vụ `logos.design-input/1.0` được dựng từ gói đã duyệt, bản dữ liệu đã công bố và trường bổ sung do người dùng khai. Câu hỏi mở và kết quả dừng có thể được tiếp nhận như sản phẩm nghiên cứu. Chúng không đạt điều kiện đầu vào Design `/1.0` vì chuẩn yêu cầu ít nhất một hypothesis.

Vòng đời đề xuất là **bản nháp → đủ điều kiện gửi duyệt → đã duyệt → Design đã nhận**. Phê duyệt gắn với snapshot. Bản thay đổi trọng yếu được rà và duyệt theo phiên bản mới. Kết quả dừng có thể lưu như thông tin và không kích hoạt thiết kế thử nghiệm. Tên đối tượng và đường nạp Design cần được kiểm chứng bằng fixture trước khi thay đổi hợp đồng hiện tại.

| Kịch bản | Đường đi | Kết quả cần thấy |
|---|---|---|
| Câu hỏi có hypothesis | Câu hỏi tạm → đọc và tìm → tổng hợp → chọn câu hỏi → thiết kế và phản biện | Gói được duyệt có hypothesis, dự đoán, điều kiện phản bác và tập xác nhận có thể dùng. Design đọc đúng snapshot và hash. |
| Câu hỏi mở | Tài liệu đã chọn → khám phá chủ đề → tổng hợp → chọn câu hỏi mở → thiết kế và phản biện | Hypothesis là `na`, `hypotheses: []`. Critic vẫn rà thiết kế. Design Workspace nhận câu hỏi và giới hạn để tham khảo. |
| Dừng vì thiếu căn cứ | Bất kỳ lộ trình nào → xác định thiếu bằng chứng hoặc dữ liệu → người dùng ghi lý do dừng | Ghi căn cứ, phần thiếu và điều kiện mở lại. Design không khởi chạy thiết kế thử nghiệm. |

## 6. Phạm vi và mức kiểm chứng

Phạm vi phương pháp phiên bản đầu gồm PDF, DOCX và tài liệu học thuật có cấu trúc do người dùng chọn hoặc tìm được từ nguồn public, cùng đọc, sàng lọc, tổng hợp, tạo câu hỏi, phát triển hypothesis và thiết kế sơ bộ. Phân tích xác nhận thuộc Design và các bước thực nghiệm tiếp theo. Quyền truy cập nguồn quyết định nội dung nào được trao cho Agent và nội dung nào được phép xuất sang gói.

Đợt kiểm hợp đồng cần bao phủ tài liệu chưa truy cập, OCR thiếu trang, nhiều báo cáo cùng study, quote đúng chữ nhưng claim sai ngữ cảnh, bằng chứng mới bác gap, exposure, cập nhật Data Workspace, thay đổi snapshot sau khi duyệt, gói không có hypothesis, Critic thiếu độc lập và Design đọc đúng gói. Bảng pha và kịch bản ở trên là tiêu chí đặc tả. Trạng thái runtime và kết quả live phải được báo cáo bằng bằng chứng thực thi riêng. Rubric hiện có nằm trong `plans/direction/question-workspace-criteria.md` ở workspace.

| Mức kiểm | Kết quả tại thời điểm viết |
|---|---|
| Test lõi Question Workspace | 37 test hiện có của `test_handoff.py` và `test_phases.py` đạt. Phạm vi gồm tạo gói có hypothesis, không có hypothesis và kết quả dừng. |
| Kiểm tra trực tiếp định dạng tại biên Design | Hai gói được tạo từ fixture Question Workspace, một gói có hai hypothesis và một gói có `hypotheses: []`, đều hợp lệ theo schema Question Workspace. Cả hai bị từ chối khi dùng trực tiếp làm đầu vào `HypothesisSet` của Design. |
| Vòng đời phê duyệt và tiếp nhận | Chưa kiểm đường thực tế từ snapshot đã duyệt đến Design. Cần quyết định hợp đồng đọc snapshot hoặc lớp chuyển đổi, rồi chạy test tích hợp cho câu hỏi mở, thay đổi sau phê duyệt và kết quả dừng. |
| Chất lượng thực hiện phương pháp | Chưa benchmark R0–R6 hoặc chạy live theo đặc tả này. |

[Test handoff của Question Workspace](../packages/question/tests/test_handoff.py) · [Design Workspace đọc bàn giao của Question Workspace](../services/management/src/management/workspace/design/intake.py).
