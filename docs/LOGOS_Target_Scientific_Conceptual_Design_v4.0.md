# LOGOS — Kiến trúc đích đến của hệ thống nghiên cứu khoa học thích nghi

> \*\*Tuyên ngôn thiết kế.\*\* LOGOS là môi trường nghiên cứu nơi con người và AI cùng chuyển một vấn đề chưa rõ thành \*\*tri thức khoa học có căn cứ\*\*, bằng cách nối liền câu hỏi, ngữ nghĩa dữ liệu, giả thuyết, lựa chọn phương pháp, thực thi, diễn giải và sản phẩm nghiên cứu. Giá trị của hệ thống không được đo bằng số giai đoạn hoàn tất hay số trang bản thảo, mà bằng khả năng tạo ra những hiểu biết đúng phạm vi, có thể phản biện, truy vết và sử dụng.

\---

## 1\. Đích đến khoa học và logic thiết kế

### 1.1. LOGOS giải quyết loại công việc nào?

Một người sử dụng có thể bắt đầu bằng câu hỏi rộng, một dataset, một nhận xét từ literature, một kết quả cần kiểm tra hoặc một vấn đề thực tiễn chưa xác định được phương pháp. Hệ thống không nên yêu cầu họ phải biết trước mọi giả thuyết, loại mô hình, ngưỡng thống kê hoặc cấu trúc bài báo. LOGOS cần giúp họ **từng bước làm rõ điều muốn biết, điều dữ liệu có thể nói, điều phép phân tích có thể suy ra và điều cần nghiên cứu tiếp**.

Nghiên cứu khoa học không đồng nghĩa với việc tìm một kết quả có ý nghĩa thống kê. Đóng góp có thể là mô tả đáng tin cậy, kiểm tra một dự đoán, ước lượng với độ bất định được làm rõ, so sánh giải thích cạnh tranh, khám phá cơ chế, kiểm chứng phương pháp, xác nhận hoặc giới hạn một kết luận, hay làm rõ vì sao câu hỏi hiện tại chưa thể trả lời. Những kết quả âm tính, tương đương, chưa kết luận hoặc phát hiện giới hạn nhận diện vẫn có giá trị khi được phát biểu đúng và giúp thay đổi hiểu biết hoặc quyết định tiếp theo.

**Điểm hoàn thành sản phẩm mặc định là Execution:** người dùng nhận một **Scientific Research Package** cùng báo cáo kết quả có thể đọc, hiểu, kiểm chứng, chia sẻ trong phạm vi quyền và tái sử dụng. Paper/manuscript là cách biên soạn tùy chọn từ cùng nguồn tri thức ấy, không phải điều kiện hoàn thành nghiên cứu.

### 1.2. North Star phải chi phối các lựa chọn kiến trúc

|North Star|Ý nghĩa đối với nghiên cứu|Hệ quả bắt buộc ở cấp thiết kế|
|-|-|-|
|**Scientific Value**|Tạo hiểu biết đúng đối tượng, đúng câu hỏi, đúng mức độ bằng chứng|Mỗi kết luận có bằng chứng, giả định, phạm vi suy luận và độ bất định; không tối ưu số verdict tích cực.|
|**Agentic Scientific Autonomy**|Agent thực sự điều tra, hình thành giả thuyết, lựa chọn và phản biện phương pháp|Quyết định khoa học có lý do và có hiệu lực đối với hướng nghiên cứu; Agent không chỉ diễn đạt lại phương án do quy tắc cố định chọn.|
|**Research Continuity**|Tri thức tích lũy qua giai đoạn, nhánh nghiên cứu và lần điều tra|Giữ lịch sử bằng chứng, quyết định, phiên bản, mức độ độc lập và thay đổi hiểu biết; không bắt đầu lại từ các tệp rời.|
|**Adaptive Research Strategy**|Chủ động dự đoán rủi ro, điều chỉnh hướng và dùng nguồn lực hiệu quả|Khi không đạt mục tiêu ban đầu, có thể tìm đường nghiên cứu hợp lệ khác, hạ phạm vi claim hoặc đề xuất bằng chứng cần thu thêm.|
|**Extensibility**|Phục vụ nhiều lĩnh vực và phương pháp, không chỉ một họ thống kê|Mô hình chung dựa trên câu hỏi–phương pháp–bằng chứng–kết luận; năng lực chuyên biệt bổ sung mà không làm thay đổi ngữ nghĩa nền.|
|**Progressive Scientific Rigor**|Độ chặt tăng tương xứng với loại claim và rủi ro thực tế|Kiểm tra có mục đích; bất định được bộc lộ; không dựng các bức tường xác nhận đồng loạt khiến nghiên cứu ngừng vô lý.|
|**Human–AI Collaboration**|Con người giữ trách nhiệm về mục tiêu, chuẩn mực và các quyết định được ủy quyền|AI đề xuất, so sánh và giải thích; Researcher phê duyệt những lựa chọn có thẩm quyền khoa học, dữ liệu và nguồn lực.|
|**End-user Scientific Utility**|Kết quả hữu ích cả khi không viết paper|Research Package, figures, tables, interpretation và khả năng kiểm chứng là sản phẩm chính thức của nghiên cứu.|

Các giá trị này **không độc lập**. Tự chủ chỉ có ý nghĩa khi gắn với khả năng giải thích và trách nhiệm bằng chứng. Tính mở rộng không cho phép pha loãng phương pháp. Linh hoạt không cho phép sửa lịch sử. Khả năng xuất bản không thể thay thế giá trị nghiên cứu. Một thiết kế tốt phải xử lý những căng thẳng đó trong cùng một mô hình, thay vì mỗi lần thêm một bộ phận để khắc phục một triệu chứng.

### 1.3. Phân biệt bất biến khoa học với hướng dẫn phương pháp

**Bất biến** là điều không thể vi phạm mà vẫn gọi kết quả là nghiên cứu có căn cứ:

* Không chế tạo dữ liệu, kết quả, tài liệu tham khảo, hình khoa học hoặc lời xác nhận của con người. Phân biệt facts, outputs của phép tính, interpretation và giả định chưa được kiểm chứng.
* Không biến evidence đã quan sát thành xác nhận độc lập bằng đổi tên phiên hoặc đổi nhãn; không thay đổi âm thầm kế hoạch đã chốt, mẫu đã sử dụng hoặc lịch sử quyết định.
* Không vượt quá giới hạn suy luận: association không tự thành causation; không có khác biệt có ý nghĩa thống kê không tự chứng minh tương đương; dự báo tốt không tự chứng minh cơ chế.
* Không tính toán, tiết lộ, xuất bản hoặc chia sẻ vượt quyền truy cập/đồng ý; không để Agent thay mặt người thật phê duyệt khi không được ủy quyền.
* Không phát hành một kết luận quan trọng khi không thể xác định nó dựa trên dữ liệu, phương pháp và bằng chứng nào, hoặc khi sự bất nhất trọng yếu vẫn bị che khuất.

**Hướng dẫn** là những chiến lược Agent có thể áp dụng hoặc thay thế theo bối cảnh: phân tích khám phá, xây dựng giả thuyết đối thủ, causal diagram, mô phỏng power, sensitivity analysis, sử dụng các mô hình cụ thể, cách bố trí figures, cách viết manuscript. Chúng không phải một chuỗi bước cố định. Một nghiên cứu định tính, một nghiên cứu dự báo và một thử nghiệm ngẫu nhiên không cần chung tập công cụ thống kê.

### 1.4. Ranh giới sản phẩm và ranh giới khoa học

LOGOS cần phân biệt **hoàn thành một hoạt động kỹ thuật** với **đạt được một kết luận khoa học** và **phát hành được một sản phẩm hữu ích**. Một phép tính có thể hoàn tất nhưng chưa đủ điều kiện diễn giải; một nghiên cứu có thể chưa giải quyết trọn câu hỏi nhưng đã tạo ra findings mô tả hợp lệ; một Research Package có thể hoàn chỉnh về tính trung thực trong khi chưa đủ nội dung để gửi tạp chí.

Do đó, hệ thống không buộc mọi nhánh nghiên cứu kết thúc bằng hypothesis `supported` hoặc manuscript. Nó phải luôn làm rõ **cái đã biết, cái còn chưa biết, cái không thể suy ra và hành động khoa học tiếp theo có thể tạo giá trị gì**.

\---

## 2\. Mô hình nhận thức thống nhất của LOGOS

### 2.1. Đối tượng trung tâm là Research Case, không phải stage

**Research Case** là một vấn đề khoa học được theo đuổi liên tục. Nó chứa mục tiêu, các câu hỏi liên quan, nguồn dữ liệu/tri thức, các hướng điều tra, quyết định và bằng chứng được hình thành theo thời gian. Một **Inquiry** là một câu hỏi hay hướng giải thích cụ thể trong Case; một **Run** là một lần vận hành có xác định ngữ cảnh và quyền bằng chứng; một **Stage** là miền trách nhiệm khoa học. Cùng một Research Case có thể có nhiều Inquiry và Run, nhưng không được tự động đồng nhất số Run với số lần xác nhận độc lập.

Thay vì mỗi stage sở hữu “sự thật” riêng, tất cả cùng phát triển **Scientific Account** — mô hình tri thức sống mô tả câu hỏi, ý nghĩa phép đo, những giải thích đang cạnh tranh, các lựa chọn khoa học, bằng chứng hiện có và mức kết luận được phép. Scientific Account là **khái niệm kiến trúc**, không yêu cầu một Agent, một service hoặc một bảng dữ liệu có đúng tên đó.

```mermaid
flowchart TD
    INT\[Research Intent: câu hỏi và giá trị muốn tạo] --> ACC\[Scientific Account: hiểu biết đang phát triển]
    DAT\[Data \& Measurement Understanding] --> ACC
    PRI\[Scientific Knowledge \& Prior Evidence] --> ACC
    ACC --> INQ\[Inquiry \& Hypothesis Reasoning]
    INQ --> DES\[Methodological Strategy \& Research Design]
    DES --> EXE\[Execution \& Evidence Production]
    EXE --> SYN\[Scientific Interpretation \& Synthesis]
    SYN --> ACC
    ACC --> PKG\[Research Package: snapshot khoa học]
    PKG --> RES\[Results Workspace / Reuse]
    PKG --> PAP\[Optional Manuscript]
    SYN -. tạo câu hỏi mới .-> INQ
    SYN -. cần hiểu lại dữ liệu .-> DAT
    SYN -. cần đổi phương pháp .-> DES
    GOV\[Scientific Decisions · Provenance · Permissions] -. chi phối .-> ACC
    GOV -. chi phối .-> PKG
```

Đây là đồ hình **quan hệ trách nhiệm và tri thức**; không phải sơ đồ thứ tự gọi service. Stage có thể quay lại hoặc song hành khi lý luận đòi hỏi. Những quyết định đã tác động tới phần evidence được xem phải được ghi lại, để linh hoạt không trở thành thay đổi hậu nghiệm không kiểm soát.

### 2.2. Ngôn ngữ khoa học cốt lõi và quan hệ giữa các đối tượng

|Đối tượng khái niệm|Nó trả lời câu hỏi gì?|Quan hệ phải được bảo toàn|
|-|-|-|
|**Research Intent**|Người dùng muốn biết, giải thích hoặc quyết định điều gì?|Dẫn đến Inquiry, target population, scope và tiêu chí giá trị.|
|**Research Question / Inquiry**|Câu hỏi có thể được làm rõ theo những hướng nào?|Dẫn đến hypotheses, estimands, methods và tình trạng answerability.|
|**Data Source / Measurement**|Quan sát gì, từ đâu, với định nghĩa và quyền gì?|Nối nguồn, đơn vị quan sát, measurement validity, sample và analyses.|
|**Scientific Prior**|Tri thức ngoài dữ liệu đang ủng hộ/phản bác điều gì?|Nối references, phạm vi áp dụng, độ tin cậy và explanatory accounts.|
|**Hypothesis / Explanatory Account**|Mệnh đề hoặc lời giải thích nào đang được cân nhắc?|Nối tiên đoán, điều kiện phản bác, đối thủ, evidence đã thấy và hướng kiểm tra.|
|**Estimand / Target of Inference**|Chính xác muốn ước lượng/so sánh/diễn giải đại lượng nào?|Nối question, population, outcome, contrast, thời gian, inference target và method.|
|**Methodological Decision**|Vì sao chọn một thiết kế hay phương pháp này?|Nối alternative methods, giả định, bằng chứng sẵn có, thẩm quyền và tác động.|
|**Analysis Specification**|Thực thi chính xác phép tính nào?|Nối data version, sample, biến, coding, estimator, uncertainty và điều kiện thực thi.|
|**Observed / Computed Result**|Quan sát hoặc tính toán thực sự cho thấy gì?|Nối executed specification, result status, đơn vị, độ bất định và computation provenance.|
|**Scientific Finding**|Các kết quả đó, khi xét bối cảnh, chứng minh hay gợi ra điều gì?|Nối supporting/opposing evidence, assumptions, competing explanations và limitations.|
|**Scientific Claim**|Có thể phát biểu điều gì cho một độc giả/nhóm sử dụng?|Nối Finding, inference ceiling, qualifiers, audience và tình trạng chấp thuận.|
|**Research Asset**|Hình, bảng, tài liệu và nguồn nào giúp hiểu/kiểm tra claim?|Nối nguồn dữ liệu/analysis, figure specification, captions và release rights.|
|**Research Package**|Tập tri thức phiên bản nào được cung cấp cho người dùng?|Nối các đối tượng đã kiểm soát quyền và nhất quán tại thời điểm phát hành.|

Ngữ nghĩa chặt nhất là chuỗi **Intent → Inquiry → Estimand → Chosen/Executed Method → Result → Finding → Claim → Research Product**. Đây không phải đường một chiều duy nhất: findings mới có thể quay lại cập nhật explanatory accounts, biến một assumption thành câu hỏi mới hoặc yêu cầu lựa chọn estimand khác. Quan hệ hai chiều phải giữ **nguồn và thời điểm** của từng thay đổi.

### 2.3. Không gộp những khái niệm vốn khác nhau

* **Construct ≠ measured variable:** khái niệm “mức độ tham gia” có thể không được đo đầy đủ bằng một cột hoặc một câu hỏi khảo sát.
* **Target population ≠ observed sample:** mẫu có thể thiếu bao phủ, sai lệch chọn hoặc thay đổi do exclusions.
* **Estimand ≠ estimator ≠ observed estimate:** muốn biết đại lượng nào, dùng cách gì để ước lượng và nhận được con số nào là ba lớp riêng.
* **Association ≠ prediction ≠ causal effect:** các yêu cầu khoa học khác nhau, dù có thể dùng thuật toán tương tự.
* **Statistical significance ≠ scientific importance ≠ validity:** p-value nhỏ không sửa được bias; margin phải có ý nghĩa miền ứng dụng.
* **Execution success ≠ scientific support:** phép tính hoàn tất không có nghĩa giả thuyết đúng.
* **Result ≠ Finding ≠ Claim:** số liệu, suy luận trên số liệu và phát biểu đưa ra công chúng có thẩm quyền khác nhau.
* **Recomputation ≠ replication ≠ fresh confirmation:** cùng dữ liệu/cùng quyết định không tạo thêm tính độc lập.
* **Evidence quality ≠ reporting completeness:** thiếu tác giả có thể cản nộp paper nhưng không làm một ước lượng trở thành sai; thiếu định nghĩa biến trọng yếu có thể làm claim không đứng vững dù report đẹp.

### 2.4. Chất lượng bằng chứng là nhiều chiều, không phải một nhãn tổng

LOGOS nên biểu diễn riêng những chiều liên quan: **tính đúng của phép tính**, chất lượng phép đo, độ hợp lý của thiết kế, identification/validity, uncertainty/precision, mức độc lập và phơi lộ dữ liệu, robustness, khả năng khái quát hóa, tính phù hợp literature, phạm vi phê duyệt và quyền công bố. Một nghiên cứu có thể mạnh ở tính toán nhưng yếu ở causal identification; cùng một result có thể phù hợp làm exploratory finding nhưng không phù hợp làm causal claim.

Một scientific account có thể mang nhiều trạng thái cùng lúc: *đã tính xong*, *đã được xác minh phép tính*, *cần làm rõ định nghĩa*, *exploratory*, *chưa được phê duyệt để phát hành*. Không rút tất cả thành một `grade` duy nhất làm che khuất đánh đổi.

### 2.5. Phương thức cập nhật Scientific Account

Mỗi cập nhật có ý nghĩa khoa học được nhận biết bằng: **điều đã biết trước**, **thông tin mới**, **đối tượng bị ảnh hưởng**, **điều gì thay đổi trong lập luận**, **người/Agent chịu trách nhiệm**, **thời điểm và quyền bằng chứng**. Nếu một assumption bị bác bỏ, không xóa kết quả cũ; cần xác định kết quả còn đúng như phép tính nhưng interpretation/claim nào phải sửa, và hướng kiểm tra mới có tính độc lập đến đâu.

Đây là nền tảng của Research Continuity và Adaptive Scientific Steering. Lịch sử hoạt động có thể hỗ trợ kiểm toán; **tri thức khoa học được kế thừa phải là những nhận định có ngữ nghĩa và provenance**, không buộc Agent đọc lại toàn bộ log để tìm hiểu điều gì đã xảy ra.

\---

## 3\. Bản đồ năng lực và trách nhiệm của các module

Các module dưới đây là **ranh giới năng lực khái niệm**, không phải sơ đồ tách service hay cấu trúc mã nguồn. Phân ranh nhằm làm rõ *ai chịu trách nhiệm về điều gì* và *đối tượng tri thức nào được tạo/cập nhật*. Một triển khai có thể gộp nhiều năng lực; không được gộp đến mức làm mất trách nhiệm khoa học.

|Module / miền năng lực|Trách nhiệm sở hữu về mặt khoa học|Giao tiếp với các miền còn lại|
|-|-|-|
|**Research Workspace \& Intent**|Định nghĩa Research Case, câu hỏi, mục tiêu, scope, tiêu chí thành công khoa học và sự tham gia của người dùng.|Cấp mục đích chung; nhận lại giới hạn và giá trị khoa học đã đạt.|
|**Data \& Measurement Intelligence**|Nguồn gốc dữ liệu, semantics, chất lượng phép đo, mẫu, đặc tính dữ liệu và điều kiện sử dụng.|Cấp quan sát có bối cảnh cho Inquiry, Design và Execution; nhận câu hỏi cần xác minh.|
|**Scientific Knowledge \& Literature**|Tri thức prior, nguồn tham khảo, độ liên quan, mâu thuẫn, khoảng trống và cách các kết quả liên hệ literature.|Cấp bối cảnh khoa học và grounds cho hypotheses, phương pháp, claims, manuscript.|
|**Inquiry \& Hypothesis Intelligence**|Xây dựng, so sánh và cập nhật câu hỏi, mệnh đề, giải thích đối thủ và hướng điều tra.|Chuyển nhu cầu phân biệt bằng chứng sang Design; nhận Findings để tái xét các giả thuyết.|
|**Methodological Intelligence \& Design**|Chọn estimand, thiết kế, assumptions, chiến lược phân tích và các specifications có thể thực thi.|Nhận question/data/priors; bàn giao lý do, phương pháp và điều kiện diễn giải cho Execution.|
|**Scientific Execution \& Verification**|Thực hiện phép tính/quan sát phù hợp; giữ actual methodology, kết quả, uncertainty, diagnostics và độ tin cậy tính toán.|Cấp Evidence và thông tin về độ phù hợp của method; yêu cầu điều chỉnh Inquiry/Design khi cần.|
|**Scientific Synthesis \& Steering**|Chuyển evidence thành Findings/Claims có điều kiện; phản biện, xác định giới hạn, lựa chọn bước điều tra kế tiếp.|Cập nhật Scientific Account và Research Package; định hướng lại các stage khi có thông tin mới.|
|**Scientific Memory, Decisions \& Provenance**|Bảo toàn quan hệ, phiên bản, sự thay đổi, evidence exposure và trách nhiệm quyết định.|Là nền tảng xuyên mọi module, không thay thế scientific reasoning của chúng.|
|**Methods \& Research Capabilities**|Khả năng thực hiện phương pháp khoa học với semantics, giả định, chất lượng và giới hạn công bố rõ ràng.|Cung cấp năng lực cho Design/Execution; mở rộng theo loại inquiry, không theo từng dataset.|
|**Results, Research Assets \& Publication**|Đóng gói, trực quan hóa và trình bày các kết luận cho end-user; biên soạn manuscript tùy chọn.|Nhận cùng một evidence graph; không tự tạo nguồn sự thật mới.|
|**Human Authority, Ethics \& Data Governance**|Quyền, approvals, ngân sách, privacy, disclosure, accountability và quản trị nghiên cứu.|Chi phối hành vi của tất cả các miền, đặc biệt điều kiện truy cập và phát hành.|

### 3.1. Một nền tảng, nhiều trách nhiệm — không tạo silo theo stage

Data \& Measurement sở hữu ý nghĩa phép đo; Hypothesis dùng ý nghĩa đó để suy luận nhưng không tự đổi định nghĩa cột. Design sở hữu phương pháp được lựa chọn; Execution biết phương pháp đã chạy có khác dự kiến không nhưng không âm thầm viết lại kế hoạch chốt. Scientific Synthesis sở hữu bản diễn giải có căn cứ; Publication trình bày nó theo người đọc chứ không bổ sung một kết luận không có nguồn. Memory bảo toàn quan hệ của toàn bộ sự việc, nhưng không trở thành “bộ não” tự tạo quyết định chỉ vì nó lưu được nhiều dữ liệu.

### 3.2. Trách nhiệm của Agent là năng lực, không phải sơ đồ nhiều Agent cố định

LOGOS cần các **vai trò tư duy khoa học**: người điều tra vấn đề (investigator), người lập luận phương pháp (methodologist), người chất vấn bằng chứng (scientific critic), người tổng hợp tri thức (synthesist), người diễn đạt cho độc giả (communicator) và người điều hướng nghiên cứu (research strategist). Một Agent có thể thực hiện nhiều vai trò; nhiều Agent có thể phản biện độc lập khi đáng chi phí. Số lượng Agent, phiên làm việc hay cách phân công **không phải một phần của tiêu chuẩn khái niệm**.

Điều bắt buộc là sự phân biệt nhiệm vụ: Agent **chọn và giải thích**; phương tiện khoa học **đo và tính**; hệ thống **kiểm soát tính nhất quán, quyền và provenance**; con người **giữ các quyết định phải chịu trách nhiệm**. Không trao cho Agent “quyền tự chủ” bằng cách để nó tự khẳng định rằng phép tính đã đúng hay giả định đã được người dùng đồng ý.

\---

## 4\. Research Lifecycle — trách nhiệm khoa học của từng stage

LOGOS phân biệt năm miền hoạt động chính: **Research Intent → Dataset → Hypothesis → Experiment Design → Execution**. Đây là các trách nhiệm nhận thức có quan hệ phụ thuộc, không phải một “dây chuyền” trong đó giai đoạn sau chỉ đọc bản tóm tắt của giai đoạn trước rồi không bao giờ quay lại. Tại bất cứ thời điểm nào, Agent có thể nhận ra measurement cần được xác minh, câu hỏi cần thu hẹp, assumptions cần sửa hoặc analysis cần thiết kế lại. Thay đổi đó phải được bảo toàn trong Scientific Account với trạng thái bằng chứng phù hợp.

Mỗi stage được mô tả theo cùng một logic: **câu hỏi khoa học chịu trách nhiệm → công việc phải giải quyết → quyền suy luận của Agent → tri thức chuyển giao → điều kiện thay đổi hướng**. Đây là cách xác định ownership, không biến công việc nghiên cứu thành checklist máy móc.

### 4.1. Research Intent — xác định nghiên cứu thật sự muốn biết gì

**Trách nhiệm trung tâm:** biến nguyện vọng của người dùng thành một *research purpose* đủ rõ để các lựa chọn sau này có thể đánh giá đúng/sai **so với mục đích**, mà không khóa cứng nghiên cứu vào giả định chưa có bằng chứng.

#### Các vấn đề khoa học cần làm rõ

Một câu hỏi thường chứa nhiều tầng ý nghĩa: nhu cầu thực tiễn, đối tượng áp dụng, khái niệm cần đo, loại suy luận kỳ vọng, yếu tố so sánh và mục tiêu đóng góp. Research Intent cần hỗ trợ người dùng phân biệt các mục tiêu thường bị trộn lẫn:

* **Descriptive / characterisation:** điều gì đang xảy ra, phân phối hoặc hình thái của hiện tượng ra sao?
* **Association / explanation-oriented inquiry:** những đại lượng nào đồng biến, trong điều kiện nào, liệu có explanatory account có cơ sở?
* **Causal inquiry:** thay đổi một can thiệp/điều kiện có thể làm kết quả thay đổi thế nào; cơ sở nhận diện là gì?
* **Prediction / decision support:** có thể dự đoán một kết quả tương lai hoặc hỗ trợ một quyết định trên quần thể nào; chi phí sai dự đoán ra sao?
* **Mechanistic / theory-building:** cơ chế, cấu trúc hoặc mô hình lý thuyết nào có thể giải thích hiện tượng?
* **Methodological / evaluation:** phương pháp đo, mô hình hoặc quy trình nghiên cứu nào đủ hiệu lực để trả lời câu hỏi?
* **Qualitative / interpretive inquiry:** trải nghiệm, ý nghĩa, quá trình và bối cảnh được hiểu và diễn giải thế nào?

Một Research Case có thể kết hợp nhiều loại Inquiry. Hệ thống không được chọn một loại thống kê theo từ khóa rồi mặc nhiên coi đó là mục tiêu người dùng.

Cần nhận diện **target population**, phạm vi thời gian/không gian, unit of analysis, outcomes hoặc hiện tượng quan tâm, mức độ tác động thực tiễn, các ràng buộc ethics/privacy và bằng chứng mà người dùng tin là có. Đồng thời phân biệt **điều người dùng khẳng định là sự thật** với **điều người dùng đang đặt giả thuyết**. Research Intent không cần buộc người dùng trả lời tất cả ngay; nó cần biết những câu trả lời nào có thể quyết định hướng nghiên cứu.

#### Vai trò Agent

Agent có trách nhiệm chuyển yêu cầu mơ hồ thành những cách hiểu hợp lý; giải thích trade-off của mỗi cách hiểu; nhận ra khi câu hỏi có thể cần nhiều nghiên cứu; phát hiện một mục tiêu không phù hợp với loại dữ liệu đang có; đề xuất đường tiếp cận giúp người dùng đạt giá trị gần nhất. Agent không được tự thay mục tiêu chỉ vì một phương án dễ chạy hơn. Khi có nhiều cách hiểu dẫn đến claims khác nhau, cần hỏi người dùng tại điểm có tác động thực chất hoặc giữ các mục tiêu như alternatives đang mở.

#### Giá trị và tri thức chuyển giao

Research Intent tạo nên **Research Purpose \& Inquiry Context** gồm: câu hỏi và lý do, loại hiểu biết mong muốn, quần thể/đối tượng dự kiến, những khái niệm còn chưa đo lường rõ, mức đóng góp kỳ vọng, giả định ban đầu, điều kiện giới hạn và các phương án diễn giải được cân nhắc. Dataset sử dụng thông tin này để hỏi *dữ liệu có khả năng đại diện và đo được những khái niệm đó không?* Hypothesis dùng nó để xác định mệnh đề đáng theo đuổi. Results Report phải quay về trả lời mục đích ban đầu, không chỉ thuật lại mô hình đã chạy.

\---

### 4.2. Dataset — thiết lập tính hợp lệ của dữ liệu như bằng chứng khoa học

**Trách nhiệm trung tâm:** làm rõ dữ liệu mô tả thế giới nào, bằng cách đo lường gì, cho quần thể nào, với giới hạn và quyền sử dụng ra sao; đồng thời chuẩn bị những phép quan sát có thể sử dụng cho Inquiry và Design.

Dataset **không chỉ là làm sạch tệp**, cũng không sở hữu quyền tuyên bố quan hệ nhân quả cuối cùng. Nó là lớp bảo vệ *measurement validity*, *sample validity* và *data semantics* của toàn bộ nghiên cứu.

#### Hiểu nguồn dữ liệu và đối tượng quan sát

Hệ thống cần biểu diễn nguồn, thời gian thu thập, phạm vi địa lý/tổ chức nếu biết, phương pháp chọn mẫu, đối tượng nghiên cứu, đơn vị quan sát, mức độ lặp theo thời gian, cấu trúc quan hệ giữa bản ghi, phiên bản dữ liệu và căn cứ quyền sử dụng. Dữ liệu có thể là bảng, chuỗi thời gian, dữ liệu phân cấp, khảo sát, văn bản, hình ảnh, dữ liệu từ instrument hoặc nhiều nguồn ghép lại. Cấu trúc của dữ liệu quyết định nhiều điều về lựa chọn phương pháp.

Phải phân biệt **metadata được cung cấp**, **metadata suy luận từ quan sát**, **metadata chưa được xác nhận** và **metadata còn thiếu**. Tên cột, pattern thống kê hoặc mô tả tự động có thể gợi ý, nhưng không tự chứng minh cách đo lường, tính đại diện, timing hay thẩm quyền sử dụng.

#### Hiểu phép đo trước khi dùng biến làm bằng chứng

Với một khái niệm khoa học, Dataset giúp xác định operationalisation: biến/cấu trúc nào đại diện, đơn vị, coding, thời gian đo, loại thang đo, mức độ phù hợp của proxy, thay đổi định nghĩa qua nguồn, missing codes, khả năng measurement error và mức độ nhạy cảm. Khi không rõ, phải giữ unknown kèm hệ quả khoa học, không âm thầm gán ý nghĩa thông dụng cho cột dữ liệu.

Với những constructs được tạo từ nhiều biến, Dataset cần bảo toàn nguồn của biến dẫn xuất, cách tổng hợp và nguy cơ chứa outcome/leakage. Vai trò **exposure, outcome, confounder, mediator, collider, instrument, selection variable** không thể được kết luận chỉ từ tên hay mức tương quan; chúng là giả định khoa học được thảo luận ở Hypothesis/Design, dựa trên data semantics mà Dataset cung cấp.

#### Chất lượng, cấu trúc và khả năng sử dụng dữ liệu

Dataset có khả năng khảo sát tính đầy đủ, phạm vi giá trị, duplicates, consistency, distributions, ngoại lệ, outliers, missingness mechanisms, heaping/rounding, categorical levels, rare groups, overlap giữa nguồn, phụ thuộc cụm/thời gian và những dấu hiệu selection. Mỗi phép kiểm phải có **câu hỏi và ý nghĩa khoa học**: một giá trị bất thường có thể là lỗi nhập liệu, một quan sát hợp lệ hiếm hoặc một nhóm quan trọng đối với hiện tượng nghiên cứu. Không được loại dữ liệu vì “không đẹp”.

Những biến đổi như làm sạch, chuẩn hóa, tạo feature, định nghĩa subgroup, liên kết nguồn, imputation hoặc chọn mẫu phải được giải thích bằng nhu cầu khoa học và quyền dữ liệu. Dataset giữ bản gốc, nghĩa của phép biến đổi, mức tác động lên mẫu và khả năng phục hồi/đối chiếu; không để preprocessing vô tình thay đổi target population hoặc làm rò rỉ outcome vào predictor.

#### Đánh giá *scientific opportunity*, không áp đặt verdict cuối cùng

Dataset cần giúp xác định **loại câu hỏi dữ liệu có thể hỗ trợ đến đâu**: có đủ phép đo và variation cho mô tả, association, prediction, identification, subgroup inference hay không; có các điều kiện dễ gây bias hoặc thiếu support/positivity hay không; có đủ dữ liệu cho xác nhận độc lập hay chỉ phù hợp khám phá. Đây là **capability assessment có điều kiện**, không phải bảng phân loại cứng cấm Hypothesis nghĩ tới những câu hỏi chưa thể kiểm ngay.

Khi dữ liệu chỉ phù hợp descriptive, hệ thống vẫn có thể tạo hiểu biết đáng giá và giữ các hypothesis cần data khác để kiểm. Khi phát hiện thiếu nguồn hoặc phép đo quan trọng, Agent đưa ra *data requirements* hoặc alternative inquiry phù hợp, thay vì tự tạo một test không có nghĩa.

#### Vai trò Agent

Agent đặt câu hỏi về nghĩa của dữ liệu, điều tra bất thường đáng chú ý, so sánh hướng operationalisation, dự đoán các vấn đề có thể phá hỏng inference về sau và đề xuất biện pháp xử lý. Các phép kiểm có thể do công cụ định lượng/định tính thực hiện; Agent phải giải thích kết quả chúng phản ánh vấn đề gì và có ảnh hưởng đến Inquiry hay không. Đối với vấn đề cần tri thức ngoài dữ liệu, Agent đề xuất câu hỏi **đúng thời điểm và có hậu quả rõ ràng**, không biến nhập dữ liệu thành bảng hỏi vô tận.

#### Giá trị và tri thức chuyển giao

Dataset tạo **Data \& Measurement Account**: nguồn và quyền, data dictionary có provenance, target/observed populations, cấu trúc sample, các định nghĩa phép đo, hồ sơ chất lượng, quyết định chuẩn bị dữ liệu, limitations có tác động khoa học, những phép quan sát khám phá được phép cung cấp và các câu hỏi còn mở. Hypothesis dùng nó làm chất liệu xây explanatory accounts; Design dùng nó xác định estimand và feasibility; Execution sử dụng đúng phiên bản và giữ actual sample; Research Package trình bày nguồn dữ liệu theo mức disclosure được phép.

\---

### 4.3. Hypothesis — phát triển và lựa chọn những mệnh đề có giá trị nhận thức

**Trách nhiệm trung tâm:** biến Research Intent và những hiểu biết từ Dataset/literature thành tập hướng điều tra có căn cứ, có khả năng tạo thêm hiểu biết — **không phải tạo nhiều câu hypothesis để đủ số lượng hoặc tối ưu khả năng được đánh dấu `supported`**.

#### Xây dựng explanatory accounts và competing hypotheses

Agent không chỉ tìm cặp biến. Một Inquiry có thể đặt ra cơ chế, mối quan hệ, mô hình phân phối, hiệu ứng dị biệt giữa nhóm, sự khác nhau giữa phép đo, hiệu lực dự báo hay một giới hạn phương pháp. Mỗi mệnh đề cần nói rõ: đối tượng, định nghĩa của điều đang được so sánh, mối liên hệ dự kiến nếu có, căn cứ khoa học, các giải thích cạnh tranh, loại bằng chứng có thể phân biệt chúng và điều kiện khiến mệnh đề cần được sửa hoặc từ bỏ.

**Competing explanations** là thành phần căn bản của suy luận khoa học: correlation có thể đến từ common causes, reverse influence, selection, measurement processes hoặc cơ chế thực sự. Prediction performance có thể đến từ information leakage; qualitative account có thể phụ thuộc bối cảnh thu thập; một phát hiện mới có thể phản ánh multiple comparisons. Agent nên tìm những alternative explanations **có sức nặng theo bối cảnh**, không liệt kê đối thủ theo công thức.

#### Literature và prior evidence là tri thức, không phải nghi thức tìm kiếm

Scientific Knowledge cung cấp lý thuyết, cơ chế, các ước lượng tương thích, định nghĩa khái niệm và nguồn phản biện. Một nghiên cứu có vẻ gần chủ đề nhưng khác population, estimand, thời gian hoặc phương pháp cần được diễn giải theo giới hạn chuyển giao. Không trộn effect scales không tương thích hoặc tuyên bố tính mới chỉ vì chưa tìm thấy một cụm từ trùng khớp.

Agent cần phân biệt **điều literature thật sự hỗ trợ**, điều suy luận theo cơ chế và điều chỉ là conjecture. Việc tìm literature nên theo giá trị thông tin: đủ để lựa chọn hướng nghiên cứu, kiểm tra giả định và định vị đóng góp, không theo số vòng tìm kiếm hoặc số abstracts cố định.

#### Tạo hypotheses có thể đánh giá theo nhiều mức độ

Hypothesis không đồng nghĩa có thể kiểm định ngay trên dataset. Một mệnh đề có thể được phân biệt bằng dữ liệu hiện có, chỉ phù hợp khám phá, phụ thuộc giả định chưa chắc chắn, cần phép đo khác, hoặc là hướng lý thuyết chưa đủ khả năng thực nghiệm. Cách biểu diễn trạng thái này giúp duy trì sáng tạo **mà không đánh tráo mức độ kiểm chứng**.

Với inferential hypothesis, Agent nên biểu diễn prediction hoặc expected pattern, scope, competing accounts và những kết quả nào sẽ tạo thông tin phản bác/ủng hộ. Với một nghiên cứu không phù hợp hypothesis testing cổ điển, mục tiêu có thể là câu hỏi diễn giải, tiêu chí chất lượng dự báo, khả năng xác nhận chủ đề hoặc methodological proposition. Không áp dụng p-value hay null hypothesis một cách cưỡng ép.

#### Định vị đóng góp và lựa chọn hướng đi

Agent cân nhắc: inquiry có trả lời mục đích người dùng không; nếu đúng, sẽ thay đổi hiểu biết gì; bằng chứng nào cần để phân biệt; assumptions có quá mạnh không; khả năng thực hiện so với tài nguyên ra sao; liệu có hướng khác mang lại thông tin khoa học tốt hơn. Nhiều inquiry có thể được giữ đồng thời nếu hợp lý; không bắt buộc chọn một hypothesis tối ưu duy nhất. Nếu một hướng không kiểm được, nó vẫn có thể được ghi như *testable in future* kèm điều kiện để mở lại.

**Evidence exposure** phải được bảo toàn: những kết quả trên dữ liệu nào đã được xem trước khi chọn hypothesis? Việc quan sát outcome trong exploration là phù hợp với hypothesis generation nhưng ảnh hưởng khả năng tuyên bố fresh confirmation. Lý do lựa chọn không được viết lại để trông như tiên đoán từ trước.

#### Vai trò Agent

Agent chủ động kết nối tài liệu, dữ liệu, tri thức miền và những giải thích cạnh tranh; phát triển mệnh đề, chọn hướng có giá trị thông tin, đề xuất cách phân biệt và chỉnh sửa khi bằng chứng đổi. Cần tránh tình trạng Agent chỉ soạn văn bản còn phương pháp và covariates thực sự được chọn nơi khác mà không dùng lập luận của nó. Một lựa chọn của Agent chỉ có ý nghĩa khi Design thực sự có thể tiếp nhận, đánh giá và phản hồi theo lý do khoa học đó.

#### Giá trị và tri thức chuyển giao

Hypothesis tạo **Inquiry \& Explanatory Account**: các hypotheses/questions, scope, basis, predicted patterns nếu phù hợp, evidence đã tiếp xúc, alternatives, conflicts, contribution hypotheses, những thông tin cần phân biệt và tình trạng theo đuổi. Design tiếp nhận **câu hỏi cần phân biệt**, không chỉ một ID hypothesis. Execution đối chiếu kết quả với prediction và giải thích cạnh tranh; Synthesis cập nhật những mệnh đề có thể giữ, sửa, bác bỏ hoặc chưa thể đánh giá.

\---

### 4.4. Experiment Design — chuyển inquiry thành chiến lược thu nhận bằng chứng có thể bảo vệ

**Trách nhiệm trung tâm:** lựa chọn *cách nào có khả năng trả lời câu hỏi với bằng chứng hiện hữu và nguồn lực cho phép*, xác lập ý nghĩa của phép so sánh/ước lượng trước khi lựa chọn công cụ thực thi, và làm rõ điều kiện mà một kết luận tương lai có thể đứng vững. “Experiment Design” ở đây bao hàm thiết kế quan sát, mô tả, dự báo, khảo sát, mô hình hóa, định tính, hỗn hợp và can thiệp; không áp đặt hình thức randomized experiment cho mọi Inquiry.

#### Xác định target of inference trước khi chọn phương pháp

Đối với định lượng, cần làm rõ **estimand**: population mục tiêu; đối tượng/biến hoặc điều kiện quan tâm; outcome/measurement; contrast; thời gian; scale; cách xử lý intercurrent events, censoring hoặc competing outcomes khi liên quan. Đối với prediction, cần làm rõ prediction target, horizon, setting triển khai, đơn vị đánh giá và lỗi nào có ý nghĩa thực tiễn. Đối với định tính, cần làm rõ đối tượng và đơn vị phân tích, sampling logic, cách tạo/diễn giải dữ liệu, positionality và criteria for credibility.

Các quyết định này cần có nguồn từ Research Intent và data semantics. Chọn một estimator trước rồi đặt câu hỏi khớp với mô hình là đảo ngược logic thiết kế. Khi mục tiêu ban đầu không thể nhận diện bằng evidence hiện có, Agent có thể chủ động đề xuất **estimand thay thế hoặc mức kết luận hẹp hơn**, nhưng phải giải thích mối quan hệ với mục đích gốc và không trình bày đó là phép trả lời hoàn toàn tương đương.

#### Lựa chọn phương pháp là bài toán lý luận có điều kiện

Methodological Intelligence cần cân nhắc những lớp câu hỏi:

1. **Design validity:** phương pháp có thể kiểm tra đại lượng cần biết hay chỉ tạo proxy/association khác?
2. **Identification:** với causal/structural claims, điều kiện nào biến dữ liệu quan sát thành căn cứ suy luận; có confounding, selection bias, interference, measurement error, reverse ordering hoặc transportability concerns không?
3. **Statistical/analytical adequacy:** dữ liệu và mẫu có hỗ trợ estimation, precision, model assumptions, dependence structure và meaningful contrasts không?
4. **Scientific alternatives:** hướng nào khác có thể phân biệt explanations tốt hơn hoặc giảm độ nhạy với assumptions?
5. **Feasibility and value:** cost, quyền dữ liệu, thời gian, mức độ sẵn có của phương pháp và giá trị của thông tin bổ sung.

Ví dụ về nhóm lựa chọn *không phải thực đơn cố định*: mô hình mô tả, phép so sánh có kiểm soát, survey inference, hierarchical models, time-series, survival models, causal inference, Bayesian estimation, quasi-experimental design, prediction validation, qualitative thematic analysis, evidence synthesis hoặc mixed methods. Không có họ mô hình nào là đường mặc định đúng cho mọi trường hợp.

#### Assumption reasoning có vai trò khoa học riêng

Một **Assumption Account** phải cho thấy giả định nào là nền tảng của phép suy luận, giả định nào chỉ giúp computational convenience, nguồn hỗ trợ là gì, mức chưa chắc chắn ra sao và claim phụ thuộc vào giả định nào. Các vai trò nhân quả của biến cần dựa trên lý thuyết, timing, cơ chế đo và lựa chọn sampling — **không suy ra từ tương quan hay thứ tự thời gian đơn lẻ**. Việc một hệ số thay đổi sau adjustment có thể phản ánh confounding, non-collapsibility, scale, selection, interactions hoặc mô hình sai; đó là đối tượng điều tra, không phải bằng chứng tự động rằng mô hình đã điều chỉnh là đúng.

Khi assumptions còn tranh luận, có thể giữ các **conditional analytical strategies**: mỗi strategy nêu rõ điều kiện nào khiến nó có ý nghĩa, bằng chứng nào có thể phân biệt và cách kết quả sẽ được diễn giải. Việc phân tích nhiều phương án cần tính đến selection/multiplicity và trạng thái exploratory/confirmatory, không chọn kết quả thuận lợi nhất làm headline mà không giải thích.

Causal diagrams, theory of change, measurement models và assumption maps là phương tiện tư duy hữu ích. Chúng chỉ nên được dùng khi giúp kiểm tra một lập luận, và phải phân biệt quan hệ do chuyên gia xác nhận, quan hệ suy luận, quan hệ còn chưa rõ; diagram không trở thành chứng minh nhân quả chỉ vì được vẽ ra.

#### Đảm bảo thiết kế có khả năng sinh bằng chứng hữu ích

Tùy phương pháp, Design có thể xét effect scale, clinically/practically meaningful differences, precision, statistical power, MDE, bias–variance, false-positive control, sample dependence, positivity/overlap, calibration, validation strategy, qualitative saturation hoặc credibility, missingness assumptions và sensitivity. **Không có một bảng chẩn đoán bắt buộc chung**. Một nghiên cứu ước lượng có thể ưu tiên độ chính xác và khả năng diễn giải hơn power của kiểm định nhị phân; nghiên cứu tương đương cần định nghĩa vùng tương đương có cơ sở; nghiên cứu dự báo cần validation phù hợp triển khai hơn một p-value có ý nghĩa thống kê.

Với nhiều hypotheses, outcomes hoặc lần xem dữ liệu, cần xác định **inferential family** và chiến lược kiểm soát sai lầm tương ứng. Tùy cấu trúc nghiên cứu có thể dùng hierarchical tests, multiplicity adjustment, false discovery control, sequential methods, Bayesian decision criteria hoặc cách khác; điều bắt buộc là **ngữ nghĩa của xác nhận** không mâu thuẫn với cách ra quyết định và mức exposure của evidence.

Design cũng cần xác định **data-use strategy**: phần evidence nào được dùng để tìm hiểu, chọn mô hình, hiệu chỉnh; phần nào còn đủ độc lập cho assessment tương ứng; có cần nguồn hoặc sample mới không; các phương án cần gì để so sánh công bằng. “Chia dữ liệu thành ba phần” là một kỹ thuật có thể dùng, không phải nguyên tắc khoa học phổ quát. Với những thiết kế không thể holdout, phải trình bày cách xử lý sự phụ thuộc và hậu quả của adaptive selection.

#### Specification đủ chặt để biết thực sự đã làm gì

Mặc dù **chiến lược nghiên cứu linh hoạt**, một phân tích đã được lựa chọn phải có mô tả đầy đủ phần làm thay đổi nghĩa của phép tính: nguồn và bản dữ liệu; unit/analysis sample; inclusion/exclusion; variable roles; transform/coding; comparison/estimand; model hoặc phương pháp; xử lý missingness; uncertainty method; assumptions; diagnostic logic; alternative analyses; threshold có nguồn; multiplicity/validation strategy và điều kiện xử lý sự cố. Phương pháp định tính cần ghi procedure, sampling/selection, coding/analysis approach, reflexivity và các bằng chứng phù hợp.

Đây là **Executable Scientific Specification** ở cấp ngữ nghĩa: đủ để một executor hiểu phải tính gì, một researcher hiểu tại sao và một độc giả tái dựng methods. Nó không phải yêu cầu thiết kế một ngôn ngữ DSL hay schema kỹ thuật riêng.

#### Precommitment, Lock và khả năng tiếp tục sáng tạo

Với những claims muốn gọi là confirmatory, các quyết định có thể bị ảnh hưởng bởi kết quả xác nhận cần được xác lập **trước khi tiếp xúc evidence tương ứng**. Researcher phê duyệt những lựa chọn có thẩm quyền, có thể dựa trên phân tích và giải thích của Agent. Sau đó hệ thống vẫn được phép phát triển alternatives, điều tra bất thường, bổ sung exploratory inquiry hoặc đề nghị amendment; nhưng phải giữ **ranh giới trước/sau khi xem bằng chứng xác nhận** và không tái gắn một phép chọn hậu nghiệm thành tiên đoán ban đầu.

Lock không nên biến thành hàng rào cấm nghiên cứu khi một diagnostic chưa đạt mục tiêu nội bộ. Nếu một thiết kế chưa đủ defensibility, Agent có thể trình bày uncertainty, thay thiết kế, giảm scope, yêu cầu data khác hoặc giữ inquiry mở. Chỉ những giới hạn khoa học, quyền và thẩm quyền không thể vượt mới đòi hỏi ngăn hành động tương ứng.

#### Vai trò Agent

Agent là **scientific methodologist**, không chỉ là người mô tả kết quả chẩn đoán từ code. Nó phân tích tương quan giữa câu hỏi, data semantics, explanatory accounts và phương pháp; so sánh những hướng đủ khác biệt về giả định và giá trị; phát hiện phương án có vẻ hợp lệ nhưng không trả lời đúng câu hỏi; dự tính điểm đứt có thể xuất hiện khi Execution; và đưa ra chiến lược điều chỉnh có lý do. Khi công cụ không hỗ trợ phương pháp thích hợp, Agent phải nhận diện khoảng năng lực và đề xuất con đường khoa học chính đáng, không âm thầm thế một mô hình không tương đương.

#### Giá trị và tri thức chuyển giao

Design tạo **Methodological Strategy \& Analysis Specifications**: estimands hoặc analytical targets; reasoning về identification/validity; phương pháp được chọn và alternatives; assumptions với nguồn; kế hoạch uncertainty, diagnostics và decision criteria; tính độc lập của evidence; chiến lược xử lý sai lệch; nghiên cứu nào sẽ được xem là exploratory/confirmatory; approval/Lock khi phù hợp. Execution nhận **một chiến lược có lý do và những phép tính có nghĩa**, không chỉ một danh sách lệnh. Scientific Synthesis có thể đối chiếu phương pháp thực tế với chiến lược đã cân nhắc.

\---

### 4.5. Execution — tạo bằng chứng thực nghiệm và hoàn thiện hiểu biết khoa học

**Trách nhiệm trung tâm:** thực hiện những phân tích/quan sát phù hợp với specifications, đánh giá điều thực sự đã diễn ra, chuyển results thành findings/claims có căn cứ, và hoàn thành **Scientific Research Package** để end-user dùng độc lập. Execution không phải chỉ chạy một estimator, trả verdict và kết thúc.

#### Phép tính phải đúng với phương pháp đã chọn

Computation cần ghi rõ **executed methodology**: dataset version, actual sample/units, exclusions, transformations, coding, procedures, estimated quantities, intervals/uncertainty, diagnostics, failures và các điều kiện tính toán ảnh hưởng nghĩa kết quả. Một mô hình thay sample, đổi nhóm tham chiếu hoặc bỏ biến trong fallback có thể thay đổi estimand; không được xem là chi tiết vận hành không đáng kể.

Kết quả phải mang theo specification và sự phân biệt **planned vs executed**. Khi hai tính toán khác nhau, cần biết khác nhau vì dữ liệu, model, numerical precision, uncertainty estimator, phương pháp hoặc coding. Recomputing cùng dữ liệu có thể hỗ trợ reproducibility của phép tính; nó không tự là fresh replication khoa học.

Tùy dạng nghiên cứu, Execution có thể sản sinh estimates, distributions, predictive performance, classification errors, model calibration, pattern summaries, qualitative themes, analytic contrasts, credible/uncertainty intervals, diagnostics, sensitivity analyses hoặc các scientific observations tương ứng. Không ép mọi outcome thành một hệ verdict như `supported/contradicted/equivalent`.

#### Scientific Verification khác với scientific inference

**Verification** hỏi phép tính có được thực hiện chính xác theo specification không, có dấu hiệu numerical instability, model misspecification, missingness, coding inconsistency, invalid comparison hoặc diagnostic bất thường không. **Inference** hỏi bằng chứng đó hỗ trợ mức phát biểu nào và dưới assumptions nào. Hai quá trình gắn bó nhưng không thay thế nhau: một con số reproducible có thể được tính đúng từ một thiết kế không nhận diện được causal estimand; một diagnostic không hội tụ không có nghĩa mọi kết quả descriptive đều vô giá trị.

Khi một phép kiểm bị thiếu, không đủ precision hoặc cho giá trị không thể diễn giải, hệ thống phải giữ **trạng thái, nguyên nhân và hệ quả khoa học** của nó. Không trình bày “không chạy” là “đã qua”; không cho một output phi lý chưa được xác minh tự quyết định toàn bộ validity assessment.

#### Agent chuyển evidence thành scientific findings như thế nào?

Sau computation, Agent cần nhận **full scientific context**: Research Intent, meaning of measurements, population, competing explanations, estimand, method choices, planned/executed differences, prior evidence và trạng thái exposure. Nó phải giải thích:

* Câu hỏi ban đầu được trả lời ở mức nào, còn khoảng cách nào giữa target inquiry và actual estimate?
* Kết quả nào là primary; kết quả nào là exploratory, secondary, sensitivity hoặc unexpected?
* Bằng chứng ủng hộ/phản bác mệnh đề nào; các lời giải thích cạnh tranh nào còn đứng vững?
* Kết quả có ổn định trước những thay đổi hợp lý của methods, sample, measurement và assumptions không?
* Uncertainty, effect scale, meaningful differences, bias risks và khả năng khái quát hóa ảnh hưởng kết luận đến đâu?
* Nếu kết quả âm tính, tương đương, inconclusive hoặc phương pháp không thực thi được, **điều gì đã học được** và đâu là inquiry tiếp theo có giá trị?

Một **Scientific Finding** là nhận định có thể lý giải và phản biện bằng evidence; nó không phải phần văn xuôi sao chép từ verdict. Mỗi finding có scope, supporting/opposing evidence, assumptions, confidence/uncertainty, related hypotheses và unresolved alternatives. Một **Claim** là phát biểu dùng cho sản phẩm người dùng, giới hạn bởi chất lượng findings và thẩm quyền công bố. Agent có thể xây dựng lập luận, nhưng không được tự suy diễn một measurement hoặc trích dẫn chưa có nguồn.

#### Khi một kết quả thay đổi theo phương pháp hoặc assumption

Execution phải có khả năng nhận diện **method-sensitive findings**: kết quả thay đổi do đối tượng mẫu, scale, covariates, operationalisation, model, missing-data assumptions, subgroup, interaction hoặc selection. Nó không chỉ gắn cờ “sensitive” mà cần giải thích *thay đổi nào hợp lý về khoa học*, tại sao các phương pháp ước lượng khác nhau, và mức claim nào được phép nếu không thể phân biệt các explanations.

Đặc biệt, một adjusted estimate không mặc nhiên đáng tin hơn unadjusted; độ phù hợp phụ thuộc estimand và theory of measurement/causation. Với predictive model, việc chỉ tốt trên sample huấn luyện không chứng minh khả năng triển khai. Với qualitative research, số lượng theme không thay thế độ sâu và tính đáng tin của interpretation. Năng lực suy luận của Agent phải phù hợp **loại research question**.

#### Execution là điểm hợp nhất kết quả, không phải điểm bắt đầu tổng hợp

Research Package sử dụng những objects đã hình thành xuyên các stage. Execution bổ sung **actual scientific evidence**, findings, interpretations, errors/limitations, table/figure-ready representations và research-next-step. Khi đã có đủ thông tin, hệ thống có thể phát hành bản kết quả với claim ceiling và gaps minh bạch. Khi một inquiry chưa thể trả lời trọn vẹn, vẫn bảo toàn kết quả hợp lệ và điều kiện để nghiên cứu tiếp; không bắt buộc hoàn tất một paper để được coi là thành quả.

#### Vai trò Agent

Ở Execution, Agent là **evidence interpreter and research strategist**: chủ động chất vấn kết quả, yêu cầu phép kiểm có giá trị thông tin, đánh giá có cần quay về Data Understanding hay Design, tìm khả năng tiếp tục một Inquiry hoặc giữ nó ở mức có thể bảo vệ. Agent không được tự thay đổi một analysis đã Lock rồi nói đó là confirmatory. Quyền tự chủ nằm ở việc suy luận sáng tạo **trong một lịch sử khoa học trung thực**.

#### Giá trị và tri thức chuyển giao

Execution hoàn thiện **Executed Evidence \& Scientific Synthesis**: actual methods, results với uncertainty, diagnostics, alternative analyses, scientifically interpreted findings, limitations, evidence provenance, figures/tables cần thiết, các claims có scope, những kết luận chưa đạt và đường nghiên cứu tiếp theo. Research Package tiếp nhận các đối tượng này trong một snapshot nhất quán; Publication sử dụng chính source đó khi được yêu cầu, không dựng lại khoa học từ văn bản.

\---

## 5\. Những năng lực xuyên suốt làm cho các stage trở thành một hệ nghiên cứu

Nếu chỉ thiết kế năm stage tách biệt, LOGOS sẽ vẫn có nguy cơ tạo ra một tập báo cáo liên kết lỏng lẻo. Những năng lực dưới đây không tồn tại để thêm vòng xử lý, mà để **giữ nguyên tính liên tục của nhận thức khoa học** qua các miền trách nhiệm đã định nghĩa.

### 5.1. Scientific Knowledge \& Literature Intelligence

Literature là một phần của Scientific Account, không chỉ là nội dung dành cho Introduction. Hệ thống cần mô hình hóa **scientific proposition, nguồn, thiết kế nghiên cứu, đối tượng, phép đo, kết quả, uncertainty, mức độ liên quan và giới hạn chất lượng**. Một nguồn có thể đóng góp giả thuyết, định nghĩa, phương pháp, prior expectation, competing mechanism hoặc counterevidence; nó không mặc nhiên trở thành bằng chứng trực tiếp cho claim đang nghiên cứu.

Các hoạt động thiết kế phù hợp gồm tìm kiếm có mục đích, nhận diện nguồn trùng, xác minh bibliographic identity, đọc và phân biệt abstract/full text khi có quyền, đối chiếu population/estimand/measurement và tổng hợp sự đồng thuận hoặc bất đồng. Nếu nguồn không đủ, phải giữ mức độ chắc chắn của evidence map tương ứng. Không được tạo tác giả, số hiệu hoặc conclusion chỉ để hoàn thiện reference list.

Tri thức literature và tri thức từ chính Research Case phải được liên hệ nhưng **không hòa trộn nguồn**: một prior result khác quần thể hoặc phương pháp có thể định hướng hypothesis mà không đủ quyền xác nhận kết quả mới; một nghiên cứu chưa có công bố không tự sở hữu tính mới chỉ vì evidence search chưa tìm thấy tương ứng.

### 5.2. Scientific Decision Intelligence

Một quyết định khoa học không chỉ là lựa chọn A/B. Nó bao gồm: **decision question**, các phương án, tiêu chí liên quan đến mục tiêu, evidence khả dụng tại thời điểm đó, assumptions, các tác động đến claims, người/Agent có thẩm quyền và điều chưa thể biết. Các quyết định đáng giữ gồm lựa chọn câu hỏi, population, cách đo, hypothesis, estimator, covariates, uncertainty framework, mức thay đổi kế hoạch, kết luận và phạm vi công bố.

Scientific Decision Intelligence giúp Agent so sánh tác động của những lựa chọn. Nếu khác biệt giữa hai phương án chỉ là chi tiết thực thi không làm đổi inferential meaning, quyết định có thể đơn giản. Nếu một lựa chọn có thể đổi population hoặc claim ceiling, Agent phải thể hiện lý do và phương án phản biện. Một quyết định đã được con người phê duyệt có thẩm quyền nhưng chưa đủ bằng chứng không tự biến assumption đó thành empirical fact.

### 5.3. Research Continuity \& Evidence Memory

Research Memory cần trả lời ở mức có nghĩa: **nghiên cứu trước đã làm gì, tìm được gì, dựa trên phương pháp nào, vì sao kết luận được giữ hoặc sửa, và những nguồn dữ liệu nào đã được sử dụng/tiết lộ?** Nó chứa lineage của inquiry, hypotheses, methods, analysis specs, evidence, findings và claims. Khi chuyển stage hay Run, người tham gia có thể truy cập bản hiểu biết đang có mà không mất hồ sơ lịch sử.

**Evidence exposure** là một quan hệ khoa học: ai/Agent được phép thấy dữ liệu hoặc summary nào; phần nào có thể ảnh hưởng tới việc chọn hypothesis và phương pháp; những observations nào vẫn đủ độc lập cho một loại confirmation. Mức độ độc lập không đến từ tên `reserve`, tên Run mới hay việc giữ raw file trong kho riêng. Một summary từng được dùng chọn model có thể làm giảm tính độc lập của đánh giá sau đó.

Phải phân biệt:

|Cách sử dụng bằng chứng|Giá trị có thể tạo|Điều không tự suy ra|
|-|-|-|
|Lặp phép tính từ cùng specification và nguồn|Tính reproducible của computation|Xác nhận độc lập về hiện tượng|
|Phân tích lại với phương pháp/giả định khác|Method sensitivity, sự hiểu biết về limitations|Tính tiên nghiệm của quyết định mới|
|Kiểm tra trên evidence độc lập thực sự|Khả năng củng cố hoặc bác bỏ claim trong điều kiện mới|Tự động có causal identification|
|Tổng hợp nhiều nguồn hoặc Runs liên quan|Bức tranh bằng chứng rộng hơn|Các nguồn không chồng lấn hoặc cùng estimand|
|Đặt một inquiry mới từ kết quả quan sát|Mở rộng tri thức và sáng tạo|Bằng chứng xác nhận cho inquiry mới|

Một revision tạo ra tri thức mới nhưng không được xóa tiền sử: **kết quả cũ có thể vẫn đúng như số liệu tính ra, trong khi interpretation cũ không còn được phép sử dụng**. Các sự kiện này phải được tách bạch và truy vết.

### 5.4. Proactive Scientific Foresight \& Adaptive Steering

LOGOS cần khả năng **nhìn trước điểm đứt khoa học** trước khi đầu tư sâu cho một hướng nghiên cứu. Foresight không phải công cụ dự đoán tương lai chắc chắn; nó là cách Agent nhận diện sớm những điều kiện có thể khiến mục tiêu không đạt: quần thể không được đo, biến không đúng construct, không thể nhận diện estimand, thiếu nguồn xác nhận, analysis không đáp ứng assumption, dữ liệu private chưa có quyền hoặc kết quả dù hợp lệ vẫn không đủ để trả lời Research Intent.

Adaptive Steering hoạt động như một vòng ra quyết định liên tục:

1. **Xác định mục tiêu khoa học hiện tại và khoảng trống có ý nghĩa.**
2. **Cân nhắc các hành động có thể làm thay đổi hiểu biết:** làm rõ data semantics, thu thêm nguồn, đổi estimand có lý do, chọn method khác, bổ sung phép kiểm, chuyển inquiry, hay dừng ở kết quả có điều kiện.
3. **Ước lượng giá trị thông tin so với chi phí, rủi ro và ảnh hưởng đến độc lập bằng chứng.**
4. **Lựa chọn, thực hiện trong phạm vi quyền và cập nhật Scientific Account.**

Vòng này là mô hình reasoning, **không phải state machine có bốn bước cứng**. Agent có thể quyết định không phân tích thêm khi chi phí lớn mà không thể thay đổi kết luận, hoặc tiếp tục điều tra nếu một câu hỏi nhỏ có thể làm đảo ngược ý nghĩa của kết quả chính. Không tính năng suất bằng số analysis được chạy.

#### Những lối ra khoa học chính đáng

Một Inquiry có thể dẫn đến **finding được hỗ trợ**, **finding trái kỳ vọng**, **ước lượng nằm trong vùng tương đương có cơ sở**, **inconclusive với nguyên nhân rõ**, **exploratory discovery**, **methodological insight** hoặc **research infeasibility account**. Mỗi loại cần được diễn đạt đúng khoa học. Không cố sản xuất một kết luận dương tính khi dữ liệu không có; cũng không gắn nhãn “failure” cho một nghiên cứu đã xác định được giới hạn nhận diện hoặc hướng data collection có giá trị.

### 5.5. Scientific Methods \& Capability Model

Hệ thống cần mở rộng năng lực nghiên cứu theo **loại phương pháp và semantics**, không theo tên dataset. Mỗi research capability cần có mô tả khái niệm về: loại câu hỏi phục vụ, inputs và data structure được hỗ trợ, assumptions, estimator/analytic procedure, uncertainty hoặc evaluation method, diagnostics, failure conditions, valid output interpretation và những gì **không** thể kết luận. Design lựa chọn dựa trên scientific appropriateness; Execution chỉ khẳng định những điều công cụ thực sự hỗ trợ.

Một năng lực mới có thể phục vụ descriptive statistics, causal identification, survey weighting, time-to-event models, hierarchical inference, Bayesian analysis, prediction, time-series, text analysis, qualitative studies hoặc methods khác. Không cần chuẩn hóa chúng thành cùng một shape số liệu hay một verdict vocabulary. **Điểm tương đồng là provenance, relation với research question và giới hạn inference**, không phải thuật toán chung.

### 5.6. Scientific Contradiction \& Critique

Phản biện là năng lực chất vấn suy luận tại đúng điểm có tác động, không phải một giai đoạn xét duyệt bổ sung. Agent cần tìm những **mâu thuẫn có thể thay đổi khoa học**: một dataset description không khớp measured source; một hypothesis dựa trên literature không tương thích; design/actual sample khác nghĩa; một uncertainty estimate không tương thích với method; hai findings trái nhau vì khác estimands; một claim dùng reference không chứng minh điều được nói.

Mỗi mâu thuẫn cần được phân loại theo **nguồn sai khác và hệ quả**: khác định nghĩa, khác phương pháp, khác bằng chứng, thiếu xác minh hay thật sự có opposing findings. Cơ chế xử lý là điều tra/hiệu chỉnh phạm vi claim hoặc ghi nhận chưa giải quyết, không dựng hàng rào phủ quyết tự động. Sự phản biện hữu ích là phản biện làm rõ *điều gì thay đổi quyết định và vì sao*.

\---

## 6\. Scientific Research Package — sản phẩm mặc định của nghiên cứu

Research Package không phải bộ file ghép ở cuối và cũng không phải một bản paper thu nhỏ. Nó là **snapshot có cấu trúc về khoa học**, cung cấp cho người dùng câu trả lời có thể hiểu được, bằng chứng đủ để kiểm tra ý nghĩa câu trả lời và những thành phần có thể tái sử dụng. Package được làm giàu từ đầu Research Case; Execution là thời điểm bổ sung kết quả thực thi và hoàn thiện phiên bản phát hành tương ứng.

### 6.1. Package phải giữ nguyên mạch lý luận

Một người đọc package phải đi được theo mạch:

**Tại sao nghiên cứu? → Câu hỏi và đối tượng → Dữ liệu có thể nói gì → Những giải thích nào được cân nhắc → Phương pháp được chọn và vì sao → Điều thực tế đã xảy ra → Findings là gì → Claims nào được phép → Limitations và next inquiries → Bằng chứng/figures/references nào hỗ trợ.**

Đây là một **scientific narrative có thể truy vết** chứ không phải báo cáo tuyến tính. Người dùng có thể bắt đầu từ finding rồi đi ngược đến method/source, hoặc từ research question để xem các alternatives đã cân nhắc. Những khoảng trống trọng yếu phải xuất hiện ngay bên cạnh conclusion liên quan, không bị đẩy hết xuống phụ lục.

### 6.2. Các thành phần cần hiện diện ở mức ngữ nghĩa

|Thành phần khoa học|Nguồn trách nhiệm|Giá trị end-user|
|-|-|-|
|Research overview, scope, purpose|Intent|Biết nghiên cứu trả lời vấn đề gì và không trả lời gì.|
|Dataset \& measurement description|Dataset|Hiểu nguồn quan sát, phép đo, population và hạn chế.|
|Hypotheses, theory, alternatives|Hypothesis \& Scientific Knowledge|Biết các giải thích đã xem xét và điều kiện phân biệt.|
|Intended and executed methodology|Design \& Execution|Hiểu chính xác nghiên cứu đã làm gì và tại sao.|
|Results \& uncertainty|Execution|Xem bằng chứng định lượng/định tính đúng đơn vị và phương pháp.|
|Evidence-grounded findings|Scientific Synthesis|Hiểu các phát hiện có ý nghĩa, không tự suy đoán từ con số.|
|Scientific interpretation \& critique|Scientific Synthesis|Nắm limitations, competing explanations và mức claim hợp lệ.|
|Figures, tables \& supplementary assets|Results \& Research Assets|Đọc trực quan, kiểm tra, thuyết trình và sử dụng lại bằng chứng.|
|Literature \& method references|Scientific Knowledge \& Methods|Đặt kết quả vào bối cảnh khoa học, đánh giá nguồn.|
|Decisions, versions, evidence provenance|Scientific Memory \& Governance|Truy vết sự hình thành tri thức và quyền phát hành.|
|Unanswered questions \& next inquiry|Scientific Steering|Tiếp tục nghiên cứu có mục tiêu, không bắt đầu lại từ đầu.|

Đây là **phạm vi thông tin cần được bảo toàn khi có liên quan**, không phải quy định mọi Inquiry bắt buộc xuất một tệp cho từng dòng. Phần không liên quan có thể vắng mặt với lý do rõ; phần còn thiếu nhưng quyết định giá trị của claim phải được phơi bày và gắn tác động.

### 6.3. Kết quả cho end-user có nhiều độ sâu nhưng chung một sự thật

**Research Results Workspace** nên hỗ trợ ba mức độ tiếp cận trong cùng một sản phẩm:

* **Executive scientific understanding:** câu hỏi, key findings, effect/observation có nghĩa, mức chắc chắn, điều kiện diễn giải, giá trị thực tiễn và giới hạn quan trọng.
* **Analytical understanding:** study design, actual sample, definitions, hypotheses, alternative analyses, figures/tables, uncertainty, explanatory accounts và open questions.
* **Evidence-level inspection:** exact specs, provenance, data/method references, source evidence, diagnostics, history of decisions và restrictions được phép xem.

Không tạo ba bộ kết luận khác nhau theo độ dài. Overview ngắn phải là một bản diễn đạt chính xác của same evidence; nếu phần chuyên sâu thay đổi, các bản rút gọn không được giữ claim cũ sai nghĩa.

### 6.4. Figures và tables là scientific assets, không phải trang trí xuất bản

Mỗi figure/table cần làm rõ một câu hỏi liên quan đến findings: **dữ liệu hình thành thế nào**, **mẫu đại diện đến đâu**, **kết quả chính là gì**, **độ bất định bao nhiêu**, **kết luận thay đổi khi assumptions khác đi không**, **mô hình dự báo có đáng tin khi áp dụng không**, **phân tích định tính dựa trên evidence nào**. Không áp đặt “tối thiểu ba figures” cho mọi Inquiry.

Bộ năng lực minh họa có thể gồm sample/data flow, descriptive distribution, comparison/effect plots, uncertainty visualization, diagnostics/calibration, time series, conceptual assumption diagrams, sensitivity summaries, evidence maps, qualitative themes và các bảng tổng hợp methods/results. Sự lựa chọn phụ thuộc loại câu hỏi và scientific narrative. Các thống kê cần có **thang đo tương thích**; không đặt correlation coefficient cạnh regression slope trên cùng trục mà không chuyển đổi có cơ sở.

**Một scientific asset có giá trị** cần giữ: nguồn evidence/analysis, sample và transformations liên quan, variables, units/axes, cách tính uncertainty, subgroup definitions/cut-points, legend, caption có nội dung, tình trạng exploratory/confirmatory khi liên quan, limitations và quyền công bố. Figure có thể được định dạng lại cho một report hoặc manuscript khác, nhưng không được tự thay dữ liệu hoặc interpolation để tăng tính thẩm mỹ.

Một assumption diagram khác plot dữ liệu: nó diễn đạt **lập luận được đề xuất**, không phải quan hệ được đo xác nhận. Hệ thống cần hiển thị sự khác biệt này, đặc biệt trong các chủ đề causal/structural.

### 6.5. Tính tự chứa phải có ngữ nghĩa, không có nghĩa chứa mọi dữ liệu

Một Research Package “độc lập” khi người dùng hoặc một tác nhân được cấp quyền có thể hiểu và kiểm tra claims quan trọng **mà không phải tái dựng quyết định từ logs**. Nó có thể tham chiếu tài sản private thay vì chứa raw observations; một tài liệu tham khảo có bản quyền có thể được dẫn bằng metadata và đoạn bằng chứng được phép dùng. Khi evidence cần thiết không thể phát hành, package phải nói rõ giới hạn kiểm chứng của bản xuất, không tự khẳng định toàn bộ evidence đều công khai.

Một package có version và scope: có thể đại diện một Inquiry, một Run hoặc synthesis của nhiều Runs. Khi tổng hợp, phải nhận diện khác biệt estimand, population, methods và sample overlap; không chọn một con số thuận lợi hoặc cộng các runs như independent evidence theo mặc định.

### 6.6. Hai hướng sản phẩm cùng xuất phát từ một nguồn

**Sử dụng kết quả (mặc định):** người dùng đọc Research Results Report, xem figures/tables, truy nguồn findings, so sánh assumptions, xuất các assets được phép và đặt Next Inquiry. Đây là một sản phẩm hoàn chỉnh ngay sau Execution.

**Tạo manuscript (tùy chọn):** Publication Composer nhận snapshot package, audience, study design/reporting needs, loại bài, citation style và template; nó tổ chức Introduction, Methods, Results, Discussion, Conclusion, references, figures/tables, supplementary materials và declarations theo nhu cầu công bố. Composer không trở thành một Scientific Core thứ hai. Nếu cần bổ sung một fact, nguồn hoặc phép tính có tác động đến science, yêu cầu đó phải quay về Scientific Account và thẩm quyền thích hợp, không được tạo ngầm trong bản thảo.

Các loại paper khác nhau cần cấu trúc khác nhau: article thực nghiệm, methods paper, descriptive report, prediction study, qualitative study, systematic synthesis. Hệ thống nên dùng reporting guidance như hỗ trợ trình bày, không lấy cấu trúc IMRaD làm điều kiện mọi inquiry phải đủ số liệu để “điền cho trọn”. Metadata về authorship, funding, conflicts, ethics, access và acknowledgements có thể cần người dùng cung cấp; chúng không được bịa khi chưa biết.

Một manuscript sẵn sàng chia sẻ phải giữ **scientific consistency** giữa abstract, body, tables, figures và conclusion: signs, units, denominators, population, effect scales, uncertainties, citations, figure numbering, limitations và claim ceiling. Đây là trách nhiệm của sản phẩm xuất bản, nhưng ý nghĩa khoa học mà nó sử dụng phải có nguồn từ Research Package.

\---

## 7\. Human–Agent collaboration, data boundaries và trách nhiệm khoa học

Tự chủ khoa học của AI không được đánh đồng với tự chủ quyền lực. **Agent có quyền chủ động đề xuất, điều tra, lập luận, thay đổi hướng trong phạm vi hợp lệ; con người giữ quyền và trách nhiệm đối với mục tiêu, những cam kết khoa học cần phê duyệt, dữ liệu và nguồn lực.** Mọi quyết định có tác động phải có attribution trung thực — không mặc định hành động tự động tương đương thẩm định của nhà nghiên cứu.

### 7.1. Năng lực Agent phải phục vụ suy luận, không phải thay thế phép đo

Agent có thể tự hình thành hypotheses, tìm bằng chứng đối lập, lựa chọn methods có căn cứ, nhận ra design không trả lời đúng estimand, yêu cầu diagnostics, giải thích findings, so sánh research strategies và đề xuất next inquiry. Agent **không được dùng văn bản tạo sinh như bằng chứng đo lường**; con số, kiểm định, model diagnostics, data aggregation và tài liệu tham khảo phải đến từ nguồn/công cụ thích hợp và giữ provenance.

Một scientific decision có thể được gợi ý bởi Agent và được con người chấp thuận. Khi Agent dùng công cụ, nó chịu trách nhiệm về **mục đích khoa học của thao tác**; công cụ chịu trách nhiệm về **ý nghĩa và độ tin cậy của kết quả thực thi**; hệ thống bảo đảm output có thể liên hệ với input và quyền. Cách phân công này giữ Agent là người suy luận thực chất chứ không phải nút cuối của một workflow nhỏ.

### 7.2. Những câu hỏi dành cho Researcher phải có giá trị quyết định

Người sử dụng không nên bị buộc giải quyết hàng chục câu hỏi kỹ thuật khi mới nhập dữ liệu. Agent cần phân biệt vấn đề tự khám phá được từ nguồn hợp lệ với vấn đề cần tri thức riêng hoặc thẩm quyền. Mỗi câu hỏi gửi Researcher nên nêu: điều chưa biết; nó ảnh hưởng đến phương án nào; nếu chưa được trả lời, hướng nghiên cứu hợp lệ nào vẫn còn; và hậu quả đối với kết luận.

Ví dụ về loại **vấn đề cần người có trách nhiệm xác nhận**: mục tiêu cần ưu tiên, ý nghĩa phép đo do người thu thập biết, phạm vi sử dụng dữ liệu, lựa chọn estimand mang ý nghĩa thực tiễn, margin có tác động quyết định, approval/Lock hoặc phát hành thông tin nhạy cảm. Không hỏi chỉ vì một trường form đang rỗng. Khi thông tin thiếu, Agent có thể trình bày các nhánh giả định và mức kết luận tương ứng, không tự chọn một khả năng như dữ kiện xác nhận.

### 7.3. Vai trò trong một Research Workspace

|Vai trò|Quyền trách nhiệm khái niệm|Giới hạn khoa học|
|-|-|-|
|**Platform Admin**|Quản trị quyền nền tảng, mô hình/capabilities, policy, vận hành và kiểm toán metadata.|Không mặc nhiên được đọc nội dung khoa học hoặc raw dữ liệu riêng tư.|
|**Project Manager**|Quản lý dự án, thành viên, nguồn lực, ngân sách và các phê duyệt thuộc dự án.|Quản lý dự án không tự biến một claim yếu thành được xác nhận.|
|**Researcher**|Xác lập/điều chỉnh Research Intent, trả lời câu hỏi khoa học, chọn/duyệt các quyết định cần thẩm quyền, Lock, chấp thuận nội dung phát hành.|Approval là trách nhiệm, không thay cho empirical evidence hay phép đo.|
|**Reviewer**|Đọc, chất vấn assumptions, kết luận, methodology và provenance; đề nghị điều chỉnh theo quyền được cấp.|Phản biện không tự thay đổi evidence gốc; phê duyệt nếu được cấu hình ủy quyền.|

Một người có thể có nhiều vai trò phù hợp. Vai trò của Agent là **scientific collaborator có phạm vi ủy quyền**; hành động của nó phải được phân biệt với lời xác nhận thực sự của Researcher/Reviewer.

### 7.4. Privacy, ethics và khả năng dùng dữ liệu ở nhiều vị trí

Scientific Account và Research Package không mặc định yêu cầu đưa tất cả raw data lên một hệ thống trung tâm. Một Research Workspace có thể tham chiếu các nguồn lưu trữ khác nhau, bao gồm dữ liệu do người dùng giữ riêng và các external connectors. **Nơi dữ liệu tồn tại** khác với **nơi điều phối quyết định nghiên cứu** và khác với **nơi công bố evidence**.

Để Agent vẫn suy luận khi raw data không được chia sẻ, hệ thống phải có cách tiếp cận **policy-approved evidence views**: metadata, schema, thống kê tổng hợp, phép kiểm được ủy quyền, kết quả có kiểm soát tiết lộ hoặc câu hỏi yêu cầu người giữ dữ liệu xác minh. Thiết kế phải xem các releases này có thể tiết lộ thông tin nhạy cảm hay ảnh hưởng tính độc lập của nghiên cứu; “không gửi raw” không tự đồng nghĩa với an toàn hoặc không làm lộ kết quả.

Quyền đọc trong workspace, quyền sử dụng cho analysis, quyền cho Agent xem, quyền chia sẻ với cộng tác viên và quyền export/publication là những quyền **khác nhau**. Privacy policy và scientific provenance phải cùng đi với evidence từ lúc thu nhận đến lúc phát hành. Một package công khai có thể mang safe references và chỉ những aggregates được phép; một package nội bộ có thể có liên kết chi tiết hơn cho người có quyền.

### 7.5. Tài nguyên là một phần của lựa chọn khoa học

Chi phí inference, thời gian tính toán, số lần chẩn đoán và ngân sách thu thập dữ liệu là các ràng buộc nghiên cứu thật. Agent nên ưu tiên hành động có **expected value of information** tốt nhất: có khả năng thay đổi quyết định, giảm bất định trọng yếu hoặc mở ra hướng khoa học hữu ích. Điều này có thể có nghĩa không tiếp tục một kiểm định bổ sung ít giá trị, giảm complexity của phương pháp hoặc xin thêm ngân sách khi một bằng chứng mới thật sự quan trọng.

Không đồng nhất tiết kiệm thời gian với giảm rigor; cũng không đồng nhất “chạy càng nhiều kiểm tra” với khoa học tốt. Số lượng phương pháp chỉ nên tăng khi giải quyết một mục tiêu nhận thức cụ thể.

\---

## 8\. Tính đa dạng của nghiên cứu: một nền tảng chung, nhiều logic chứng cứ

Một hệ thống mở rộng lâu dài cần tránh mặc định rằng mọi nghiên cứu là observational regression trên dữ liệu bảng. Cấu trúc câu hỏi–bằng chứng–phương pháp–finding–claim vẫn chung, nhưng **định nghĩa validity, uncertainty, diagnostics và contribution phải phù hợp với từng nhánh khoa học**.

|Nhánh inquiry|Câu hỏi trọng tâm|Những vấn đề khoa học đặc thù|Hướng chứng cứ và presentation phù hợp|
|-|-|-|-|
|**Descriptive \& survey**|Đặc điểm hoặc phân phối của quần thể là gì?|Coverage, sampling weights, nonresponse, measurement, denominators.|Estimates có precision, bảng mẫu, distribution, phạm vi khái quát hóa.|
|**Associational / explanatory**|Mối liên hệ tồn tại và thay đổi theo điều kiện nào?|Confounding, selection, measurement, functional form, dependence.|Conditional associations, alternatives, uncertainty, sensitivity.|
|**Causal / interventional**|Nếu thay đổi can thiệp thì kết quả thế nào?|Counterfactual identification, exchangeability, positivity, consistency, interference, treatment timing.|Estimands và identification assumptions, effect estimates, design-specific diagnostics.|
|**Prediction / ML**|Dự báo có hữu ích ở môi trường mục tiêu không?|Leakage, shift, validation, calibration, fairness, decision cost.|Held-out/appropriate validation, error/calibration views, subgroup performance và usage limits.|
|**Time series / longitudinal**|Quá trình thay đổi theo thời gian ra sao?|Ordering, autocorrelation, seasonality, non-stationarity, censoring, temporal leakage.|Temporal diagnostics, trajectories, forecasts với uncertainty và horizons.|
|**Experimental / quasi-experimental**|Thiết kế so sánh có hỗ trợ inference mong muốn không?|Allocation, adherence, attrition, comparability, design assumptions.|Protocol fidelity, outcomes, uncertainty, deviations và sensitivity.|
|**Qualitative / interpretive**|Trải nghiệm, cơ chế xã hội hoặc ý nghĩa được hình thành thế nào?|Sampling rationale, context, reflexivity, coding credibility, conflicting accounts.|Themes, evidence excerpts có quyền, interpretive account, limitations.|
|**Mixed methods**|Những dạng bằng chứng khác nhau giải thích hiện tượng chung ra sao?|Integration logic, agreement/conflict, differing units and epistemic assumptions.|Joint displays, comparative explanations, rõ ranh giới từng evidence type.|
|**Methodological research**|Phương pháp hoặc phép đo có hiệu lực trong những điều kiện nào?|Reference validity, benchmark design, bias, calibration, failure modes, generalisability.|Benchmark evidence, failure conditions, comparative methods.|
|**Evidence synthesis**|Tổng thể tri thức hiện hữu hỗ trợ điều gì?|Source selection, heterogeneity, publication bias, comparable effects, quality appraisal.|Evidence maps, structured synthesis, quantified pooling khi hợp lệ.|

Bảng này minh họa **cách tư duy theo family of research**, không quy định LOGOS phải có ngay mọi phương pháp. Khi bổ sung một family mới, cần giữ sự tương thích với Scientific Account và Research Package, đồng thời để chính family đó định nghĩa assumptions và nguồn đánh giá đáng tin — thay vì nhét vào một nhãn `p < 0.05` chung.

### 8.1. Những chuẩn mực khoa học có tính xuyên lĩnh vực

**Construct validity.** Cần hỏi phép đo thực sự đại diện điều gì. Một construct có thể cần nhiều indicators và những mối quan hệ giữa chúng; việc đặt tên biến không đủ.

**Internal validity và inferential scope.** Cần phân biệt điều thiết kế có thể loại trừ với điều chỉ được giả định; điều dữ liệu thấy khác với điều kết luận hướng tới.

**Uncertainty và quyết định.** Confidence interval, credible interval, prediction interval, uncertainty về qualitative interpretation và model uncertainty trả lời các câu hỏi khác nhau. Không mô tả chúng như cùng một độ tin cậy tổng quát.

**Bias và robustness.** Sensitivity analysis có ý nghĩa khi thay đổi một giả định hoặc nguồn bias có liên quan; nhiều kiểm tra “đều pass” không tự chứng minh sự đúng đắn nếu cùng chia sẻ một lỗi nền.

**Replication và reusability.** Đánh giá một kết quả cần biết specification, sample, nguồn, phiên bản và mức độc lập; cùng một dữ liệu tạo nhiều analysis không tự thành nhiều xác nhận.

**Ethics và consequential validity.** Khi conclusions có thể ảnh hưởng đến con người hoặc quyết định thực tế, phạm vi áp dụng, rủi ro thiên lệch, nguồn dữ liệu và quyền phát hành là một phần của validity, không chỉ là metadata pháp lý.

### 8.2. Quy chuẩn khoa học không thay thế chuẩn báo cáo chuyên ngành

Các reporting guidelines có thể giúp lựa chọn phần Methods, Results, limitations và disclosures cần trình bày. Tuy nhiên, **reporting completeness khác scientific validity**, và không nên biến một hướng dẫn cho nghiên cứu quan sát thành quy tắc chung cho một dự án dự báo hay định tính. Publication Composer phải chọn chuẩn trình bày theo loại nghiên cứu và mục tiêu công bố; Scientific Core phải bảo toàn evidence đủ nghĩa trước khi chuyển sang biên soạn.

\---

## 9\. Điều kiện để một thiết kế được coi là phù hợp với North Star

Tài liệu này xác lập **các thuộc tính cần đạt của thiết kế đích đến**, không phải bộ acceptance tests cho một phiên triển khai. Một phương án kiến trúc phù hợp cần giải thích được các quan hệ sau theo cách thống nhất:

1. **Question alignment.** Mọi finding có thể truy về câu hỏi/estimand/đối tượng mà nó thực sự trả lời; một kết quả khác mục tiêu ban đầu được gọi tên như sự thay đổi có lý do.
2. **Scientific ownership.** Khi Agent lựa chọn giả thuyết, covariates, phương pháp hay hướng phục hồi, lựa chọn và căn cứ đó có ảnh hưởng thực tế tới nghiên cứu, không bị biến thành ghi chú ngoài lề.
3. **Evidence semantics.** Một estimate không tách khỏi executed specification; một source không tách khỏi nghĩa phép đo; một claim không tách khỏi assumptions, uncertainty và scope.
4. **Provenance \& independence.** Không thể âm thầm sửa kết luận hoặc nâng một sự quan sát lại thành fresh confirmation; người đọc hiểu dữ liệu nào đã được sử dụng và bối cảnh lựa chọn.
5. **Adaptive validity.** Khi assumptions/methods gặp giới hạn, hệ thống có khả năng điều tra, thay đổi hướng hợp lệ, phát hành kết quả từng phần hoặc dừng với lý do khoa học rõ ràng; không buộc “pass mọi gate” hoặc “ra paper bằng mọi giá”.
6. **Cross-stage coherence.** Dataset, Hypothesis, Design, Execution và Scientific Synthesis không tạo các phiên bản mâu thuẫn về population, claim type, sample hay phương pháp mà không có quan hệ giải thích.
7. **End-user independence.** Sau Execution, người dùng có thể đọc, hiểu, kiểm chứng ở mức quyền cho phép và tái sử dụng output; không phải mở event logs hay tạo paper để biết kết quả.
8. **Scientific asset integrity.** Figures, tables và narratives dùng cùng nguồn evidence, không thay đổi signs, units, methods hoặc phạm vi khi chuyển format.
9. **Human accountability.** Thẩm quyền con người được gắn đúng người/hành động; sự suy luận hoặc thao tác tự động không bị trình bày thành phê duyệt thực tế của Researcher.
10. **Methodological extensibility.** Một family phương pháp mới vẫn tham gia được chuỗi question–design–evidence–finding–product mà không bắt toàn hệ thống hiểu một bộ verdict đặc thù.

### 9.1. Các đánh đổi kiến trúc cần được giải quyết tại mô hình chung

|Căng thẳng|Nguyên tắc lựa chọn|
|-|-|
|Agent tự chủ vs. scientific control|Mở quyền suy luận và lựa chọn trong phạm vi; bảo vệ factual provenance, authorisation và giới hạn claims.|
|Quy trình linh hoạt vs. confirmatory inference|Cho phép khám phá và revision; ghi rõ thứ tự quyết định và evidence exposure để không giả tạo tính tiên nghiệm.|
|Rigor vs. khả năng tiến hành nghiên cứu|Ưu tiên kiểm tra ảnh hưởng đến quyết định; chuyển sang kết quả có điều kiện khi đúng, chỉ chặn hành động vi phạm bất biến.|
|Research Package đầy đủ vs. dữ liệu riêng tư|Đủ nội dung ngữ nghĩa và quyền truy vết; không mặc nhiên đưa raw/private evidence vào package xuất.|
|Nhiều phương pháp vs. khái niệm chung|Chuẩn hóa quan hệ khoa học và provenance; để phương pháp chuyên biệt định nghĩa semantics của nó.|
|Một nghiên cứu liên tục vs. nhiều Runs|Research Case giữ tri thức; mỗi Run giữ trạng thái evidence, phương pháp và sự độc lập riêng, có relation về lineage.|
|Results Report vs. academic manuscript|Cùng nguồn evidence và claims; khác mục đích trình bày, không khác sự thật khoa học.|
|Scientific foresight vs. quá nhiều dự đoán/kiểm tra|Chỉ điều tra những thiếu sót có khả năng thay đổi đường nghiên cứu hoặc kết luận.|

### 9.2. Điều gì nên cố định, điều gì chủ ý để mở?

**Cố định về nghĩa:** trách nhiệm của từng stage; phân biệt fact/assumption/result/finding/claim; scope và provenance; thẩm quyền Researcher; evidence exposure; quan hệ của phương pháp với đối tượng nghiên cứu; quyền dữ liệu; Research Package là sản phẩm độc lập; manuscript là tùy chọn.

**Để mở về chiến lược:** loại hypotheses, số vòng điều tra, cấu trúc collaboration giữa Agents, phương pháp cụ thể, cách ưu tiên giải pháp, loại diagrams/figures, mức độ can thiệp của người dùng theo bối cảnh nghiên cứu. Sự linh hoạt này là **năng lực khoa học được thiết kế**, không phải thiếu quyết định kiến trúc.

**Để mở về implementation:** framework Agent/orchestration, cơ sở dữ liệu, storage, UI toolkit, mô hình triển khai, language, compute location, protocols và rendering technology. Những lựa chọn đó cần phục vụ semantics đích đến, không được thay thế hoặc định nghĩa lại chúng theo tiện lợi kỹ thuật.

\---

## 10\. Thuật ngữ, căn cứ kiến trúc và giá trị sử dụng tài liệu

### 10.1. Ngôn ngữ chung

|Thuật ngữ|Định nghĩa nhất quán|
|-|-|
|**North Star**|Tập giá trị khoa học, tính tự chủ, liên tục và hữu ích định hướng thiết kế hệ thống.|
|**Research Case**|Vấn đề nghiên cứu liên tục với mục tiêu, nguồn, các Inquiry và lịch sử bằng chứng.|
|**Inquiry**|Một câu hỏi hoặc hướng giải thích cụ thể được theo đuổi trong Case.|
|**Run**|Một lần vận hành nghiên cứu có input, evidence exposure và lịch sử riêng; không đồng nghĩa một thử nghiệm độc lập.|
|**Stage**|Miền trách nhiệm nhận thức, không nhất thiết là bước tuần tự bất hồi.|
|**Scientific Account**|Mô hình tri thức đang được cập nhật, liên kết ý nghĩa dữ liệu, giả thuyết, methods, evidence và conclusions.|
|**Scientific Prior**|Tri thức có nguồn tồn tại trước/ngoài phân tích hiện tại, với giới hạn độ liên quan và độ tin cậy.|
|**Hypothesis / Explanatory Account**|Mệnh đề, dự đoán hoặc giải thích có căn cứ và các điều kiện phân biệt/đánh giá.|
|**Estimand**|Đại lượng đích mà nghiên cứu muốn hiểu hoặc ước lượng.|
|**Analysis Specification**|Định nghĩa khoa học đủ rõ của phép phân tích và cách diễn giải kết quả.|
|**Result**|Dữ kiện/ước lượng từ một phân tích hoặc quan sát theo specification có nguồn.|
|**Finding**|Nhận định khoa học dựa trên một hoặc nhiều results cùng bối cảnh, assumptions và counterevidence.|
|**Claim**|Phát biểu sử dụng/được phép công bố phù hợp với mức evidence, scope và quyền.|
|**Decision Context**|Phương án, lý do, bằng chứng đã biết và thẩm quyền tại thời điểm quyết định.|
|**Evidence Exposure**|Dữ liệu hoặc kết quả một chủ thể đã biết và có thể ảnh hưởng lựa chọn khoa học.|
|**Scientific Steering**|Năng lực điều chỉnh chiến lược nghiên cứu dựa trên giá trị thông tin và giới hạn bằng chứng.|
|**Scientific Research Package**|Snapshot có cấu trúc, có provenance, chứa tri thức nghiên cứu dùng độc lập sau Execution.|
|**Research Results Report**|Cách trình bày dễ hiểu cho end-user từ cùng Research Package.|
|**Manuscript**|Sản phẩm xuất bản học thuật tùy chọn dựa trên Research Package và nguồn bổ sung được xác minh.|

### 10.2. Các nguồn tham chiếu về nguyên lý — không phải một template bắt buộc

Các nguồn dưới đây cung cấp ngôn ngữ và những hướng tư duy bổ trợ. Tài liệu LOGOS **không tự nhận** tuân thủ/có chứng nhận bất kỳ tiêu chuẩn nào chỉ vì tham khảo chúng, và không dùng một reporting guideline như quy tắc thiết kế phương pháp cho mọi lĩnh vực.

* [ISO/IEC/IEEE 42010:2022 — Architecture Description](https://www.iso.org/standard/74393.html): tư duy thiết kế xoay quanh stakeholder concerns, viewpoints và sự nhất quán giữa các góc nhìn kiến trúc.
* [arc42 — Architecture Documentation](https://docs.arc42.org/): cách kết nối mục tiêu, bối cảnh, quyết định, structural/runtime views và mối quan tâm xuyên suốt; không áp dụng máy móc bộ mục lục.
* [W3C PROV — Provenance](https://www.w3.org/TR/prov-overview/): các ý niệm về entity, activity, responsible agent và derivation phục vụ truy vết nguồn gốc.
* [FAIR Guiding Principles](https://www.nature.com/articles/sdata201618): findability, accessibility, interoperability và reusability của scientific objects/metadata, với quyền truy cập phù hợp.
* [RO-Crate — Research Object Packaging](https://www.researchobject.org/ro-crate/specification/1.2/): hướng biểu diễn các research assets và metadata có quan hệ để chia sẻ hoặc lưu trữ; không thay thế semantic model nội tại của LOGOS.
* [EQUATOR Network — Reporting Guidelines](https://equator-network.org/reporting-guidelines/): lựa chọn yêu cầu báo cáo phù hợp study design; không đồng nghĩa một mẫu manuscript chung cho mọi nghiên cứu.

### 10.3. Ý nghĩa quy chuẩn của tài liệu này

Tài liệu quy định **đích đến và tính nhất quán khoa học của LOGOS**: một kiến trúc được coi là phù hợp nếu nó giữ được các quan hệ và trách nhiệm đã mô tả, dù hiện thực hóa bằng số lượng Agent hoặc thành phần kỹ thuật khác nhau. Những mô tả về loại phương pháp, figures, diagnostics hay logic lựa chọn là **hướng thiết kế cần giải thích và vận dụng**; chỉ các bất biến khoa học, ranh giới dữ liệu, thẩm quyền và integrity của output là những điều không thể bỏ qua.

**Kết luận kiến trúc:** LOGOS không phải một pipeline sinh kết quả rồi giao cho một trình viết báo. Nó là **hệ thống hình thành và tích lũy hiểu biết khoa học**. Research Intent giữ mục đích; Dataset bảo vệ ý nghĩa bằng chứng; Hypothesis phát triển những lời giải thích có giá trị; Experiment Design lựa chọn phương thức kiểm tra có căn cứ; Execution tạo results và scientific findings; Scientific Account bảo toàn sự liên kết của tất cả; Research Package giao giá trị cho người dùng; manuscript chỉ là một cách công bố tri thức ấy khi cần.

