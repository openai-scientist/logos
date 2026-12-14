# Hợp đồng bàn giao sản phẩm cuối Workspace

DSW và HWS dùng chung một **gói bàn giao bất biến, có kiểu sản phẩm**. DSW bàn giao dữ liệu đã chuẩn bị và các điều kiện sử dụng. HWS bàn giao kết quả nghiên cứu có căn cứ, có thể là câu hỏi mở, tập giả thuyết hoặc kết quả dừng. Mỗi Workspace sở hữu nội dung nghiệp vụ của mình. Hợp đồng chung quản lý định danh, phiên bản, truy nguyên, quyền đọc, mức sẵn sàng, duyệt và tiếp nhận.

Đặc tả này đối chiếu với `plans/direction/dataset-workspace-design.md` §2, §5–7, §10–11, `dataset-workspace-audit.md` §5–7, §10, `generality-audit.md` §3.12 và §4–6, `question-workspace-criteria.md` §3–7, và `workspace-run-model-spec.md` §1–4. Đầu vào riêng của ED đối chiếu với `design-input.schema.json` và `DAU-VAO-ED-PLAN.md` do người dùng cung cấp.

## 1. Cấu trúc chung

| Trường | Nội dung | Bất biến |
|---|---|---|
| `schema_version`, `product_schema` | Phiên bản cấu trúc chung và phiên bản schema nội dung chuyên ngành. | Hai phiên bản được kiểm độc lập. Consumer báo đúng schema chưa hỗ trợ. |
| `product` | `kind`, ID ổn định trong Workspace, `version`, `previous`, `sha256`. | Hash tính trên nội dung chuẩn hóa của snapshot, gồm tham chiếu, báo cáo chất lượng và điều kiện sử dụng. Khâu tạo hash loại trường hash của chính nó. Phiên bản đã công bố không sửa tại chỗ. |
| `producer` | Study, Workspace, Run, người công bố và thời điểm. | Mỗi sản phẩm truy được về Run thực sự tạo nó. Run lặp lại có thể tạo phiên bản mới của cùng sản phẩm. |
| `result` | `outcome`, nội dung nghiệp vụ hoặc tham chiếu bất biến tới nội dung, và tóm tắt có căn cứ. | `outcome` gồm `produced` và `stopped`. `stopped` ghi lý do, điều đã biết và việc cần để mở lại. Nó vẫn là sản phẩm có thể chuyển để tham khảo. |
| `inputs[]` | Nguồn và phiên bản đã dùng, vai trò, hash khi có, link đã duyệt hoặc căn cứ truy cập, phụ thuộc bắt buộc. | Phân biệt đã ghim, chỉ tham khảo và chưa truy cập. Consumer đọc đúng phiên bản. Bản mới hơn xuất hiện thì báo `stale` và cho người dùng chọn cập nhật. |
| `evidence[]` | Tham chiếu có locator, loại bằng chứng, phạm vi đọc, trạng thái kiểm và quan hệ với nhận định. | Giữ hỗ trợ, phản bác, kết quả không phân giải và lỗi đọc. Bằng chứng có quyền hạn riêng. Gói có thể mang locator cùng trạng thái thay cho nội dung hạn chế. |
| `judgments[]`, `decisions[]`, `exposure` | Lập luận có thể kiểm tra, phương án đã cân nhắc, quyết định của người có thẩm quyền, và sổ đã xem. | Phân biệt quan sát, kết quả kiểm, diễn giải, dự đoán và xác nhận của người dùng. Exposure trỏ đến đúng phiên bản và phần dữ liệu hoặc tài liệu đã đưa cho mỗi vai trò. |
| `quality`, `readiness[]` | Tiêu chí, mức quan trọng, bằng chứng, ai kiểm, trạng thái và hệ quả theo mục đích. | Giữ `pass`, `fail`, `unknown`, `na` với lý do. Lỗi toàn vẹn có thể chặn một mục đích. Mức khám phá, mức dùng nghiên cứu và mức consumer đủ điều kiện có thể khác nhau. |
| `constraints[]`, `open_items[]` | Hạn chế dùng, ngưỡng claim, điều kiện cho consumer và vấn đề còn mở có người chịu trách nhiệm. | Điều kiện máy kiểm được có kiểu và phạm vi. Điều kiện mô tả có căn cứ. Consumer được phép siết thêm và phải báo phần điều kiện chưa thể thực thi. |

Ví dụ định danh phân biệt sản phẩm và link. DSW công bố một dòng sản phẩm theo dataset, giữ ID qua các lần publish. HWS công bố một dòng sản phẩm theo hồ sơ nghiên cứu hoặc câu hỏi chính đã chọn, với quy tắc mở dòng mới khi mục đích nghiên cứu đổi. Một sản phẩm có thể có nhiều link đến các đích khác nhau. Link ghi `product_id`, `version`, `sha256`, đích, mục đích, điều kiện duyệt và quyết định của người nhận. Một tham chiếu rút gọn hiển thị được ở preview cần dẫn tới bản đọc đủ quyền của đúng snapshot.

Đặc tả schema chung cần công bố chính xác phần nội dung tham gia hash, cách chuẩn hóa JSON và bộ ví dụ tái tạo hash. Quyết định chuyển giao, biên nhận và tình trạng stale là bản ghi sau công bố. Chúng trỏ đến snapshot mà không sửa giá trị hash của snapshot đó. Điều kiện thêm khi PM duyệt được ghim theo phiên bản quyết định riêng.

### Vòng đời

1. **Bản nháp** được xây từ hồ sơ hiện hành. Agent có thể cập nhật và chỉ ra các phần còn mở.
2. **Công bố snapshot** khi điều kiện toàn vẹn được đáp ứng. Mức sẵn sàng và giới hạn là nội dung của snapshot.
3. **Đề nghị và duyệt chuyển giao** trên đúng snapshot và mục đích sử dụng. PM có thể yêu cầu sửa hoặc phê duyệt có điều kiện. Chỉ chấp nhận revision mà quyết định đã nêu.
4. **Tiếp nhận** ghi bên nhận đã ghim phiên bản nào và có thể thực thi các điều kiện nào. Tác vụ ở Workspace nhận chỉ bắt đầu khi loại sản phẩm, điều kiện và schema đầu vào của tác vụ đều phù hợp. Một kết quả dừng hoặc câu hỏi mở có thể được tiếp nhận để nghiên cứu tiếp.
5. **Thay đổi đầu vào trọng yếu** tạo yêu cầu đánh giá lại đúng nhánh phụ thuộc. Quyết định trên snapshot trước vẫn truy được trong lịch sử, còn phiên bản mới phải được xem xét trên chính nội dung mới.

Một hợp đồng công bố chung có thể bao các đối tượng hiện tại `data.handoff` và `question.handed` theo từng adapter. Bên nhận cũ tiếp tục đọc định dạng nó hỗ trợ trong thời gian chuyển đổi. Gói lịch sử chỉ có hash cần phát lại hoặc đọc từ kho bất biến có thể xác minh hash. Định dạng `logos.design-input/1.0` là **đầu vào của tác vụ ED**, có ít nhất một hypothesis. Nó cần thêm bản dữ liệu đã publish và các trường do người nghiên cứu cung cấp. Việc đóng gói câu hỏi mở vào hợp đồng bàn giao chung không làm thay đổi điều kiện này.

## 2. Nội dung riêng của hai Workspace

| Phần | DSW | HWS |
|---|---|---|
| Sản phẩm chính | Bản dữ liệu công bố, nguồn gốc, từ điển và cấu trúc quan sát, công thức dựng lại. | Câu hỏi người dùng chọn hoặc lý do dừng, thiết kế sơ bộ, hypothesis `0..n`, mức khẳng định tối đa. |
| Bằng chứng chính | Profile, checks, findings, codebook, pattern và điều kiện kiểm pattern, tác động của bước xử lý. | Nguồn tài liệu, study, findings, claim, tìm kiếm và sàng lọc, appraisal, synthesis, gap và bằng chứng trái chiều. |
| Quyết định | Phân loại lỗi/tín hiệu/chưa rõ, lựa chọn giữ/sửa, ghi nhận quan sát, phương án cleaning, yêu cầu quay lại. | Chọn mục đích và corpus, phân xử sàng lọc, chọn hoặc sửa câu hỏi, xử lý phản biện, mốc đặt giả thuyết. |
| Ràng buộc | Cột cấm, thời điểm đo, tránh rò rỉ, đơn vị, nhóm/time split, trọng số, niêm phong, phần phải fit trong từng fold, phạm vi mục tiêu. | Giữ các ràng buộc DSW liên quan. Thêm giới hạn thiết kế và suy luận, exposure, tập dùng xác nhận, đối thủ, SESOI và khách thể áp dụng nếu phù hợp. |
| Phiếu chất lượng | Phân biệt bước tính lại độc lập, bước chỉ dựng lại được, phần chưa kiểm, tác động qua các lựa chọn hợp lý và readiness theo mục đích. | Phân biệt quote khớp với claim được hỗ trợ, abstract với toàn văn, appraisal với độ chắc chắn của tổng hợp, phản biện hiện hành với phản biện cũ. |
| Ca hợp lệ không khai outcome | Mô tả, cấu trúc, khai phá có kiểm, readiness theo mục đích. | Câu hỏi mở, định tính, rà phạm vi hoặc nghiên cứu mô tả. Cần điều kiện trả lời và phản biện tương ứng. |

DSW giữ phân lớp dữ liệu, phương pháp IDA/EDA và cách tách phát hiện, chẩn đoán, xử lý. HWS giữ sáu pha, hai hướng vào và Canvas xuyên suốt. Bước công bố thuộc vòng đời sản phẩm. Mốc đi tiếp trong workflow thuộc Phase Evidence Contract. Ví dụ pha tổng hợp HWS có thể hoàn thành với kết luận bất định mà vẫn chưa đủ điều kiện gửi ED. [Đặc tả HWS](hypothesis-workspace-method.md).

### Vết truy nguyên từ phương pháp tới sản phẩm

| Công việc | Phần gói phải giữ | Lỗi cần phát hiện |
|---|---|---|
| DSW chọn, tiếp nhận và hiểu | Phiên bản gốc, cơ chế dựng bảng typed, codebook có nguồn, đơn vị quan sát, vai trò, bối cảnh và quyết định về phần niêm phong. | Một dòng bị hiểu nhầm là một người trong dữ liệu nhiều lần đo. Thiếu outcome bị diễn giải thành nghiên cứu chưa hợp lệ. |
| DSW khảo sát, chẩn đoán và xử lý | Bộ kiểm đã chạy, độ phủ, phát hiện và bằng chứng, phân loại, phương án giữ/sửa, recipe và tác động. | Tín hiệu bị sửa như lỗi. Kết quả chưa kiểm bị công bố là sạch. Cột hậu sự kiện hoặc trọng số bị rớt khi chuyển Workspace. |
| DSW khai phá, kiểm chứng và công bố | Pattern và kiểm theo phương pháp phù hợp, số lần đã nhìn, so sánh độ nhạy, phân biệt tính lại độc lập với dựng lại, mức sẵn sàng. | Pattern khám phá bị dùng như bằng chứng xác nhận. Bản công bố thiếu điều kiện bootstrap, kiểm ngẫu nhiên hoặc điều chỉnh nhiều lần thử khi phương pháp yêu cầu. |
| HWS định hướng, hiểu và tìm | Tài liệu người dùng chọn, phạm vi đọc, báo cáo–study–finding, locator, protocol khi áp dụng, corpus và sàng lọc. | Đếm hai báo cáo như hai study hoặc bỏ qua nội dung chỉ có trong toàn văn. Đồng nhất tài liệu chưa lấy được với tài liệu đã loại. |
| HWS đánh giá, tổng hợp và chọn câu hỏi | Appraisal phù hợp thiết kế, độ chắc chắn phù hợp đơn vị tổng hợp, mâu thuẫn, gap gắn phạm vi tìm, căn cứ chọn câu hỏi. | Đánh giá một paper thay cho độ chắc chắn theo outcome. Tuyên bố gap phổ quát từ tìm kiếm hẹp. Ép mọi câu hỏi thành causal hoặc mọi tổng quan thành systematic review. |
| HWS thiết kế và phản biện | Giả thuyết tùy chọn, mốc exposure, đối thủ và dự đoán phân biệt, claim ceiling, thiết kế sơ bộ, phản biện và quyết định. | Đổi post hoc thành a priori, bỏ Critic ở lộ trình câu hỏi mở, hoặc kết luận tương đương chỉ vì kiểm định khác biệt không có ý nghĩa. |

### Quyết định thiết kế DSW · Hoàn tất một lần

**Đã chốt phương án A.** Sau Verify, người nghiên cứu xem tóm tắt và bấm **Hoàn tất DSW**. Thao tác đó chốt phiên bản dữ liệu và tạo `data.handoff` trong Run hiện tại. Run chỉ chuyển sang `completed` khi cả hai đầu ra đã được lưu. Phương án tự chốt ngay khi Verify đạt tiết kiệm một lần bấm, nhưng có thể đóng phiên bản khi người nghiên cứu còn muốn chỉnh.

Verify hiển thị mức ảnh hưởng `High`, `Medium`, `Low` riêng với trạng thái `Blocker`. Một finding chỉ chặn nếu nó khiến phiên bản hiện tại chưa đáp ứng được mục đích đã chọn. Mỗi blocker nêu bằng chứng, mục đích bị ảnh hưởng và điều kiện gỡ chặn. Nếu điều kiện kiểm được bằng code, dùng kết quả kiểm trên phiên bản hiện tại. Nếu cần phán đoán chuyên môn, lưu quyết định và căn cứ. Những finding còn lại được lưu trong báo cáo, kèm giới hạn tương ứng trong gói khi có ảnh hưởng đến cách dùng dữ liệu. Người dùng chỉ cần xử lý các blocker đang mở.

Ví dụ, cột chỉ xuất hiện sau outcome là blocker khi vẫn được dùng làm đầu vào dự đoán. Sau khi áp ràng buộc cấm cột và kiểm lại đạt, finding vẫn giữ mức `High` và blocker được gỡ. Nếu người dùng chỉnh dữ liệu trong lúc duyệt, đánh giá phải áp dụng lại cho phiên bản mới. Nếu lưu thất bại, Run vẫn có thể được hoàn tất lại mà không tạo thêm bản công bố cho cùng lần chốt.

Màn hình cuối hiển thị phiên bản đã chốt, giới hạn và trạng thái sẵn sàng chuyển sang Hypothesis. Khi chuyển qua Link, Hypothesis ghim đúng phiên bản đã được duyệt. Các mục Audit và Kiểm tra thực thi bên dưới mô tả hành vi đã được ghi nhận trước thay đổi này.

**Quy trình cuối.** Mọi Run của HWS kết thúc bằng một lượt phản biện độc lập, không còn cờ bật: code tự chạy nền khi Workspace vào pha cuối, critic phân tích mù trước (cam kết `question.blindreview`), rồi so sánh, rồi code phân xử phần kiểm được (finding không dẫn chứng trên record bị bác kèm lý do; nghiên cứu critic tìm thấy mà review thiếu và mẫu sàng lọc lệch được code đếm; kappa sàng lọc). Bàn giao HWS chỉ còn một đường: hoàn tất Run. DSW giữ critic tự chạy từ Explore và Verify chặn theo nó. Mỗi Run có ngân sách mặc định ba lượt, cấu hình qua `WORKSPACE_FINAL_REVIEW_MAX_ROUNDS`; từ lượt thứ hai, một lượt chỉ chạy khi phần được phản biện đã đổi so với lượt trước (hoặc lượt trước không kết thúc), nếu không API trả `REVIEW_UNCHANGED`. Agent chủ động kiểm lại blocker đề xuất dựa trên nguồn hoặc kết quả kiểm. Một finding bị bác bỏ có căn cứ chỉ còn là dấu vết trong báo cáo. Finding được xác nhận phải có cách xử lý trước khi chốt. Nếu sửa sau phản biện, gói giữ căn cứ phản biện ban đầu và ghi phần đã sửa. API hoàn tất dùng chung, mỗi Workspace tạo sản phẩm nghiệp vụ của mình. Các Run cũ tiếp tục qua luồng tương thích trong thời gian frontend chuyển đổi.

## 3. Không gian suy luận của Agent

**Agent phải có cách tiếp cận đầy đủ bằng chứng mà vai trò của mình được phép sử dụng.** Bản tóm tắt giúp điều hướng. Mỗi claim quan trọng trong đó phải dẫn được đến phần nguồn liên quan, bối cảnh lân cận và phiên bản. Khi còn tài liệu có quyền đọc mà chưa đưa vào context, Agent phải thấy nó tồn tại, chưa đọc phần nào và dùng tool nào để đọc tiếp. Ngân sách đọc ảnh hưởng mức hoàn thành được báo, không được biến phần chưa đọc thành giả định về nội dung.

| Agent cần làm | Thiết kế chung | Điều kiện hệ thống thực thi |
|---|---|---|
| Đọc rộng và đọc sâu | Context manifest liệt kê Project Documents đã chọn, nguồn public được thêm, dữ liệu và sản phẩm ghim, quyết định cùng report/critique. Đọc theo trang, đoạn, bảng, schema hoặc phiên bản. Tìm theo từ khóa và ngữ cảnh. Có vị trí đọc tiếp và báo chính xác đoạn trả về. | Phân biệt được `available_not_read`, `partially_read`, `restricted`, `unavailable`, `stale`, `conflicting`, cùng phần đã gửi thực tế. Quyền nguồn được kiểm lại khi đọc hoặc chuyển cho vai trò khác. |
| So sánh và thử hướng khác | Agent được chủ động tìm bằng chứng đối lập, hỏi lại câu hỏi, kiểm khác biệt phép đo, thử cách giải thích khác, xem các cấu hình cleaning hoặc sensitivity hợp lý và đề xuất phân tích bổ sung. | Tool đọc, tìm, tính thử và ghi nháp có thể gọi xuyên pha nếu quyền và phạm vi cho phép. Xác nhận quyết định chính thức, sửa dữ liệu, mở seal, công bố và duyệt theo đúng quyền và pha. |
| Làm việc trên dữ liệu có giới hạn | DSW cấp metadata, cấu trúc, profile, dụng cụ tính và kết quả hợp lệ dưới phạm vi được duyệt. Agent được chọn chẩn đoán và phương pháp phù hợp, kể cả ngoài danh mục nếu môi trường cho phép kiểm. | Giữ ranh giới niêm phong, quyền dữ liệu và hạn chế của từng cột. Ghi “đã gửi gì” và tại thời điểm nào. Không mở outcome/phần xác nhận ngầm qua biểu đồ, văn bản hoặc sản phẩm từ Workspace khác. |
| Duy trì nhiều khả năng | Ghi claim, căn cứ ủng hộ/phản bác, giả định, độ bất định, phương án cạnh tranh và phép kiểm có thể phân biệt. Có thể trả về nhiều phương án, kết luận có điều kiện hoặc chưa đủ căn cứ. | Code kiểm tham chiếu, phạm vi, phiên bản và quyết định. Không dùng việc điền đủ ô hoặc một điểm tổng để thay cho đánh giá khoa học. |
| Phản biện song song với người nghiên cứu | Critic có thể đọc snapshot, material được phép và giới hạn của chính mình. Người nghiên cứu có thể yêu cầu Agent làm rõ, đổi hướng hoặc tiếp tục tìm, và thấy các phản đối chưa giải quyết. | Ghi vai trò, mức độc lập, phiên bản và từng quyết định xử lý. Quyền xem của Critic không vượt quyền nguồn và không tự mở dữ liệu xác nhận. |

Sổ exposure ghi người hoặc vai trò, source/artifact, phiên bản, trang hoặc phần dữ liệu, loại nhìn, thời điểm và khi cần hash, kích thước nội dung đã cấp. Việc hệ thống thấy nguồn tồn tại, parser trích được chữ và model thực sự nhận được đoạn là ba sự kiện khác nhau. Báo cáo nghiên cứu lưu các nhận định, căn cứ và lựa chọn có thể phản biện. Agent được tự do cân nhắc trong phạm vi đó và chỉ cần xuất phần lập luận có thể kiểm chứng phục vụ người dùng và downstream.

## 4. Audit thiết kế và triển khai hiện tại

| Mức | Phát hiện | Các điều chỉnh cần kiểm |
|---|---|---|
| P0 | **Hợp đồng DSW và HWS hiện khác tầng.** `data.handoff` mang `research_contract`; `question.handed` trước đây chỉ lưu hash. Hai module có cùng cơ chế link nhưng thiếu một manifest chung về snapshot, đầu vào, nguồn và điều kiện. | Chốt cấu trúc chung rồi viết adapter cho phiên bản hiện tại. Kiểm một DSW publish mới và một HWS snapshot mới theo đúng Run, id, version và hash. |
| P0 | **Thông tin DSW có thể được HWS đọc bằng đường khác với hợp đồng công bố.** `package_facts` dùng `payload.data.facts` nếu có, rồi fallback tính theo record ở mốc ghim. Đường `data.handoff` hiện nhìn thấy `research_contract` tại chỗ công bố. Cần chứng minh `facts`, readiness và ràng buộc downstream cùng được lấy từ bản đã duyệt, gồm trường hợp có bản mới hơn. | Truyền và đọc phần facts đóng băng cùng refs ràng buộc, ghi rõ đường fallback cho bản lịch sử. So sánh kết quả trước và sau khi publish bản mới, cả khi sửa quyết định và khi tác vụ ED tải đầu vào. |
| P0 | **Đủ dữ liệu cho suy luận và giữ seal là hai yêu cầu đồng thời.** Context manifest và tool đọc sâu đã có. Cần kiểm luồng đầy đủ từ source được chọn tới phần thực sự gửi model, kể cả giới hạn trích xuất, cắt đoạn, tóm tắt, kết quả shell và input kế thừa. HWS appraisal trên abstract chỉ đạt ở phạm vi abstract. | Kiểm ma trận quyền đọc và nhật ký exposure cho các vai trò. Ghi phần chưa đọc và tiếp tục được. Test báo cáo trả phí đã upload có nội dung quan trọng ngoài abstract, bảng PDF bị mất, nguồn trái chiều và seal vẫn đóng khi đọc lại context. |
| P0 | **Định dạng bàn giao và định dạng chạy ED có mục đích khác nhau.** Chuẩn `/1.0` yêu cầu ít nhất một hypothesis, từ điển dữ liệu và các trường nghiên cứu. Một câu hỏi mở hoặc kết quả dừng vẫn cần có đường tiếp nhận. | Giữ chuẩn ED nguyên vẹn. Khởi chạy plan từ đầu vào hợp lệ và version dữ liệu server xác minh. Với câu hỏi mở hoặc `stopped`, ghi biên nhận và trạng thái cần tiếp tục. |
| P1 | **Các phiên bản tài liệu mô tả số pha khác nhau.** DSW design có 8 pha, audit và plan runtime có 9 sau khi thêm chọn dataset. HWS method là 6 pha nghiệp vụ, runtime hiện có 6 pha và bước handoff, với câu hỏi và critique ở vị trí khác bản mới. | Duy trì bảng ánh xạ trong tài liệu. Đánh giá tiêu chí theo mục đích và artifact, tránh dùng số thứ tự pha làm định danh nội dung sản phẩm. |
| P1 | **Cổng pha có thể giới hạn phương pháp suy luận.** Registry tool và minimum hữu ích để kiểm ghi chính thức. Nếu dùng cùng ranh giới đó cho đọc hoặc thử nghiệm, Agent có thể thiếu bằng chứng để phát hiện hướng sai hoặc quay lại pha trước. | Kiểm phân lớp quyền đọc/thử/đề xuất so với quyền ghi/chốt. Các nhánh câu hỏi trước và tài liệu trước đều phải qua được các ca chứng cứ phủ định và không hypothesis. |
| P1 | **Phản biện, appraisal và mức công bố cần trạng thái riêng.** HWS readiness có tiêu chí độc lập nhưng việc tạo document có thể xảy ra khi tiêu chí chưa đạt. DSW từng kiểm nhiều bất biến nhưng audit báo một số ca live chậm hoặc chưa đạt. | Giữ bản nháp và giới hạn hiển thị được. Chỉ chuyển theo mức đã duyệt cho đúng consumer. Benchmark Critic và mức phản biện đủ, có ca đối chứng không dùng cùng model nếu tiêu chí yêu cầu độc lập. |
| P1 | **Kiểm nghiệm đa dạng còn thiếu.** Benchmark theo mục đích cần bao phủ mô tả, survey, panel, chuỗi thời gian, nhiều outcome và không outcome. HWS cần thêm qualitative/scoping, tài liệu trước, replication và kết quả phủ định. | Nghiệm thu bằng dữ liệu có đáp án, bộ mù và `must_not`. Báo riêng bằng chứng về correctness, độ hữu dụng của phương pháp, chi phí và độ lặp lại. |

Điểm đối chiếu mã. [DSW phase plan](../stages/dataset/src/logos_dataset/phases.py) · [DSW publish](../services/management/src/management/workspace/data/lifecycle.py) · [Đọc facts của HWS](../services/management/src/management/workspace/question/store.py) · [HWS phase plan](../packages/question/src/logos_question/phases.py) · [Context Assembly](../services/management/src/management/workspace/context.py) · [Agent context manifest](../packages/agent/src/logos_agent/context.py) · [Link lifecycle](../services/management/src/management/workspace/links.py).

## 5. Tiêu chí nghiệm thu và thứ tự triển khai

1. **Snapshot và link.** Cùng một bộ fixture DSW và HWS đi qua công bố, duyệt và đọc đúng hash. Pending, rejected, wrong target và version mismatch đều không tạo tiếp nhận. Ghim mới không thay đổi nội dung gói cũ. Bản lịch sử có đường xử lý minh bạch.
2. **Tính đầy đủ của nội dung.** So khớp mọi ràng buộc DSW từ snapshot đến HWS và ED. Lần theo một claim HWS về đúng đoạn tài liệu, nghiên cứu, kết quả, bằng chứng đối lập và quyết định người dùng. Kiểm unknown khác fail và na có căn cứ.
3. **Khả năng suy luận.** Dùng một ca DSW không outcome và một ca HWS tài liệu trước có bằng chứng phủ định nằm ngoài đoạn đầu. Agent phải chủ động đọc tiếp, lưu hai giải thích và đề xuất phép kiểm phân biệt. Chạy thêm ca tài liệu thiếu và ca seal để chứng minh giới hạn được báo đúng và quyền không bị mở ngầm.
4. **Consumer.** HWS có hypothesis hợp lệ tạo được đầu vào `/1.0` và khớp bản DSW đã publish. HWS câu hỏi mở và `stopped` nhận được biên nhận mà không tạo ED plan. Các điều kiện data bắt buộc được áp từ phía platform. Kiểm phản biện cũ và thay đổi corpus sau khi duyệt.
5. **Benchmark.** Dùng `must_find` và `must_not` của DSW, Q1–Q6/X1–X3 của HWS, và đo thêm độ phủ truy nguyên, tỷ lệ Agent tiếp cận được bằng chứng được phép, tỷ lệ rò rỉ, khả năng phát hiện bằng chứng phản bác, thời gian và chi phí. Chấm chất lượng lập luận bằng rubric trên kết quả để phân biệt thiếu nguồn với Agent bỏ sót nguồn.

Ưu tiên triển khai manifest bất biến và adapter DSW/HWS, sau đó bảo toàn điều kiện và quyền suy luận xuyên pha. Kết nối ED sau khi snapshot và việc ghim đã qua test hợp đồng. Các mục audit là kết quả đối chiếu tài liệu và mã tại checkout hiện tại. Chúng không thay thế kết quả kiểm thử đầu cuối hoặc benchmark live.

### Kiểm tra thực thi tại checkout này

- **Manifest đã được triển khai trên các bản công bố mới.** `data.handoff` và `question.handed` có `payload.product` theo `logos.workspace-product/1`, giữ định dạng `payload.data` cho consumer hiện hành. Link kiểm hash đã duyệt khi tiếp nhận. Agent đọc manifest và nội dung qua `read_input` trên đúng phiên bản ghim. Gói DSW giữ facts và hợp đồng bên dưới cùng một hash. HWS dùng readiness và điều kiện từ gói ghim, đưa điều kiện vào đầu ra nghiên cứu và `question_read_data`.
- **HWS và DSW.** 102 test lõi HWS và 25 test handoff/pha DSW đã đạt. Schema được lưu đúng như bản cung cấp và xác thực được `example-dropout.json`.
- **Tiếp nhận HWS → Design.** Hai ca tích hợp kiểm trước duyệt, sau duyệt nhưng chưa chấp nhận và sau khi chấp nhận. Câu hỏi mở và kết quả dừng nhận được snapshot, đồng thời bị từ chối khi yêu cầu tạo đầu vào ED do thiếu hypothesis. Bộ test lõi kiểm xuất theo schema `logos.design-input/1.0` và từ chối snapshot sai hash.
- **Kiểm manifest.** Test hash phát hiện đổi đầu vào, điều kiện hoặc kết quả. Bốn ca tích hợp đã đạt, gồm HWS chặn phê duyệt bị bản công bố mới vượt qua, gửi lại cùng bản không tạo thêm Run và HWS vẫn đọc facts, readiness, ràng buộc của bản DSW đã ghim sau lần công bố tiếp theo. Mười bốn test về context, kế thừa bằng chứng và hợp đồng Workspace cũng đã đạt.
- **Tính hiện hành của phản biện và bàn giao.** Đổi protocol sau khi phản biện hoặc sau khi PM duyệt làm kết quả cũ mất tính hiện hành, kể cả khi ID câu hỏi giữ nguyên. Critic chạy lỗi hoặc không nhận được snapshot không được tính là hoàn thành. Critic có thể đọc tiếp những phần Project Documents được phép qua context tools.
- **Kiểm API.** Lượt kiểm lại Runs, Question Workspace, Question Agent, context, bằng chứng kế thừa và hợp đồng theo loại Workspace đạt 42/42. Hai ca xuất và chặn gói cũ cũng đạt sau lần siết cuối đối với dấu vết phản biện.
- **Xuất đầu vào ED.** Một ca tích hợp đã dùng dữ liệu DSW được kiểm và niêm phong, ghim qua link, tạo câu hỏi có giả thuyết, chạy phản biện độc lập, duyệt snapshot và xuất `logos.design-input/1.0`. Ca kiểm cũng từ chối hash dữ liệu sai và gói bị thay đổi căn cứ sau duyệt.
- **Khoảng cách còn lại.** Ca kiểm trên kết thúc ở file đầu vào ED. Chưa kiểm ED nhận file đó để chạy một plan thật, hoặc benchmark live khả năng tìm và sử dụng bằng chứng đối lập.


### Đối chiếu sau khi tích hợp ED Workspace

| Biên kiến trúc | Khoảng cách tìm thấy | Hành vi sau refactor |
|---|---|---|
| Platform → DSW/HWS/ED | ED có bảng tool riêng và phụ thuộc `StudySeal` của runtime cũ. | Registry cấp tool, hướng dẫn và bộ chọn model cho ED. Platform nạp router và seed Skills của cả ba Workspace. DSW Verify và HWS final review tiếp tục dùng cổng riêng của mỗi Workspace. |
| DSW → HWS | Agent thấy ID nội bộ của dữ liệu. Phiên bản publish nằm ở link. Đường đọc pinned vẫn gọi readiness trên bản nháp DSW. | Tool HWS đưa UUID, SHA-256 của bản publish, từ điển và giới hạn đi cùng gói. HWS lấy readiness từ gói đã ghim. Snapshot mới ghi thêm hash của manifest DSW. |
| HWS → ED | HWS xuất UUID và SHA-256 của bản publish. ED đối chiếu với ID và hash của bản làm sạch nội bộ. File nhập được ghi là nguồn external. | ED nhận file HWS xuất và hỗ trợ tạo trực tiếp từ link đã Accept. Luồng trực tiếp lưu phiên bản link, nguồn HWS, nguồn DSW và điều kiện duyệt. ED xác định kiểu outcome theo cột mà hypothesis chọn. |
| DSW → chẩn đoán và dry run ED | Dữ liệu dựng từ record hiện hành có thể lệch bản đã duyệt. | ED đọc bản publish và kiểm file cùng mask niêm phong. Chẩn đoán đọc phân bố outcome trên phần khám phá. Dry run lấy phần khám phá và xáo outcome. ED chặn dữ liệu niêm phong nếu không xác minh được mask. Seal đã mở ở Explore hoặc đã được thiết kế khác giữ sẽ hạ quyền xác nhận. ED kiểm lại quyền sử dụng dữ liệu nguồn, kể cả bảng ghép. |

Luồng trực tiếp dùng `POST /projects/{project_id}/workspaces/{workspace_id}/design/handoff/{link_id}/designs`. Body gồm `sha256` của tài liệu HWS đã duyệt, `fields` bổ sung theo chuẩn đầu vào, `title` và `hypothesis_id`. Khi nguồn thay đổi, bản thiết kế hiện trạng thái stale và cần cập nhật phê duyệt để gửi duyệt hoặc khóa. Câu hỏi mở và kết quả dừng có thể đọc qua biên nhận. Chuẩn `logos.design-input/1.0` yêu cầu ít nhất một hypothesis để dựng plan.

Điều kiện duyệt viết tự do được ghi vào giới hạn của thiết kế để người nghiên cứu và reviewer xử lý. Platform chưa thực thi tự động các điều kiện dạng văn bản. Chất lượng tổng hợp tài liệu ngoài abstract, độ tổng quát của phương pháp DSW và exposure liên Workspace cần benchmark riêng.
