# Rà soát kiến trúc DSW, HWS và Experiment Design

Phạm vi là platform trên nhánh `refactor/dsw-hws-platform` sau khi tích hợp ED từ `origin/dev`. Căn cứ gồm mô hình Module → Workspace → Run, hợp đồng bàn giao chung, phương pháp HWS và mã runtime của ba module. Status trong bảng nói về mã đang chạy. Chất lượng lập luận của agent cần bằng chứng riêng từ benchmark.

## Workspace, tiến độ và đầu ra

| Thành phần | Đơn vị công việc | Tiến độ | Khi nào bàn giao |
|---|---|---|---|
| Platform | Workspace là dòng nghiên cứu. Run ghi phạm vi của một lượt làm việc trên Study Record. | Registry khai báo khả năng từng kind. `PhasePlan` cung cấp tiến độ, tiêu chí có bằng chứng, chuyển pha có lý do và phạm vi tool theo pha. | Run hoàn tất có thể đề nghị Link. Project Manager duyệt bản cụ thể và người gửi Accept. |
| DSW | Workspace giữ dòng dữ liệu, revision của recipe, niêm phong, findings và quyết định của người nghiên cứu. | Chín pha từ chọn dữ liệu đến bàn giao. Code đo và dựng lại. Agent chẩn đoán, đề xuất và giải thích. Verify kiểm tính tái tạo và đọc Critic. | `data.handoff` mang bản publish, provenance, readiness, giới hạn và ràng buộc. Hoàn tất Run theo luồng hiện hành kiểm review độc lập và blocker. Route publish tương thích tiếp tục tồn tại. |
| HWS | Workspace giữ hồ sơ nghiên cứu, câu hỏi, nguồn, tổng hợp, giả thuyết tùy chọn và critique. | Dùng shared `PhasePlan`, context manifest và Skills. Pha cuối kích hoạt một vòng review nền theo Run. | Hoàn tất Run đóng băng `question.handed`. Có thể bàn giao câu hỏi mở hoặc kết quả dừng. Đầu vào cho ED yêu cầu hypothesis. |
| ED | Workspace chứa nhiều `design.protocol`, gồm các phương án và họ giả thuyết. Mỗi design có lịch sử quyết định, bản gửi và bản khóa riêng. | Chín bước của `ed-1.2` được tính riêng cho mỗi design từ Protocol và blockers. Trạng thái `waiting` ở S9 chỉ bản chờ duyệt. S9 hoàn tất khi PM khóa Protocol. | API của design đã khóa trả Experiment Index và các phần `protocol`, `design` có hash. ED nhận Link từ HWS. Đường ra ED → Execution chưa đăng ký sản phẩm trong lifecycle Link của platform. |

[Registry của Workspace](../services/management/src/management/workspace/kinds.py) · [Dịch vụ phase](../services/management/src/management/workspace/phases.py) · [Hợp đồng bàn giao](workspace-handoff-contract.md) · [Phương pháp HWS](hypothesis-workspace-method.md).

## ED hiện vận hành thế nào

1. Người nghiên cứu tạo design từ link HWS đã Accept, từ tài liệu đầu vào chuẩn hoặc từ nguồn khai trực tiếp. Một Workspace chứa được nhiều design. Mỗi design có `base_seq` để từ chối thao tác trên bản đã đổi. API đọc tính Protocol từ quyết định, dữ kiện đầu vào và chuẩn. Khi quyết định đổi, hệ thống dựng lại plan và phát các sự kiện `design.build_*`. [API ED](../services/management/src/management/workspace/design/routes.py).
2. S1 xác định estimand và phạm vi. S2 chọn biến và lý do. S3 chốt tập hàng, cách chia và exposure. S4 khai báo phương pháp, baseline và xử lý đa kiểm định. S5 chốt quy tắc kết luận và SESOI. S6 chẩn đoán độ nhạy, độ chính xác và power. S7 giữ kiểm tra robustness và giả thuyết cạnh tranh. S8 kiểm thử chương trình. S9 phản biện và khóa. Những bước này là trạng thái tính từ từng design. Phase API chung ở cấp Workspace chưa phục vụ ED. [Chuẩn ED](../packages/design/src/logos_design/standards/ed-1.2.toml).
3. **Assistant** dùng session, stream, Skills, kiểm ngân sách và quyền của platform. Mỗi người nghiên cứu có một session riêng trên từng design. Khi mở lại, Assistant dùng lịch sử hội thoại, danh sách tác vụ và thông tin nối tiếp của session đó. Bước từ màn hình được đối chiếu với các bước của design để nạp Skills phù hợp. Tool đọc và giải thích plan, ghi đề xuất, soạn câu trả lời critique, đọc hoặc đề nghị thay run function, khởi chạy và chờ dry run. Tool kiểm design đích ở server. Sửa run function cần người nghiên cứu đồng ý và phiên bản đã lưu còn khớp tại lúc ghi. Người nghiên cứu lưu quyết định và nộp plan. Project Manager có quyền trả lại hoặc khóa. [Assistant](../services/management/src/management/workspace/design/assistant.py) · [Toolkit](../services/management/src/management/workspace/design/toolkit.py).
4. **Review tư vấn** chạy theo từng bước S1–S7 hoặc cả plan. Methodologist đề xuất trong phạm vi trường được phép. Code kiểm đề xuất trước khi ghi. Skeptic đọc phần plan tương ứng và các đề xuất đã tạo rồi ghi phản bác. Đây là review tư vấn theo hash. **Critic ở S9** đọc Protocol trong một lượt riêng, ghi phát hiện theo checklist, và có endpoint kiểm lại bản sửa theo hash. Các vai review ghi phiên bản và SHA-256 của Skill platform đã đọc cùng lượt review. Cảnh báo về thiếu model độc lập vẫn hiện theo chính sách ED hiện hành. [Review các bước](../services/management/src/management/workspace/design/review.py) · [Critic](../services/management/src/management/workspace/design/critic.py).
5. **Dry run** chạy trong sandbox trên bản sao các hàng khám phá với outcome đã xáo. Platform tạo fold, fit và chấm, ghi nguồn và hash của dữ liệu, code, môi trường và kiểm leakage. Kết quả được ghim theo hash của đầu vào chạy. Hash của critique bao phủ nội dung phương pháp. Hash khóa bao phủ toàn Protocol đã duyệt. [Dry run](../services/management/src/management/workspace/design/run.py) · [Các hàm hash](../packages/design/src/logos_design/check.py) · [Khóa Protocol](../packages/design/src/logos_design/lifecycle.py).

## Tích hợp Agent và Skills

- DSW, HWS và ED dùng runtime `logos_agent` trên OpenAI Agents SDK. DSW và HWS lấy phase ở cấp Workspace từ `PhasePlan`. ED lấy bước của design đang mở. Các quyết định, kiểm chứng và quy tắc khóa của ED tiếp tục do chuẩn ED và code thực thi.
- Skill Registry phục vụ các kind qua cùng một adapter. Dùng `GET /projects/{project_id}/workspaces/{workspace_id}/skills` để xem phiên bản ghim và `POST .../skills/{name}/upgrade` để nhận phiên bản được đề nghị. Workspace đã ghim Skill nhận metadata theo bước khi chấp nhận phiên bản mới. Các đường dẫn `/data/skills` tiếp tục phục vụ client cũ.
- Để mở chat và lấy `session_id`, gọi `POST .../design/designs/{design_id}/ask`. Sau khi tải lại trang, dùng `GET .../design/sessions/waiting?design_id={design_id}` để tra lượt chờ của người đang mở. Gửi quyết định qua API approvals hiện có. Stream và Study Record tiếp tục thuộc Workspace. Client có thể ghép sự kiện theo `turn_id`. Triển khai schema `20261212_0134` trước khi khởi động phiên bản server này.

## Các gap đã refactor

| Gap | Thay đổi |
|---|---|
| DSW có hai đường publish. Lỗi finalize ở route publish trực tiếp có thể rollback database và để sót file. | Dùng cùng cơ chế cleanup của luồng hoàn tất Run. Nếu DB hoặc Run fail sau khi ghi, dọn bản publish và file niêm phong cùng lượt. |
| HWS chọn nguồn từ pin gần nhất. Pin tham khảo từ DSW khác có thể đổi nguồn nghiên cứu đang ghim. | Ưu tiên `data.handoff` đã ghim. Pin tham khảo và chế độ tương thích tiếp tục phục vụ khi chưa có gói bàn giao. |
| ED báo critique đã cũ bằng một dòng ghi chú, nhưng vẫn có thể dùng review cũ để gửi duyệt. Ngân sách cũ cũng có thể chặn review lại. | Đổi Protocol làm critique thành blocker. Chạy critique lại trên hash mới. Chặn ghi kết quả nếu plan đổi giữa lượt. Phát hiện mới có ID riêng. Blocker cũ giữ hash lúc phát hiện đến khi bản sửa có kiểm chứng. |
| Review và kiểm bản sửa của ED tự dựng Runtime. | Dùng kiểm ngân sách project trước khi gọi model và trong lúc chạy tool review. Ghi provenance của Skill theo vai và lượt review. |
| Hai design trong cùng Workspace chia sẻ chat và tác vụ đang làm. | Ghim session theo người và design. Tool kiểm đối tượng ở server và kiểm lại phiên bản trước khi thực thi thao tác đã duyệt. |
| Adapter Skills nằm trong DSW. | Chuyển sang lớp Workspace chung. ED tự nạp hướng dẫn ở bước phù hợp và cung cấp API nâng phiên bản Skill đã ghim. |

## Khoảng cách còn lại

- **Run và sản phẩm của ED.** Cần gắn chính thức thao tác khóa và hiện vật bàn giao với một Run. Sau đó dùng Product Manifest và Link để Execution tiếp nhận đúng phiên bản đã khóa. Hiện luồng khóa trực tiếp hoạt động theo design và không phụ thuộc việc kết thúc Run.
- **Public API tiến độ.** Cần thống nhất schema chung cho trạng thái, blocker, lý do và bằng chứng của ED ở cấp `design_id`. Một Workspace có nhiều design nên cần định danh chủ thể trước khi dùng chung Phase API. Giữ S1–S9 và từng tính toán nghiệp vụ của ED.
- **Review nền.** ED giữ hàng đợi review trong tiến trình. Cần kiểm khôi phục sau restart, trạng thái review đang chạy, và tương tranh khi cùng nộp hoặc khóa. Review tư vấn vẫn có thể hiển thị kết quả cũ cùng hash của nó. Client phải liên kết đề xuất với đúng phiên bản người dùng đang xem. Chuẩn khai báo `assistant_calls_per_step` nhưng runtime hiện chỉ áp ngân sách project và giới hạn lượt critique.
- **Chính sách tương thích.** DSW còn route publish tương thích và ED ghi cảnh báo nếu thiếu model review độc lập. Hai luồng hiện có cần tiêu chí chuyển đổi rõ trước khi thay đổi quyền publish, submit hoặc lock của người dùng cũ.
- **Chất lượng nghiên cứu.** Cần benchmark riêng cho năng lực khám phá bảng đa dạng của DSW, đọc tài liệu dài và bằng chứng trái chiều của HWS, và chất lượng estimand, validation, robustness của ED. Các test hợp đồng xác minh hành vi của platform.
