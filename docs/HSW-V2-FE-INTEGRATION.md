# Hypothesis Studio V2 · Hướng dẫn tích hợp FE

Trong repo FE, xem `mockups/hypo-v2.html` và `src/lib/api/services/hsw/index.ts`.

## Đọc đúng run

```http
GET /api/v1/projects/{project_id}/workspaces/{workspace_id}/question/studio-summary?run_id={run_id}
```

Dùng chung client và helper với `getProgress` trong service HSW. Ví dụ sau minh họa lời gọi sau khi khai báo kiểu payload.

```ts
const path = withRunId(`${questionWorkspacePath(projectId, workspaceId)}/studio-summary`, runId);
const response = await apiService.get<ApiResult<StudioSummary>>(path, undefined, { signal });
return response.data;
```

Chỉ bật query khi có đủ ba ID. Đưa project, workspace và run vào query key. Khi đổi run, hủy request cũ và bỏ dữ liệu hiển thị của run trước. Đọc payload trong `ApiResult.data`. Sau khi có quyết định, sửa giả thuyết, cập nhật nguồn, phản biện hoặc bàn giao, làm mới đúng query của run đó.

Run đã dừng hoặc hoàn thành chỉ cho phép xem. Với `RUN_MISMATCH` và `RUN_ID_REQUIRED`, giữ nguyên phạm vi run, tải lại danh sách và hiện thông báo BE qua Sonner. Không gọi lại bằng cách bỏ ID.

## Bố cục 7 bước

| Bước | Màn hình chính | Mở Detail |
|---|---|---|
| Context | Mục tiêu, giới hạn kết luận, dữ liệu đã ghim và holdout | Nguồn, đơn vị quan sát, ràng buộc, tiêu chí ra quyết định |
| Question | Sơ đồ biến → câu hỏi chính → giả thuyết, bảng câu hỏi | Quần thể, điều chỉnh, tiêu chí hoàn thành |
| Literature | Luồng sàng lọc và danh sách nghiên cứu | Tên gốc, DOI, trích dẫn nguyên văn và lý do chọn hoặc loại |
| Synthesis | Nguồn, khoảng trống nghiên cứu và giả thuyết liên quan | Bằng chứng của từng liên kết và giới hạn của nguồn |
| Hypothesis | Giả thuyết chính nếu xác định được, các giả thuyết còn lại, phương pháp và tiêu chí | Câu hỏi gốc, công thức, ngưỡng và cơ sở nghiên cứu |
| Critique | Ý kiến cần xử lý, trạng thái phản biện, kiểm tra trước bàn giao | Nội dung gốc, bằng chứng, quyết định và lý do |
| Handoff | Tập giả thuyết, yêu cầu còn thiếu theo bước, giới hạn chuyển tiếp | Hồ sơ và nguồn gốc gói bàn giao |

Nút mở chi tiết dùng nhãn **Detail**. Giữ liên kết đến đúng đối tượng và phiên bản. H1, H2, H3 trong mock là nhãn minh họa. Không dùng vị trí trong mảng để xác định giả thuyết chính hoặc liên kết nguồn.

## Context, Question và Hypothesis

Payload trong `data` gồm `context`, `questions[]`, `hypotheses[]`, `evidence` và `review`. Truyền `run_id` cả khi chỉ có một run. Đây là API đọc bổ sung, giữ luồng ghi hiện tại.

| Vị trí | Hiển thị mặc định | Dữ liệu đầy đủ |
|---|---|---|
| Context | `context.objective_display`, `domain`, `claim_ceiling` | `objective`, `scope`, `purpose`, `claim_ceiling_reasons` |
| Data Card | `context.data.pin_status`, `readiness`, `rows` | `version`, `roles`, `constraints`, `pin_reason`, `holdout` |
| Question | `questions[].title`, `role`, `rationale_display` | `question`, `rationale`, `population`, `unit`, `targets`, `threats`, `rivals`, `done_when` |
| Hypothesis | `hypotheses[].title`, `role`, `rationale_display` | `claim`, `rationale`, `grounds`, `chain`, `test`, `prediction`, `refuted_if`, `sesoi`, `zone`, `looked`, `limits` |

Các trường hiển thị là trích đoạn. Dùng `question` hoặc `claim` đầy đủ trong Detail. `rationale_display` của câu hỏi là chuỗi, của giả thuyết là danh sách. Khi `context.domain` trống, dùng nhãn “Domain unknown”. Không lấy câu trả lời về độ chắc chắn thay thế tên lĩnh vực.

Nối `questions[].detail.id` với `hypotheses[].question_id` hoặc tra `questions[].hypothesis_ids`. Dùng `signals` của câu hỏi để xác định nguồn tín hiệu. `detail.version` là phiên bản đối tượng nghiên cứu. `detail.object_id` có thể null. Phân biệt câu hỏi được chọn (`primary`) với giả thuyết đối chiếu (`rival`). Khi thiếu bằng chứng về vai trò chính, giữ nhãn “Hypothesis”.

### Thẻ giả thuyết

Với mỗi phần tử trong `hypotheses`, lấy phương pháp từ `test.quantity`, phạm vi từ `test.rows` và đơn vị từ `test.unit`. Hai ô Supports và Challenges dùng `test.supports` và `test.refutes`. Giữ `test.undecided` trong Detail. Nếu `test` là null thì hiển thị “Test plan pending” và không tạo tiêu chí thay thế. Khi `test.needs_new_data` là true, nêu rõ giới hạn đó trên thẻ.

`prediction` là chuỗi chỉ hướng (`> 0`, `< 0`, `!= 0`, `≈ 0`) hoặc null. `sesoi` có thể null hoặc chứa `value`, `metric`, `source`. Giữ nguyên dấu và đơn vị, không lấy `zone` để tự suy ra ngưỡng còn thiếu. `look`, `looked` và `limits` cho biết phạm vi đã xem và những giới hạn phải giữ lại.

## Literature và Synthesis

Đọc từ `data.evidence`. Dùng `flow` cho sơ đồ PRISMA, `screening` cho các vòng duyệt và `sources[]` cho danh sách. Danh sách có thể chứa cả nguồn chưa sàng lọc và nguồn cũ thiếu ID bài báo, nên không lấy độ dài của nó làm số bài đã đọc toàn văn.

| Trường | Cách dùng |
|---|---|
| `sources[].id`, `title`, `year`, `authors`, `doi` | Giữ nguyên tên công trình trong Detail. Khi thiếu DOI thì bỏ liên kết. |
| `sources[].status`, `reason`, `decision` | Dùng trạng thái đã ghi nhận. Quyết định theo vòng có thể null. Nếu có, giữ `round`, `outcome`, `criterion` cho Detail. |
| `sources[].card` | Khi có thẻ, dùng `id` và `version` của thẻ. Hiện nguyên văn `quote` khi nguồn được giữ và trích dẫn đã kiểm tra. Giữ mức độ tiếp cận `evidence_depth`. |
| `verified_literature[]` | Các thẻ hiện hành có `included` và `quote_checked`. Phân biệt ID thẻ với `paper_id`. |
| `data_entries[]` | Mỗi mục có `id`, `kind` và `data_version`. Đây là tham chiếu phân tích, phát hiện hoặc mẫu dữ liệu. |
| `hypothesis_links[]` | Ghép `hypothesis_id` và `version` với giả thuyết. `verified_source_ids` trỏ đến ID thẻ. `refs` có thể chứa loại bằng chứng khác. |
| `gaps[]`, `stale_card_ids[]` | Chỉ nối khoảng trống nghiên cứu khi có tham chiếu thật. Tách nguồn cũ khỏi bằng chứng hiện hành. |

Ví dụ một ô có liên kết trong ma trận dùng nhãn **Linked**. Không diễn giải là nghiên cứu đã chứng minh giả thuyết. Giữ `/question/literature` và `/question/evidence` cho lịch sử tìm kiếm và hồ sơ chi tiết.

## Critique và Handoff

Đọc từ `data.review`.

- `workflow.current_phase`, `visited` và `summarized` mô tả lịch sử. Một lần rời bước có thể diễn ra khi vẫn còn tiêu chí chưa đạt.
- `critique.state` thể hiện tình trạng hiện tại, `recorded_state` là trạng thái đã ghi. Giữ cảnh báo **Review out of date** khi stale, kể cả khi mọi ý kiến lần trước có câu trả lời. Dùng `critique.blockers` để nhận diện trở ngại.
- `critique.objections[]` chứa `number`, `subject`, `text`, `severity`, `status`, `blocking`, `evidence` và `resolution`. Dùng `resolution.outcome` khi có quyết định. Câu trả lời không đồng nghĩa với đã sửa. Đối chiếu số thứ tự với cùng ID và version phản biện khi mở Detail.
- `preflight` là nhóm kiểm tra của bước Critique trong `exit_requirements[]`. Chỉ tính nhóm này một lần. Với từng bước, dùng `applicable`, `why_not`, `checks` và `pending`. Bỏ tiêu chí `na` khỏi mẫu số. Phân biệt trạng thái chưa rõ với không đạt.
- `ethics`, `limitations.carried`, `limitations.readiness_notes` và `readiness` mô tả điều kiện chuyển tiếp. Kiểm tra `provenance.pin_status` và `pin_reason` khi hiển thị dữ liệu đã ghim.
- `handoff.latest` có thể null. Khi có, dùng `document_available` và `current` để phân biệt gói cũ với gói hiện hành. Không gọi thao tác publish khi mở tab. API bàn giao vẫn quyết định một gói có đủ điều kiện chuyển sang Design hay không.

## Quy tắc diễn giải

- Hiện rõ phạm vi thăm dò và dữ liệu đã xem. Chỉ hiển thị số hàng còn niêm phong khi có dữ liệu xác nhận. Không mặc định tỷ lệ 80/20.
- Giữ riêng số tài liệu có trích dẫn đã xác minh và số bằng chứng từ dữ liệu. Ví dụ 8 tài liệu và 20 mục dữ liệu không tạo thành tỷ lệ xác minh 8/28.
- Mốc OR 0.80 trong mock là tham chiếu chọn sau khi xem dữ liệu. Không biến nó thành kết quả quan sát, thay đổi xác suất hay ngưỡng xác nhận. Khi ngưỡng chưa có, hiện “Threshold pending design”.
- Dùng `GET .../workspaces/{workspace_id}/phases` cho trạng thái 7 bước. Số bước đã đi qua, số ý kiến đã giải quyết và số điều kiện bàn giao đạt là ba phép đếm riêng. Có thể đã trả lời mọi ý kiến trong lần phản biện trước và vẫn cần đánh giá lại do dữ liệu đã thay đổi.

