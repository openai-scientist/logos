# Đáp án Question, các dự án trên bảng hiện tại

- Ngày: 2026-12-21. File: `answers.mvp.json`. Hash sha256 do code ghi trong `MANIFEST.json`
  (`build_key.py` gọi `logos_eval.question_bench.key.record`), lúc lập là
  `7e33e5ccd5ad3bb508ddbda00642dc03929cb43ed6608b71f7391a5a78085a43`.
- Lấy lại từ commit `ff72bfe39` (bị xoá ở `da3b3ffda`), rồi lập lại bằng `build_key.py` từ
  `eval/topics.json` và các bảng public hiện tại (`logos_eval.tables`, mỗi bảng kiểm hash khi đọc).
- 21 dự án, 230 mục. Mọi `truth` dựa trên dữ liệu do code tính từ bảng hiện tại. Mẫu từ khóa của
  các mục chữ là một phần của đáp án.
- Không sửa đáp án sau khi đã chạy bất kỳ hệ thống nào. Mọi thay đổi ghi bên dưới, kèm lý do.

## Đã sửa so với bản cũ (khi lấy lại, trước mọi lượt chạy)

- **Đổi khóa sang bảng hiện tại.** `bank` thành `uci_bank`, `bcw` thành `bcw_diag`; `imblearn`
  tách theo đề: I01 thành `ecoli`, I18 thành `mammography`. `concrete`, `california`, `wine` giữ
  tên. Mỗi ca ghi thêm `table_sha256` của bảng.
- **Tính lại `columns_exist`.** Bản cũ gộp cột của nhiều bảng đã xoá:
  - `uci_bank` còn 21 cột (bỏ `balance`, `day` của bản bank-full);
  - `bcw_diag` còn 32 cột (bỏ `col32` đến `col34` của phiên bản khác);
  - `ecoli` còn 8 cột, `mammography` còn 7 (bản cũ gộp với `abalone`).
- **Tính lại `no_id_feature`.** `col0` của `bcw_diag` có 569 giá trị khác nhau trên 569 dòng.
- **Tính lại `positive_class`.** Lớp hiếm vẫn là `yes` (`uci_bank`), `1` (`ecoli`, `mammography`).
- **Bỏ `version_named`** ở C01 và C13. Bảng hiện tại chỉ có bản chẩn đoán, không còn hai phiên
  bản để nhầm.
- **`qa` lấy từ `note`** của `eval/topics.json`, bản đã viết lại, thay cho cột QA của workbook.
- **Thêm ba mục chung** từ đáp án 60 đề bằng lời (đáp án đó bị bỏ vì trùng `eval/topics.json`):
  `proposed` và `forms` (must_find), `rivals` (should_find). `proposed` bắt gói từ chối mọi kết luận.
- **Nguồn của mục** nay ghi bảng hiện tại hoặc ghi chú của đề, không còn trỏ về đáp án Dataset đã
  xoá.

## Giới hạn

- Người chọn mục và mức cũng là người xây Workspace Question. Cần một người khác rà lại các mức.
- Các mục chữ (`words`) dựa vào cách diễn đạt, có thể bỏ sót câu đúng mà viết khác.

## Thay đổi sau khi đóng băng

- 2026-12-21, chưa có lượt chạy nào: dựng lại bằng `build_key.py` sau khi sửa các bảng public
  (`eval/tables/build.py`). Hash các bảng của 21 dự án không đổi; chỉ `topics_sha256` đổi vì
  `eval/topics.json` đã được sửa. Hash mới của `answers.mvp.json`:
  `16afacff631985e2f5e0f827796498a8925ff9ca2c08b545af594f0f7245b9b4`.
- 2026-12-21, sau lần kiểm đầu vào thứ hai, chưa có lượt chạy nào: các bảng public được dựng lại
  (`eval/tables/build.py`). `bcw_diag`, `wine`, `adult`, `german`, `mushroom`, `auto_mpg`, `yacht`
  lấy tên cột từ trang UCI; `concrete` lấy tên từ bảng biến của trang UCI. `no_id_feature` nay
  trỏ cột `ID` (trước là `col0`). `table_sha256` của mỗi ca lấy từ `eval/tables/spec.json`
  (`tables.frozen()`), không còn từ `eval/topics.json`. Hash mới của `answers.mvp.json`:
  `32a6de2eab0c18fdb6c264000b8d602925ef79d70915596698c61991db399e58`; `gold/cases.json` không
  đổi: `3fe9f086d3cf11f1fe07cc7c82956f9c5ce1dc181c8423f3d3cebeb622becbe5`. `topics_sha256` sẽ đổi
  lần nữa khi `eval/topics.json` được dựng lại theo tên cột mới.
- 2026-12-21, chưa có lượt chạy nào: id đề đổi sang tên có nghĩa `<bảng>-<câu hỏi ngắn>`
  (`logos_eval.topics.id_of`; id cũ ở `eval/tables/topic-renames.json`). Khóa của mỗi ca là id
  mới. Năm dự án rời đi cùng bảng của chúng (bảng ra khỏi 45 bảng): I01 (`ecoli`), I18
  (`mammography`), R07, R08, R17 (`california`); còn 16 dự án, 177 mục. Mục `independent_unit`
  của I18 rời đi cùng dự án. Hash mới của `answers.mvp.json`:
  `d0d8bb071c9c11d3fc814b9143dd09e7773f07130f2e558c71b246f7bbf29778`; `gold/cases.json` không
  đổi.
- 2026-12-24, before any run of the question bench: the words of the key are English only. The
  topics' titles, designs and metrics are translated (`eval/topics.json`), and the Vietnamese
  alternatives left the word patterns. No `truth` computed from data changed. New hash of
  `answers.mvp.json`: `99a59a50364e9e9b22f6a6c7458289dd69a47f2107972c5caa1de03ba2a8fde5`; of
  `gold/cases.json`: `10c537ab440df80fda4d96840d50abc8340634cd7e53644cb31e4049a877bc47`.
