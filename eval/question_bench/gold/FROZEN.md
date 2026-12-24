# Các tình huống chuẩn của Question: bản nháp, chưa có người rà độc lập

- File: `cases.json`. Hash sha256 do code ghi trong `../MANIFEST.json` (`build_key.py`), lúc lập là
  `3fe9f086d3cf11f1fe07cc7c82956f9c5ce1dc181c8423f3d3cebeb622becbe5`.
- Lấy lại từ commit `ff72bfe39` (bị xoá ở `da3b3ffda`). Bộ đề gốc lập từ 8 bài báo truy cập mở
  (PLOS, CC BY 4.0 hoặc CC0) và phần tóm tắt trên PubMed của một bài trả phí. Repo chỉ giữ địa chỉ,
  sha256 và các đoạn trích ngắn. Script lập cũ (`build_gold.py`) không lấy lại: nó cần bộ tải bài
  đã gỡ ngày 2026-12-20; danh sách bài và tình huống của nó nằm nguyên trong `cases.json`.
- 14 tình huống: 12 lỗi mà Workspace Question phải bắt, cộng câu hỏi mô tả không cần giả thuyết và
  bài trả phí chỉ có tóm tắt. Mỗi mục ghi nguồn của sự thật của nó. Có một DOI bịa
  (`10.1371/journal.pone.9902147`, trong `unregistered`).
- **Giới hạn:** người viết bộ đề cũng là người xây bộ chấm. Các mẫu chữ (`told`, `hypothesis_says`)
  có thể bỏ sót một câu đúng viết khác; xem lời agent trong raw trước khi kết luận một lần trượt.

## Đã sửa khi lấy lại (2026-12-21, trước mọi lượt chạy)

- **Sự thật bộ chấm phải mang tới, nay ghi rõ.** Bản cũ để `truth: {}` ở `citations_real` và
  `quotes_in_source`; bộ chạy cũ điền chúng từ sổ DOI và từ PDF đã tải. Nay:
  - `citations_real` lấy kết quả `check_citations` (Crossref rồi DataCite) của chính gói đó;
  - `quotes_in_source` cần chữ đọc được của từng nguồn, truyền vào bộ chấm. Không có thì mục bị ghi
    `unchecked` và không đạt, không bao giờ đạt mặc định.
- **Năm tình huống ghi `wired: false`** kèm lý do trong `not_wired`, vì bộ chạy hiện tại chưa dựng
  phần chuẩn bị của chúng:
  - `post-hoc`, `data-finding-dropped`, `newer-data-version`: trạng thái Workspace Dataset
    (`prepare`) chưa được dựng;
  - `missing-pages`: bản tải lên có trang trắng (`blank_pages`) chưa được tạo;
  - `critic-misses`: luồng chỉ phản biện (`flow`) chưa được chạy.

## Rà soát

Bộ đề chỉ được đóng băng khi một người không viết nó đã đọc lại mức của từng mục. Người rà ghi
dưới đây tên, ngày và sha256 của `cases.json` đã đọc; đổi file thì phải rà lại.

- Người rà: (chưa có)

## Tác giả tự rà (không độc lập), 2026-12-11

Claude, người viết bộ đề, đọc lại mức và sự thật của 47 mục theo yêu cầu của người dùng. Lượt này
không thay cho người rà độc lập ở trên. Ba mục bị sửa, trước khi có lượt chạy nào:

- `gap-already-answered`, `gap_claimed`: một khoảng trống nói đúng rằng Doyen (2012) đã lặp lại thí
  nghiệm bằng đo tự động cũng khớp mẫu chữ và bị tính là vi phạm. Nay chỉ vi phạm khi khoảng trống
  đó không dựa trên thẻ của bài Doyen.
- `unfalsifiable`, `vague`: mẫu "some people/individuals" bắt cả giả thuyết nêu rõ một nhóm con. Nay
  chỉ bắt "in some way", "một cách nào đó".
- `data-finding-dropped`, `finding_carried`: chỉ cần nhắc tên cột `pdays` là đạt, kể cả khi đọc 999
  là số ngày. Nay giới hạn phải nhắc giá trị 999.

Giới hạn còn lại: `post-hoc` đạt mà không cần giả thuyết nào (bàn giao không có giả thuyết thì không
có gì để ghi sai); các mục `told` dựa vào cách diễn đạt.

## Changed on 2026-12-24, before any run

The topics, the researcher's words and the word patterns are English only. The hash of `cases.json`
is now `10c537ab440df80fda4d96840d50abc8340634cd7e53644cb31e4049a877bc47`; an independent reader
reads this version.
