# Báo cáo trích xuất Opcode

## Quy trình xử lý

Quy trình chỉ tìm APK trong `data/raw/malware/` và `data/raw/benign/`. Chương
trình tính mã băm cho từng tệp, kiểm tra cấu trúc ZIP và sự hiện diện của DEX,
sau đó dùng Androguard phân tích tĩnh các DEX. APK không được cài đặt hoặc thực
thi. Lỗi phân tích được ghi theo từng APK; lỗi của phương thức được giữ trong
`opcode_sequences_raw.jsonl`.

Mỗi bản ghi phương thức gốc bao gồm mã/tên/đường dẫn APK, SHA-256, nhãn, nguồn,
tên gói nếu có, tên/chỉ số DEX, lớp, phương thức, mô tả chữ ký, số lượng và
danh sách mnemonic theo đúng thứ tự, trạng thái trích xuất, cùng hai trường
`method_error` và `error`. Các phương thức luôn được giữ riêng, không ghép chuỗi
Opcode giữa chúng.

## Hai chế độ lọc

- **Giữ tất cả:** giữ mọi phương thức hợp lệ, không rỗng, không phụ thuộc độ dài.
- **Lọc theo độ dài tối thiểu:** chỉ giữ phương thức có ít nhất
  `MIN_OPCODE_LENGTH` Opcode. Ngưỡng mặc định là 15; chế độ mặc định là giữ tất
  cả.

Lọc chỉ quyết định dữ liệu đầu vào cho bước tạo đặc trưng, không xóa bản trích
xuất gốc. `filter_comparison.csv` so sánh số phương thức và Opcode của hai chế độ.
`data/processed/short_method_report.csv` ghi từng phương thức dưới ngưỡng bị loại
trong chế độ lọc, bao gồm APK chứa phương thức đó.

## Các tệp đầu ra

- `data/output/opcode_sequences_raw.jsonl`: toàn bộ bản ghi trích xuất phương thức.
- `data/output/opcode_sequences_all.jsonl`: phương thức hợp lệ, không rỗng, đã chuẩn hóa.
- `data/output/opcode_sequences_filtered.jsonl`: phương thức đạt ngưỡng cấu hình.
- `data/output/opcode_sequences.jsonl`: dữ liệu đang được chọn làm đầu vào.
- `data/output/extraction_report.csv`: trạng thái kiểm tra/trích xuất theo APK.
- `data/output/opcode_statistics*.csv`: số liệu Opcode và độ dài phương thức thực tế.
- `data/output/filter_comparison.csv`: so sánh chế độ giữ tất cả và chế độ lọc.
- `data/processed/cleaning_report.csv` và `short_method_report.csv`: bản ghi bị loại.

## Tình trạng dữ liệu hiện tại

Thư mục dự án hiện không có APK đầu vào. Vì vậy, số APK, lớp, phương thức và Opcode
hiện tại đều bằng 0; đây không phải kết quả trích xuất thực nghiệm. Dữ liệu giả
lập chỉ dùng kiểm tra logic tạm thời. Chưa xác minh Androguard trên APK
thật trong môi trường hiện tại; cần cài Androguard và cung cấp APK được phép
sử dụng.
