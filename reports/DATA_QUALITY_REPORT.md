# Báo cáo chất lượng dữ liệu

## Dữ liệu quan sát được hiện tại

Thư mục đầu vào của dự án không có file `.apk`. Tệp
`data/output/extraction_report.csv` hiện chỉ có dòng tiêu đề và
`opcode_sequences.jsonl` đang rỗng. Báo cáo trích xuất gần nhất ghi nhận 0 APK,
0 phương thức và 0 Opcode. Đây là số liệu quan sát khi đầu vào rỗng, không phải kết
quả phát hiện mã độc thực nghiệm.

| Chỉ số | Giá trị quan sát |
|---|---:|
| Số APK phát hiện | 0 |
| APK lành tính / mã độc | 0 / 0 |
| APK không hợp lệ / thiếu DEX | 0 / 0 |
| APK trích xuất hợp lệ | 0 |
| Phương thức / lỗi phương thức | 0 / 0 |
| Lượt Opcode / mnemonic duy nhất | 0 / 0 |
| Ma trận nghiên cứu ML/DL | Chưa tạo |

## Các kiểm tra chất lượng trong quy trình xử lý

- Tính toàn vẹn ZIP, sự hiện diện DEX, SHA-256, APK lỗi, hash trùng và xung
  đột nhãn.
- Danh sách chia tập ở cấp APK và kiểm tra mã băm SHA-256 trùng giữa tập huấn
  luyện, tập xác thực và tập kiểm thử.
- Số mẫu lành tính/mã độc của từng tập và cảnh báo tên gói trùng giữa các tập
  nếu có siêu dữ liệu.
- TF-IDF/Chi-square cho ML chỉ học từ tập huấn luyện; từ vựng cho DL cũng chỉ
  lấy từ tập này.
- Lỗi phương thức và phương thức ngắn bị loại được ghi nhận, không xóa bản trích
  xuất gốc.

`data/processed/data_quality_report.json` ghi số lượng APK theo từng tập, mã băm
bị trùng, tên gói trùng, trạng thái trích xuất và cấu hình các bước học đọc từ
các tệp đặc trưng đã tạo. Không tự điền giá trị ước lượng khi dữ liệu thiếu.
Nếu chưa có đầu ra đặc trưng, trạng thái kiểm tra rò rỉ là
`not_run_no_feature_outputs`; điều này không được xem là kết quả kiểm tra đạt.

Bộ kiểm thử tự động hiện có 17 kiểm thử đạt. Dữ liệu giả lập chỉ dùng để kiểm
tra logic, không phải APK hay thống kê thực nghiệm.

## Giới hạn kiểm chứng

Môi trường Python 3.14 hiện không nạp được Androguard. Dữ liệu giả lập dùng bộ
phân tích thay thế nên không thay thế kiểm thử APK thật. Việc phân tích APK
thật, cân bằng bộ dữ liệu, trùng lặp cùng ứng dụng, so sánh lọc trên dữ liệu
thực và thống kê đặc trưng ML/DL chỉ có thể xác minh khi có dữ liệu được cấp
phép cùng các thư viện đã khai báo.
