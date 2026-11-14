# Báo cáo rà soát dự án

## Phạm vi và căn cứ

Rà soát các module Python hiện có, `requirements.txt`, cấu hình, giao diện dòng
lệnh/luồng xử lý, bộ kiểm thử, README và các thư mục dữ liệu đầu vào/đầu ra của
dự án. APK được xem là dữ liệu không tin cậy và chỉ phân tích tĩnh.

Tài liệu tham khảo là *Android malware detection through opcode sequences
using deep learning LSTM and GRU networks*, DOI
[10.11591/ijeecs.v38.i2.pp1106-1114](https://doi.org/10.11591/ijeecs.v38.i2.pp1106-1114).
Tóm tắt được lập chỉ mục mô tả việc trích xuất Opcode bằng Androguard và các
mô hình mạng nơ-ron hồi tiếp. Kho mã này chỉ chuẩn bị dữ liệu, không triển khai
hoặc huấn luyện các mô hình phân loại đó.

## Chức năng hiện có được giữ lại

- Tính SHA-256, kiểm tra APK/ZIP, quét thư mục theo nhãn, phát hiện bản sao và
  xung đột nhãn.
- Duyệt tĩnh DEX/lớp/phương thức, trích xuất mnemonic, giữ ranh giới phương thức, chia
  tập ở cấp APK và thống kê Opcode.
- N-gram cho ML (N=1–4), TF-IDF và Chi-square chỉ học từ tập huấn luyện, ma trận thưa
  và nhãn được căn chỉnh.
- Từ vựng cho DL, PAD/UNK/METHOD_SEP, mã hóa độ dài cố định, cắt chuỗi,
  chia cửa sổ không chồng lấp và nhãn APK.
- Kiểm thử đơn vị dùng dữ liệu giả lập tạm; không dùng dữ liệu này để tuyên bố
  kết quả thực nghiệm.

## Các thiếu sót đã xử lý

- Lưu bản JSONL trích xuất gốc của mọi phương thức, kể cả phương thức rỗng hoặc lỗi; giữ
  cả trường `method_error` và trường tương thích `error`.
- Ghi mã APK, tên/chỉ số DEX, tên gói nếu Androguard cung cấp và định danh
  phương thức trong đầu ra trích xuất.
- Bổ sung hai chế độ: giữ mọi phương thức không rỗng hoặc đặt ngưỡng độ dài;
  ghi phương thức bị loại theo APK, thống kê Opcode trước/sau và CSV so sánh.
- Ghi cảnh báo tên gói xuất hiện ở nhiều tập dữ liệu và báo cáo chất lượng/
  rò rỉ dữ liệu ở dạng JSON.
- Gỡ giai đoạn đánh giá và mã huấn luyện Random Forest/SVM/XGBoost để tuân thủ
  phạm vi đã nêu của dự án.
- Bổ sung các tài liệu rà soát, trích xuất, tạo đặc trưng, chất lượng dữ
  liệu và bàn giao.

## Kết quả rà soát và giới hạn

- Thư mục dự án hiện không có APK. Báo cáo trích xuất và tệp chuỗi Opcode không có
  bản ghi; chưa thể xác minh chia tập hoặc ma trận ML/DL trên dữ liệu thật.
- Bộ kiểm thử tự động hiện có **17 kiểm thử đạt**.
- Môi trường Python 3.14 đang dùng không phân giải được `androguard`, dù thư
  viện đã được khai báo trong `requirements.txt`. Kiểm thử đơn vị có thể kiểm tra
  luồng trích xuất bằng bộ phân tích giả lập được truyền vào; việc phân tích APK thật
  vẫn chưa được xác minh cho tới khi có thư viện và APK được cấp phép.
- Tên gói chỉ được ghi nếu đối tượng APK của Androguard cung cấp
  `get_package()`. Chưa suy luận quan hệ phiên bản/gia đình ứng dụng.
- Bộ dữ liệu nhỏ hoặc mất cân bằng có thể không có đủ mẫu ở mọi tập/lớp.
  Quy trình ghi số liệu thực tế; các bước tạo đặc trưng phía sau báo lỗi đầu vào thay
  vì tự tạo dữ liệu.
- Trang bài báo tham khảo không truy cập được trong lần rà soát; DOI và tóm
  tắt được đối chiếu qua Crossref. Ngưỡng 15 Opcode do yêu cầu đề bài nêu có
  thể cấu hình; báo cáo không khẳng định ngưỡng này luôn tốt hơn.

## Các phần chủ động không thay đổi

Giữ nguyên chuẩn hóa mnemonic, tạo N-gram riêng trong từng phương thức, ranh giới
học từ tập huấn luyện và mã token/cửa sổ cho DL. Không cài đặt/chạy APK, không tự tìm
hoặc tải mẫu APK bên ngoài và không huấn luyện mô hình phân loại.
