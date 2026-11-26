# Báo cáo tạo đặc trưng

## Bàn giao nhánh học máy (ML)

Mỗi APK tương ứng một tài liệu/một hàng. N-gram được tạo riêng trong từng
phương thức rồi tổng hợp ở cấp APK. Bộ phân tích tùy chỉnh bảo toàn các ký tự
mnemonic như `/` và `-`; không tạo N-gram bắc qua ranh giới phương thức.

Từ vựng và trọng số IDF của TF-IDF chỉ được học từ tập huấn luyện. Chi-square
cũng chỉ được học từ ma trận và nhãn của tập này. Tập xác thực và tập kiểm thử
được biến đổi bằng các đối tượng đã học từ tập huấn luyện. Đầu ra gồm ba ma trận CSR `.npz`, các nhãn
`.npy` kiểu số nguyên được căn chỉnh, vectorizer, selector, cấu hình đặc trưng
và thống kê đặc trưng.

## Bàn giao nhánh học sâu (DL)

Từ vựng chỉ được xây dựng từ tập huấn luyện. PAD có ID 0, UNK có ID 1,
METHOD_SEP có ID 2. Opcode chỉ xuất hiện trong tập xác thực/kiểm thử được ánh xạ
sang UNK. Các phương thức được ghép bằng METHOD_SEP trước khi đệm, cắt chuỗi
hoặc chia cửa sổ không chồng lấp. Tập dữ liệu được gán cho APK trước khi tạo
cửa sổ; mỗi cửa sổ giữ nhãn và mã băm APK trong `window_metadata.csv`.

Độ dài tối đa được cấu hình rõ ràng hoặc chọn theo phân vị chiều dài chuỗi
huấn luyện. Phần đệm được thêm ở cuối; khi cắt chuỗi có thể giữ phần đầu hoặc
phần cuối. Thống kê mỗi tập gồm số lượng PAD/UNK, chiều dài chuỗi, số APK/mẫu/
cửa sổ, số chuỗi bị cắt và kích thước từ vựng.

## Kiểm chứng và giới hạn

Kiểm thử đơn vị dùng dữ liệu giả lập tạm để kiểm tra token, ranh giới phương
thức, việc học chỉ từ tập huấn luyện, căn chỉnh ma trận/nhãn, tách biệt từ vựng,
UNK/PAD, cắt chuỗi và siêu dữ liệu cửa sổ. Các kiểm tra này xác nhận luồng mã,
không chứng minh chất lượng mô hình hoặc hành vi trên APK thật. Dự án chỉ tạo
đặc trưng, không huấn luyện mô hình phân loại ML hay DL.

Hiện không có APK thật; chưa tạo ma trận đặc trưng hoặc từ vựng từ dữ liệu
thực để bàn giao cho nghiên cứu.
