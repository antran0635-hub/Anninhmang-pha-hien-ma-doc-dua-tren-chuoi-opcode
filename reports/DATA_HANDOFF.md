# Hướng dẫn bàn giao dữ liệu

## Các bước trước khi bàn giao

1. Đặt APK có quyền sử dụng vào `data/raw/benign/` và
   `data/raw/malware/`. Không thực thi APK.
2. Có thể tạo `data/raw/metadata.csv` với hai cột `apk_path,source`; đường dẫn
   cần trỏ tới file APK. Ghi chính xác nguồn và thông tin giấy phép.
3. Cài các thư viện trong `requirements.txt`, sau đó chạy kiểm thử:

   ```powershell
   python -m pip install -r requirements.txt
   python -m unittest discover -s tests -v
   ```

4. Chọn giữ tất cả phương thức không rỗng (mặc định) hoặc lọc theo độ dài tối thiểu.
   Ngưỡng cấu hình trong `config.py` là `MIN_OPCODE_LENGTH`, mặc định bằng 15:

   ```powershell
   python main.py --stage extract --keep-all-methods
   python main.py --stage extract --filter-short-methods --min-opcode-length 15
   ```

5. Kiểm tra báo cáo trích xuất, so sánh lọc, cảnh báo tên gói và chất lượng dữ
   liệu. Chỉ chạy bước tạo đặc trưng khi có phương thức hợp lệ và đủ ba danh sách
   chia tập:

   ```powershell
   python main.py --stage ml --n 2 --k 1000
   python main.py --stage dl --windowing
   ```

## Các tệp ML

Trong `data/output/ml/`, bàn giao `X_train_ml.npz`,
`X_validation_ml.npz`, `X_test_ml.npz`, các nhãn `y_*_ml.npy` tương ứng,
`tfidf_vectorizer.pkl`, `selected_features.pkl` và `feature_config.json`.
Dùng SciPy `sparse.load_npz` để đọc ma trận và NumPy
`load(..., allow_pickle=False)` để đọc nhãn. Giữ bộ vector hóa/bộ chọn đặc trưng và thứ tự
đặc trưng cùng các ma trận. Chỉ nạp tệp pickle từ nguồn bàn giao đáng tin cậy.

## Các tệp DL

Trong `data/output/dl/`, bàn giao `X_train_dl.npy`,
`X_validation_dl.npy`, `X_test_dl.npy`, các nhãn `y_*_dl.npy` tương ứng,
`vocabulary.json` và `sequence_config.json`. Nếu bật windowing, bàn giao thêm
`window_metadata.csv` để người nhận ánh xạ cửa sổ về mã băm APK và tổng hợp kết
quả ở cấp APK.

## Nguồn gốc và khả năng tái lập

Kèm danh sách chia tập, `extraction_report.csv`,
`data_quality_report.json`, `filter_comparison.csv`, các tệp thống kê/cấu hình
cần thiết, giấy phép nguồn dữ liệu và phiên bản mã đã dùng. Không bàn giao APK nếu
giấy phép không cho phép phân phối lại. Dữ liệu giả lập và kết quả kiểm thử không phải
kết quả thực nghiệm. Kho mã này không huấn luyện mô hình phân loại.
