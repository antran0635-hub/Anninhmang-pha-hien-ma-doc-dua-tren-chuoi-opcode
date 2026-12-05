BỘ FILE KIỂM TRA – CHƯA PHẢI KẾT QUẢ ML BASELINE HOÀN CHỈNH
Nguồn: gitnhom.rar, fdroid_batch.
Train: 1 APK benign, nhãn 0. Validation và test: 0 APK.
X_train_ml.npz: TF-IDF bigram trong từng phương thức, 10481 đặc trưng, không nối qua ranh giới phương thức. Không chọn Chi-square do thiếu lớp malware. Thứ tự cột trong feature_names.json.
X_validation_ml.npz và X_test_ml.npz: ma trận không hàng, cùng số cột; y tương ứng rỗng đúng dữ liệu nguồn.
baseline_test.json chỉ ghi trạng thái bị chặn, không phải kết quả đánh giá; mọi chỉ số null.
Không dùng bộ này để so sánh ML/DL hoặc nộp như kết quả thực nghiệm. Không ghi đè bộ dữ liệu hoàn chỉnh của nhóm.
