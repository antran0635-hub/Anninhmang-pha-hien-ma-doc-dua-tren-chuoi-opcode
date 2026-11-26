# 15. Mô hình Machine Learning cổ điển – Baseline

Xem [báo cáo đầy đủ](reports/ML_BASELINE_REPORT.md).

## Chuẩn bị và chạy

Chạy tại thư mục gốc repository, sau khi chuẩn bị APK hợp pháp và xác minh đầu ra ML của pipeline hiện có. Không cài đặt/chạy APK và không đưa APK mã độc lên GitHub.

```powershell
python -m pip install -r requirements.txt
python -m pip install joblib
python main.py --stage extract
python main.py --stage ml --n 2 --min-df 2 --max-features 20000 --k 1000
python train_baseline.py
```

Nếu đã có đầu ra hợp lệ thì bỏ qua hai lệnh main.py. Chương trình đọc X_train_ml.npz, X_validation_ml.npz, X_test_ml.npz và y tương ứng. Cần bảo đảm artifact_manifest.json hợp lệ theo pipeline gốc; module mới chỉ kiểm tra hình dạng, nhãn và giá trị ma trận, không xác minh hash provenance. Không dùng ma trận của phiên chạy khác nhau.

## Phương pháp

MNB, Logistic Regression, Linear SVM và Random Forest dùng cùng đặc trưng hiện có. Chọn theo F1 validation (ưu tiên recall, precision khi hòa), fit lại classifier trên train + validation, giữ nguyên vectorizer/selector đã fit trên train, đánh giá test cuối cùng. Không chia lại dữ liệu. Khác báo cáo Word (80/20 và 5-fold CV); tránh CV trên ma trận TF-IDF/Chi-square đã fit toàn train. N-gram n=2 của dự án không mặc nhiên tương đương unigram + bigram trong Word. Muốn tái lập thiết kế Word phải xây dựng pipeline CV từ opcode thô, fit vectorizer/selector trong từng fold.

## Đầu ra

- `data/output/baseline/baseline_validation.csv`: so sánh 4 mô hình.
- `data/output/baseline/baseline_test.json`: chỉ số mô hình được chọn.
- `data/output/baseline/classification_report.txt`: báo cáo từng lớp.
- `data/output/baseline/baseline_opcode_model.joblib`: classifier (nhận vector đặc trưng, cần giữ vectorizer/selector tương ứng; chỉ tải file đáng tin).

Không có số liệu thực nghiệm nếu chưa có dữ liệu thật. Chọn `--output-dir data/output/baseline_run2` khi chạy lại. Không commit dữ liệu, ma trận hay model nếu chưa kiểm tra quyền chia sẻ.

## Kiểm thử

```powershell
python -m unittest discover -s tests -p test_ml_baseline.py
```

Kiểm thử sử dụng dữ liệu giả lập, không đại diện độ chính xác trên APK thật.
