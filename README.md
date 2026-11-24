# Phát hiện mã độc Android dựa trên chuỗi Opcode

Bài tập lớn môn An ninh mạng - HAUI

**Phần thực hiện: Mô hình Machine Learning cổ điển (Baseline)**

**Mục lục**

1. [Giới thiệu](#1-giới-thiệu)
2. [Yêu cầu môi trường](#2-yêu-cầu-môi-trường)
3. [Cấu trúc thư mục](#3-cấu-trúc-thư-mục)
4. [Chuẩn bị dữ liệu](#4-chuẩn-bị-dữ-liệu)
5. [Đặc trưng sử dụng](#5-đặc-trưng-sử-dụng)
6. [Các mô hình Machine Learning](#6-các-mô-hình-machine-learning)
7. [Quy trình huấn luyện](#7-quy-trình-huấn-luyện)
8. [Các chỉ số đánh giá](#8-các-chỉ-số-đánh-giá)
9. [Chạy chương trình](#9-chạy-chương-trình)
10. [Kết quả thực nghiệm](#10-kết-quả-thực-nghiệm)
11. [Hạn chế và hướng phát triển](#11-hạn-chế-và-hướng-phát-triển)
12. [Báo cáo và tài liệu tham khảo](#12-báo-cáo-và-tài-liệu-tham-khảo)

## 1. Giới thiệu

Trong phần này, nhóm sử dụng các đặc trưng opcode đã được xử lý ở giai đoạn trước để phân loại ứng dụng Android thành hai lớp: lành tính và mã độc. Bốn thuật toán được sử dụng là Naive Bayes, Logistic Regression, Linear SVM và Random Forest. Linear SVM là mô hình baseline đề xuất ban đầu; mô hình tốt nhất sẽ được chọn dựa trên kết quả thực nghiệm.

## 2. Yêu cầu môi trường

- Python 3.10 trở lên (khuyến nghị).
- NumPy, Pandas, SciPy, scikit-learn và joblib.

```bash
pip install -r requirements.txt
```

## 3. Cấu trúc thư mục

```text
data/                           Hướng dẫn dữ liệu đầu vào
reports/                        Báo cáo nghiên cứu
  ML_BASELINE_REPORT.md         Nội dung báo cáo từ Word
src/
  __init__.py                   Khai báo package
  ml_baseline.py                Huấn luyện và đánh giá mô hình
tests/
  test_ml_baseline.py            Kiểm thử bằng dữ liệu giả lập
main.py                         Chương trình chính
train_baseline.py               Cách gọi khác của main.py
requirements.txt                Danh sách thư viện
.gitignore                      Các tệp không đưa lên GitHub
README.md                       Hướng dẫn sử dụng
GitHub_ML_Baseline/              Bản mã nguồn cũ để đối chiếu
```

## 4. Chuẩn bị dữ liệu

Sử dụng dữ liệu đầu ra từ [pipeline của nhóm](https://github.com/dotuananh0206-sudo/anninhmang). Đặt các tệp sau vào thư mục `data/output/ml/` hoặc chỉ định đường dẫn bằng tham số `--input-dir`.

| Tập dữ liệu | Ma trận đặc trưng | Nhãn |
| --- | --- | --- |
| Train | X_train_ml.npz | y_train_ml.npy |
| Validation | X_validation_ml.npz | y_validation_ml.npy |
| Test | X_test_ml.npz | y_test_ml.npy |

Nhãn 0 là benign, nhãn 1 là malware. Các tệp phải được tạo từ cùng một lần chạy pipeline và có cùng thứ tự đặc trưng. Kiểm tra manifest và nguồn gốc dữ liệu bằng pipeline nhóm trước khi sử dụng. Không đưa APK mã độc lên GitHub.

## 5. Đặc trưng sử dụng

Opcode được trích xuất theo từng phương thức trong DEX. N-gram biểu diễn các lệnh liên tiếp, không ghép qua ranh giới phương thức. TF-IDF chuyển các n-gram thành vector số. Bản triển khai hiện tại sử dụng ma trận TF-IDF đã qua lựa chọn đặc trưng Chi-square từ pipeline nhóm, không fit lại bộ biến đổi trên validation hoặc test.

## 6. Các mô hình Machine Learning

| Mô hình | Tham số chính | Đặc điểm |
| --- | --- | --- |
| Multinomial Naive Bayes | alpha=1.0 | Đơn giản, huấn luyện nhanh |
| Logistic Regression | max_iter=1000 | Phân loại tuyến tính |
| Linear SVM | C=1.0 | Phù hợp dữ liệu thưa, nhiều đặc trưng |
| Random Forest | n_estimators=200, min_samples_leaf=2 | Kết hợp nhiều cây quyết định |

## 7. Quy trình huấn luyện

1. Đọc dữ liệu train và validation.
2. Huấn luyện lần lượt bốn mô hình trên train.
3. So sánh F1-score trên validation; nếu bằng nhau xét Recall và Precision.
4. Huấn luyện lại mô hình được chọn trên train + validation, giữ nguyên bộ biến đổi đặc trưng.
5. Đánh giá trên test và lưu kết quả.

Báo cáo Word đề xuất chia 80/20 và kiểm định chéo 5 fold. Bản triển khai thống nhất theo config.py của nhóm: train/validation/test 70/15/15 (tỷ lệ mục tiêu), seed 42. Không thực hiện cross-validation trên ma trận đã fit trước.

## 8. Các chỉ số đánh giá

| Chỉ số | Ý nghĩa |
| --- | --- |
| Accuracy | Tỷ lệ dự đoán đúng |
| Precision | Tỷ lệ cảnh báo mã độc đúng |
| Recall | Tỷ lệ mã độc được phát hiện |
| F1-score | Cân bằng Precision và Recall |
| ROC-AUC | Khả năng phân biệt hai lớp |
| FPR | Tỷ lệ ứng dụng lành bị báo nhầm |

Ma trận nhầm lẫn gồm TP, TN, FP, FN. Trong bài toán này cần chú ý FN vì đây là số mẫu mã độc bị bỏ sót.

## 9. Chạy chương trình

Tại thư mục gốc:

```bash
python main.py
```

Nếu dữ liệu ở thư mục khác hoặc cần chạy lại:

```bash
python main.py --input-dir data/output/ml --output-dir data/output/baseline_run2
```

Kiểm thử:

```bash
python -m unittest discover -s tests
```

Đã chạy kiểm thử: 1 test thành công (0,429 giây, scikit-learn 1.8.0). Bốn mô hình đều chạy được trên dữ liệu giả lập. Kết quả không phản ánh độ chính xác trên APK thật.

## 10. Kết quả thực nghiệm

Sau khi chạy, chương trình tạo các tệp trong thư mục đầu ra:

- `baseline_validation.csv`: bảng so sánh bốn mô hình.
- `baseline_test.json`: chỉ số của mô hình được chọn trên test.
- `classification_report.txt`: báo cáo phân loại.
- `baseline_opcode_model.joblib`: mô hình đã huấn luyện (cần bộ biến đổi đặc trưng tương ứng).

| Mô hình | F1 validation | Thời gian huấn luyện |
| --- | --- | --- |
| Naive Bayes | Chưa đo | Chưa đo |
| Logistic Regression | Chưa đo | Chưa đo |
| Linear SVM | Chưa đo | Chưa đo |
| Random Forest | Chưa đo | Chưa đo |

Hiện chưa có kết quả trên dữ liệu APK thật. Các ma trận đầu ra được loại khỏi GitHub nhóm bằng .gitignore; cần nhận dữ liệu từ thành viên phụ trách. Xem bảng kiểm thử giả lập và phương pháp thống nhất trong [báo cáo](reports/ML_BASELINE_REPORT.md).

## 11. Hạn chế và hướng phát triển

Phân tích tĩnh không phản ánh đầy đủ hành vi lúc chạy. N-gram không nắm được quan hệ dài giữa các opcode. Cần kiểm tra mẫu trùng và các biến thể gần nhau giữa các tập dữ liệu. Kết quả baseline sẽ được dùng để so sánh với LSTM và Transformer trên cùng bộ dữ liệu.

## 12. Báo cáo và tài liệu tham khảo

- [Báo cáo nghiên cứu đầy đủ](reports/ML_BASELINE_REPORT.md)
- [Mã nguồn huấn luyện](src/ml_baseline.py)
- [N-gram Opcode Analysis for Android Malware Detection](https://arxiv.org/abs/1612.01445)
- [Android malware detection through opcode sequences using deep learning LSTM and GRU networks](https://doi.org/10.11591/ijeecs.v38.i2.pp1106-1114)
- [Tài liệu scikit-learn](https://scikit-learn.org/stable/)
