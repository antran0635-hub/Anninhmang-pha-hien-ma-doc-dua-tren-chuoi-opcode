# Android Malware Detection bằng Deep Learning trên chuỗi Dalvik Opcode

**Bài tập lớn An ninh mạng – HAUI | Phần thực hiện: Deep Learning (BiLSTM và Transformer)**

## 1. Giới thiệu

Module này phân loại ứng dụng Android (APK) thành hai lớp: benign (0) và malware (1), dựa trên chuỗi Dalvik Opcode đã được pipeline chung của nhóm trích xuất và mã hóa.

Phần Deep Learning tập trung xây dựng, huấn luyện và đánh giá hai mô hình BiLSTM và Transformer. Module sử dụng dữ liệu đã được chuẩn bị từ pipeline chung, không trích xuất APK, không tạo lại vocabulary và không chia lại dữ liệu.

## 2. Môi trường

- Python 3.10 trở lên.
- PyTorch.
- NumPy, Pandas.
- scikit-learn.
- Matplotlib.
- pytest.

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

Chương trình có thể chạy trên CPU, GPU hoặc Google Colab.

## 3. Cấu trúc thư mục

```text
Android-Malware-DL-Baseline/
│
├── README.md
├── requirements.txt
├── main.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── lstm_model.py
│   ├── transformer_model.py
│   ├── train.py
│   └── evaluate.py
│
├── notebooks/
│
├── tests/
│   └── test_models.py
│
├── data/
│   └── README.md
│
├── models/
│
└── results/
    └── figures/
```

## 4. Dữ liệu đầu vào

Dữ liệu được lấy từ pipeline chung của nhóm tại thư mục `data/output/dl/`.

Các tệp cần thiết:

| Tệp | Chức năng |
|---|---|
| X_train_dl.npy | Dữ liệu huấn luyện |
| y_train_dl.npy | Nhãn huấn luyện |
| X_validation_dl.npy | Dữ liệu kiểm định |
| y_validation_dl.npy | Nhãn kiểm định |
| X_test_dl.npy | Dữ liệu kiểm tra |
| y_test_dl.npy | Nhãn kiểm tra |
| vocabulary.json | Từ điển Opcode |
| sequence_config.json | Cấu hình chuỗi |

Quy ước nhãn:

- 0: Benign (ứng dụng lành tính).
- 1: Malware (ứng dụng độc hại).

Quy ước mã hóa Opcode:

| Token | ID |
|---|---:|
| PAD | 0 |
| UNK | 1 |
| METHOD_SEP | 2 |
| Opcode khác | Từ 3 trở đi |

Vocabulary được xây dựng từ tập Train. Các tập dữ liệu đã được chia sẵn nên module không thực hiện chia lại dữ liệu.

**Lưu ý:** Không sử dụng dữ liệu giả để báo cáo kết quả thực nghiệm và không tải APK hoặc dữ liệu bị hạn chế quyền truy cập lên GitHub công khai.

Nếu pipeline bật windowing, mỗi mẫu có thể đại diện cho một cửa sổ Opcode thay vì một APK hoàn chỉnh. Khi đó cần tổng hợp dự đoán theo APK gốc bằng `window_metadata.csv` trước khi báo cáo chỉ số cấp APK.

## 5. Xây dựng mô hình

### 5.1. BiLSTM

Mô hình BiLSTM được sử dụng để học các mối quan hệ tuần tự trong chuỗi Dalvik Opcode theo cả chiều xuôi và chiều ngược.

Kiến trúc:

```text
Input Opcode Sequence
        |
    Embedding
        |
 Bidirectional LSTM
        |
     Dropout
        |
 Fully Connected
        |
   Classification
```

Cấu hình mặc định:

- Embedding dimension: 128.
- Hidden dimension: 128.
- Số lớp LSTM: 2.
- Bidirectional: True.
- Dropout: 0.3.

### 5.2. Transformer Encoder

Transformer sử dụng cơ chế Self-Attention để học mối quan hệ giữa các Opcode trong chuỗi, kể cả những phần tử ở xa nhau.

Kiến trúc:

```text
Input Opcode Sequence
        |
    Embedding
        |
 Positional Encoding
        |
 Transformer Encoder
        |
 Masked Mean Pooling
        |
 Fully Connected
        |
   Classification
```

Cấu hình mặc định:

- Embedding dimension: 128.
- Số lớp Encoder: 2.
- Attention heads: 4.
- Feed Forward dimension: 256.
- Dropout: 0.1.

Các cấu hình trên là giá trị khởi đầu để thực nghiệm, chưa khẳng định là cấu hình tối ưu.

## 6. Quy trình huấn luyện

Hai mô hình được huấn luyện độc lập trên cùng bộ dữ liệu Train và sử dụng Validation để theo dõi hiệu quả.

Cấu hình huấn luyện mặc định:

| Tham số | Giá trị |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | BCEWithLogitsLoss |
| Batch size | 64 |
| Epoch tối đa | 15 |
| Early Stopping | Có |
| Patience | 4 |
| Random seed | 42 |

Checkpoint tốt nhất được lựa chọn dựa trên F1-score của tập Validation. Tập Test chỉ được sử dụng để đánh giá cuối cùng sau khi hoàn tất lựa chọn mô hình.

## 7. Các chỉ số đánh giá

Sử dụng các chỉ số:

- **Accuracy:** Tỷ lệ dự đoán chính xác trên tổng số mẫu.
- **Precision:** Tỷ lệ mẫu malware được dự đoán đúng trong số các mẫu được dự đoán là malware.
- **Recall:** Tỷ lệ malware thực tế được mô hình phát hiện.
- **F1-score:** Trung bình điều hòa của Precision và Recall.
- **Confusion Matrix:** Ma trận thể hiện số lượng dự đoán đúng và sai.
- **Training Time:** Thời gian huấn luyện.
- **Inference Time:** Thời gian suy luận.

Trong bài toán phát hiện mã độc, cần phân tích Recall và F1-score cùng Accuracy để đánh giá khả năng phát hiện malware.

## 8. Cài đặt và chạy chương trình

### Bước 1. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Bước 2. Chuẩn bị dữ liệu

Đặt các tệp NPY và JSON cần thiết vào:

```text
data/output/dl/
```

### Bước 3. Huấn luyện và đánh giá

Chạy cả hai mô hình:

```bash
python main.py --input-dir data/output/dl
```

Có thể tùy chỉnh tham số:

```bash
python main.py --input-dir data/output/dl --epochs 20 --batch-size 32 --learning-rate 0.0005
```

### Bước 4. Kiểm thử

```bash
pytest -q
```

## 9. Kết quả thực nghiệm

Sau khi chương trình chạy thành công, các kết quả được lưu trong thư mục `results/`, bao gồm:

- `model_comparison.csv`: Bảng so sánh các mô hình.
- `training_history.json`: Lịch sử huấn luyện.
- `test_metrics.json`: Các chỉ số đánh giá trên tập Test.
- `figures/`: Các biểu đồ và Confusion Matrix.

Bảng kết quả thực nghiệm:

| Mô hình | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| BiLSTM | Chưa chạy | Chưa chạy | Chưa chạy | Chưa chạy |
| Transformer | Chưa chạy | Chưa chạy | Chưa chạy | Chưa chạy |

Các chỉ số sẽ được cập nhật sau khi chạy thực nghiệm trên dữ liệu thực tế của nhóm.

## 10. Hạn chế và hướng phát triển

- Kết quả phụ thuộc vào chất lượng nhãn và tính đại diện của tập dữ liệu.
- Việc cắt chuỗi Opcode có thể làm mất một phần thông tin.
- Transformer có thể yêu cầu nhiều bộ nhớ và tài nguyên tính toán khi xử lý chuỗi dài.
- Khi sử dụng windowing, cần tổng hợp dự đoán theo APK để đánh giá ở cấp ứng dụng.

Hướng phát triển:
- Tối ưu siêu tham số.
- Thử nghiệm các phương pháp xử lý mất cân bằng dữ liệu.
- So sánh thêm các kiến trúc Deep Learning.
- Phân tích lỗi dự đoán và khả năng tổng quát hóa của mô hình.

## 11. Tài liệu tham khảo

1. Repository pipeline dữ liệu của nhóm: https://github.com/dotuananh0206-sudo/anninhmang
2. PyTorch Documentation: https://pytorch.org/docs/stable/index.html
3. scikit-learn Documentation: https://scikit-learn.org/stable/modules/model_evaluation.html

---

**Project:** Android Malware Detection using Deep Learning  
**Models:** BiLSTM and Transformer Encoder  
**Input:** Dalvik Opcode Sequences  
**Output:** Benign / Malware Classification
