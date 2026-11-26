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

### 1.1. Lý do chọn phương pháp

Ứng dụng Android thường được phân phối dưới dạng APK. Trong đó, các tệp DEX chứa bytecode của chương trình. Tài liệu Android Open Source Project [1] mô tả cấu trúc DEX và tập lệnh Dalvik; đây là cơ sở để nhóm đọc các lệnh mà không cần cài đặt ứng dụng. Phân tích tĩnh phù hợp với giai đoạn sàng lọc vì có thể xử lý nhiều tệp theo cùng một quy trình. Tuy nhiên, một chuỗi lệnh chỉ phản ánh phần mã quan sát được chứ không khẳng định ứng dụng có thực hiện hành vi độc hại hay không.

Bài toán đặt ra là phân loại nhị phân: với mỗi APK, dự đoán nhãn 0 (benign) hoặc 1 (malware). Khác với cách tìm một chuỗi lệnh cố định, ML học từ nhiều mẫu đã gán nhãn. Nhóm cần kiểm tra xem thông tin về tần suất và thứ tự gần nhau của các opcode có đủ để phân biệt hai lớp hay không.

### 1.2. Tổng quan nghiên cứu

| Nghiên cứu | Nội dung liên quan | Áp dụng vào đề tài |
| --- | --- | --- |
| Kang và cộng sự (2016) [2] | Biểu diễn mã Android bằng opcode n-gram | Xây dựng đặc trưng cho ML cổ điển |
| Lakshmanarao và cộng sự (2025) [3] | Khai thác chuỗi opcode bằng các mạng hồi tiếp | Làm cơ sở đối chiếu với học sâu |
| Pendlebury và cộng sự (2019) [4] | Phân tích sai lệch do cách tổ chức dữ liệu đánh giá | Kiểm soát tập train và test |

Phần của nhóm không tái lập nguyên xi các công trình này. Nhóm xây dựng một đường chuẩn trên dữ liệu chung để so sánh với các mô hình học sâu. Các số liệu đã công bố trong bài báo không được dùng thay cho kết quả của nhóm.

## 2. Yêu cầu môi trường

- Python 3.10 trở lên (khuyến nghị).
- NumPy, Pandas, SciPy, scikit-learn và joblib.

```bash
pip install -r requirements.txt
```

### 2.1. Vai trò của các thư viện

| Thư viện | Công việc |
| --- | --- |
| NumPy | Đọc mảng nhãn, nối các tập nhãn |
| Pandas | Tạo bảng so sánh và ghi CSV |
| SciPy | Đọc ma trận thưa NPZ và ghép các ma trận theo hàng |
| scikit-learn | Huấn luyện mô hình và tính chỉ số phân loại |
| joblib | Lưu classifier sau huấn luyện |
| unittest | Kiểm tra chức năng trên dữ liệu nhỏ |

Có thể thực hành trên VS Code hoặc Google Colab. Khi chạy trong Colab cần tải thư mục mã nguồn và dữ liệu đặc trưng lên môi trường làm việc. Nên ghi lại phiên bản Python và thư viện bằng các lệnh sau để thuận tiện tái lập:

```bash
python --version
python -m pip freeze
```

Androguard được sử dụng ở giai đoạn phân tích APK của nhóm [5], không phải thư viện bắt buộc của module baseline khi đầu vào đã là ma trận số.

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

### 3.1. Mối liên hệ giữa các module

`main.py` tiếp nhận đường dẫn dữ liệu và gọi hàm `run()` trong `src/ml_baseline.py`. Hàm này đọc các tập dữ liệu, tạo mô hình, huấn luyện và xuất kết quả. `train_baseline.py` là một cách gọi tương thích, không xây dựng thêm mô hình khác. Các hàm được tách riêng để khi cần đổi tham số hoặc kiểm tra một bước, không phải sửa toàn bộ chương trình.

Thư mục `data/output/ml/` do người dùng cung cấp; thư mục `data/output/baseline/` chỉ xuất hiện khi chạy thành công. Hai thư mục này không phải dữ liệu có sẵn trong repository. Báo cáo nghiên cứu được lưu riêng tại `reports/`, tránh đưa toàn bộ code và tài liệu dài vào README.

## 4. Chuẩn bị dữ liệu

Sử dụng dữ liệu đầu ra từ [pipeline của nhóm](https://github.com/dotuananh0206-sudo/anninhmang). Đặt các tệp sau vào thư mục `data/output/ml/` hoặc chỉ định đường dẫn bằng tham số `--input-dir`.

| Tập dữ liệu | Ma trận đặc trưng | Nhãn |
| --- | --- | --- |
| Train | X_train_ml.npz | y_train_ml.npy |
| Validation | X_validation_ml.npz | y_validation_ml.npy |
| Test | X_test_ml.npz | y_test_ml.npy |

Nhãn 0 là benign, nhãn 1 là malware. Các tệp phải được tạo từ cùng một lần chạy pipeline và có cùng thứ tự đặc trưng. Kiểm tra manifest và nguồn gốc dữ liệu bằng pipeline nhóm trước khi sử dụng. Không đưa APK mã độc lên GitHub.

### 4.1. Kiểm tra dữ liệu trước huấn luyện

Một hàng của ma trận tương ứng với một APK, một cột tương ứng với một đặc trưng được lựa chọn. Nếu ma trận train có kích thước m × d thì m là số ứng dụng huấn luyện và d là số đặc trưng. Mảng nhãn phải có đúng m phần tử. Ba tập cần có cùng d và cùng ý nghĩa từng cột; chỉ kiểm tra số cột bằng nhau chưa đủ để xác nhận chúng tương thích.

Cần đối chiếu SHA-256 và thông tin package ở bước chia dữ liệu. Nếu nhiều phiên bản gần giống nhau xuất hiện ở cả train và test, mô hình có thể đạt điểm cao do nhận ra những mẫu đã gặp. Manifest và feature_config.json của pipeline là tài liệu cần giữ lại để xác nhận các ma trận thuộc cùng phiên chạy.

### 4.2. Phân chia dữ liệu

| Tập | Tỷ lệ mục tiêu | Vai trò |
| --- | ---: | --- |
| Train | 70% | Học đặc trưng và tham số mô hình |
| Validation | 15% | So sánh, chọn mô hình |
| Test | 15% | Đánh giá sau cùng |

Seed được cấu hình là 42 trong dự án nhóm. Ví dụ nếu có 2.000 APK và chia đúng tỷ lệ thì sẽ có 1.400/300/300 mẫu. Đây chỉ là ví dụ minh họa; cách chia theo nhóm có thể làm số lượng thực tế khác tỷ lệ mục tiêu. Không chia lại sáu file đã được chuẩn bị.

Việc thu thập APK và xác định nhãn phải tuân thủ quyền sử dụng dữ liệu. Chỉ phân tích trong môi trường phù hợp, không chạy hoặc công khai mẫu mã độc.

## 5. Đặc trưng sử dụng

Opcode được trích xuất theo từng phương thức trong DEX. N-gram biểu diễn các lệnh liên tiếp, không ghép qua ranh giới phương thức. TF-IDF chuyển các n-gram thành vector số. Bản triển khai hiện tại sử dụng ma trận TF-IDF đã qua lựa chọn đặc trưng Chi-square từ pipeline nhóm, không fit lại bộ biến đổi trên validation hoặc test.

### 5.1. Opcode và N-gram

Một chỉ thị có tên lệnh và có thể có toán hạng. Nhóm quan tâm đến tên lệnh (mnemonic), chẳng hạn const/4, move-result, if-eqz hoặc return-void. Ví dụ chuỗi minh họa:

```text
const/4 → invoke-virtual → move-result → return-void
```

| Kiểu | Đặc trưng minh họa |
| --- | --- |
| Unigram | const/4; invoke-virtual; move-result; return-void |
| Bigram | const/4 → invoke-virtual; invoke-virtual → move-result; move-result → return-void |
| Trigram | const/4 → invoke-virtual → move-result; invoke-virtual → move-result → return-void |

N-gram dài hơn lưu được nhiều thông tin cục bộ hơn nhưng cũng làm tăng số đặc trưng. Không nối lệnh cuối của phương thức trước với lệnh đầu phương thức sau. Cấu hình n thực tế lấy từ feature_config.json, không mặc định bigram bao gồm unigram.

### 5.2. TF-IDF

TF là số lần đặc trưng xuất hiện trong một APK. IDF giảm ảnh hưởng của đặc trưng có mặt trong nhiều APK. Với biến thể làm trơn, công thức thường dùng là:

$$IDF(t)=\ln\left(\frac{1+N}{1+DF(t)}\right)+1$$

$$TFIDF(t,d)=TF(t,d)\times IDF(t)$$

Ví dụ giả sử N = 4, một đặc trưng có DF = 1, IDF = ln(5/2) + 1 ≈ 1,916; đặc trưng có mặt trong cả 4 mẫu có IDF = 1. Đây là ví dụ số học trước chuẩn hóa, không phải thống kê dữ liệu nhóm. Theo tài liệu scikit-learn [6], phép biến đổi còn có thể dùng TF dưới tuyến tính và chuẩn hóa L2 tùy tham số.

### 5.3. Lựa chọn đặc trưng Chi-square

Số lượng opcode n-gram có thể rất lớn, nên pipeline nhóm sử dụng Chi-square để xếp hạng đặc trưng không âm theo mối liên hệ với nhãn. Chọn k đặc trưng có điểm cao giúp giảm số chiều. Giá trị k thực tế cần đọc từ cấu hình phiên chạy; không khẳng định lựa chọn này luôn làm tăng F1.

Từ vựng, trọng số IDF và các cột được chọn chỉ được học trên train. Validation và test dùng lại phép biến đổi đã học [7]. Điều này giúp tránh việc thông tin của tập đánh giá ảnh hưởng đến đặc trưng.

## 6. Các mô hình Machine Learning

| Mô hình | Tham số chính | Đặc điểm |
| --- | --- | --- |
| Multinomial Naive Bayes | alpha=1.0 | Đơn giản, huấn luyện nhanh |
| Logistic Regression | max_iter=1000 | Phân loại tuyến tính |
| Linear SVM | C=1.0 | Phù hợp dữ liệu thưa, nhiều đặc trưng |
| Random Forest | n_estimators=200, min_samples_leaf=2 | Kết hợp nhiều cây quyết định |

### 6.1. Multinomial Naive Bayes

MNB áp dụng quy tắc Bayes và giả định các đặc trưng độc lập có điều kiện theo lớp. Với vector không âm x, mô hình chọn lớp có điểm log lớn nhất:

$$\hat{y}=\arg\max_c\left[\log P(c)+\sum_j x_j\log P(j|c)\right]$$

Tham số alpha = 1 giúp làm trơn xác suất. MNB là lựa chọn đơn giản để làm mốc ban đầu. Nó có thể nhận TF-IDF không âm trong thực hành, dù mô hình xác suất gốc phù hợp với dữ liệu đếm. Hạn chế là opcode liên tiếp thường phụ thuộc nhau.

### 6.2. Logistic Regression

Logistic Regression tính điểm tuyến tính z = w·x + b, sau đó chuyển thành xác suất bằng sigmoid:

$$P(y=1|x)=\frac{1}{1+e^{-z}}$$

Nếu xác suất dự đoán vượt ngưỡng mặc định của bộ phân loại, mẫu được gán lớp malware. Mô hình có trọng số riêng cho các đặc trưng, thuận tiện xem xét mức ảnh hưởng của n-gram. Trong code, max_iter = 1000 và class_weight = balanced giúp mô hình có đủ số vòng tối ưu và cân đối ảnh hưởng của lớp ít mẫu. Điều này không bảo đảm tự động xử lý mọi dạng mất cân bằng.

### 6.3. Linear SVM

SVM tìm một ranh giới phân loại trong không gian đặc trưng. Với SVM tuyến tính, điểm quyết định là:

$$f(x)=w^Tx+b$$

Dấu của điểm quyết định xác định lớp. Tham số C điều chỉnh mức phạt sai số so với điều chuẩn. Với ma trận thưa có nhiều cột, LinearSVC là lựa chọn phù hợp để thử trước. Code dùng C = 1 và class_weight = balanced. LinearSVC mặc định không cung cấp xác suất trực tiếp; khi tính ROC-AUC sử dụng decision_function.

### 6.4. Random Forest

Random Forest xây dựng nhiều cây quyết định trên các mẫu bootstrap và tập con đặc trưng. Kết quả dự đoán tổng hợp từ các cây. Code dùng 200 cây, min_samples_leaf = 2 và balanced_subsample. RF có thể học quan hệ phi tuyến nhưng thời gian huấn luyện và kích thước mô hình có thể lớn hơn mô hình tuyến tính.

### 6.5. So sánh và lựa chọn

| Tiêu chí | MNB | LR | Linear SVM | RF |
| --- | --- | --- | --- | --- |
| Kiểu mô hình | Xác suất | Tuyến tính | Tuyến tính | Tập hợp cây |
| Đặc trưng thưa | Phù hợp | Phù hợp | Phù hợp | Có thể dùng |
| Điểm ROC-AUC | Xác suất | Xác suất | Điểm quyết định | Xác suất |
| Vai trò | Mốc đơn giản | Đối chứng | Baseline đề xuất | Đối chứng phi tuyến |

Các nhận xét trên là đặc điểm thuật toán, không phải xếp hạng thực nghiệm. Tham khảo tài liệu thư viện [8–11].

## 7. Quy trình huấn luyện

1. Đọc dữ liệu train và validation.
2. Huấn luyện lần lượt bốn mô hình trên train.
3. So sánh F1-score trên validation; nếu bằng nhau xét Recall và Precision.
4. Huấn luyện lại mô hình được chọn trên train + validation, giữ nguyên bộ biến đổi đặc trưng.
5. Đánh giá trên test và lưu kết quả.

Báo cáo Word đề xuất chia 80/20 và kiểm định chéo 5 fold. Bản triển khai thống nhất theo config.py của nhóm: train/validation/test 70/15/15 (tỷ lệ mục tiêu), seed 42. Không thực hiện cross-validation trên ma trận đã fit trước.

### 7.1. Các bước xử lý trong mã nguồn

```mermaid
flowchart TD
 A["Ma trận đặc trưng từ nhóm"] --> B["Đọc train và validation"]
 B --> C["Huấn luyện MNB, LR, SVM, RF"]
 C --> D["Tính F1, Recall, Precision trên validation"]
 D --> E["Chọn mô hình và fit lại trên train + validation"]
 E --> F["Đánh giá test"]
 F --> G["Lưu bảng kết quả và classifier"]
```

Bốn mô hình dùng cùng một tập đặc trưng và nhãn. Việc chọn mô hình dựa trên F1 trước, sau đó Recall và Precision giúp hạn chế chọn chỉ dựa trên Accuracy. Sau khi chọn, code ghép train và validation để huấn luyện lại classifier. Bộ TF-IDF và selector vẫn được giữ nguyên. Test không tham gia lựa chọn hoặc thay đổi tham số.

Cross-validation có thể dùng trong nghiên cứu mở rộng, nhưng phải thực hiện lại bước học từ vựng, IDF và Chi-square trong từng fold từ dữ liệu thô. Không áp dụng CV trực tiếp lên ma trận đã fit toàn train rồi coi đó là đánh giá không rò rỉ.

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

### 8.1. Ma trận nhầm lẫn

Quy ước lớp dương là malware.

| Nhãn thực tế / Dự đoán | Benign (0) | Malware (1) |
| --- | --- | --- |
| Benign (0) | TN | FP |
| Malware (1) | FN | TP |

Các công thức:

- Accuracy = (TP + TN) / (TP + TN + FP + FN).
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × Precision × Recall / (Precision + Recall).
- FPR = FP / (FP + TN).

ROC-AUC đo khả năng xếp hạng hai lớp qua các ngưỡng dự đoán; không phải tỷ lệ dự đoán đúng tại một ngưỡng cụ thể [12].

### 8.2. Ví dụ tính toán

Giả sử một tập kiểm tra minh họa có TN = 90, FP = 10, FN = 20, TP = 80. Khi đó Accuracy = 170/200 = 85%, Precision = 80/90 ≈ 88,89%, Recall = 80/100 = 80%, F1 ≈ 84,21%, FPR = 10%. Ví dụ này cho thấy mô hình bỏ sót 20 mẫu mã độc dù Accuracy tương đối cao. Đây là số liệu giả định để giải thích công thức, không phải thực nghiệm.

Trong báo cáo chính, cần xem cả F1, FN và FP. Recall thấp làm tăng nguy cơ bỏ sót mã độc; FPR cao có thể gây nhiều cảnh báo nhầm.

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

Bộ kiểm thử chức năng sử dụng dữ liệu giả lập để kiểm tra bốn mô hình. Kết quả không phản ánh độ chính xác trên APK thật.

### 9.1. Kiểm tra trước khi chạy

- Đứng tại thư mục gốc có main.py và requirements.txt.
- Kiểm tra đủ sáu file dữ liệu và nguồn gốc của chúng.
- Chọn thư mục kết quả chưa tồn tại.
- Không sử dụng dữ liệu giả lập làm số liệu đánh giá APK.

Nếu lỗi FileNotFoundError, cần kiểm tra đường dẫn input-dir. Nếu chương trình báo số đặc trưng không khớp, không được tự cắt hoặc thêm cột; cần tạo lại ma trận bằng cùng pipeline. Nếu một tập thiếu một trong hai lớp, cần kiểm tra lại quy trình chia dữ liệu vì ROC-AUC nhị phân yêu cầu cả hai lớp.

### 9.2. Giải thích các hàm chính

| Hàm | Chức năng |
| --- | --- |
| load_split() | Đọc NPZ, NPY; kiểm tra kích thước và nhãn |
| build_models() | Khởi tạo 4 classifier |
| evaluate() | Dự đoán và tính chỉ số |
| run() | Điều phối huấn luyện, chọn mô hình và ghi kết quả |

Xem trực tiếp [mã nguồn](src/ml_baseline.py) để theo dõi từng bước.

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

### 10.1. Kế hoạch nhận xét kết quả

Sau khi có dữ liệu thật, ghi lại số mẫu mỗi lớp trong từng tập, số chiều đặc trưng, cấu hình n-gram và phiên bản thư viện. Từ baseline_validation.csv, so sánh F1 của bốn mô hình và thời gian huấn luyện. Sau đó sử dụng baseline_test.json để nhận xét kết quả của mô hình được chọn.

Nếu Linear SVM tốt hơn các mô hình khác, cần dựa trên số liệu để giải thích lợi ích của ranh giới tuyến tính trong không gian đặc trưng. Nếu RF tốt hơn, có thể xem xét khả năng học tương tác phi tuyến, nhưng không thể khẳng định nguyên nhân chỉ dựa vào F1. Nếu các mô hình gần nhau, cần xét Recall, Precision và chi phí tính toán.

### 10.2. Bảng đánh giá test

| Mô hình được chọn | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chưa xác định | — | — | — | — | — | — | — |

Các file ma trận thật chưa được cung cấp. Bảng được giữ trống để điền sau thực nghiệm; kết quả kiểm thử chức năng trước đây không được đưa vào bảng này.

## 11. Hạn chế và hướng phát triển

Phân tích tĩnh không phản ánh đầy đủ hành vi lúc chạy. N-gram không nắm được quan hệ dài giữa các opcode. Cần kiểm tra mẫu trùng và các biến thể gần nhau giữa các tập dữ liệu. Kết quả baseline sẽ được dùng để so sánh với LSTM và Transformer trên cùng bộ dữ liệu.

### 11.1. Hạn chế của phương pháp

Thứ nhất, phân tích tĩnh không thể quan sát đầy đủ mã chỉ xuất hiện hoặc hành vi chỉ xảy ra khi chạy. Thứ hai, đặc trưng opcode có thể phản ánh thư viện dùng chung hoặc trình biên dịch thay vì bản chất hành vi. Thứ ba, mô hình học từ mẫu cũ có thể suy giảm khi gặp ứng dụng phát hành ở thời điểm mới.

Nghiên cứu TESSERACT [4] đặt vấn đề về việc đánh giá thiếu thực tế khi phân bố dữ liệu hoặc thứ tự thời gian bị sai lệch. Đối với đề tài này, nhóm nên giữ thông tin nguồn dữ liệu, thời điểm thu thập nếu có và kiểm tra các APK liên quan giữa các tập.

### 11.2. Hướng phát triển

Có thể thử thay đổi n-gram, số đặc trưng và tham số C bằng validation, nhưng không điều chỉnh dựa trên test. Sau đó so sánh với LSTM/Transformer bằng cùng danh sách APK, nhãn và tập chia. Mô hình học sâu có thể khai thác quan hệ dài hơn nhưng cần đánh giá cả chi phí tính toán. Baseline có vai trò giúp xác định liệu phần tăng độ phức tạp có đem lại cải thiện đáng kể hay không.

## 12. Báo cáo và tài liệu tham khảo

- [Báo cáo nghiên cứu đầy đủ](reports/ML_BASELINE_REPORT.md)
- [Mã nguồn huấn luyện](src/ml_baseline.py)
- [N-gram Opcode Analysis for Android Malware Detection](https://arxiv.org/abs/1612.01445)
- [Android malware detection through opcode sequences using deep learning LSTM and GRU networks](https://doi.org/10.11591/ijeecs.v38.i2.pp1106-1114)
- [Tài liệu scikit-learn](https://scikit-learn.org/stable/)

### 12.1. Nguồn tham khảo bổ sung

1. Android Open Source Project, [Dalvik bytecode format](https://source.android.com/docs/core/runtime/dalvik-bytecode) và [DEX format](https://source.android.com/docs/core/runtime/dex-format).
2. B. Kang và cộng sự, [N-gram Opcode Analysis for Android Malware Detection](https://arxiv.org/abs/1612.01445), 2016.
3. A. Lakshmanarao và cộng sự, [Android malware detection through opcode sequences using deep learning LSTM and GRU networks](https://doi.org/10.11591/ijeecs.v38.i2.pp1106-1114), 2025.
4. F. Pendlebury và cộng sự, [TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury), USENIX Security 2019.
5. Androguard, [Parsing Instructions and Bytecode](https://androguard.readthedocs.io/en/latest/intro/instructions.html).
6. scikit-learn, [Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html).
7. scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).
8. scikit-learn, [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html).
9. scikit-learn, [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
10. scikit-learn, [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html).
11. scikit-learn, [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
12. scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html).

Các tài liệu trên được dùng để tìm hiểu lý thuyết và xây dựng quy trình. Các cấu hình, đường dẫn và cách chạy được đối chiếu với mã nguồn của nhóm; ví dụ tính toán là minh họa riêng.

