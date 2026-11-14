# Phát hiện mã độc Android dựa trên chuỗi Opcode

## 1. Giới thiệu

Dự án cung cấp pipeline phân tích tĩnh APK Android và chuẩn bị dữ liệu cho đề
tài phát hiện mã độc dựa trên chuỗi Dalvik Opcode. Pipeline trích xuất
mnemonic theo từng method, tạo đặc trưng N-gram/TF-IDF cho Machine Learning
(ML), hoặc Vocabulary/chuỗi số nguyên cho Deep Learning (DL). Dự án không huấn
luyện hay đánh giá mô hình phân loại.

APK không được cài đặt hoặc thực thi. Các kiểm thử tự động dùng dữ liệu giả lập
trong thư mục tạm; chúng không phải kết quả thực nghiệm.

## 2. Yêu cầu môi trường

Môi trường cần Python 3.10 trở lên. Các phiên bản thư viện được ghim trong
`requirements.txt`; SciPy và scikit-learn có phiên bản tương ứng với Python
3.10–3.13 và Python 3.14 trở lên.

- Androguard: đọc APK/DEX tĩnh.
- Pandas, NumPy: đọc, thống kê và lưu dữ liệu.
- Matplotlib: tạo biểu đồ.
- scikit-learn: TF-IDF và Chi-square.
- SciPy: lưu ma trận thưa ML.

## 3. Cấu trúc thư mục

Thư mục được chia theo dữ liệu đầu vào, kết quả và các module độc lập:

```text
data/
  raw/malware/             APK được gắn nhãn mã độc
  raw/benign/              APK được gắn nhãn lành tính
  processed/               Báo cáo bản ghi bị loại
  output/
    opcode_sequences.jsonl Chuỗi Opcode theo APK và method
    train.csv              Danh sách APK Training
    validation.csv         Danh sách APK Validation
    test.csv               Danh sách APK Testing
    ml/                    Ma trận và đối tượng đã fit cho ML
    dl/                    Vocabulary và chuỗi số nguyên cho DL
src/
  apk_manager.py           Nhận diện, kiểm tra và hash APK
  opcode_extractor.py      Trích xuất Opcode từ DEX
  data_cleaner.py          Kiểm tra nhãn, hash, chuỗi method
  opcode_normalizer.py     Chuẩn hóa mnemonic
  dataset_splitter.py      Chia dữ liệu ở cấp APK
  opcode_statistics.py     Thống kê Opcode và vẽ biểu đồ
  ngram_extractor.py       Sinh N-gram trong từng method
  tfidf_processor.py       Analyzer và TF-IDF
  feature_selector.py      Chi-square
  vocabulary_builder.py    Vocabulary hai chiều
  sequence_encoder.py      Mã hóa, padding, truncation, windowing
  ml_feature_pipeline.py   Pipeline đặc trưng ML
  dl_feature_pipeline.py   Pipeline đặc trưng DL
  model_evaluation.py      Đánh giá baseline ML và độ dao động qua cross-validation
pipeline.py                Điều phối các giai đoạn
main.py                    Điểm chạy chính, hỗ trợ chọn giai đoạn
feature_engineering.py     Điểm chạy riêng cho ML
tests/                     Kiểm thử tự động
reports/figures/           Biểu đồ thống kê
```

## 4. Chuẩn bị dữ liệu APK

Chỉ đặt APK vào thư mục có nhãn phù hợp với căn cứ của bộ dữ liệu. Chương trình
không tự suy đoán nhãn APK. Có thể khai báo nguồn thu thập bằng
`data/raw/metadata.csv`, gồm hai cột `apk_path,source`; nếu không có thông tin
nguồn, báo cáo ghi `unspecified`.

Có thể tìm hiểu các bộ dữ liệu nghiên cứu Drebin, CIC-AndMal2017 hoặc xin quyền
truy cập AndroZoo. Phải tuân thủ điều kiện truy cập, giấy phép và quy định của
nguồn dữ liệu. Không chia sẻ mẫu nếu nguồn không cho phép.

Chương trình tính SHA-256, kiểm tra cấu trúc ZIP và sự hiện diện của DEX. Bản
sao cùng SHA-256 chỉ được xử lý một lần. Nếu cùng hash có nhãn khác nhau, các
bản ghi đó bị đánh dấu xung đột và loại khỏi các tập. Lỗi một APK không làm
dừng xử lý APK khác.

## 5. Cài đặt thư viện

Các lệnh sau tạo môi trường riêng và cài đúng các phiên bản đã khai báo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 6. Chạy riêng từng giai đoạn hoặc toàn pipeline

`main.py` mặc định chạy giai đoạn trích xuất để giữ cách chạy trước đây. Dùng
`--stage` để chạy riêng giai đoạn mong muốn hoặc lần lượt chạy toàn bộ:

```powershell
python main.py --stage extract
python main.py --stage ml --n 2 --min-df 1 --max-df 1.0 --k 1000
python main.py --stage dl --windowing
python main.py --stage evaluate --models random_forest svm --cv-splits 5 --cv-repeats 3
python main.py --stage all --n 2 --k 1000 --windowing
```

`pipeline.py` cung cấp cùng bộ điều khiển:

```powershell
python pipeline.py --stage all
```

Các giai đoạn `ml` và `dl` đọc các tệp Prompt 1 hiện có, không chia lại dữ liệu.
Có thể chạy module ML độc lập bằng `python feature_engineering.py --n 3`.
N-gram hỗ trợ N=1, 2, 3, 4; dùng tham số `--output-dir` khác nhau khi so sánh
nhiều cấu hình để tránh ghi đè kết quả trước. `all` lần lượt trích xuất, tạo
đặc trưng ML/DL rồi chạy đánh giá các mô hình ML đã chọn.

## 7. Vai trò các module

Các module được tái sử dụng giữa các giai đoạn; pipeline chỉ điều phối và không
viết lại dữ liệu đầu vào:

- Nhánh trích xuất: `apk_manager.py`, `opcode_extractor.py`,
  `data_cleaner.py`, `opcode_normalizer.py`, `dataset_splitter.py`,
  `opcode_statistics.py`.
- Nhánh ML: `ngram_extractor.py`, `tfidf_processor.py`,
  `feature_selector.py`, `ml_feature_pipeline.py`.
- Nhánh DL: `vocabulary_builder.py`, `sequence_encoder.py`,
  `dl_feature_pipeline.py`.
- Tích hợp và báo cáo: `pipeline.py` gọi đúng từng nhánh và tổng hợp các số liệu
  thực tế đã được tạo thành `data/output/project_summary.json`.
- Đánh giá ML: `model_evaluation.py` so sánh Random Forest/SVM và tùy chọn
  XGBoost trên các đặc trưng ML đã tạo.

## 8. Trích xuất Opcode

Androguard duyệt các DEX, class và method. Dữ liệu là mnemonic theo thứ tự
trong method, không phải bytecode thô. Mỗi dòng `opcode_sequences.jsonl` đại
diện một method và chứa APK, SHA-256, nhãn, nguồn, class, tên method,
descriptor, Opcode và trạng thái. Ranh giới method được giữ rõ; không ghép
Opcode hai method thành một chuỗi không đánh dấu.

Kết quả gồm `extraction_report.csv`, `opcode_statistics.csv`, các tệp chia
tập `train.csv`, `validation.csv`, `test.csv`, báo cáo làm sạch trong
`data/processed/cleaning_report.csv` và biểu đồ trong `reports/figures/`.
Tỷ lệ chia mặc định 70/15/15, seed cố định; nhãn gắn ở cấp APK.

## 9. Feature Engineering cho ML

Một APK là một tài liệu ML; các N-gram được tạo riêng trong từng method rồi
tổng hợp tần suất ở cấp APK. Analyzer tùy chỉnh bảo toàn mnemonic như
`const/4`, `invoke-virtual`, `if-eqz`, thứ tự token và ranh giới method.
Vocabulary TF-IDF chỉ fit trên Training; Chi-square cũng chỉ fit trên
Training. Validation và Testing chỉ được transform bằng các đối tượng đó.

```powershell
python feature_engineering.py --n 2 --min-df 1 --max-df 1.0 --max-features 50000 --k 1000
```

Mỗi hàng của `X_*_ml.npz` là một APK; mỗi cột là một N-gram đã chọn theo thứ
tự được lưu trong vectorizer và selector. Giá trị là TF-IDF. Tệp
`feature_statistics.csv` ghi số N-gram, số đặc trưng trước/sau chọn và điểm
Chi-square; `feature_config.json` ghi cấu hình. `tfidf_vectorizer.pkl` chứa
vocabulary/IDF đã fit. `selected_features.pkl` chứa selector đã fit cùng tên
đặc trưng theo thứ tự đầu ra.

## 10. Feature Engineering cho DL

Mỗi APK được biểu diễn thành chuỗi các ID Opcode. Các method được ghép ở cấp
APK bằng token `<METHOD_SEP>`; do đó ranh giới method không bị mất. Từ vựng
chỉ được xây dựng trên các Opcode xuất hiện trong Training:

- `<PAD>` có ID 0 và chỉ dùng để bổ sung độ dài, không dùng cho Opcode hợp lệ.
- `<UNK>` có ID 1 và dùng cho Opcode Validation/Testing chưa có trong Training.
- `<METHOD_SEP>` có ID 2 và đánh dấu ranh giới hai method.
- Các Opcode còn lại nhận ID duy nhất từ 3 trở đi; `id_to_token` cho phép tra
  ngược ID về token.

Mặc định độ dài tối đa tự chọn theo phân vị 95 của độ dài chuỗi Training sau
khi thêm dấu phân cách method. Có thể cố định bằng `--max-sequence-length`.
Không dùng phân phối Testing để chọn chiều dài. Chuỗi ngắn được PAD ở cuối;
chuỗi dài mặc định giữ phần đầu (`--truncation head`) và cắt phần còn lại, hoặc
giữ phần cuối bằng `--truncation tail`.

Nếu bật `--windowing`, chuỗi dài được chia thành các cửa sổ liền kề, không
chồng lấp. Các tập được xác định ở cấp APK trước khi chia cửa sổ, vì vậy mọi
cửa sổ của APK giữ nguyên nhãn và ở cùng một tập. `window_metadata.csv` lưu
SHA-256, nhãn, chỉ số cửa sổ, số cửa sổ và độ dài trước/sau cho từng mẫu.

## 11. Tệp đầu ra

Các tệp dưới đây được tạo từ dữ liệu thực đầu vào; không có số liệu giả được
đưa vào báo cáo:

- `data/output/dl/vocabulary.json`: ánh xạ xuôi/ngược, token đặc biệt và ghi
  nhận Vocabulary chỉ fit từ Training.
- `data/output/dl/X_train_dl.npy`, `X_validation_dl.npy`, `X_test_dl.npy`: mảng
  số nguyên kích thước `[số mẫu, độ dài tối đa]`; nếu windowing bật, số mẫu là
  số cửa sổ thay vì số APK.
- `data/output/dl/y_train_dl.npy`, `y_validation_dl.npy`, `y_test_dl.npy`: nhãn
  cùng thứ tự hàng với mảng X tương ứng.
- `data/output/dl/sequence_statistics.csv`: số APK/cửa sổ, độ dài trước/sau,
  tỷ lệ APK bị cắt, tỷ lệ PAD và tỷ lệ UNK.
- `data/output/dl/sequence_config.json`: độ dài, cách padding/cắt, cấu hình
  windowing và cách gán nhãn.
- `data/output/dl/window_metadata.csv`: ánh xạ từng hàng/cửa sổ về APK gốc.
- `data/output/project_summary.json`: tổng hợp trạng thái APK, nhãn, top
  Opcode, đặc trưng ML và thống kê DL nếu các báo cáo tương ứng đã tồn tại.
- `reports/figures/dl_sequence_length_distribution.png`: phân bố độ dài chuỗi
  theo từng tập.

Nếu `data/output/` chưa có JSONL hoặc manifest Prompt 1 thì không thể sinh ma
trận dựa trên dữ liệu thực. Pipeline sẽ báo lỗi đầu vào thay vì tạo kết quả
thực nghiệm giả.

## 12. Tải dữ liệu bằng Python

Ví dụ sau tải các mảng DL, nhãn và Vocabulary. Không có bước huấn luyện trong
đoạn mã:

```python
import json
import numpy as np

with open("data/output/dl/vocabulary.json", encoding="utf-8") as file:
    vocabulary = json.load(file)

X_train = np.load("data/output/dl/X_train_dl.npy", allow_pickle=False)
y_train = np.load("data/output/dl/y_train_dl.npy", allow_pickle=False)
X_validation = np.load("data/output/dl/X_validation_dl.npy", allow_pickle=False)
y_validation = np.load("data/output/dl/y_validation_dl.npy", allow_pickle=False)
X_test = np.load("data/output/dl/X_test_dl.npy", allow_pickle=False)
y_test = np.load("data/output/dl/y_test_dl.npy", allow_pickle=False)

assert X_train.shape[0] == y_train.shape[0]
assert X_validation.shape[0] == y_validation.shape[0]
assert X_test.shape[0] == y_test.shape[0]
pad_id = vocabulary["special_tokens"]["PAD"]["id"]
unk_id = vocabulary["special_tokens"]["UNK"]["id"]
```

Đầu vào này có thể được chuyển cho mã huấn luyện LSTM, BiLSTM hoặc Transformer
ở giai đoạn tiếp theo. Với windowing, dùng `window_metadata.csv` để biết cửa
sổ thuộc APK nào; khi tính dự đoán ở cấp APK, cần tổng hợp các cửa sổ theo
`apk_sha256`. Nhãn số nhất quán ở cả hai nhánh: `0 = benign`, `1 = malware`.

Đối với ML, dùng `scipy.sparse.load_npz` để tải `X_*_ml.npz` và
`numpy.load(..., allow_pickle=False)` để tải nhãn. Nếu cần biến đổi APK mới
bằng cùng đặc trưng ML, tải `tfidf_vectorizer.pkl`, rồi áp dụng vectorizer đã
fit và selector đã lưu trong `selected_features.pkl`; không fit lại trên
Validation/Testing.

Ví dụ dùng đúng thứ tự N-gram đã fit để biến đổi một APK mới:

```python
import pickle
from src.ngram_extractor import encode_apk_methods

with open("data/output/ml/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)
with open("data/output/ml/selected_features.pkl", "rb") as file:
    selected = pickle.load(file)

document = encode_apk_methods([["const/4", "invoke-virtual", "return-void"]])
X_new = selected["selector"].transform(vectorizer.transform([document]))
```

Tài liệu mới phải được mã hóa thành danh sách method như trên; không nối
Opcode giữa hai method. Không gọi `fit` hoặc `fit_transform` với dữ liệu mới.

Khi mã hóa Opcode DL cho APK mới, có thể tra ID bằng `token_to_id` hoặc dùng
encoder đã xây dựng để tự chèn separator, UNK và PAD:

```python
from src.sequence_encoder import encode_methods

methods = [["const/4", "invoke-virtual"], ["return-void"]]
with open("data/output/dl/sequence_config.json", encoding="utf-8") as file:
    sequence_config = json.load(file)

X_new, lengths, unknown_count, was_truncated = encode_methods(
    methods,
    vocabulary,
    max_length=sequence_config["max_length"],
    windowing=sequence_config["windowing"],
    truncation=sequence_config["truncation"],
)
```

## 13. Kiểm thử và phạm vi

Chạy toàn bộ kiểm thử bằng:

```powershell
python -m unittest discover -s tests -v
```

Các kiểm thử bao phủ APK/DEX giả lập, multidex, thứ tự Opcode, ranh giới
method, hash trùng, nhãn, N-gram, TF-IDF, Chi-square, Vocabulary, UNK/PAD,
truncation, windowing, nhãn, Data Leakage và luồng đánh giá ML. Dữ liệu fixture
chỉ dùng trong thư mục tạm và không được xem là kết quả nghiên cứu.

Pipeline không huấn luyện mô hình Deep Learning. Giai đoạn `evaluate` huấn
luyện các baseline ML trong bộ đánh giá để kiểm tra dữ liệu và độ ổn định; đây
không thay thế quy trình thử nghiệm, tinh chỉnh và báo cáo mô hình nghiên cứu.

## 14. Đánh giá độ ổn định mô hình ML

Trước khi chạy, cần có dữ liệu thực đã được chia ở Prompt 1 và các đầu ra đặc
trưng ML được tạo thành công. Giai đoạn này cần các manifest `train.csv`,
`validation.csv`, `test.csv`, `opcode_sequences.jsonl` cùng các tệp trong
`data/output/ml/`. Bộ kiểm thử tự động dùng dữ liệu tổng hợp trong thư mục tạm,
không tạo kết quả thực nghiệm trong các thư mục dữ liệu của dự án.

Chạy đánh giá với hai baseline mặc định:

```powershell
python main.py --stage evaluate --models random_forest svm --cv-splits 5 --cv-repeats 3
```

Muốn chạy toàn pipeline, bao gồm cả đánh giá, dùng `--stage all`. Muốn thêm
XGBoost, cài thư viện tùy chọn trước rồi thêm `xgboost` vào danh sách:

```powershell
python -m pip install xgboost
python main.py --stage evaluate --models random_forest svm xgboost
```

Quy trình chống rò rỉ dữ liệu:

1. Cross-validation lặp trên Training; mỗi fold tự fit lại TF-IDF và Chi-square
   chỉ bằng phần Training của fold đó.
2. Các mô hình cuối được fit trên Training. Mô hình được chọn bằng F1 trên
   Validation (nếu hòa thì xét F1 trung bình CV); ngưỡng phân loại cũng chỉ
   được chọn từ Validation.
3. Mô hình thắng cuộc được đánh giá trên Testing đúng một lần sau khi hoàn tất
   lựa chọn. Không điều chỉnh mô hình hoặc ngưỡng dựa trên kết quả Testing.

Mặc định 5-fold × 3 lần lặp cần ít nhất 5 APK của mỗi lớp trong Training.
Nếu thiếu mẫu ở một lớp, giảm `--cv-splits` chỉ khi số lượng mẫu phù hợp;
chương trình sẽ báo lỗi thay vì tự ý giảm số fold. Cả hai lớp cũng cần có mặt
trong Training và Validation. Các số liệu CV gồm F1 trung bình và độ lệch
chuẩn (`cv_f1_std`); độ lệch chuẩn nhỏ hơn biểu thị kết quả ít dao động hơn
trên các fold của phép chia này, nhưng không có một ngưỡng phổ quát để kết
luận mô hình “ổn định”. Cần xem xét đồng thời số mẫu, mất cân bằng lớp,
Validation, kết quả Testing và khả năng tái lập trên tập dữ liệu độc lập.

Kết quả được lưu trong `data/output/evaluation/`:

- `cv_fold_metrics.csv`: các chỉ số từng fold/lần lặp.
- `model_comparison.csv`: trung bình và độ lệch chuẩn CV cùng kết quả
  Validation của từng mô hình.
- `final_test_metrics.json`: mô hình được chọn, ánh xạ nhãn và chỉ số Testing
  (Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision/PR-AUC, FPR
  và confusion counts).
- `best_model.pkl`: mô hình thắng cuộc, ngưỡng, vectorizer và selector đã fit.
- `evaluation_protocol.json`: thông tin về cách fit, chọn mô hình và dùng tập
  Testing.

Hiện workspace chưa có APK hoặc ma trận ML thực; do đó chỉ có thể xác nhận
chức năng đánh giá bằng dữ liệu tổng hợp, chưa thể đưa ra nhận định thực nghiệm
về độ ổn định của mô hình trên dữ liệu nghiên cứu. Bộ đánh giá hiện áp dụng
cho Random Forest, SVM và tùy chọn XGBoost; chưa đánh giá mô hình Deep Learning.
