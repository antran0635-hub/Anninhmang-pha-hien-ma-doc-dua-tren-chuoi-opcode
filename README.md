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
  data_cleaner.py          Kiểm tra nhãn/hash và lọc method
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
pipeline.py                Điều phối các giai đoạn
main.py                    Điểm chạy chính, hỗ trợ chọn giai đoạn
feature_engineering.py     Điểm chạy riêng cho ML
tests/                     Kiểm thử tự động
reports/figures/           Biểu đồ thống kê
reports/*_REPORT.md        Báo cáo kiểm toán, trích xuất, chất lượng và FE
reports/DATA_HANDOFF.md    Hướng dẫn bàn giao ma trận ML/DL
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
python main.py --stage all --n 2 --k 1000 --windowing
```

`pipeline.py` cung cấp cùng bộ điều khiển:

```powershell
python pipeline.py --stage all
```

Lọc method ngắn có thể bật/tắt trong `config.py` qua `FILTER_SHORT_METHODS`;
ngưỡng được điều khiển bởi `MIN_OPCODE_LENGTH`. Có thể ghi đè khi chạy:

```powershell
python main.py --stage extract --filter-short-methods --min-opcode-length 15
python main.py --stage extract --keep-all-methods
```

Mặc định giữ mọi method không rỗng. Hai chế độ được so sánh trong
`data/output/filter_comparison.csv`; tệp `opcode_sequences.jsonl` phản ánh chế
độ đang chọn. Các giai đoạn `ml` và `dl` đọc các tệp trích xuất hiện có, không chia lại dữ liệu.
Có thể chạy module ML độc lập bằng `python feature_engineering.py --n 3`.
N-gram hỗ trợ N=1, 2, 3, 4; dùng tham số `--output-dir` khác nhau khi so sánh
nhiều cấu hình để tránh ghi đè kết quả trước. `all` lần lượt trích xuất và tạo
đặc trưng ML/DL. Dự án chỉ chuẩn bị dữ liệu, không huấn luyện classifier.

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

## 8. Trích xuất Opcode

Androguard duyệt các DEX, class và method. Dữ liệu là mnemonic theo thứ tự
trong method, không phải bytecode thô. Mỗi dòng JSONL lưu `apk_id`, SHA-256,
nhãn, nguồn, package name (nếu đọc được), tên/index DEX, class, method,
descriptor, Opcode, trạng thái và lỗi. Ranh giới method được giữ rõ.

- `opcode_sequences_raw.jsonl`: toàn bộ method, kể cả lỗi, method không có
  code và chuỗi rỗng; giữ thông tin lỗi trích xuất.
- `opcode_sequences_all.jsonl`: mọi method trích xuất hợp lệ, không rỗng.
- `opcode_sequences_filtered.jsonl`: chỉ method đạt `MIN_OPCODE_LENGTH`.
- `opcode_sequences.jsonl`: chế độ đang chọn dùng cho các bước tiếp theo.

Kết quả còn gồm `extraction_report.csv`, thống kê Opcode cho hai chế độ,
`filter_comparison.csv`, danh sách method ngắn bị loại trong
`data/processed/short_method_report.csv`, các tệp chia tập `train.csv`,
`validation.csv`, `test.csv`, báo cáo làm sạch và biểu đồ trong
`reports/figures/`. Tỷ lệ chia mục tiêu là 70/15/15, seed cố định; nhãn gắn ở
cấp APK. Các APK cùng package name được giữ trong cùng một tập, kể cả khi
có nhãn khác nhau. Khi thiếu package name, mỗi SHA-256 là một nhóm riêng.
Thuật toán phân bổ nhóm xấp xỉ tỷ lệ theo lớp; nhóm lớn có thể làm lệch tỷ lệ
hoặc khiến một tập nhỏ bị rỗng. Không tự suy luận quan hệ gia đình mã độc.
Manifest bên ngoài có package trùng giữa các tập sẽ bị ML/DL từ chối.

Biểu đồ của mọi method được lưu tại `reports/figures/all/`, của chế độ lọc tại
`reports/figures/filtered/`; các ảnh ở `reports/figures/` mô tả chế độ đang chọn.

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
- `data/output/ml/X_train_ml.npz`, `X_validation_ml.npz`, `X_test_ml.npz` và
  `y_*_ml.npy`: ma trận CSR và nhãn ML theo cùng thứ tự hàng.
- `data/output/ml/tfidf_vectorizer.pkl`, `selected_features.pkl`,
  `feature_config.json`: trạng thái fit và thứ tự đặc trưng để tái sử dụng.
- `data/output/filter_comparison.csv`: số method/Opcode của hai chế độ lọc.
- `data/output/package_split_warnings.csv`: package name xuất hiện ở nhiều split.
- `data/processed/data_quality_report.json`: đếm nhãn, kiểm tra SHA-256 và
  khai báo Training-only của các bước fit nếu đầu ra FE tồn tại.
- `data/output/project_summary.json`: tổng hợp trạng thái APK, nhãn, top
  Opcode, đặc trưng ML và thống kê DL nếu các báo cáo tương ứng đã tồn tại.
- `reports/figures/dl_sequence_length_distribution.png`: phân bố độ dài chuỗi
  theo từng tập.

Nếu `data/output/` chưa có JSONL hoặc manifest Prompt 1 thì không thể sinh ma
trận dựa trên dữ liệu thực. Pipeline sẽ báo lỗi đầu vào thay vì tạo kết quả
thực nghiệm giả.

### Kiểm tra nguồn gốc và tính đầy đủ của đầu ra

Mỗi lần trích xuất tạo `dataset_manifest.json`, gồm ID phiên chạy và SHA-256 của
JSONL/các manifest chia tập. Nhánh ML/DL chỉ nhận bộ dữ liệu đã trích xuất hoàn tất.
Đầu vào JSONL và CSV độc lập chưa có dataset manifest vẫn được hỗ trợ và kiểm tra.
Mỗi nhánh ghi `artifact_manifest.json` sau khi hoàn tất, liên kết hash đầu vào với
hash của đầy đủ ma trận, nhãn, cấu hình, thống kê và các đối tượng đã fit.

Báo cáo chất lượng xác minh các tệp này trước khi trả `passed`. Đầu ra thiếu,
bị sửa, thuộc dữ liệu/phiên trích xuất trước hoặc không có completion manifest
sẽ bị đánh dấu `failed`; số liệu đặc trưng không hợp lệ không được đưa vào
`project_summary.json`. Bộ dữ liệu hợp lệ nhưng chưa chạy nhánh đặc trưng có
trạng thái `not_run_no_feature_outputs`. Các đầu ra cũ cần được tạo lại bằng
`--stage ml`, `--stage dl` hoặc `--stage all`; không sửa manifest bằng tay.
Kiểm tra này xác nhận tính nhất quán của pipeline, không chứng minh nhãn dữ liệu
đúng hay loại bỏ được mọi quan hệ giữa các mẫu.

Nhánh DL dùng SQLite tạm để lập chỉ mục method trên đĩa, sau đó ghi từng cửa sổ
vào tệp NumPy qua `memmap`. Không giữ toàn bộ opcode hoặc ma trận của ba tập trong
RAM. Bộ nhớ vẫn phụ thuộc metadata APK, kích thước một method/cửa sổ và vocabulary;
cần đủ dung lượng đĩa cho bộ đệm tạm và đầu ra. Định dạng `.npy`, thứ tự hàng,
padding và metadata cửa sổ được giữ nguyên.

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

Các kiểm thử dùng fixtures giả lập tạm thời và bao phủ APK/DEX, multidex,
thứ tự Opcode, ranh giới method, hash trùng, lọc method ngắn, N-gram, TF-IDF,
Chi-square, Vocabulary, UNK/PAD, truncation và windowing. Fixtures không phải
kết quả nghiên cứu.

## 14. Báo cáo và bàn giao

Các tài liệu rà soát và bàn giao nằm trong `reports/`: `PROJECT_AUDIT.md`,
`EXTRACTION_REPORT.md`, `FEATURE_ENGINEERING_REPORT.md`,
`DATA_QUALITY_REPORT.md` và `DATA_HANDOFF.md`. Chỉ đầu ra tạo thành công từ dữ
liệu đầu vào hợp lệ mới được bàn giao. Không có APK thật thì chưa thể báo cáo
kết quả thực nghiệm hoặc tạo ma trận dữ liệu nghiên cứu.
