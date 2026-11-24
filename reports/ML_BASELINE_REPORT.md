# Mô hình Machine Learning cổ điển – Baseline

> Bản báo cáo triển khai đã chỉnh theo cấu hình của nhóm (70/15/15, seed 42). Bản thiết kế ban đầu được lưu tại [báo cáo gốc](../GitHub_ML_Baseline/reports/ML_BASELINE_REPORT.md). Chưa có kết quả trên APK thật.

## 3.1. Mục tiêu và vai trò của mô hình Baseline

Trong đề tài phát hiện mã độc dựa trên chuỗi opcode, nhóm cần kiểm chứng liệu các mẫu lệnh máy xuất hiện trong ứng dụng có chứa đủ thông tin để phân biệt phần mềm độc hại và phần mềm lành tính hay không. Trước khi áp dụng LSTM hoặc Transformer, việc xây dựng một nhóm mô hình Machine Learning cổ điển (baseline) là cần thiết để tạo mốc so sánh công bằng về chất lượng phân loại, thời gian huấn luyện và chi phí tính toán.

Baseline không đồng nghĩa với mô hình có chất lượng kém. Đây là mô hình đơn giản, dễ tái lập, có thể hoạt động hiệu quả với đặc trưng thưa và số lượng mẫu vừa phải. Trong nghiên cứu liên quan, phương pháp trích xuất opcode n-gram kết hợp các bộ phân loại như SVM và Random Forest đã được sử dụng để phát hiện mã độc Android \[2\], \[3\].

- Xây dựng biểu diễn đặc trưng số cho mỗi ứng dụng từ chuỗi opcode, nhất quán giữa tất cả các mô hình.

- Huấn luyện và so sánh bốn bộ phân loại cổ điển; lựa chọn Linear SVM + TF-IDF làm cấu hình baseline chuẩn ban đầu.

- Tạo quy trình đánh giá có thể lặp lại bằng các tập train, validation và test đã chia sẵn.

- Cung cấp kết quả nền để so sánh với LSTM/Transformer trên chính bộ dữ liệu và phép chia giống nhau.

## 3.2. Cơ sở dữ liệu và biểu diễn opcode

### 3.2.1. Khái niệm opcode và lý do lựa chọn

Opcode (operation code) là phần của chỉ thị máy mô tả thao tác cần thực hiện. Trong Android, mã chương trình được biên dịch thành bytecode trong các tệp DEX, ví dụ classes.dex; khi phân tích tĩnh có thể thu được tên lệnh Dalvik như const/4, invoke-virtual, move-result, if-eqz, return-void. Opcode phản ánh kiểu thao tác và các mẫu thực thi ở mức lệnh, nhưng không chứa đầy đủ ngữ nghĩa chương trình hoặc hành vi lúc chạy \[1\], \[4\].

Ví dụ minh họa một phương thức có chuỗi lệnh: const/4 → invoke-virtual → move-result → if-eqz → return-void. Một ứng dụng thực tế có nhiều lớp và nhiều phương thức, nên dữ liệu đầu vào phù hợp là danh sách các chuỗi opcode theo từng phương thức, không phải chỉ một đoạn văn bản opcode duy nhất.

### 3.2.2. Liên hệ với bài báo tham khảo

Bài báo của Lakshmanarao và cộng sự (IJEECS, 2025) khai thác chuỗi opcode từ APK Android bằng Androguard, sau đó sử dụng RNN, LSTM, Bi-LSTM và GRU. Bài báo mô tả 1.000 APK mã độc và 1.000 APK lành tính; chuỗi opcode ngắn dưới 15 phần tử được lọc bỏ trong quy trình trích xuất \[1\]. Đây là cơ sở để lựa chọn cùng nguồn biểu diễn opcode cho baseline, nhưng baseline ML cổ điển trong tài liệu này là phần đề xuất bổ sung, không phải thí nghiệm đã được bài báo trên công bố.

Bài báo gốc mô tả nguồn APK mẫu, nhưng không cung cấp ngay trong trang công bố một bộ CSV hoàn chỉnh đã trích opcode để người đọc tải và tái lập. Vì vậy, nhóm phải tự kiểm tra quyền truy cập dữ liệu, trích xuất và ghi lại quy trình thu thập; tuyệt đối không coi các con số trong bài báo là kết quả huấn luyện baseline của nhóm.

## 3.3. Chuẩn bị dữ liệu cho mô hình cổ điển

### 3.3.1. Cấu trúc dữ liệu đầu vào

Mỗi hàng dữ liệu tương ứng với một ứng dụng APK và có các cột tối thiểu: mã băm SHA-256, nhãn thực tế và danh sách chuỗi opcode theo từng phương thức. Để giữ ranh giới phương thức, trường opcode_methods nên lưu dưới dạng JSON với cấu trúc mảng hai chiều. Khi gom đặc trưng n-gram, các lệnh ở cuối phương thức trước không được ghép với lệnh đầu phương thức sau.

| **Trường dữ liệu**   | **Ví dụ minh họa**                                     | **Ý nghĩa**                                                     |
|----------------------|--------------------------------------------------------|-----------------------------------------------------------------|
| sha256               | \<64 ký tự hex\>                                       | Dấu vân tay tệp APK để phát hiện bản sao chính xác.             |
| label                | 0 hoặc 1                                               | 0 = benign (lành tính); 1 = malware (mã độc).                   |
| opcode_methods       | \[\["const/4", "invoke-virtual"\], \["return-void"\]\] | Danh sách các phương thức, mỗi phương thức là một chuỗi opcode. |
| source (tùy chọn)    | Nguồn thu thập                                         | Đối chiếu xuất xứ và tính hợp lệ của nhãn.                      |
| family_id (tùy chọn) | Tên họ / nhóm liên quan                                | Dùng để giảm rủi ro rò rỉ thông tin giữa các tập dữ liệu.       |

Bảng 3.1. Đề xuất định dạng dữ liệu sau bước trích xuất opcode.

### 3.3.2. Tiền xử lý và kiểm soát chất lượng

- Kiểm tra tệp APK hợp lệ, xác nhận có DEX; thống kê và tách riêng APK phân tích lỗi, không âm thầm gán chuỗi rỗng.

- Chuẩn hóa nhãn 0/1 và định dạng opcode; bỏ toán hạng/địa chỉ nếu mục tiêu chỉ phân tích tên opcode; nhất quán cách viết toàn bộ dữ liệu.

- Lọc phương thức có số opcode dưới ngưỡng xác định trước (có thể tham khảo ngưỡng 15 từ \[1\]), đồng thời báo cáo số phương thức và số APK bị loại.

- Loại bản sao dựa trên SHA-256 và kiểm tra các chuỗi opcode giống hệt nhau; nếu cùng đặc trưng lại mang nhãn mâu thuẫn phải xem xét nguồn gốc trước khi huấn luyện.

- Ghi lại phiên bản công cụ, số lượng mẫu sau lọc, phân phối nhãn, độ dài chuỗi, số phương thức/ứng dụng; không dùng thông tin của tập test để chọn đặc trưng.

### 3.3.3. Phân chia tập huấn luyện, xác thực và kiểm thử

Theo config.py của nhóm, tỷ lệ chia mục tiêu là 70% train, 15% validation và 15% test, random_state = 42. Số lượng thực tế có thể khác do quy tắc chia theo nhóm APK/package. Không chia lại ma trận đầu vào.

| Tập | Tỷ lệ mục tiêu | Mục đích |
| --- | --- | --- |
| Train | 70% | Fit TF-IDF, Chi-square và huấn luyện bốn mô hình |
| Validation | 15% | Chọn mô hình theo F1, Recall, Precision |
| Test | 15% | Đánh giá cuối cùng |

Nếu có 2.000 mẫu và chia đúng tỷ lệ thì số lượng minh họa là 1.400/300/300; chưa xác nhận số mẫu thật. Kiểm tra manifest và tránh trùng APK/package giữa các tập. Thiết kế 80/20 và 5-fold CV trong Word ban đầu là phương án khác, không dùng trong bản tích hợp.

## 3.4. Trích xuất đặc trưng n-gram và TF-IDF

### 3.4.1. Mô hình n-gram trên opcode

N-gram là dãy gồm n opcode liên tiếp.

Với chuỗi ví dụ $O\  = \ \lbrack const/4,\ invoke - virtual,\ move - result,\ if - eqz\rbrack$, ta nhận được:

| **Giá trị n** | **Các đặc trưng trích được**                                                  |
|---------------|-------------------------------------------------------------------------------|
| Unigram (n=1) | const/4; invoke-virtual; move-result; if-eqz                                  |
| Bigram (n=2)  | const/4 → invoke-virtual; invoke-virtual → move-result; move-result → if-eqz  |
| Trigram (n=3) | const/4 → invoke-virtual → move-result; invoke-virtual → move-result → if-eqz |

Bảng 3.2. Minh họa cách sinh opcode n-gram trong phạm vi một phương thức.

Unigram đo tần suất từng opcode; bigram bổ sung quan hệ kế cận giữa hai lệnh; trigram có thể nắm mẫu dài hơn nhưng làm tăng mạnh số chiều, độ thưa và rủi ro overfitting. Với bộ dữ liệu khoảng vài nghìn ứng dụng, cấu hình n = 1–2 là điểm xuất phát hợp lý; các phương án 1-gram, 1–3-gram chỉ nên được thử thêm trong tập train qua kiểm định chéo \[2\], \[3\].

### 3.4.2. Mã hóa TF, TF-IDF

Sau khi sinh n-gram, mỗi APK được xem như một tài liệu gồm các đặc trưng. Hai cách biểu diễn được đề xuất là: (i) Count/TF: số lần hoặc tần suất xuất hiện của n-gram; (ii) TF-IDF: tăng trọng số cho n-gram xuất hiện thường xuyên trong một APK nhưng không quá phổ biến trên toàn bộ tập huấn luyện.

Công thức diễn giải: $TF - IDF(t,d)\  = \ TF(t,d)\  \times \ IDF(t),\ với\ IDF(t)$ ≈ log\[(1+N)/(1+DF(t))\] + 1 theo biến thể có làm trơn. Ở đây t là một opcode n-gram, d là APK, N là số APK trong tập train và DF(t) là số APK chứa đặc trưng t. Có thể áp dụng chuẩn hóa L2 để mô hình tập trung vào cấu trúc tần suất thay vì chỉ phụ thuộc độ dài chương trình \[6\].

Ví dụ, “return-void” có thể xuất hiện ở hầu hết ứng dụng nên trọng số IDF thường thấp; ngược lại, một cặp lệnh hiếm có thể nhận trọng số cao hơn. Tuy nhiên, hiếm không đồng nghĩa với độc hại: mô hình phải học tương quan giữa đặc trưng và nhãn, đồng thời chịu kiểm tra trên dữ liệu độc lập.

### 3.4.3. Giới hạn số chiều và lựa chọn đặc trưng

- Đề xuất min_df = 2 để loại n-gram chỉ xuất hiện đúng một mẫu trong tập train, hạn chế nhiễu ngẫu nhiên.

- Đề xuất max_features = 20.000 đặc trưng theo tần suất trên train; điều chỉnh theo RAM và kích thước dữ liệu thực tế.

- Giữ ma trận thưa (sparse matrix) thay vì chuyển thành dense, nhất là khi dùng SVM tuyến tính hoặc Logistic Regression.

- Khảo sát thêm CountVectorizer và TF-IDF để đánh giá đóng góp của bước mã hóa; phép lựa chọn n và số chiều thực hiện trong cross-validation.

## 3.5. Các thuật toán Machine Learning cổ điển

### 3.5.1. Multinomial Naive Bayes (MNB)

Multinomial Naive Bayes dựa trên định lý Bayes và giả định các đặc trưng độc lập có điều kiện theo lớp. Trong bài toán này, mô hình học mức độ xuất hiện của các opcode n-gram tương ứng với lớp benign hoặc malware. Đầu vào có thể là Count hoặc các giá trị TF-IDF không âm; tham số làm trơn Laplace alpha giúp hạn chế xác suất bằng 0.

Ưu điểm: dễ cài đặt, nhanh, chi phí tính toán thấp, phù hợp làm mốc tối thiểu. Hạn chế: giả định độc lập khó đúng với các opcode có quan hệ liên tiếp, nên khó khai thác các phụ thuộc dài trong chương trình.

### 3.5.2. Logistic Regression (LR)

Logistic Regression là mô hình phân loại tuyến tính ước lượng xác suất thuộc lớp malware qua hàm sigmoid: P(y=1\|x)=1/(1+exp\[−(w·x+b)\]). Mô hình tối ưu các hệ số của n-gram bằng hàm mất mát log-loss và điều chuẩn để giảm overfitting.

Ưu điểm: tốc độ huấn luyện tốt trên ma trận TF-IDF thưa, có thể xuất xác suất và phân tích trọng số đặc trưng. Hạn chế: ranh giới phân loại tuyến tính và không trực tiếp biểu diễn thứ tự dài hạn của opcode.

### 3.5.3. Support Vector Machine tuyến tính (Linear SVM) – baseline chính

Linear SVM tìm siêu phẳng phân cách hai nhóm ứng dụng và tối đa hóa biên giữa chúng. Với nhãn y ∈ {−1,+1}, biểu thức quyết định là f(x)=w·x+b; mô hình dùng hàm hinge loss và tham số điều chuẩn C để cân bằng sai số huấn luyện với khả năng tổng quát hóa. Vì vector TF-IDF có số chiều lớn nhưng thưa, SVM tuyến tính là lựa chọn hợp lý để làm mô hình baseline chính.

Điểm mạnh: xử lý tốt không gian đặc trưng cao chiều, huấn luyện tương đối gọn, tái lập dễ dàng; điểm yếu: không trực tiếp học quan hệ cách xa trong opcode như LSTM/Transformer, và LinearSVC không xuất xác suất chuẩn sẵn. Có thể sử dụng giá trị decision_function để tính ROC-AUC, hoặc hiệu chỉnh xác suất trên phần train nếu thật sự cần.

### 3.5.4. Random Forest (RF)

Random Forest kết hợp nhiều cây quyết định được học trên các mẫu và tập đặc trưng được lấy ngẫu nhiên; dự đoán cuối cùng dựa trên kết quả tổng hợp của các cây. Mô hình có khả năng biểu diễn quan hệ phi tuyến và thường được dùng trong nghiên cứu phát hiện mã độc với đặc trưng tĩnh \[2\], \[7\].

Ưu điểm: có thể xử lý quan hệ phi tuyến và cung cấp độ quan trọng đặc trưng; nhược điểm: tốn tài nguyên hơn trong không gian n-gram rất thưa, dễ tăng thời gian huấn luyện khi có nhiều cây và nhiều đặc trưng. Vì vậy, RF là đối chứng bổ sung chứ không mặc định là mô hình tốt nhất.

| **Thuật toán** | **Vai trò**            | **Điểm mạnh chính**              | **Giới hạn cần theo dõi**         |
|----------------|------------------------|----------------------------------|-----------------------------------|
| MNB            | Baseline rất đơn giản  | Nhanh; ít tham số                | Giả định độc lập của n-gram.      |
| LR             | Đối chứng tuyến tính   | Dễ giải thích; xuất xác suất     | Không nắm phụ thuộc dài.          |
| Linear SVM     | Baseline đề xuất chính | Phù hợp TF-IDF thưa/cao chiều    | Không học ngữ cảnh dài.           |
| RF             | Đối chứng phi tuyến    | Khả năng học tương tác đặc trưng | Tốn RAM/thời gian với n-gram lớn. |

Bảng 3.3. Lý do lựa chọn các mô hình Machine Learning cổ điển.

## 3.6. Thiết kế kiến trúc và cấu hình thực nghiệm

APK có nhãn → trích opcode → làm sạch và chia dữ liệu → TF-IDF, Chi-square fit trên train → huấn luyện bốn mô hình → chọn trên validation → fit lại classifier trên train + validation → đánh giá test.

| Thành phần | Cấu hình |
| --- | --- |
| Nhãn | 0: benign, 1: malware |
| Chia dữ liệu | 70/15/15 theo config nhóm; seed 42 |
| N-gram, TF-IDF, Chi-square | Theo feature_config.json của phiên chạy nhóm; không giả định n=2 là unigram + bigram |
| MNB | alpha=1.0 |
| LR | max_iter=1000, class_weight=balanced |
| LinearSVC | C=1.0, class_weight=balanced |
| RF | 200 cây, min_samples_leaf=2, class_weight=balanced_subsample |
| Đánh giá | Accuracy, Precision, Recall, F1, ROC-AUC, FPR, TP/TN/FP/FN, thời gian |

## 3.7. Huấn luyện và lựa chọn mô hình

Bốn mô hình dùng cùng ma trận train và validation. Chọn theo F1 lớp malware trên validation; nếu bằng nhau, xét Recall rồi Precision. Huấn luyện lại classifier được chọn trên train + validation, giữ nguyên vectorizer và selector đã fit trên train. Sau đó đánh giá test độc lập. Không chạy CV trên đặc trưng đã fit trước. Nếu muốn nghiên cứu thêm CV, cần fit toàn bộ bộ biến đổi trong từng fold từ opcode thô.

## 3.8. Tiêu chí đánh giá kết quả

Ma trận nhầm lẫn với malware là lớp dương: TP là APK mã độc được phát hiện đúng, FN là mã độc bị bỏ lọt, FP là APK lành tính bị báo nhầm, TN là APK lành tính được nhận đúng. Các chỉ số được tính như sau:

| **Chỉ số**   | **Công thức**                                 | **Ý nghĩa trong an ninh mạng**              |
|--------------|-----------------------------------------------|---------------------------------------------|
| Accuracy     | (TP + TN) / (TP + TN + FP + FN)               | Tỷ lệ dự đoán đúng toàn bộ.                 |
| Precision    | TP / (TP + FP)                                | Độ tin cậy của cảnh báo mã độc.             |
| Recall / TPR | TP / (TP + FN)                                | Khả năng phát hiện mã độc; thấp gây bỏ lọt. |
| F1-score     | 2 × Precision × Recall / (Precision + Recall) | Cân bằng Precision và Recall.               |
| FPR          | FP / (FP + TN)                                | Tỷ lệ báo động giả đối với ứng dụng lành.   |
| ROC-AUC      | Diện tích dưới ROC                            | Khả năng xếp hạng hai lớp theo ngưỡng.      |
| Thời gian    | Giây / APK, giây huấn luyện                   | Chi phí triển khai và sử dụng thực tế.      |

Bảng 3.5. Các chỉ số cần báo cáo trong kết quả baseline.

Nếu tỷ lệ malware/benign lệch nhiều, Accuracy có thể đánh lừa. Do đó, bảng kết quả chính cần nêu F1, Precision, Recall, số FP, số FN và tập test đã sử dụng. Với LinearSVC, ROC-AUC có thể tính từ decision_function; không nên diễn giải điểm số này như xác suất đã hiệu chỉnh.

## 3.9. Các rủi ro, hạn chế và biện pháp kiểm soát

Thứ nhất, phân tích tĩnh chỉ quan sát mã hiện có trong APK, nên khó phát hiện hành vi tải thêm mã, giải mã lúc chạy, phản xạ hoặc kiểm tra môi trường. Opcode còn chịu tác động của kỹ thuật làm rối (obfuscation), đóng gói và phiên bản công cụ biên dịch; mô hình có thể học dấu vết của bộ thư viện hay công cụ build thay vì hành vi độc hại thực chất.

Thứ hai, tập APK có thể chứa mẫu trùng hoặc gần trùng (ví dụ cùng mã nguồn được đóng gói lại). Nếu dữ liệu tương tự bị phân bổ vào cả train và test, độ chính xác sẽ bị thổi phồng. Cần kiểm tra SHA-256, chuỗi opcode giống hệt, package và malware family nếu có. Tập hợp nhãn cũng có sai số, đặc biệt khi nhãn lấy từ nguồn không được kiểm chứng; phải ghi rõ chính sách xử lý mẫu không chắc nhãn.

Thứ ba, n-gram dài làm tăng số chiều nhanh chóng và có thể suy giảm khả năng khái quát. Vì thế giới hạn từ vựng, min_df, điều chuẩn C, và lựa chọn n cần được áp dụng trong train. Baseline cũng thiếu khả năng biểu diễn quan hệ phụ thuộc xa mà các mô hình học sâu có thể tận dụng; đây chính là cơ sở khoa học của bước so sánh với LSTM/Transformer.

Lưu ý an toàn thực hành: chỉ phân tích các APK có quyền sử dụng trong máy ảo/phòng thí nghiệm cô lập, không cài đặt hoặc chạy trực tiếp mẫu nghi ngờ trên máy cá nhân, không phát tán tập mẫu mã độc qua tài khoản chia sẻ công cộng.

## 3.10. Triển khai thực nghiệm bằng Python

### 3.10.1. Chuẩn bị môi trường và dữ liệu

Cài thư viện bằng `pip install -r requirements.txt`. Tại thư mục gốc repository, đặt sáu file X_train_ml.npz, y_train_ml.npy, X_validation_ml.npz, y_validation_ml.npy, X_test_ml.npz, y_test_ml.npy vào data/output/ml. Kiểm tra artifact_manifest.json, feature_config.json và nguồn gốc ma trận theo pipeline nhóm trước khi chạy.

### 3.10.2. Huấn luyện và đánh giá

```bash
python main.py
python -m unittest discover -s tests -v
```

Mã nguồn đầy đủ: [src/ml_baseline.py](../src/ml_baseline.py). Mô hình đã lưu là classifier trên vector đặc trưng, cần giữ bộ TF-IDF/selector tương ứng.

## 3.11. Kết quả và nhận xét

### Kiểm thử chức năng

Bộ unittest sử dụng dữ liệu giả lập, mỗi tập có 16 mẫu và hai đặc trưng phân biệt hoàn toàn hai lớp. Kết quả dưới đây là mức kỳ vọng của bài kiểm thử; không dùng để đánh giá APK thật.

| Mô hình | Accuracy validation | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| MNB | 1.0 | 1.0 | 1.0 | 1.0 |
| LR | 1.0 | 1.0 | 1.0 | 1.0 |
| Linear SVM | 1.0 | 1.0 | 1.0 | 1.0 |
| RF | 1.0 | 1.0 | 1.0 | 1.0 |

Nếu tất cả mô hình đạt điểm tối đa, ma trận nhầm lẫn kỳ vọng trên test giả lập là TN=8, TP=8, FP=0, FN=0. Kết quả này chỉ kiểm tra chức năng, không chứng minh khả năng phát hiện mã độc thật.

### Bảng kết quả trên dữ liệu thật (chưa thực hiện)

| Mô hình | F1 validation | Recall | Precision | Thời gian train |
| --- | --- | --- | --- | --- |
| MNB | Chưa đo | — | — | — |
| LR | Chưa đo | — | — | — |
| Linear SVM | Chưa đo | — | — | — |
| RF | Chưa đo | — | — | — |

| Mô hình được chọn | Accuracy test | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Chưa chọn | — | — | — | — | — |

Các ma trận thật không có tại đường dẫn đã kiểm tra trên GitHub nhóm; .gitignore loại các file đầu ra. Cần nhận dữ liệu từ nhóm trước khi điền bảng. Kết quả giả lập không dùng thay thế.

## 3.12. Nguyên tắc so sánh với LSTM/Transformer và kết luận mục

Khi so sánh baseline với học sâu, phải dùng cùng tập APK, cùng định nghĩa nhãn, cùng bộ train/validation/test và quy tắc loại trùng. Baseline nhận vector TF-IDF n-gram; LSTM/Transformer có thể nhận chuỗi token và embedding, nhưng không được tiếp cận tập test trong huấn luyện hoặc chọn tham số. Báo cáo nên so sánh thêm số tham số, thời gian train, thời gian dự đoán mỗi APK, bộ nhớ sử dụng và hiệu năng dưới phép tách theo family/time nếu có.

Bài báo tham khảo \[1\] ghi RNN 87%, LSTM 96%, GRU 93%; riêng Bi-LSTM có đoạn văn ghi 96,2% nhưng mục so sánh/kết luận ghi 95,6%. Đây là các con số được báo cáo trong công trình đã xuất bản, không phải kết quả nhóm thực nghiệm, và chưa đủ điều kiện so sánh trực tiếp với baseline tự triển khai. Khi trích dẫn, cần ghi rõ sự không nhất quán Bi-LSTM trong chính bài báo.

Tóm lại, mô hình Machine Learning cổ điển đóng vai trò đường chuẩn thực nghiệm có chi phí thấp, dễ kiểm chứng. Nhóm chọn TF-IDF trên đặc trưng n-gram của pipeline nhóm kết hợp Linear SVM làm baseline khởi đầu và sử dụng Multinomial Naive Bayes, Logistic Regression, Random Forest để đối chiếu. Việc khẳng định mô hình nào tốt nhất chỉ được thực hiện sau khi chạy trên dữ liệu APK đã được làm sạch và đánh giá theo quy trình thống nhất; bước này tạo nền tảng khoa học để đánh giá lợi ích bổ sung của LSTM hoặc Transformer.

## TÀI LIỆU THAM KHẢO

\[1\] A. Lakshmanarao et al., “Android malware detection through opcode sequences using deep learning LSTM and GRU networks,” Indonesian Journal of Electrical Engineering and Computer Science, vol. 38, no. 2, pp. 1106–1114, May 2025. DOI: 10.11591/ijeecs.v38.i2.pp1106-1114. https://ijeecs.iaescore.com/index.php/IJEECS/article/view/40409

\[2\] G. Canfora, A. De Lorenzo, E. Medvet, F. Mercaldo, C. A. Visaggio, “Effectiveness of Opcode ngrams for Detection of Multi Family Android Malware,” IWSMA, 2015. https://arts.units.it/bitstream/11368/2864919/1/2015_IWSMA_OpcodeNGramsForAndroidMalwareDetection.pdf

\[3\] B. Kang, S. Y. Yerima, S. Sezer, K. McLaughlin, “N-gram Opcode Analysis for Android Malware Detection,” arXiv:1612.01445, 2016. https://arxiv.org/abs/1612.01445

\[4\] Androguard, “Parsing Instructions and Bytecode,” tài liệu kỹ thuật trực tuyến. https://androguard.readthedocs.io/en/latest/intro/instructions.html

\[5\] scikit-learn, “Common pitfalls and recommended practices – Data leakage,” tài liệu kỹ thuật. https://scikit-learn.org/stable/common_pitfalls.html

\[6\] scikit-learn, “TfidfVectorizer,” tài liệu API. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

\[7\] Y. Yang et al., “An Android Malware Detection Model Based on DT-SVM,” Security and Communication Networks, 2020. https://doi.org/10.1155/2020/8841233

\[8\] scikit-learn, “StratifiedKFold” và “GridSearchCV,” tài liệu API. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html

## Phụ lục: Giải thích bổ sung và tài liệu nghiên cứu

### Lý do chọn phương pháp

Ứng dụng Android thường được phân phối dưới dạng APK. Trong đó, các tệp DEX chứa bytecode của chương trình. Tài liệu Android Open Source Project [1] mô tả cấu trúc DEX và tập lệnh Dalvik; đây là cơ sở để nhóm đọc các lệnh mà không cần cài đặt ứng dụng. Phân tích tĩnh phù hợp với giai đoạn sàng lọc vì có thể xử lý nhiều tệp theo cùng một quy trình. Tuy nhiên, một chuỗi lệnh chỉ phản ánh phần mã quan sát được chứ không khẳng định ứng dụng có thực hiện hành vi độc hại hay không.

Bài toán đặt ra là phân loại nhị phân: với mỗi APK, dự đoán nhãn 0 (benign) hoặc 1 (malware). Khác với cách tìm một chuỗi lệnh cố định, ML học từ nhiều mẫu đã gán nhãn. Nhóm cần kiểm tra xem thông tin về tần suất và thứ tự gần nhau của các opcode có đủ để phân biệt hai lớp hay không.

### Tổng quan nghiên cứu

| Nghiên cứu | Nội dung liên quan | Áp dụng vào đề tài |
| --- | --- | --- |
| Kang và cộng sự (2016) [2] | Biểu diễn mã Android bằng opcode n-gram | Xây dựng đặc trưng cho ML cổ điển |
| Lakshmanarao và cộng sự (2025) [3] | Khai thác chuỗi opcode bằng các mạng hồi tiếp | Làm cơ sở đối chiếu với học sâu |
| Pendlebury và cộng sự (2019) [4] | Phân tích sai lệch do cách tổ chức dữ liệu đánh giá | Kiểm soát tập train và test |

Phần của nhóm không tái lập nguyên xi các công trình này. Nhóm xây dựng một đường chuẩn trên dữ liệu chung để so sánh với các mô hình học sâu. Các số liệu đã công bố trong bài báo không được dùng thay cho kết quả của nhóm.

### Opcode và N-gram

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

### TF-IDF

TF là số lần đặc trưng xuất hiện trong một APK. IDF giảm ảnh hưởng của đặc trưng có mặt trong nhiều APK. Với biến thể làm trơn, công thức thường dùng là:

$$IDF(t)=\ln\left(\frac{1+N}{1+DF(t)}\right)+1$$

$$TFIDF(t,d)=TF(t,d)\times IDF(t)$$

Ví dụ giả sử N = 4, một đặc trưng có DF = 1, IDF = ln(5/2) + 1 ≈ 1,916; đặc trưng có mặt trong cả 4 mẫu có IDF = 1. Đây là ví dụ số học trước chuẩn hóa, không phải thống kê dữ liệu nhóm. Theo tài liệu scikit-learn [6], phép biến đổi còn có thể dùng TF dưới tuyến tính và chuẩn hóa L2 tùy tham số.

### Lựa chọn đặc trưng Chi-square

Số lượng opcode n-gram có thể rất lớn, nên pipeline nhóm sử dụng Chi-square để xếp hạng đặc trưng không âm theo mối liên hệ với nhãn. Chọn k đặc trưng có điểm cao giúp giảm số chiều. Giá trị k thực tế cần đọc từ cấu hình phiên chạy; không khẳng định lựa chọn này luôn làm tăng F1.

Từ vựng, trọng số IDF và các cột được chọn chỉ được học trên train. Validation và test dùng lại phép biến đổi đã học [7]. Điều này giúp tránh việc thông tin của tập đánh giá ảnh hưởng đến đặc trưng.

### Multinomial Naive Bayes

MNB áp dụng quy tắc Bayes và giả định các đặc trưng độc lập có điều kiện theo lớp. Với vector không âm x, mô hình chọn lớp có điểm log lớn nhất:

$$\hat{y}=\arg\max_c\left[\log P(c)+\sum_j x_j\log P(j|c)\right]$$

Tham số alpha = 1 giúp làm trơn xác suất. MNB là lựa chọn đơn giản để làm mốc ban đầu. Nó có thể nhận TF-IDF không âm trong thực hành, dù mô hình xác suất gốc phù hợp với dữ liệu đếm. Hạn chế là opcode liên tiếp thường phụ thuộc nhau.

### Logistic Regression

Logistic Regression tính điểm tuyến tính z = w·x + b, sau đó chuyển thành xác suất bằng sigmoid:

$$P(y=1|x)=\frac{1}{1+e^{-z}}$$

Nếu xác suất dự đoán vượt ngưỡng mặc định của bộ phân loại, mẫu được gán lớp malware. Mô hình có trọng số riêng cho các đặc trưng, thuận tiện xem xét mức ảnh hưởng của n-gram. Trong code, max_iter = 1000 và class_weight = balanced giúp mô hình có đủ số vòng tối ưu và cân đối ảnh hưởng của lớp ít mẫu. Điều này không bảo đảm tự động xử lý mọi dạng mất cân bằng.

### Linear SVM

SVM tìm một ranh giới phân loại trong không gian đặc trưng. Với SVM tuyến tính, điểm quyết định là:

$$f(x)=w^Tx+b$$

Dấu của điểm quyết định xác định lớp. Tham số C điều chỉnh mức phạt sai số so với điều chuẩn. Với ma trận thưa có nhiều cột, LinearSVC là lựa chọn phù hợp để thử trước. Code dùng C = 1 và class_weight = balanced. LinearSVC mặc định không cung cấp xác suất trực tiếp; khi tính ROC-AUC sử dụng decision_function.

### Random Forest

Random Forest xây dựng nhiều cây quyết định trên các mẫu bootstrap và tập con đặc trưng. Kết quả dự đoán tổng hợp từ các cây. Code dùng 200 cây, min_samples_leaf = 2 và balanced_subsample. RF có thể học quan hệ phi tuyến nhưng thời gian huấn luyện và kích thước mô hình có thể lớn hơn mô hình tuyến tính.

### So sánh và lựa chọn

| Tiêu chí | MNB | LR | Linear SVM | RF |
| --- | --- | --- | --- | --- |
| Kiểu mô hình | Xác suất | Tuyến tính | Tuyến tính | Tập hợp cây |
| Đặc trưng thưa | Phù hợp | Phù hợp | Phù hợp | Có thể dùng |
| Điểm ROC-AUC | Xác suất | Xác suất | Điểm quyết định | Xác suất |
| Vai trò | Mốc đơn giản | Đối chứng | Baseline đề xuất | Đối chứng phi tuyến |

Các nhận xét trên là đặc điểm thuật toán, không phải xếp hạng thực nghiệm. Tham khảo tài liệu thư viện [8–11].

### Ma trận nhầm lẫn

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

### Ví dụ tính toán

Giả sử một tập kiểm tra minh họa có TN = 90, FP = 10, FN = 20, TP = 80. Khi đó Accuracy = 170/200 = 85%, Precision = 80/90 ≈ 88,89%, Recall = 80/100 = 80%, F1 ≈ 84,21%, FPR = 10%. Ví dụ này cho thấy mô hình bỏ sót 20 mẫu mã độc dù Accuracy tương đối cao. Đây là số liệu giả định để giải thích công thức, không phải thực nghiệm.

Trong báo cáo chính, cần xem cả F1, FN và FP. Recall thấp làm tăng nguy cơ bỏ sót mã độc; FPR cao có thể gây nhiều cảnh báo nhầm.

### Kế hoạch nhận xét kết quả

Sau khi có dữ liệu thật, ghi lại số mẫu mỗi lớp trong từng tập, số chiều đặc trưng, cấu hình n-gram và phiên bản thư viện. Từ baseline_validation.csv, so sánh F1 của bốn mô hình và thời gian huấn luyện. Sau đó sử dụng baseline_test.json để nhận xét kết quả của mô hình được chọn.

Nếu Linear SVM tốt hơn các mô hình khác, cần dựa trên số liệu để giải thích lợi ích của ranh giới tuyến tính trong không gian đặc trưng. Nếu RF tốt hơn, có thể xem xét khả năng học tương tác phi tuyến, nhưng không thể khẳng định nguyên nhân chỉ dựa vào F1. Nếu các mô hình gần nhau, cần xét Recall, Precision và chi phí tính toán.

### Bảng đánh giá test

| Mô hình được chọn | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chưa xác định | — | — | — | — | — | — | — |

Các file ma trận thật chưa được cung cấp. Bảng được giữ trống để điền sau thực nghiệm; kết quả kiểm thử chức năng trước đây không được đưa vào bảng này.

### Hạn chế của phương pháp

Thứ nhất, phân tích tĩnh không thể quan sát đầy đủ mã chỉ xuất hiện hoặc hành vi chỉ xảy ra khi chạy. Thứ hai, đặc trưng opcode có thể phản ánh thư viện dùng chung hoặc trình biên dịch thay vì bản chất hành vi. Thứ ba, mô hình học từ mẫu cũ có thể suy giảm khi gặp ứng dụng phát hành ở thời điểm mới.

Nghiên cứu TESSERACT [4] đặt vấn đề về việc đánh giá thiếu thực tế khi phân bố dữ liệu hoặc thứ tự thời gian bị sai lệch. Đối với đề tài này, nhóm nên giữ thông tin nguồn dữ liệu, thời điểm thu thập nếu có và kiểm tra các APK liên quan giữa các tập.

### Hướng phát triển

Có thể thử thay đổi n-gram, số đặc trưng và tham số C bằng validation, nhưng không điều chỉnh dựa trên test. Sau đó so sánh với LSTM/Transformer bằng cùng danh sách APK, nhãn và tập chia. Mô hình học sâu có thể khai thác quan hệ dài hơn nhưng cần đánh giá cả chi phí tính toán. Baseline có vai trò giúp xác định liệu phần tăng độ phức tạp có đem lại cải thiện đáng kể hay không.

### Nguồn tham khảo bổ sung (số trích dẫn trong phụ lục)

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
