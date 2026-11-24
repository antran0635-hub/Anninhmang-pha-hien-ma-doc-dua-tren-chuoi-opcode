# Mô hình Machine Learning cổ điển – Baseline

> Nội dung chuyển từ báo cáo Word. Thiết kế gốc dùng 80/20 và CV 5 fold; bản tích hợp `train_baseline.py` giữ split 70/15/15 của nhóm và chọn theo validation, không chạy CV trên đặc trưng đã fit. Kết quả thực nghiệm chưa có.

## 3.1. Mục tiêu và vai trò của mô hình Baseline

Trong đề tài phát hiện mã độc dựa trên chuỗi opcode, nhóm cần kiểm chứng liệu các mẫu lệnh máy xuất hiện trong ứng dụng có chứa đủ thông tin để phân biệt phần mềm độc hại và phần mềm lành tính hay không. Trước khi áp dụng LSTM hoặc Transformer, việc xây dựng một nhóm mô hình Machine Learning cổ điển (baseline) là cần thiết để tạo mốc so sánh công bằng về chất lượng phân loại, thời gian huấn luyện và chi phí tính toán.

Baseline không đồng nghĩa với mô hình có chất lượng kém. Đây là mô hình đơn giản, dễ tái lập, có thể hoạt động hiệu quả với đặc trưng thưa và số lượng mẫu vừa phải. Trong nghiên cứu liên quan, phương pháp trích xuất opcode n-gram kết hợp các bộ phân loại như SVM và Random Forest đã được sử dụng để phát hiện mã độc Android \[2\], \[3\].

- Xây dựng biểu diễn đặc trưng số cho mỗi ứng dụng từ chuỗi opcode, nhất quán giữa tất cả các mô hình.

- Huấn luyện và so sánh bốn bộ phân loại cổ điển; lựa chọn Linear SVM + TF-IDF làm cấu hình baseline chuẩn ban đầu.

- Tạo quy trình đánh giá có thể lặp lại bằng chia dữ liệu có kiểm soát và kiểm định chéo.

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

### 3.3.3. Phân chia tập huấn luyện và kiểm thử

Thiết kế tiêu chuẩn sử dụng 80% dữ liệu để huấn luyện/kiểm định chéo và 20% giữ riêng để kiểm thử cuối cùng, có phân tầng theo nhãn (stratified split). Nếu dữ liệu thực tế còn 2.000 APK duy nhất và cân bằng 1.000/1.000 sau khi lọc, cách chia này tương ứng khoảng 1.600 mẫu train và 400 mẫu test; đây chỉ là ví dụ số học, không phải số lượng đã xác nhận của nhóm.

Khi có metadata về họ mã độc, chiến dịch, nhà phát triển hoặc bộ APK gần trùng, nên ưu tiên chia theo nhóm hoặc theo thời gian để tránh việc những biến thể quá giống nhau xuất hiện ở cả train và test. Mọi phép chọn từ vựng, TF-IDF và lựa chọn đặc trưng phải nằm trong Pipeline và chỉ được fit trên train hoặc fold đang huấn luyện \[5\].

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

Kiến trúc tổng quát được thống nhất như sau: Bộ dữ liệu APK có nhãn → phân tích tĩnh để trích opcode theo phương thức → kiểm tra và làm sạch → chia train/test → sinh opcode n-gram và mã hóa TF-IDF bằng Pipeline → huấn luyện các bộ phân loại → kiểm định chéo trên train → chọn mô hình → đánh giá một lần trên test độc lập.

Hình 3.1. Quy trình baseline dạng tuyến tính (mô tả bằng văn bản; có thể chuyển thành sơ đồ khối ở bản báo cáo tổng hợp).

| **Thành phần**   | **Thông số đề xuất ban đầu**                        | **Giải thích**                                              |
|------------------|-----------------------------------------------------|-------------------------------------------------------------|
| Nhãn             | 0: benign; 1: malware                               | Lớp dương là malware để diễn giải Recall/F1.                |
| Đầu vào          | Tên opcode theo từng phương thức                    | Không ghép n-gram xuyên qua ranh giới phương thức.          |
| N-gram           | (1,2)                                               | Unigram + bigram; thử (1,1), (1,3) ở bước mở rộng.          |
| Vector hóa       | TF-IDF; min_df=2; max_features=20.000               | Fit trên train hoặc từng fold train.                        |
| Tỷ lệ chia       | 80% train; 20% test                                 | Stratified split; ưu tiên group/time split nếu có metadata. |
| Cross-validation | StratifiedKFold 5 folds; seed=42                    | Chọn cấu hình dựa trên F1 lớp malware.                      |
| LinearSVC        | C=1.0; class_weight=balanced                        | Thử C ∈ {0.1, 1, 10} trong train khi cần.                   |
| LR               | max_iter=1000; class_weight=balanced                | Tối ưu tuyến tính, dùng để đối chiếu.                       |
| MNB              | alpha=1.0                                           | Baseline nhẹ và dễ tái lập.                                 |
| RF               | 200 cây; min_samples_leaf=2                         | Giới hạn độ phức tạp ban đầu.                               |
| Đánh giá         | Precision, Recall, F1, Accuracy, ROC-AUC, thời gian | Luôn báo cáo thêm confusion matrix và số FP/FN.             |

Bảng 3.4. Bộ tham số mặc định để khởi động thực nghiệm (không phải kết quả tối ưu đã được xác nhận).

## 3.7. Huấn luyện, kiểm định chéo và lựa chọn mô hình

Để bảo đảm công bằng, bốn thuật toán sử dụng cùng tập APK, cùng cách trích opcode, cùng cấu hình TF-IDF và cùng phương án chia train/test. Trên tập train, thực hiện Stratified 5-fold Cross-Validation: chia train thành năm fold, lần lượt dùng bốn fold để học và một fold để xác thực, sau đó lấy F1 trung bình và độ lệch chuẩn qua năm lần. Tập test được khóa lại, không dùng để lựa chọn mô hình, thay tham số hoặc chọn đặc trưng.

Ưu tiên chọn mô hình theo F1 của lớp malware. Khi hai cấu hình tương đương, xét thêm Recall (tránh bỏ lọt mã độc), Precision (giảm cảnh báo nhầm), thời gian huấn luyện/suy luận và số đặc trưng. Nếu mục tiêu triển khai nhạy với cảnh báo giả, có thể điều chỉnh ngưỡng theo tập validation, nhưng cần công bố rõ cách chọn ngưỡng.

Nếu nhóm có thông tin họ mã độc, cần chạy thêm một lượt đánh giá theo nhóm (GroupKFold/StratifiedGroupKFold) hoặc đánh giá mẫu xuất hiện về sau. Kết quả phân tách ngẫu nhiên thường lạc quan hơn so với bối cảnh đối mặt mẫu mới thực tế; hai loại kết quả không nên trình bày như nhau.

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

## 3.10. Triển khai thực nghiệm bằng Python (mẫu có thể chạy)

### 3.10.1. Chuẩn bị môi trường và dữ liệu

Mã thực nghiệm dưới đây giả định nhóm đã hoàn tất bước trích xuất opcode và lưu tệp opcode_dataset.csv với ba cột sha256, label, opcode_methods; trường opcode_methods là chuỗi JSON gồm nhiều phương thức. Chương trình sẽ chuyển dữ liệu thành văn bản có đánh dấu ranh giới phương thức, sinh unigram + bigram riêng trong từng phương thức, fit TF-IDF trong Pipeline, kiểm định chéo bốn mô hình và đánh giá mô hình được chọn trên test. Để chạy: pip install pandas scikit-learn joblib.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p># Mau tao mot dong du lieu sau khi trich xuat opcode</p>
<p>import json</p>
<p>record = {</p>
<p>"sha256": "&lt;sha256_cua_apk&gt;",</p>
<p>"label": 1,</p>
<p>"opcode_methods": json.dumps([</p>
<p>["const/4", "invoke-virtual", "move-result"],</p>
<p>["if-eqz", "return-void"]</p>
<p>], ensure_ascii=False)</p>
<p>}</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

Đoạn dưới là mã minh họa lấy opcode trực tiếp từ các phương thức DEX bằng Androguard. API cụ thể có thể thay đổi theo phiên bản; cần thử trên một APK hợp pháp và ghi nhận phiên bản trước khi chạy hàng loạt. Chỉ lấy tên lệnh, không xuất toán hạng.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p># Minh hoa buoc trich opcode tu mot APK (chua xu ly hang loat)</p>
<p>from androguard.misc import AnalyzeAPK</p>
<p>apk, dex_list, analysis = AnalyzeAPK("sample.apk")</p>
<p>method_sequences = []</p>
<p>for dex in dex_list:</p>
<p>for cls in dex.get_classes():</p>
<p>for method in cls.get_methods():</p>
<p>if method.get_code() is None:</p>
<p>continue</p>
<p>seq = [ins.get_name() for ins in method.get_instructions()]</p>
<p>if len(seq) &gt;= 15:</p>
<p>method_sequences.append(seq)</p>
<p># Luu method_sequences vao cot opcode_methods (JSON) [1], [4]</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

### 3.10.2. Mã huấn luyện và đánh giá baseline

Khi sao chép sang Google Colab hoặc Python, nhóm chỉ cần đặt tệp CSV trong cùng thư mục thực thi, hoặc thay đường dẫn đọc CSV tương ứng. Code đánh giá tập test đúng một lượt sau khi chọn mô hình bằng điểm F1-CV trên tập train; kết quả số học chỉ xuất hiện sau khi nhóm cung cấp tệp dữ liệu thực tế.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p>import json</p>
<p>import hashlib</p>
<p>import joblib</p>
<p>import pandas as pd</p>
<p>from sklearn.model_selection import train_test_split, StratifiedKFold</p>
<p>from sklearn.model_selection import cross_val_score</p>
<p>from sklearn.pipeline import Pipeline</p>
<p>from sklearn.feature_extraction.text import TfidfVectorizer</p>
<p>from sklearn.naive_bayes import MultinomialNB</p>
<p>from sklearn.linear_model import LogisticRegression</p>
<p>from sklearn.svm import LinearSVC</p>
<p>from sklearn.ensemble import RandomForestClassifier</p>
<p>from sklearn.metrics import classification_report, confusion_matrix</p>
<p>from sklearn.metrics import accuracy_score, precision_score, recall_score</p>
<p>from sklearn.metrics import f1_score, roc_auc_score</p>
<p>SEED = 42</p>
<p>def normalize_methods(raw):</p>
<p>"""Chuan hoa JSON opcode theo tung phuong thuc."""</p>
<p>methods = json.loads(raw) if isinstance(raw, str) else raw</p>
<p>if not isinstance(methods, list):</p>
<p>raise ValueError("opcode_methods phai la danh sach")</p>
<p>result = []</p>
<p>for method in methods:</p>
<p>if isinstance(method, str):</p>
<p>method = method.split()</p>
<p>if not isinstance(method, list):</p>
<p>continue</p>
<p>tokens = [str(t).strip().lower() for t in method if str(t).strip()]</p>
<p>if tokens:</p>
<p>result.append(" ".join(tokens))</p>
<p>return " ||| ".join(result)</p>
<p>def opcode_ngrams(document):</p>
<p>"""Sinh unigram + bigram, khong qua ranh gioi method."""</p>
<p>features = []</p>
<p>for method in document.split("|||"):</p>
<p>tokens = method.strip().split()</p>
<p>for n in (1, 2):</p>
<p>for i in range(len(tokens) - n + 1):</p>
<p>features.append("__".join(tokens[i:i+n]))</p>
<p>return features</p>
<p>df = pd.read_csv("opcode_dataset.csv", dtype={"sha256": str})</p>
<p>need = {"sha256", "label", "opcode_methods"}</p>
<p>if not need.issubset(df.columns):</p>
<p>raise ValueError("Thieu cot: " + str(need - set(df.columns)))</p>
<p>mapping = {"0": 0, "1": 1, "benign": 0, "malware": 1}</p>
<p>df["label"] = df["label"].astype(str).str.strip().str.lower().map(mapping)</p>
<p>if df["label"].isna().any():</p>
<p>raise ValueError("Co nhan label khong hop le")</p>
<p>df["doc"] = df["opcode_methods"].apply(normalize_methods)</p>
<p>df = df[df["doc"].str.len() &gt; 0].copy()</p>
<p>df["signature"] = df["doc"].apply(</p>
<p>lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()</p>
<p>)</p>
<p>for key in ["sha256", "signature"]:</p>
<p>if (df.groupby(key)["label"].nunique() &gt; 1).any():</p>
<p>raise ValueError("Xung dot nhan tren " + key)</p>
<p>df = df.drop_duplicates(subset=["sha256"])</p>
<p>df = df.drop_duplicates(subset=["signature"])</p>
<p>X, y = df["doc"], df["label"].astype(int)</p>
<p>if y.nunique() != 2 or y.value_counts().min() &lt; 10:</p>
<p>raise ValueError("Can 2 lop va du mau moi lop")</p>
<p>X_train, X_test, y_train, y_test = train_test_split(</p>
<p>X, y, test_size=0.2, random_state=SEED, stratify=y</p>
<p>)</p>
<p>models = {</p>
<p>"MNB": MultinomialNB(alpha=1.0),</p>
<p>"LR": LogisticRegression(max_iter=1000, class_weight="balanced"),</p>
<p>"LinearSVM": LinearSVC(C=1.0, class_weight="balanced",</p>
<p>random_state=SEED),</p>
<p>"RF": RandomForestClassifier(n_estimators=200,</p>
<p>min_samples_leaf=2,</p>
<p>class_weight="balanced_subsample",</p>
<p>random_state=SEED, n_jobs=-1),</p>
<p>}</p>
<p>cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)</p>
<p>results = []</p>
<p>pipelines = {}</p>
<p>for name, model in models.items():</p>
<p>pipe = Pipeline([</p>
<p>("tfidf", TfidfVectorizer(analyzer=opcode_ngrams,</p>
<p>min_df=2, max_features=20000,</p>
<p>sublinear_tf=True)),</p>
<p>("model", model)</p>
<p>])</p>
<p>scores = cross_val_score(pipe, X_train, y_train, cv=cv,</p>
<p>scoring="f1", n_jobs=1)</p>
<p>results.append((name, scores.mean(), scores.std()))</p>
<p>pipelines[name] = pipe</p>
<p>cv_table = pd.DataFrame(results, columns=["Mo_hinh", "F1_CV", "Do_lech_chuan"])</p>
<p>print(cv_table.sort_values("F1_CV", ascending=False))</p>
<p>best_name = cv_table.sort_values("F1_CV", ascending=False).iloc[0]["Mo_hinh"]</p>
<p>best = pipelines[best_name]</p>
<p>best.fit(X_train, y_train)</p>
<p>pred = best.predict(X_test)</p>
<p>print("Mo hinh duoc chon:", best_name)</p>
<p>print("Accuracy:", accuracy_score(y_test, pred))</p>
<p>print("Precision:", precision_score(y_test, pred, zero_division=0))</p>
<p>print("Recall:", recall_score(y_test, pred, zero_division=0))</p>
<p>print("F1:", f1_score(y_test, pred, zero_division=0))</p>
<p>print("Confusion [0,1]:\n", confusion_matrix(y_test, pred, labels=[0,1]))</p>
<p>print(classification_report(y_test, pred, zero_division=0))</p>
<p>if hasattr(best, "decision_function"):</p>
<p>score = best.decision_function(X_test)</p>
<p>else:</p>
<p>score = best.predict_proba(X_test)[:, 1]</p>
<p>print("ROC-AUC:", roc_auc_score(y_test, score))</p>
<p>joblib.dump(best, "baseline_opcode_model.joblib")</p>
<p>cv_table.to_csv("baseline_cv.csv", index=False)</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

Giải thích các điểm cần chú ý: (1) Hàm opcode_ngrams chỉ sinh tổ hợp trong cùng một phương thức; (2) Pipeline bảo đảm TF-IDF được học từ dữ liệu train theo từng fold; (3) lọc bản sao opcode y hệt và xung đột nhãn trước khi tách tập; (4) mô hình tốt nhất được chọn theo F1-CV, sau đó fit lại trên train và đo trên test; (5) chương trình xuất bảng baseline_cv.csv và mô hình đã huấn luyện baseline_opcode_model.joblib.

Lưu ý: đoạn code là baseline thực hành tối giản. Nếu có nhiều APK thuộc cùng family hoặc các biến thể gần trùng, phải thay bước chia dữ liệu bằng chia nhóm phù hợp; loại trùng chính xác không giải quyết hoàn toàn rò rỉ giữa các biến thể. Nếu số mẫu ít, cần điều chỉnh n_splits và ngưỡng lọc để mỗi fold còn đủ hai lớp.

## 3.11. Khung bảng báo cáo kết quả và cách nhận xét

Sau khi chạy trên dữ liệu thật, nhóm điền kết quả vào các bảng dưới đây. Không thay các ô trống bằng con số của bài báo tham khảo, vì chúng được đo từ những quy trình khác nhau.

| **Mô hình**         | **F1-CV (mean ± std)** | **Thời gian train** | **Ghi chú**            |
|---------------------|------------------------|---------------------|------------------------|
| MNB                 | Chưa thực nghiệm       | Chưa đo             | TF-IDF n=1–2           |
| Logistic Regression | Chưa thực nghiệm       | Chưa đo             | TF-IDF n=1–2           |
| Linear SVM          | Chưa thực nghiệm       | Chưa đo             | Baseline chính ban đầu |
| Random Forest       | Chưa thực nghiệm       | Chưa đo             | Đối chứng phi tuyến    |

Bảng 3.6. Kết quả kiểm định chéo trên tập huấn luyện (mẫu điền kết quả).

| **Mô hình được chọn** | **Accuracy** | **Precision** | **Recall** | **F1-score** | **ROC-AUC** |
|-----------------------|--------------|---------------|------------|--------------|-------------|
| Chưa chọn             | —            | —             | —          | —            | —           |

Bảng 3.7. Đánh giá cuối cùng trên tập test độc lập (mẫu điền kết quả).

Mẫu nhận xét sau thực nghiệm: “Trên cùng bộ dữ liệu và cùng cấu hình biểu diễn opcode n-gram (1–2) bằng TF-IDF, mô hình ... đạt F1-CV trung bình ..., cao/thấp hơn ... điểm so với ... . Khi đánh giá trên tập test độc lập, mô hình đạt Precision ..., Recall ... và F1 ... ; số mẫu mã độc bị bỏ lọt là FN = ... . Kết quả cho thấy ... . Trong lần thử nghiệm tiếp theo, nhóm sẽ đánh giá thêm trên mẫu thuộc họ mã độc chưa xuất hiện trong tập train để kiểm tra khả năng tổng quát hóa.”

## 3.12. Nguyên tắc so sánh với LSTM/Transformer và kết luận mục

Khi so sánh baseline với học sâu, phải dùng cùng tập APK, cùng định nghĩa nhãn, cùng bộ train/validation/test và quy tắc loại trùng. Baseline nhận vector TF-IDF n-gram; LSTM/Transformer có thể nhận chuỗi token và embedding, nhưng không được tiếp cận tập test trong huấn luyện hoặc chọn tham số. Báo cáo nên so sánh thêm số tham số, thời gian train, thời gian dự đoán mỗi APK, bộ nhớ sử dụng và hiệu năng dưới phép tách theo family/time nếu có.

Bài báo tham khảo \[1\] ghi RNN 87%, LSTM 96%, GRU 93%; riêng Bi-LSTM có đoạn văn ghi 96,2% nhưng mục so sánh/kết luận ghi 95,6%. Đây là các con số được báo cáo trong công trình đã xuất bản, không phải kết quả nhóm thực nghiệm, và chưa đủ điều kiện so sánh trực tiếp với baseline tự triển khai. Khi trích dẫn, cần ghi rõ sự không nhất quán Bi-LSTM trong chính bài báo.

Tóm lại, mô hình Machine Learning cổ điển đóng vai trò đường chuẩn thực nghiệm có chi phí thấp, dễ kiểm chứng. Nhóm chọn TF-IDF trên unigram + bigram kết hợp Linear SVM làm baseline khởi đầu và sử dụng Multinomial Naive Bayes, Logistic Regression, Random Forest để đối chiếu. Việc khẳng định mô hình nào tốt nhất chỉ được thực hiện sau khi chạy trên dữ liệu APK đã được làm sạch và đánh giá theo quy trình thống nhất; bước này tạo nền tảng khoa học để đánh giá lợi ích bổ sung của LSTM hoặc Transformer.

## TÀI LIỆU THAM KHẢO

\[1\] A. Lakshmanarao et al., “Android malware detection through opcode sequences using deep learning LSTM and GRU networks,” Indonesian Journal of Electrical Engineering and Computer Science, vol. 38, no. 2, pp. 1106–1114, May 2025. DOI: 10.11591/ijeecs.v38.i2.pp1106-1114. https://ijeecs.iaescore.com/index.php/IJEECS/article/view/40409

\[2\] G. Canfora, A. De Lorenzo, E. Medvet, F. Mercaldo, C. A. Visaggio, “Effectiveness of Opcode ngrams for Detection of Multi Family Android Malware,” IWSMA, 2015. https://arts.units.it/bitstream/11368/2864919/1/2015_IWSMA_OpcodeNGramsForAndroidMalwareDetection.pdf

\[3\] B. Kang, S. Y. Yerima, S. Sezer, K. McLaughlin, “N-gram Opcode Analysis for Android Malware Detection,” arXiv:1612.01445, 2016. https://arxiv.org/abs/1612.01445

\[4\] Androguard, “Parsing Instructions and Bytecode,” tài liệu kỹ thuật trực tuyến. https://androguard.readthedocs.io/en/latest/intro/instructions.html

\[5\] scikit-learn, “Common pitfalls and recommended practices – Data leakage,” tài liệu kỹ thuật. https://scikit-learn.org/stable/common_pitfalls.html

\[6\] scikit-learn, “TfidfVectorizer,” tài liệu API. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

\[7\] Y. Yang et al., “An Android Malware Detection Model Based on DT-SVM,” Security and Communication Networks, 2020. https://doi.org/10.1155/2020/8841233

\[8\] scikit-learn, “StratifiedKFold” và “GridSearchCV,” tài liệu API. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
