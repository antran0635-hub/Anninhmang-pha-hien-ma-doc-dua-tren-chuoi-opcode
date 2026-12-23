# Chạy ứng dụng Android Malware Detector

## 1. Mở dự án

Giải nén toàn bộ thư mục dự án và mở thư mục gốc `Android-Malware-Detection-Complete` bằng Visual Studio Code.

## 2. Tạo môi trường Python (khuyến nghị Python 3.10 hoặc 3.11)

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-demo.txt
```

Nếu PowerShell chặn kích hoạt môi trường, có thể chạy trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

## 3. Chạy ứng dụng

Tại thư mục gốc dự án:

```powershell
streamlit run demo/app.py
```

Không chạy `streamlit run app.py` ở thư mục gốc vì `app.py` nằm trong thư mục `demo`.

## 4. Lưu ý về mô hình và dữ liệu

- APK được phân tích tĩnh bằng Androguard; ứng dụng không cài đặt hay thực thi APK.
- Hai checkpoint `BiLSTM` và `Transformer` được nạp từ `Android-Malware-DL-Baseline/results/models/` theo đúng cấu trúc `model_state_dict`.
- Vocabulary và cấu hình chuỗi nằm tại `anninhmang/data/output/dl/`.
- Tệp vocabulary hiện ghi `data_status: SYNTHETIC_DEMO_ONLY`. Vì vậy, dự đoán DL chỉ là kiểm thử kỹ thuật trên mô hình huấn luyện bằng dữ liệu giả lập, chưa phải bằng chứng mô hình phát hiện mã độc trên APK thật.
- ML Baseline có classifier `.joblib`, nhưng bản ZIP không chứa `tfidf_vectorizer.pkl` và `selected_features.pkl`. Ứng dụng sẽ báo thiếu thành phần thay vì tự tạo xác suất giả. Muốn bật ML cần khôi phục đúng hai artifact đã fit từ dữ liệu huấn luyện gốc.
- Một số JSONL opcode trong `anninhmang/data/output/` đang rỗng trong ZIP, nên không thể tái tạo chính xác vectorizer/selector từ bản ZIP này.
- Trang Thống kê đọc `comparison/output_real/unified_model_comparison.csv` và `comparison/output_real/comparison_metrics.png`.

## 5. Nếu không trích xuất được APK

Kiểm tra đã cài `androguard==4.1.4`, đúng Python environment, và tệp APK có `AndroidManifest.xml` cùng `classes.dex`. Ứng dụng không thay APK thật bằng chuỗi opcode minh họa khi trích xuất thất bại.
