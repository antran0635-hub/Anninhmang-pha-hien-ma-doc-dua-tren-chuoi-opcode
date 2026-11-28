
import hashlib
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

FE_DIR = ROOT_DIR / "anninhmang"
ML_DIR = ROOT_DIR / "Android-Malware-ML-Baseline"
DL_DIR = ROOT_DIR / "Android-Malware-DL-Baseline"

COMP_OUT = ROOT_DIR / "comparison" / "output"

if str(FE_DIR) not in sys.path:
    sys.path.insert(0, str(FE_DIR))


# =========================================================
# 2. CẤU HÌNH STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Android Malware Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. CSS GIAO DIỆN
# =========================================================

st.markdown("""
<style>

/* NỀN CHÍNH */

.stApp {
    background: linear-gradient(
        135deg,
        #081525 0%,
        #0d1b2d 55%,
        #10243a 100%
    );
    color: #f1f5f9;
}

/* THANH ĐẦU TRANG */

[data-testid="stHeader"] {
    background: rgba(8, 21, 37, 0.95);
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #101f32;
    border-right: 1px solid #29445f;
}

[data-testid="stSidebar"] * {
    color: #e2eaf4 !important;
}

/* CHỮ */

.stApp p,
.stApp span,
.stApp label,
.stApp li {
    color: #e2eaf4;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 800 !important;
}

/* CAPTION */

[data-testid="stCaptionContainer"] {
    color: #b8c7d9 !important;
}

/* NHÃN INPUT */

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #e2eaf4 !important;
}

/* HERO */

.hero-tag {
    color: #67e8f9 !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

/* THẺ TỔNG QUAN */

.result-card {
    background: #14263b;
    border: 1px solid #2b4965;
    border-radius: 15px;
    padding: 20px;
    min-height: 145px;
    margin-bottom: 12px;
}

.result-title {
    color: #b7c9dc !important;
    font-size: 13px;
    font-weight: 700;
}

.result-value {
    color: #67e8f9 !important;
    font-size: 23px;
    font-weight: 800;
    margin: 12px 0;
}

.result-sub {
    color: #c2d0df !important;
    font-size: 12px;
    line-height: 1.8;
    overflow-wrap: anywhere;
}

/* MÀU KẾT QUẢ */

.safe-text {
    color: #4ade80 !important;
}

.danger-text {
    color: #fb7185 !important;
}

.unknown-text {
    color: #fbbf24 !important;
}

/* NÚT BẤM */

.stButton > button {
    background: linear-gradient(
        90deg,
        #087eaa,
        #2563eb
    );
    color: #ffffff !important;
    border: 1px solid #38bdf8;
    border-radius: 10px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #0e7490;
    color: #ffffff !important;
    border: 1px solid #67e8f9;
}

/* Ô NHẬP */

.stTextInput input,
.stTextArea textarea {
    background: #172a40 !important;
    color: #ffffff !important;
    border: 1px solid #42617e !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #a8bacd !important;
}

/* TẢI FILE */

[data-testid="stFileUploader"] {
    background: #14263b;
    border: 1px dashed #38bdf8;
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: #e2eaf4 !important;
}

[data-testid="stFileUploader"] button {
    color: #ffffff !important;
    background: #12618a !important;
}

/* RADIO */

[data-testid="stRadio"] label {
    color: #e2eaf4 !important;
}

/* TAB */

[data-testid="stTabs"] button {
    color: #cbd5e1 !important;
    font-weight: 700;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #67e8f9 !important;
}

/* BẢNG */

[data-testid="stDataFrame"] {
    border: 1px solid #36536e;
    border-radius: 12px;
}

/* ĐƯỜNG PHÂN CÁCH */

hr {
    border-color: #36536e !important;
}

/* THÔNG BÁO */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9fb2c7 !important;
    font-size: 12px;
    padding: 25px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HEADER
# =========================================================

st.markdown(
    '<p class="hero-tag">CYBER SECURITY • ANDROID ANALYSIS</p>',
    unsafe_allow_html=True
)

st.title("🛡️ Android Malware Detection")

st.write(
    "Hệ thống phát hiện mã độc Android dựa trên chuỗi "
    "Dalvik Opcode, kết hợp Machine Learning và Deep Learning."
)

st.caption(
    "Phân tích tĩnh ứng dụng Android • Bài tập lớn An ninh mạng HAUI"
)

st.divider()


# =========================================================
# 5. THẺ TỔNG QUAN
# =========================================================

overview1, overview2, overview3 = st.columns(3)

with overview1:
    st.markdown("""
    <div class="result-card">
        <div class="result-title">PHƯƠNG PHÁP</div>
        <div class="result-value">Static Analysis</div>
        <div class="result-sub">
            Phân tích tĩnh, không thực thi APK
        </div>
    </div>
    """, unsafe_allow_html=True)

with overview2:
    st.markdown("""
    <div class="result-card">
        <div class="result-title">ĐẶC TRƯNG</div>
        <div class="result-value">Dalvik Opcode</div>
        <div class="result-sub">
            Chuỗi lệnh được trích xuất từ DEX
        </div>
    </div>
    """, unsafe_allow_html=True)

with overview3:
    st.markdown("""
    <div class="result-card">
        <div class="result-title">MÔ HÌNH</div>
        <div class="result-value">ML + DL</div>
        <div class="result-sub">
            Baseline, BiLSTM và Transformer
        </div>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# =========================================================
# 6. SESSION STATE
# =========================================================

if "methods_data" not in st.session_state:
    st.session_state.methods_data = []

if "extract_source" not in st.session_state:
    st.session_state.extract_source = ""


# =========================================================
# 7. TRÍCH XUẤT OPCODE
# =========================================================

def extract_opcode_methods_from_apk(apk_bytes):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".apk"
    ) as tmp:

        tmp.write(apk_bytes)
        tmp_path = Path(tmp.name)

    try:

        # Giữ import theo cấu trúc code ban đầu.
        from src.opcode_extractor import extract_apk_opcodes

        records = extract_apk_opcodes(str(tmp_path))

        methods = [
            record["opcodes"]
            for record in records
            if record.get("opcodes")
        ]

        if methods:
            return methods, "Pipeline thật (Androguard)"

    except Exception as error:

        error_message = str(error)

    finally:

        tmp_path.unlink(missing_ok=True)

    # DỮ LIỆU MINH HỌA KHI PIPELINE CHƯA HOẠT ĐỘNG

    sample_methods = [
        [
            "const/4",
            "invoke-virtual",
            "move-result-object",
            "if-eqz",
            "return-void"
        ],
        [
            "new-instance",
            "invoke-direct",
            "const-string",
            "invoke-virtual",
            "move-result",
            "return"
        ],
        [
            "sget-object",
            "invoke-virtual",
            "check-cast",
            "invoke-interface",
            "return-void"
        ]
    ]

    return sample_methods, "Mô phỏng - chưa trích xuất được Opcode thật"


# =========================================================
# 8. DỰ ĐOÁN ML BASELINE
# =========================================================

def predict_ml_baseline(methods):

    vec_path = (
        FE_DIR / "data" / "output" / "ml"
        / "tfidf_vectorizer.pkl"
    )

    sel_path = (
        FE_DIR / "data" / "output" / "ml"
        / "selected_features.pkl"
    )

    model_path = (
        ML_DIR / "data" / "output" / "baseline"
        / "baseline_opcode_model.joblib"
    )

    if (
        vec_path.exists()
        and sel_path.exists()
        and model_path.exists()
    ):

        from src.ngram_extractor import encode_apk_methods

        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)

        with open(sel_path, "rb") as f:
            selected = pickle.load(f)

        clf = joblib.load(model_path)

        doc = encode_apk_methods(methods)

        X_new = selected["selector"].transform(
            vectorizer.transform([doc])
        )

        pred = int(clf.predict(X_new)[0])

        if hasattr(clf, "predict_proba"):

            prob = float(
                clf.predict_proba(X_new)[0][1]
            )

        elif hasattr(clf, "decision_function"):

            score = float(
                clf.decision_function(X_new)[0]
            )

            prob = float(
                1.0 / (1.0 + np.exp(-score))
            )

        else:

            prob = float(pred)

        return (
            pred,
            prob,
            "Mô hình thật (baseline_opcode_model.joblib)"
        )

    # MÔ PHỎNG - KHÔNG PHẢI DỰ ĐOÁN THỰC TẾ

    total_ops = sum(len(method) for method in methods)

    prob = min(
        0.95,
        max(0.08, (total_ops % 100) / 100.0)
    )

    return (
        1 if prob >= 0.5 else 0,
        prob,
        "Mô phỏng - chưa có model ML thật"
    )


# =========================================================
# 9. DỰ ĐOÁN DEEP LEARNING
# =========================================================

def predict_dl_model(methods, arch):

    vocab_path = (
        FE_DIR / "data" / "output" / "dl"
        / "vocabulary.json"
    )

    cfg_path = (
        FE_DIR / "data" / "output" / "dl"
        / "sequence_config.json"
    )

    models_dir = DL_DIR / "models"

    ckpt_candidates = (
        list(models_dir.glob(f"*{arch.lower()}*.pt"))
        if models_dir.exists()
        else []
    )

    if (
        vocab_path.exists()
        and cfg_path.exists()
        and ckpt_candidates
    ):

        import torch

        from src.sequence_encoder import encode_methods

        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)

        with open(cfg_path, encoding="utf-8") as f:
            seq_cfg = json.load(f)

        X_new, _, _, _ = encode_methods(
            methods,
            vocab,
            max_length=seq_cfg["max_length"],
            windowing=seq_cfg.get("windowing", False),
            truncation=seq_cfg.get("truncation", "head")
        )

        device = torch.device("cpu")

        # Lưu ý: checkpoint cần tương thích với kiến trúc model.
        model = torch.load(
            ckpt_candidates[0],
            map_location=device,
            weights_only=False
        )

        model.eval()

        with torch.no_grad():

            logits = model(
                torch.tensor(
                    X_new,
                    dtype=torch.long
                )
            )

            probs = (
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .reshape(-1)
            )

        apk_prob = float(np.mean(probs))

        return (
            1 if apk_prob >= 0.5 else 0,
            apk_prob,
            f"Checkpoint thật ({ckpt_candidates[0].name})"
        )

    # MÔ PHỎNG - KHÔNG PHẢI DỰ ĐOÁN THỰC TẾ

    total_ops = sum(len(method) for method in methods)

    prob = min(
        0.97,
        max(0.06, ((total_ops * 7) % 100) / 100.0)
    )

    return (
        1 if prob >= 0.5 else 0,
        prob,
        f"Mô phỏng ({arch} - chưa có checkpoint thật)"
    )


# =========================================================
# 10. TẠO TAB
# =========================================================

tab_scan, tab_compare = st.tabs([
    "🔍 PHÂN TÍCH APK",
    "📊 SO SÁNH MÔ HÌNH"
])


# =========================================================
# TAB 1: PHÂN TÍCH APK
# =========================================================

with tab_scan:

    st.header("🔍 Phân tích ứng dụng Android")

    st.write(
        "Tải APK hoặc nhập chuỗi Dalvik Opcode để kiểm tra "
        "khả năng phân loại của các mô hình."
    )

    # SIDEBAR

    st.sidebar.header("⚙️ CẤU HÌNH PHÂN TÍCH")

    selected_models = st.sidebar.multiselect(
        "Chọn mô hình đối chiếu:",
        [
            "ML Baseline (TF-IDF + Chi2)",
            "Deep Learning (BiLSTM)",
            "Deep Learning (Transformer)"
        ],
        default=[
            "ML Baseline (TF-IDF + Chi2)",
            "Deep Learning (BiLSTM)",
            "Deep Learning (Transformer)"
        ]
    )

    st.markdown("### 📂 CHỌN NGUỒN DỮ LIỆU")

    input_mode = st.radio(
        "Bạn muốn phân tích dữ liệu bằng cách nào?",
        [
            "Tải lên tệp ứng dụng (.apk)",
            "Nhập trực tiếp chuỗi Dalvik Opcode mẫu"
        ],
        horizontal=True
    )

    # -----------------------------------------------------
    # TẢI APK
    # -----------------------------------------------------

    if input_mode == "Tải lên tệp ứng dụng (.apk)":

        st.markdown("### 📤 TẢI LÊN ỨNG DỤNG ANDROID")

        uploaded_apk = st.file_uploader(
            "Chọn tệp APK",
            type=["apk"],
            help="Chỉ phân tích tĩnh, không cài đặt hoặc thực thi APK."
        )

        st.caption(
            "Chỉ sử dụng tệp bạn có quyền phân tích."
        )

        if uploaded_apk is not None:

            raw_bytes = uploaded_apk.getvalue()

            sha256_val = hashlib.sha256(
                raw_bytes
            ).hexdigest()

            st.markdown("### 📋 THÔNG TIN TỆP APK")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Tên tệp",
                uploaded_apk.name
            )

            c2.metric(
                "Kích thước",
                f"{len(raw_bytes) / 1024:.1f} KB"
            )

            c3.metric(
                "Định dạng",
                "Android APK"
            )

            st.markdown("**Mã SHA-256:**")

            st.code(
                sha256_val,
                language="text"
            )

            if st.button(
                "🚀 TRÍCH XUẤT OPCODE & PHÂN TÍCH",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Đang phân tích tĩnh APK..."
                ):

                    methods, source = (
                        extract_opcode_methods_from_apk(
                            raw_bytes
                        )
                    )

                    st.session_state.methods_data = methods

                    st.session_state.extract_source = source

    # -----------------------------------------------------
    # NHẬP OPCODE THỦ CÔNG
    # -----------------------------------------------------

    else:

        st.markdown("### ⌨️ NHẬP CHUỖI DALVIK OPCODE")

        sample_text = st.text_area(
            "Mỗi dòng tương ứng với một method:",
            value=(
                "const/4 invoke-virtual move-result-object "
                "if-eqz return-void\n"
                "new-instance invoke-direct const-string "
                "invoke-virtual return"
            ),
            height=150
        )

        if st.button(
            "🚀 PHÂN TÍCH CHUỖI OPCODE",
            type="primary",
            use_container_width=True
        ):

            methods = [
                line.strip().split()
                for line in sample_text.splitlines()
                if line.strip()
            ]

            st.session_state.methods_data = methods

            st.session_state.extract_source = (
                "Nhập thủ công theo method"
            )

    # -----------------------------------------------------
    # HIỂN THỊ KẾT QUẢ TRÍCH XUẤT
    # -----------------------------------------------------

    methods_data = st.session_state.methods_data

    extract_source = st.session_state.extract_source

    if methods_data:

        st.divider()

        st.subheader("1. Kết quả trích xuất Opcode")

        total_ops = sum(
            len(method) for method in methods_data
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Số lượng Method",
            len(methods_data)
        )

        c2.metric(
            "Tổng số Opcode",
            total_ops
        )

        c3.metric(
            "Số lượng Method có dữ liệu",
            sum(bool(method) for method in methods_data)
        )

        st.markdown("**Nguồn trích xuất:**")

        st.info(extract_source)

        preview_lines = [
            f"[Method {i+1}] " + " ".join(method[:25])
            for i, method in enumerate(methods_data[:5])
        ]

        st.code(
            "\n".join(preview_lines),
            language="text"
        )

        if "Mô phỏng" in extract_source:

            st.warning(
                "Dữ liệu Opcode đang được mô phỏng. "
                "Đây chưa phải dữ liệu trích xuất thực tế từ APK."
            )

        st.divider()

        # -------------------------------------------------
        # PHÂN LOẠI
        # -------------------------------------------------

        st.subheader("2. Kết quả phân loại theo mô hình")

        if not selected_models:

            st.info(
                "Hãy chọn ít nhất một mô hình ở thanh bên trái."
            )

        else:

            cols = st.columns(len(selected_models))

            for idx, model_label in enumerate(selected_models):

                start_time = time.perf_counter()

                if "ML Baseline" in model_label:

                    label, prob, status = (
                        predict_ml_baseline(methods_data)
                    )

                elif "BiLSTM" in model_label:

                    label, prob, status = (
                        predict_dl_model(
                            methods_data,
                            "BiLSTM"
                        )
                    )

                else:

                    label, prob, status = (
                        predict_dl_model(
                            methods_data,
                            "Transformer"
                        )
                    )

                elapsed_ms = (
                    time.perf_counter() - start_time
                ) * 1000

                is_simulated = (
                    "Mô phỏng" in status
                    or "Mô phỏng" in extract_source
                )

                if is_simulated:

                    result_class = "unknown-text"
                    result_icon = "⚠️"

                elif label == 1:

                    result_class = "danger-text"
                    result_icon = "⚠️"

                else:

                    result_class = "safe-text"
                    result_icon = "🛡️"

                result_name = (
                    "MALWARE"
                    if label == 1
                    else "BENIGN"
                )

                with cols[idx]:

                    st.markdown(f"""
                    <div class="result-card">

                        <div class="result-title">
                            {model_label}
                        </div>

                        <div class="result-value {result_class}">
                            {result_icon} {result_name}
                        </div>

                        <div class="result-sub">

                            Xác suất mã độc:
                            <b>{prob * 100:.2f}%</b>

                            <br>

                            Thời gian suy luận:
                            <b>{elapsed_ms:.2f} ms</b>

                            <br>

                            Trạng thái:
                            {status}

                        </div>

                    </div>
                    """, unsafe_allow_html=True)

                    if is_simulated:

                        st.warning(
                            "Kết quả mô phỏng, "
                            "không phải dự đoán từ mô hình đã huấn luyện."
                        )

        st.caption(
            "Lưu ý: Chỉ kết quả từ pipeline và mô hình thật "
            "mới được sử dụng làm kết quả phân tích thực tế."
        )


# =========================================================
# TAB 2: SO SÁNH THỰC NGHIỆM
# =========================================================

with tab_compare:

    st.header("📊 So sánh hiệu suất các mô hình")

    st.write(
        "Bảng và biểu đồ được đọc từ thư mục "
        "comparison/output."
    )

    csv_file = (
        COMP_OUT / "comparison_results.csv"
    )

    chart_metrics = (
        COMP_OUT / "metrics_comparison.png"
    )

    chart_time = (
        COMP_OUT / "inference_time_comparison.png"
    )

    if csv_file.exists():

        try:

            df_comp = pd.read_csv(csv_file)

            st.subheader("📋 Bảng kết quả thực nghiệm")

            st.dataframe(
                df_comp,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("📈 Biểu đồ so sánh")

            c_left, c_right = st.columns(2)

            if chart_metrics.exists():

                c_left.image(
                    str(chart_metrics),
                    caption=(
                        "So sánh Accuracy, Precision, "
                        "Recall và F1-score"
                    ),
                    use_container_width=True
                )

            else:

                c_left.info(
                    "Chưa có biểu đồ metrics_comparison.png"
                )

            if chart_time.exists():

                c_right.image(
                    str(chart_time),
                    caption=(
                        "So sánh thời gian suy luận trung bình"
                    ),
                    use_container_width=True
                )

            else:

                c_right.info(
                    "Chưa có biểu đồ inference_time_comparison.png"
                )

        except Exception as error:

            st.error(
                f"Không thể đọc file kết quả: {error}"
            )

    
    else:

        st.warning(
            "CHƯA CÓ DỮ LIỆU THỰC NGHIỆM",
            icon="📊"
        )

        with st.container(border=True):

            st.subheader("📊 Chưa có kết quả so sánh")

            st.write(
                "Hệ thống chưa tìm thấy file "
                "`comparison_results.csv`."
            )

            st.write(
                "Sau khi hoàn thành huấn luyện và đánh giá "
                "các mô hình, bảng số liệu và biểu đồ sẽ "
                "được hiển thị tự động tại khu vực này."
            )

            st.markdown("**Các chỉ số sẽ được trình bày:**")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", "Chưa có")
            col2.metric("Precision", "Chưa có")
            col3.metric("Recall", "Chưa có")
            col4.metric("F1-score", "Chưa có")

        st.info(
            "Lưu ý: Không sử dụng dữ liệu mô phỏng thay cho "
            "kết quả thực nghiệm chính thức."
        )



# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    ANDROID MALWARE DETECTION • HAUI
    <br>
    Static Analysis | Dalvik Opcode |
    Machine Learning | Deep Learning
</div>
""", unsafe_allow_html=True)
