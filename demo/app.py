import hashlib
import json
import pickle
import sys
import tempfile
import time
from html import escape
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
    page_title="Malware Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. CSS GIAO DIỆN
# =========================================================

st.markdown("""
<style>

:root {
    --navy: #1b3470;
    --blue: #2b5fd9;
    --blue-dark: #244fb8;
    --bg: #f4f7fb;
    --line: #dfe7f3;
    --text: #1a2540;
    --muted: #64748b;
}

/* NỀN CHÍNH */

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

footer,
#MainMenu {
    visibility: hidden;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1d3a75 0%, #14264f 100%);
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #cfdcf5 !important;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #f4f7fb;
    border: none;
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: var(--text) !important;
}

.brand {
    text-align: center;
    padding: 6px 0 14px;
}

.brand-name {
    color: #ffffff;
    font-size: 22px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: 12px;
}

.nav-sep {
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    margin: 6px 0 16px;
}

/* NÚT BẤM CHUNG */

.stButton,
div[data-testid="stButton"] {
    width: 100%;
}

.stButton > button {
    width: 100%;
    min-height: 48px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 16px;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--blue);
    color: #ffffff;
    border: none;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: var(--blue-dark);
    color: #ffffff;
}

.stButton > button:disabled {
    background: #b9c6e3 !important;
    color: #ffffff !important;
}

/* NÚT ĐIỀU HƯỚNG TRONG SIDEBAR */

[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    color: #cfdcf5;
    border: none;
    justify-content: flex-start;
    padding: 0 16px;
    min-height: 46px;
    font-size: 17px;
    font-weight: 600;
}

[data-testid="stSidebar"] .stButton > button p {
    color: inherit !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.10);
    color: #ffffff;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--blue);
    color: #ffffff;
}

/* TIÊU ĐỀ TRANG */

.hero {
    display: flex;
    align-items: center;
    gap: 22px;
    margin-bottom: 26px;
}

.hero-title {
    color: var(--text);
    font-size: 34px;
    font-weight: 800;
    line-height: 1.2;
}

.hero-sub {
    color: var(--muted);
    font-size: 16px;
    margin-top: 6px;
}

/* KHUNG NỘI DUNG */

[class*="st-key-panel"] {
    background: #ffffff;
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 14px rgba(27, 52, 112, 0.06);
    padding: 8px 10px;
}

[class*="st-key-panel"] p,
[class*="st-key-panel"] li {
    color: var(--text);
}

.panel-title {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--text);
    font-size: 19px;
    font-weight: 800;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--line);
}

.panel-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: #e6eefc;
    font-size: 17px;
}

/* TAB DẠNG NÚT */

[data-baseweb="tab-list"] {
    gap: 10px;
}

[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none;
}

button[data-baseweb="tab"] {
    background: #eef2f9;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 18px;
    height: auto;
}

button[data-baseweb="tab"] p {
    color: #334155 !important;
    font-weight: 700;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--blue);
    border-color: var(--blue);
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #ffffff !important;
}

[data-baseweb="tab-panel"] {
    padding-top: 14px;
}

/* Ô NHẬP */

.stTextArea [data-baseweb="textarea"],
.stTextArea [data-baseweb="base-input"] {
    background: #ffffff !important;
    border-radius: 10px;
}

.stTextArea [data-baseweb="textarea"] {
    border: 1px solid #c9d4e6;
}

.stTextArea textarea {
    background: #ffffff !important;
    color: var(--text) !important;
    font-family: Consolas, "Courier New", monospace;
    font-size: 14px;
}

.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
}

[data-testid="InputInstructions"] {
    color: var(--muted) !important;
}

/* TẢI FILE */

[data-testid="stFileUploader"] section {
    background: #f6f9ff;
    border: 1.5px dashed #9db7ea;
    border-radius: 12px;
}

[data-testid="stFileUploader"] section * {
    color: #334155 !important;
}

[data-testid="stFileUploader"] section button {
    background: #ffffff;
    border: 1px solid #c9d4e6;
}

/* KẾT QUẢ */

.verdict {
    display: flex;
    align-items: center;
    gap: 26px;
    padding: 6px 6px 22px;
}

.ring {
    width: 128px;
    height: 128px;
    border-radius: 50%;
    border: 9px solid;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.ring-safe { background: #e7f8f0; border-color: #bdeed9; }
.ring-bad  { background: #fdebee; border-color: #f7c5ce; }
.ring-warn { background: #fff6e0; border-color: #fbe0a0; }
.ring-idle { background: #f1f5f9; border-color: #e2e8f0; }

.verdict-title {
    font-size: 38px;
    font-weight: 800;
    line-height: 1.1;
}

.verdict-sub {
    color: #334155;
    font-size: 15px;
    margin-top: 6px;
}

.c-safe { color: #0fa974; }
.c-bad  { color: #e11d48; }
.c-warn { color: #d97706; }
.c-idle { color: #94a3b8; }

.detail {
    border-top: 1px solid var(--line);
    padding-top: 18px;
}

.detail-title {
    color: var(--text);
    font-size: 18px;
    font-weight: 800;
    margin-bottom: 10px;
}

.detail-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    align-items: center;
    padding: 7px 0;
    color: #334155;
    font-size: 16px;
}

.detail-row b {
    color: var(--text);
    font-weight: 600;
}

.pill {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 999px;
    font-weight: 700;
}

.pill-safe { background: #d9f5e8; color: #0b8a5f; }
.pill-bad  { background: #fde4e9; color: #be123c; }
.pill-warn { background: #fdefc9; color: #b45309; }
.pill-idle { background: #eef2f6; color: #64748b; }

.detail-note {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
    margin-top: 10px;
    overflow-wrap: anywhere;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HÀM HỖ TRỢ GIAO DIỆN
# =========================================================

SHIELD_PATH = "M32 4 L56 13 V32 C56 46 46 56 32 61 C18 56 8 46 8 32 V13 Z"

BUG_ICON = (
    '<g fill="#fff" stroke="#fff" stroke-width="2.4" stroke-linecap="round">'
    '<ellipse cx="32" cy="37" rx="8" ry="11" stroke="none"/>'
    '<circle cx="32" cy="23" r="4.5" stroke="none"/>'
    '<path fill="none" d="M24 31 L18 27 M24 38 L17 38 M25 45 L19 49 '
    'M40 31 L46 27 M40 38 L47 38 M39 45 L45 49 M29 19 L26 15 M35 19 L38 15"/>'
    '</g>'
)


def compact(markup):
    """Bỏ thụt lề và dòng trống để Markdown không hiểu nhầm HTML là code block."""
    return "".join(line.strip() for line in markup.splitlines())


def shield_svg(size, fill, stroke, inner="", stroke_w=3):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{SHIELD_PATH}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{stroke_w}" stroke-linejoin="round"/>'
        f'{inner}</svg>'
    )


def page_header(title, subtitle):
    st.markdown(
        compact(f"""
        <div class="hero">
            <div>{shield_svg(76, "#2f66e0", "#cfe0ff", BUG_ICON)}</div>
            <div>
                <div class="hero-title">{title}</div>
                <div class="hero-sub">{subtitle}</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True
    )


def panel_title(text, icon):
    st.markdown(
        f'<div class="panel-title"><span class="panel-icon">{icon}</span>{text}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# 5. TRÍCH XUẤT OPCODE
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
# 6. DỰ ĐOÁN ML BASELINE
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
# 7. DỰ ĐOÁN DEEP LEARNING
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
# 8. LOGIC PHÂN TÍCH (DÙNG CHUNG CHO MỌI NGUỒN DỮ LIỆU)
# =========================================================

# nhãn hiển thị -> kiến trúc DL (None = ML Baseline)
MODELS = {
    "ML Baseline (TF-IDF + Chi²)": None,
    "Deep Learning (BiLSTM)": "BiLSTM",
    "Deep Learning (Transformer)": "Transformer",
}


def parse_opcode_text(text):
    """Mỗi dòng là một method, các opcode cách nhau bằng khoảng trắng."""
    return [
        line.split()
        for line in text.splitlines()
        if line.strip()
    ]


def load_from_file(file_name, raw_bytes):
    if file_name.lower().endswith(".apk"):
        return extract_opcode_methods_from_apk(raw_bytes)

    text = raw_bytes.decode("utf-8", errors="ignore")
    return parse_opcode_text(text), "Tệp văn bản Opcode"


def run_analysis(load_fn, model_label):
    """Nạp dữ liệu -> dự đoán -> lưu kết quả vào session_state."""

    st.session_state.result = None

    start_time = time.perf_counter()

    try:

        with st.spinner("Đang phân tích..."):

            methods, source = load_fn()

            if not methods:

                st.warning(
                    "Không tìm thấy chuỗi opcode hợp lệ trong dữ liệu đầu vào."
                )

                return

            arch = MODELS[model_label]

            if arch is None:
                label, prob, status = predict_ml_baseline(methods)
            else:
                label, prob, status = predict_dl_model(methods, arch)

            st.session_state.result = {
                "label": label,
                "prob": prob,
                "status": status,
                "source": source,
                "model": model_label,
                "simulated": (
                    "Mô phỏng" in status
                    or "Mô phỏng" in source
                ),
                "n_methods": len(methods),
                "n_ops": sum(len(method) for method in methods),
                "elapsed": time.perf_counter() - start_time,
            }

    except Exception as error:

        st.error(f"Không thể phân tích: {error}")


# =========================================================
# 9. SIDEBAR
# =========================================================

NAV_ITEMS = [
    ("Phân tích", "🏠"),
    ("Thống kê", "📊"),
    ("Giới thiệu", "ℹ️"),
]

if "page" not in st.session_state:
    st.session_state.page = "Phân tích"

if "result" not in st.session_state:
    st.session_state.result = None


def render_sidebar():

    model_label = None

    with st.sidebar:

        st.markdown(
            compact(f"""
            <div class="brand">
                {shield_svg(84, "#2f66e0", "#ffffff", BUG_ICON)}
                <div class="brand-name">Malware<br>Detector</div>
            </div>
            <div class="nav-sep"></div>
            """),
            unsafe_allow_html=True
        )

        for name, icon in NAV_ITEMS:

            is_active = st.session_state.page == name

            if st.button(
                f"{icon}  {name}",
                key=f"nav_{name}",
                type="primary" if is_active else "secondary"
            ):

                st.session_state.page = name
                st.rerun()

        if st.session_state.page == "Phân tích":

            st.markdown(
                '<div class="nav-sep" style="margin-top:18px"></div>',
                unsafe_allow_html=True
            )

            model_label = st.selectbox(
                "Mô hình phân tích",
                list(MODELS.keys()),
                key="model_label"
            )

    return model_label


# =========================================================
# 10. TRANG PHÂN TÍCH
# =========================================================

def render_input_panel(model_label):

    with st.container(border=True, key="panel_input"):

        panel_title("Dữ liệu đầu vào", "📝")

        tab_text, tab_file = st.tabs([
            "⌨️  Nhập chuỗi Opcode",
            "📄  Tải file"
        ])

        # --- Nhập chuỗi Opcode ---
        with tab_text:

            text = st.text_area(
                "Chuỗi Opcode",
                placeholder=(
                    "Ví dụ: const/4 invoke-virtual "
                    "move-result-object if-eqz return-void"
                ),
                height=210,
                max_chars=10000,
                label_visibility="collapsed",
                key="opcode_text"
            )

            st.caption(
                "Mỗi dòng là một method, các opcode cách nhau bằng khoảng trắng."
            )

            if st.button(
                "🔍  Phân tích",
                type="primary",
                key="btn_text"
            ):

                if not text.strip():

                    st.session_state.result = None

                    st.warning(
                        "Vui lòng nhập chuỗi opcode trước khi phân tích."
                    )

                else:

                    run_analysis(
                        lambda: (
                            parse_opcode_text(text),
                            "Nhập thủ công theo method"
                        ),
                        model_label
                    )

        # --- Tải file ---
        with tab_file:

            uploaded = st.file_uploader(
                "Chọn tệp",
                type=["apk", "txt"],
                label_visibility="collapsed",
                help=(
                    "APK: phân tích tĩnh, không cài đặt hay thực thi. "
                    "TXT: mỗi dòng là một method."
                )
            )

            raw_bytes = None

            if uploaded is not None:

                raw_bytes = uploaded.getvalue()

                st.caption(
                    f"SHA-256: `{hashlib.sha256(raw_bytes).hexdigest()}`"
                )

            if st.button(
                "🔍  Phân tích",
                type="primary",
                key="btn_file",
                disabled=uploaded is None
            ):

                run_analysis(
                    lambda: load_from_file(uploaded.name, raw_bytes),
                    model_label
                )


def verdict_kind(result):

    if result is None:
        return "idle"

    if result["simulated"]:
        return "warn"

    return "bad" if result["label"] == 1 else "safe"


def verdict_icon(kind, color):

    if kind == "safe":
        return (
            f'<path d="M21 33 L29 41 L44 24" fill="none" stroke="{color}" '
            f'stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    if kind == "bad":
        return (
            f'<path d="M32 19 V35" stroke="{color}" stroke-width="5" '
            f'stroke-linecap="round"/>'
            f'<circle cx="32" cy="44" r="3" fill="{color}"/>'
        )

    if kind == "warn":
        return (
            f'<text x="32" y="44" text-anchor="middle" font-size="28" '
            f'font-weight="800" fill="{color}" '
            f'font-family="Arial, sans-serif">?</text>'
        )

    return "".join(
        f'<circle cx="{x}" cy="34" r="3" fill="{color}"/>'
        for x in (22, 32, 42)
    )


VERDICT_COLORS = {
    "idle": "#94a3b8",
    "safe": "#10b981",
    "bad": "#e11d48",
    "warn": "#d97706",
}


def render_result_panel(result):

    kind = verdict_kind(result)

    if kind == "idle":
        title = "Chưa có kết quả"
        sub = "Nhập dữ liệu rồi bấm Phân tích"
    elif kind == "safe":
        title = "An toàn"
        sub = "Chương trình không phải là mã độc"
    elif kind == "bad":
        title = "Mã độc"
        sub = "Phát hiện dấu hiệu mã độc"
    else:
        guess = "nghi là mã độc" if result["label"] == 1 else "có vẻ an toàn"
        title = "Mô phỏng"
        sub = f"Kết quả minh họa ({guess}), chưa có mô hình thật"

    color = VERDICT_COLORS[kind]

    if result is None:
        model_text = confidence_text = time_text = "—"
        note = ""
    else:
        model_text = escape(result["model"])
        # Độ tin cậy = xác suất của lớp được dự đoán
        confidence = max(result["prob"], 1 - result["prob"]) * 100
        confidence_text = f'<span class="pill pill-{kind}">{confidence:.1f}%</span>'
        time_text = f'{result["elapsed"]:.2f} giây'
        note = (
            f'Dữ liệu: {result["n_methods"]} method, {result["n_ops"]} opcode '
            f'({escape(result["source"])})<br>'
            f'Mô hình: {escape(result["status"])}'
        )

    with st.container(border=True, key="panel_output"):

        panel_title("Kết quả phân tích", "🛡️")

        st.markdown(
            compact(f"""
            <div class="verdict">
                <div class="ring ring-{kind}">
                    {shield_svg(70, "none", color, verdict_icon(kind, color), 3.5)}
                </div>
                <div>
                    <div class="verdict-title c-{kind}">{title}</div>
                    <div class="verdict-sub">{sub}</div>
                </div>
            </div>
            <div class="detail">
                <div class="detail-title">📊 Thông tin chi tiết</div>
                <div class="detail-row"><span>Mô hình phân tích:</span><b>{model_text}</b></div>
                <div class="detail-row"><span>Độ tin cậy:</span><b>{confidence_text}</b></div>
                <div class="detail-row"><span>Thời gian xử lý:</span><b>{time_text}</b></div>
                <div class="detail-note">{note}</div>
            </div>
            """),
            unsafe_allow_html=True
        )


def render_analysis_page(model_label):

    page_header(
        "Phát hiện mã độc dựa trên chuỗi Opcode",
        "Nhập chuỗi opcode hoặc tải file để phân tích và xác định "
        "chương trình có phải là mã độc hay không."
    )

    col_input, col_result = st.columns(2, gap="large")

    # Cột trái chạy trước nên kết quả mới đã nằm trong session_state
    # khi cột phải được vẽ.
    with col_input:
        render_input_panel(model_label)

    with col_result:
        render_result_panel(st.session_state.result)


# =========================================================
# 11. TRANG THỐNG KÊ
# =========================================================

def render_stats_page():

    page_header(
        "Thống kê và so sánh mô hình",
        "Bảng và biểu đồ được đọc từ thư mục comparison/output."
    )

    csv_file = COMP_OUT / "comparison_results.csv"

    if not csv_file.exists():

        with st.container(border=True, key="panel_stats_empty"):

            panel_title("Chưa có kết quả so sánh", "📊")

            st.write(
                "Chưa tìm thấy file `comparison_results.csv`. "
                "Sau khi huấn luyện và đánh giá xong các mô hình, "
                "bảng số liệu và biểu đồ sẽ hiển thị tại đây."
            )

            st.caption(
                "Không dùng dữ liệu mô phỏng thay cho kết quả thực nghiệm chính thức."
            )

        return

    try:
        df_comp = pd.read_csv(csv_file)
    except Exception as error:
        st.error(f"Không thể đọc file kết quả: {error}")
        return

    with st.container(border=True, key="panel_stats_table"):

        panel_title("Bảng kết quả thực nghiệm", "📋")

        st.dataframe(df_comp, hide_index=True)

    st.write("")

    charts = [
        (
            COMP_OUT / "metrics_comparison.png",
            "So sánh Accuracy, Precision, Recall và F1-score"
        ),
        (
            COMP_OUT / "inference_time_comparison.png",
            "So sánh thời gian suy luận trung bình"
        ),
    ]

    columns = st.columns(2, gap="large")

    for column, (path, caption) in zip(columns, charts):

        with column:

            if path.exists():
                st.image(str(path), caption=caption)
            else:
                st.info(f"Chưa có biểu đồ {path.name}")


# =========================================================
# 12. TRANG GIỚI THIỆU
# =========================================================

def render_about_page():

    page_header(
        "Giới thiệu",
        "Phát hiện mã độc Android bằng phân tích tĩnh chuỗi Dalvik Opcode."
    )

    with st.container(border=True, key="panel_about"):

        panel_title("Cách hệ thống hoạt động", "ℹ️")

        st.markdown(
            """
1. **Đầu vào:** tệp APK hoặc chuỗi Dalvik Opcode (mỗi dòng là một method).
2. **Trích xuất:** lấy chuỗi opcode của từng method từ DEX bằng Androguard.
3. **Mã hóa:** chuyển chuỗi opcode thành đặc trưng cho từng mô hình.
4. **Phân loại:** mô hình trả về nhãn **An toàn** hoặc **Mã độc** kèm độ tin cậy.

**Các mô hình:** ML Baseline (TF-IDF + Chi²), BiLSTM và Transformer.

**Lưu ý:** hệ thống chỉ phân tích tĩnh, không cài đặt hay thực thi APK.
Kết quả gắn nhãn *Mô phỏng* chỉ để minh họa giao diện, không phải dự đoán
từ mô hình đã huấn luyện.
            """
        )

        st.caption("Bài tập lớn An ninh mạng - HAUI")


# =========================================================
# 13. ĐIỀU HƯỚNG
# =========================================================

selected_model = render_sidebar()

current_page = st.session_state.page

if current_page == "Phân tích":
    render_analysis_page(selected_model)

elif current_page == "Thống kê":
    render_stats_page()

else:
    render_about_page()
