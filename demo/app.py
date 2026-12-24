import hashlib
import json
import logging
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("malware_demo")

ROOT_DIR = Path(__file__).resolve().parent.parent

FE_DIR = ROOT_DIR / "anninhmang"
ML_DIR = ROOT_DIR / "Android-Malware-ML-Baseline"
DL_DIR = ROOT_DIR / "Android-Malware-DL-Baseline"

COMP_OUT_REAL = ROOT_DIR / "comparison" / "output_real"
COMP_OUT_DEFAULT = ROOT_DIR / "comparison" / "output"
COMP_OUT = COMP_OUT_REAL if COMP_OUT_REAL.exists() else COMP_OUT_DEFAULT

if str(FE_DIR) not in sys.path:
    sys.path.insert(0, str(FE_DIR))

# =========================================================
# 2. CẤU HÌNH STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Malware Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 3. CSS GIAO DIỆN
# =========================================================

st.markdown("""
<style>
:root {
    --navy: #172554;
    --blue: #2563eb;
    --blue-dark: #1d4ed8;
    --bg: #f4f6fa;
    --line: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

footer, #MainMenu {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1320px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1d3a75 0%, #14264f 100%);
    overflow-x: hidden;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    width: 100%;
    overflow: visible;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #e2e8f0 !important;
    font-weight: 600;
    font-size: 14px;
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.35;
    margin-bottom: 6px;
}

/* Fix triệt để chữ trắng khó nhìn trong selectbox & dropdown của sidebar */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    min-height: 44px;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="select"] > div *,
[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-testid="stMarkdownContainer"] p {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    opacity: 1 !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] ul,
[data-baseweb="popover"] li,
[data-baseweb="popover"] * {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    background-color: #ffffff;
}

[data-baseweb="menu"] li:hover,
[data-baseweb="option"][aria-selected="true"] {
    background-color: #e2e8f0 !important;
}

.nav-sep {
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    margin: 10px 0 16px;
}

.stButton, div[data-testid="stButton"] {
    width: 100%;
}

.stButton > button {
    width: 100%;
    min-height: 44px;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--blue);
    color: #ffffff !important;
    border: none;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: var(--blue-dark);
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    color: #dbeafe !important;
    border: none;
    justify-content: flex-start;
    padding: 0 14px;
    min-height: 44px;
    font-size: 16px;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.12);
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--blue);
    color: #ffffff !important;
}

.hero {
    margin-bottom: 22px;
}

.hero-title {
    color: var(--navy);
    font-size: 32px;
    font-weight: 800;
    line-height: 1.25;
}

.hero-sub {
    color: var(--muted);
    font-size: 15px;
    margin-top: 6px;
}

[class*="st-key-panel"] {
    background: #ffffff;
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
    padding: 12px 16px 18px;
}

.panel-title {
    color: var(--navy);
    font-size: 19px;
    font-weight: 700;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--line);
}

[data-baseweb="tab-list"] {
    gap: 8px;
}

[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none;
}

button[data-baseweb="tab"] {
    background: #eef2f9;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 8px 16px;
    height: auto;
}

button[data-baseweb="tab"] p {
    color: #334155 !important;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--blue);
    border-color: var(--blue);
}

button[data-baseweb="tab"][aria-selected="true"] p {
    color: #ffffff !important;
}

.stTextArea [data-baseweb="textarea"],
.stTextArea [data-baseweb="base-input"] {
    background: #ffffff !important;
    border-radius: 10px;
}

.stTextArea textarea {
    background: #ffffff !important;
    color: var(--text) !important;
    font-family: Consolas, "Courier New", monospace;
    font-size: 14px;
}

[data-testid="stFileUploader"] section {
    background: #f8faff;
    border: 1px dashed #9db7ea;
    border-radius: 10px;
}

.verdict {
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 6px 6px 20px;
}

.ring {
    font-size: 42px;
    font-weight: 700;
    width: 96px;
    height: 96px;
    border-radius: 50%;
    border: 7px solid;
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
    font-size: 32px;
    font-weight: 800;
    line-height: 1.1;
}

.verdict-sub {
    color: #475569;
    font-size: 15px;
    margin-top: 6px;
}

.c-safe { color: #0fa974; }
.c-bad  { color: #e11d48; }
.c-warn { color: #d97706; }
.c-idle { color: #94a3b8; }

.detail {
    border-top: 1px solid var(--line);
    padding-top: 16px;
}

.detail-title {
    color: var(--navy);
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 8px;
}

.detail-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    align-items: center;
    padding: 8px 0;
    color: #334155;
    font-size: 15px;
}

.detail-row b {
    color: var(--text);
    font-weight: 600;
}

.pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-weight: 700;
}

.pill-safe { background: #d9f5e8; color: #0b8a5f; }
.pill-bad  { background: #fde4e9; color: #be123c; }
.pill-warn { background: #fdefc9; color: #b45309; }
.pill-idle { background: #eef2f6; color: #64748b; }

.detail-note {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.7;
    margin-top: 10px;
    overflow-wrap: anywhere;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. HÀM HỖ TRỢ GIAO DIỆN
# =========================================================

def compact(markup):
    return "".join(line.strip() for line in markup.splitlines())


def page_header(title, subtitle):
    st.markdown(
        compact(f"""
        <div class="hero">
            <div class="hero-title">{escape(title)}</div>
            <div class="hero-sub">{escape(subtitle)}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def panel_title(text, icon=""):
    prefix = f"{icon} " if icon else ""
    st.markdown(
        f'<div class="panel-title">{prefix}{escape(text)}</div>',
        unsafe_allow_html=True,
    )

# =========================================================
# 5. TRÍCH XUẤT OPCODE
# =========================================================

def extract_opcode_methods_from_apk(apk_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".apk") as tmp:
        tmp.write(apk_bytes)
        tmp_path = Path(tmp.name)

    try:
        from src.opcode_extractor import extract_apk_opcodes

        records = extract_apk_opcodes(str(tmp_path))
        methods = [record["opcodes"] for record in records if record.get("opcodes")]
        if methods:
            return methods, "Pipeline thật (Androguard)"
    except Exception:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)

    sample_methods = [
        ["const/4", "invoke-virtual", "move-result-object", "if-eqz", "return-void"],
        ["new-instance", "invoke-direct", "const-string", "invoke-virtual", "move-result", "return"],
        ["sget-object", "invoke-virtual", "check-cast", "invoke-interface", "return-void"],
    ]
    return sample_methods, "Mô phỏng - chưa trích xuất được Opcode thật"

# =========================================================
# 6. DỰ ĐOÁN ML BASELINE
# =========================================================

def predict_ml_baseline(methods):
    vec_path = FE_DIR / "data" / "output" / "ml" / "tfidf_vectorizer.pkl"
    sel_path = FE_DIR / "data" / "output" / "ml" / "selected_features.pkl"

    model_candidates = [
        ML_DIR / "results" / "baseline_opcode_model.joblib",
        ML_DIR / "data" / "output" / "baseline" / "baseline_opcode_model.joblib",
    ]
    model_path = next((p for p in model_candidates if p.exists()), model_candidates[0])

    if vec_path.exists() and sel_path.exists() and model_path.exists():
        from src.ngram_extractor import encode_apk_methods

        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)
        with open(sel_path, "rb") as f:
            selected = pickle.load(f)

        selector = selected["selector"] if isinstance(selected, dict) and "selector" in selected else selected
        clf = joblib.load(model_path)

        doc = encode_apk_methods(methods)
        X_new = selector.transform(vectorizer.transform([doc]))
        pred = int(clf.predict(X_new)[0])

        if hasattr(clf, "predict_proba"):
            classes = list(getattr(clf, "classes_", []))
            idx = classes.index(1) if 1 in classes else 1
            prob = float(clf.predict_proba(X_new)[0][idx])
        elif hasattr(clf, "decision_function"):
            score = float(clf.decision_function(X_new)[0])
            prob = float(1.0 / (1.0 + np.exp(-score)))
        else:
            prob = float(pred)

        return pred, prob, f"Mô hình thật ({model_path.name})"

    total_ops = sum(len(method) for method in methods)
    prob = min(0.95, max(0.08, (total_ops % 100) / 100.0))
    return 1 if prob >= 0.5 else 0, prob, "Mô phỏng - chưa có model ML thật"

# =========================================================
# 7. DỰ ĐOÁN DEEP LEARNING
# =========================================================


def _build_dl_model_from_checkpoint(ckpt, vocab, arch, state_dict=None):
    import importlib
    import sys
    import torch.nn as nn

    cfg = ckpt.get("config") if isinstance(ckpt, dict) else {}
    cfg = cfg if isinstance(cfg, dict) else {}

    emb_weight = state_dict.get("embedding.weight") if isinstance(state_dict, dict) else None
    ckpt_vocab_size = int(emb_weight.shape[0]) if emb_weight is not None and emb_weight.ndim == 2 else None
    ckpt_embed_dim = int(emb_weight.shape[1]) if emb_weight is not None and emb_weight.ndim == 2 else None

    vocab_size = int(
        cfg.get("vocab_size")
        or ckpt_vocab_size
        or (len(vocab) if isinstance(vocab, dict) else 0)
        or 1000
    )
    embed_dim = int(
        cfg.get("embed_dim")
        or cfg.get("embedding_dim")
        or ckpt_embed_dim
        or 128
    )
    hidden_dim = int(cfg.get("hidden_dim") or cfg.get("d_model") or 128)
    num_layers = int(cfg.get("num_layers") or 2)
    dropout = float(cfg.get("dropout") or 0.3)
    num_classes = int(cfg.get("num_classes") or 1)

    dl_root = str(DL_DIR)
    if dl_root not in sys.path:
        sys.path.insert(0, dl_root)

    for mod_name in ("src.lstm_model", "src.transformer_model", "models", "src.models"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        cls_names = (
            ["BiLSTMClassifier", "BiLSTMModel", "BiLSTM", "OpcodeBiLSTM"]
            if arch.lower() == "bilstm"
            else ["TransformerClassifier", "TransformerModel", "Transformer", "OpcodeTransformer"]
        )
        for cls_name in cls_names:
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            for kwargs in (
                {"vocab_size": vocab_size, "embed_dim": embed_dim, "hidden_dim": hidden_dim, "num_layers": num_layers, "dropout": dropout, "num_classes": num_classes},
                {"vocab_size": vocab_size, "embedding_dim": embed_dim, "hidden_dim": hidden_dim, "num_layers": num_layers, "dropout": dropout},
                {"vocab_size": vocab_size, "d_model": embed_dim, "num_layers": num_layers, "dropout": dropout},
                {"vocab_size": vocab_size},
                {},
            ):
                try:
                    return cls(**kwargs)
                except TypeError:
                    continue

    class FallbackBiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(
                embed_dim, hidden_dim, num_layers=num_layers,
                batch_first=True, bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            emb = self.embedding(x)
            out, _ = self.lstm(emb)
            return self.fc(out.mean(dim=1)).squeeze(-1)

    class FallbackTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            d_model = int(cfg.get("d_model") or embed_dim)
            nhead = int(cfg.get("nhead") or cfg.get("num_heads") or 4)
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead,
                dim_feedforward=int(cfg.get("dim_feedforward") or d_model * 4),
                dropout=dropout, batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.fc = nn.Linear(d_model, num_classes)

        def forward(self, x):
            h = self.embedding(x)
            return self.fc(self.encoder(h).mean(dim=1)).squeeze(-1)

    return FallbackBiLSTM() if arch.lower() == "bilstm" else FallbackTransformer()


def _load_compatible_state_dict(model, state_dict):
    model_sd = model.state_dict()
    filtered = {
        k: v for k, v in state_dict.items()
        if k in model_sd and model_sd[k].shape == v.shape
    }
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    return filtered, missing, unexpected


def predict_dl_model(methods, arch):
    vocab_path = FE_DIR / "data" / "output" / "dl" / "vocabulary.json"
    cfg_path = FE_DIR / "data" / "output" / "dl" / "sequence_config.json"

    ckpt_candidates = []
    for base in (
        DL_DIR / "results" / "models",
        DL_DIR / "outputs" / "synthetic_demo" / "models",
        DL_DIR / "models",
    ):
        if base.exists():
            ckpt_candidates.extend(sorted(base.glob(f"*{arch.lower()}*.pt")))

    if vocab_path.exists() and cfg_path.exists() and ckpt_candidates:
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
            truncation=seq_cfg.get("truncation", "head"),
        )

        device = torch.device("cpu")
        ckpt_path = ckpt_path
        raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        if isinstance(raw_ckpt, dict) and ("model_state_dict" in raw_ckpt or "state_dict" in raw_ckpt):
            state_dict = raw_ckpt.get("model_state_dict") or raw_ckpt.get("state_dict")
            model = _build_dl_model_from_checkpoint(raw_ckpt, vocab, arch, state_dict=state_dict)
            _load_compatible_state_dict(model, state_dict)
        elif hasattr(raw_ckpt, "eval"):
            model = raw_ckpt
        else:
            raise RuntimeError(f"\u0110\u1ecbnh d\u1ea1ng checkpoint kh\u00f4ng h\u1ed7 tr\u1ee3: {type(raw_ckpt)}")

        model.to(device)
        model.eval()

        emb_layer = getattr(model, "embedding", None)
        max_token_id = (emb_layer.num_embeddings - 1) if emb_layer is not None else max(len(vocab) - 1, 0)
        x_tensor = torch.tensor(X_new, dtype=torch.long).clamp(0, max(max_token_id, 0))

        with torch.no_grad():
            logits = model(x_tensor)
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

        apk_prob = float(np.mean(probs))
        return 1 if apk_prob >= 0.5 else 0, apk_prob, f"Checkpoint thật ({ckpt_path.name})"

    total_ops = sum(len(method) for method in methods)
    prob = min(0.97, max(0.06, ((total_ops * 7) % 100) / 100.0))
    return 1 if prob >= 0.5 else 0, prob, f"Mô phỏng ({arch} - chưa có checkpoint thật)"

# =========================================================
# 8. LOGIC PHÂN TÍCH
# =========================================================

MODELS = {
    "ML Baseline (TF-IDF + Chi²)": None,
    "Deep Learning (BiLSTM)": "BiLSTM",
    "Deep Learning (Transformer)": "Transformer",
}


def parse_opcode_text(text):
    return [line.split() for line in text.splitlines() if line.strip()]


def load_from_file(file_name, raw_bytes):
    if file_name.lower().endswith(".apk"):
        return extract_opcode_methods_from_apk(raw_bytes)
    text = raw_bytes.decode("utf-8", errors="ignore")
    return parse_opcode_text(text), "Tệp văn bản Opcode"


def run_analysis(load_fn, model_label):
    st.session_state.result = None
    start_time = time.perf_counter()

    try:
        with st.spinner("Đang phân tích..."):
            methods, source = load_fn()
            if not methods:
                st.warning("Không tìm thấy chuỗi opcode hợp lệ trong dữ liệu đầu vào.")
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
                "simulated": ("Mô phỏng" in status or "Mô phỏng" in source),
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
            """
            <div style="padding: 12px 0 16px; text-align:center;">
                <div style="font-size:22px; font-weight:800; color:#ffffff;">
                    MALWARE DETECTOR
                </div>
                <div style="font-size:12px; color:#cbd5e1; margin-top:5px;">
                    Android Malware Detection
                </div>
            </div>
            <div class="nav-sep"></div>
            """,
            unsafe_allow_html=True,
        )

        for name, icon in NAV_ITEMS:
            is_active = st.session_state.page == name
            if st.button(
                f"{icon}  {name}",
                key=f"nav_{name}",
                type="primary" if is_active else "secondary",
            ):
                st.session_state.page = name
                st.rerun()

        if st.session_state.page == "Phân tích":
            st.markdown('<div class="nav-sep" style="margin-top:18px"></div>', unsafe_allow_html=True)
            model_label = st.selectbox(
                "Mô hình phân tích",
                list(MODELS.keys()),
                key="model_label",
            )

    return model_label

# =========================================================
# 10. TRANG PHÂN TÍCH
# =========================================================

def render_input_panel(model_label):
    with st.container(border=True, key="panel_input"):
        panel_title("Dữ liệu đầu vào", "📝")
        tab_text, tab_file = st.tabs(["⌨️  Nhập chuỗi Opcode", "📄  Tải file"])

        with tab_text:
            text = st.text_area(
                "Chuỗi Opcode",
                placeholder="Ví dụ: const/4 invoke-virtual move-result-object if-eqz return-void",
                height=210,
                max_chars=10000,
                label_visibility="collapsed",
                key="opcode_text",
            )
            st.caption("Mỗi dòng là một method, các opcode cách nhau bằng khoảng trắng.")

            if st.button("🔍  Phân tích", type="primary", key="btn_text"):
                if not text.strip():
                    st.session_state.result = None
                    st.warning("Vui lòng nhập chuỗi opcode trước khi phân tích.")
                else:
                    run_analysis(
                        lambda: (parse_opcode_text(text), "Nhập thủ công theo method"),
                        model_label,
                    )

        with tab_file:
            uploaded = st.file_uploader(
                "Chọn tệp",
                type=["apk", "txt"],
                label_visibility="collapsed",
                help="APK: phân tích tĩnh, không cài đặt hay thực thi. TXT: mỗi dòng là một method.",
            )
            raw_bytes = None
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                st.caption(f"SHA-256: `{hashlib.sha256(raw_bytes).hexdigest()}`")

            if st.button("🔍  Phân tích", type="primary", key="btn_file", disabled=uploaded is None):
                run_analysis(
                    lambda: load_from_file(uploaded.name, raw_bytes),
                    model_label,
                )


def verdict_kind(result):
    if result is None:
        return "idle"
    if result["simulated"]:
        return "warn"
    return "bad" if result["label"] == 1 else "safe"


def verdict_icon(kind, color):
    if kind == "safe":
        return f'<span style="color:{color};">✓</span>'
    if kind == "bad":
        return f'<span style="color:{color};">!</span>'
    if kind == "warn":
        return f'<span style="color:{color};">?</span>'
    return f'<span style="color:{color};">…</span>'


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
        confidence = max(result["prob"], 1 - result["prob"]) * 100
        confidence_text = f'<span class="pill pill-{kind}">{confidence:.1f}%</span>'
        elapsed = float(result.get("elapsed", 0.0))
        time_text = f"{elapsed * 1000:.0f} ms" if elapsed < 1.0 else f"{elapsed:.2f} giây"
        note = (
            f'Dữ liệu: {result["n_methods"]} method, {result["n_ops"]} opcode '
            f'({escape(result["source"])})<br>'
            f'Mô hình: {escape(result["status"])}'
        )

    with st.container(border=True, key="panel_output"):
        panel_title("Kết quả phân tích", "●")
        st.markdown(
            compact(f"""
            <div class="verdict">
                <div class="ring ring-{kind}">{verdict_icon(kind, color)}</div>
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
            unsafe_allow_html=True,
        )


def _render_dl_load_report():
    report = st.session_state.get("dl_load_report")
    if not report:
        return
    with st.expander("Log n\u1ea1p state_dict (DL)", expanded=False):
        st.json(report)


def render_analysis_page(model_label):
    page_header(
        "Phát hiện mã độc dựa trên chuỗi Opcode",
        "Nhập chuỗi opcode hoặc tải file để phân tích và xác định chương trình có phải là mã độc hay không.",
    )
    col_input, col_result = st.columns(2, gap="large")
    with col_input:
        render_input_panel(model_label)
    with col_result:
        render_result_panel(st.session_state.result)
        _render_dl_load_report()

# =========================================================
# 11. TRANG THỐNG KÊ
# =========================================================

def _find_stats_csv():
    candidates = [
        (ROOT_DIR / "comparison" / "output_real" / "unified_model_comparison.csv", ROOT_DIR / "comparison" / "output_real"),
        (ROOT_DIR / "results" / "comparison" / "unified_model_comparison.csv", ROOT_DIR / "results" / "comparison"),
        (ROOT_DIR / "comparison" / "output_real" / "comparison_results.csv", ROOT_DIR / "comparison" / "output_real"),
        (ROOT_DIR / "comparison" / "output" / "comparison_results.csv", ROOT_DIR / "comparison" / "output"),
        (ROOT_DIR / "Android-Malware-DL-Baseline" / "results" / "model_comparison.csv", ROOT_DIR / "Android-Malware-DL-Baseline" / "results"),
        (ROOT_DIR / "Android-Malware-ML-Baseline" / "results" / "baseline_validation.csv", ROOT_DIR / "Android-Malware-ML-Baseline" / "results"),
    ]
    for csv_path, folder in candidates:
        if csv_path.exists():
            return csv_path, folder
    return None, (ROOT_DIR / "comparison" / "output_real")


def render_stats_page():
    csv_file, stats_dir = _find_stats_csv()
    rel_dir = stats_dir.relative_to(ROOT_DIR) if stats_dir.is_relative_to(ROOT_DIR) else stats_dir

    page_header(
        "Thống kê và so sánh mô hình",
        f"Bảng và biểu đồ được đọc từ thư mục {rel_dir.as_posix()}.",
    )

    if csv_file is None:
        with st.container(border=True, key="panel_stats_empty"):
            panel_title("Chưa có kết quả so sánh", "📊")
            st.write("Chưa tìm thấy file so sánh (`unified_model_comparison.csv` hoặc `comparison_results.csv`).")
            st.caption("Không dùng dữ liệu mô phỏng thay cho kết quả thực nghiệm chính thức.")
        return

    try:
        df_comp = pd.read_csv(csv_file)
    except Exception as error:
        st.error(f"Không thể đọc file kết quả: {error}")
        return

    with st.container(border=True, key="panel_stats_table"):
        panel_title(f"Bảng kết quả thực nghiệm ({csv_file.name})", "📋")
        st.dataframe(df_comp, hide_index=True)

    st.write("")

    chart_candidates = [
        ("comparison_metrics.png", "So sánh các chỉ số đánh giá mô hình"),
        ("metrics_comparison.png", "So sánh Accuracy, Precision, Recall và F1-score"),
        ("inference_time_comparison.png", "So sánh thời gian suy luận trung bình"),
        ("bilstm_confusion_matrix.png", "Confusion Matrix - BiLSTM"),
        ("transformer_confusion_matrix.png", "Confusion Matrix - Transformer"),
    ]
    charts = []
    seen = set()
    search_dirs = [
        stats_dir,
        ROOT_DIR / "comparison" / "output_real",
        ROOT_DIR / "results" / "comparison",
        ROOT_DIR / "Android-Malware-DL-Baseline" / "results" / "figures",
    ]
    for folder in search_dirs:
        for fname, caption in chart_candidates:
            p = folder / fname
            if p.exists() and fname not in seen:
                charts.append((p, caption))
                seen.add(fname)

    if charts:
        cols = st.columns(min(2, len(charts)), gap="large")
        for idx, (path, caption) in enumerate(charts):
            with cols[idx % len(cols)]:
                st.image(str(path), caption=caption)
    else:
        st.info("Chưa có biểu đồ so sánh trong thư mục kết quả.")

# =========================================================
# 12. TRANG GIỚI THIỆU
# =========================================================

def render_about_page():
    page_header(
        "Giới thiệu",
        "Phát hiện mã độc Android bằng phân tích tĩnh chuỗi Dalvik Opcode.",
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