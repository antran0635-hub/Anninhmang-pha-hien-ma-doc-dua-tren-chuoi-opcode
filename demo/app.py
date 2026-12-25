import hashlib
import importlib.util
import json
import logging
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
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
[data-testid="stSidebar"] [data-baseweb="stSelectbox"] div[data-testid="stMarkdownContainer"] p {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #0f172a !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.25) !important;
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
        <div class="hero" translate="no">
            <div class="hero-title">{escape(title)}</div>
            <div class="hero-sub">{escape(subtitle)}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def panel_title(text, icon=""):
    prefix = f"{icon} " if icon else ""
    st.markdown(
        f'<div class="panel-title" translate="no">{prefix}{escape(text)}</div>',
        unsafe_allow_html=True,
    )

# =========================================================
# 5. TRÍCH XUẤT OPCODE
# =========================================================

def extract_opcode_methods_from_apk(apk_bytes):
    """Trích xuất Opcode từ APK bằng worker chạy trong tiến trình riêng."""

    worker_path = ROOT_DIR / "demo" / "extract_worker.py"

    if not worker_path.is_file():
        raise RuntimeError(f"Không tìm thấy worker: {worker_path}")

    if not apk_bytes:
        raise ValueError("File APK rỗng.")

    try:
        with tempfile.TemporaryDirectory(prefix="apk_extract_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            apk_path = tmp_dir / "input.apk"
            result_path = tmp_dir / "result.json"
            apk_path.write_bytes(apk_bytes)

            command = [
                sys.executable,
                str(worker_path),
                str(FE_DIR),
                str(apk_path),
                str(result_path),
            ]

            completed = subprocess.run(
                command,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                check=False,
            )

            if not result_path.exists() or result_path.stat().st_size == 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                raise RuntimeError(
                    "Worker không tạo được kết quả JSON. "
                    f"Exit code: {completed.returncode}. {detail[-1500:]}"
                )

            with result_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)

            if completed.returncode != 0 or not payload.get("ok"):
                detail = payload.get("error", "Không rõ nguyên nhân")
                stderr = (completed.stderr or "").strip()
                raise RuntimeError(
                    f"Không thể trích xuất Opcode: {detail}. "
                    f"{stderr[-1000:]}"
                )

            methods = payload.get("methods")
            if not isinstance(methods, list) or not methods:
                raise RuntimeError("Worker không trả về danh sách Opcode hợp lệ.")

            if any(
                not isinstance(method, list)
                or not method
                or any(not isinstance(op, str) for op in method)
                for method in methods
            ):
                raise RuntimeError("Dữ liệu Opcode do worker trả về không hợp lệ.")

            total_opcodes = sum(len(method) for method in methods)
            truncated = bool(payload.get("truncated", False))

            status = "Pipeline thật (Androguard - Worker)"
            if truncated:
                status += " | Đã giới hạn dữ liệu trích xuất (tối đa 50.000 method / 3.000.000 opcode)"

            logger.info(
                "APK extraction completed: methods=%d, opcodes=%d, truncated=%s",
                len(methods),
                total_opcodes,
                truncated,
            )
            return methods, status

    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            "Trích xuất APK vượt quá thời gian giới hạn 300 giây."
        ) from error

# =========================================================
# 6. DỰ ĐOÁN ML BASELINE
# =========================================================

def _load_fe_module_isolated(rel_file: str, module_alias: str):
    """Nạp trực tiếp module tiền xử lý từ FE_DIR, tránh xung đột tên `src`."""
    target = FE_DIR / rel_file
    if not target.is_file():
        raise RuntimeError(f"Không tìm thấy module tiền xử lý: {target}")
    spec = importlib.util.spec_from_file_location(module_alias, str(target))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Không thể nạp spec cho module: {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict_ml_baseline(methods):
    vec_path = FE_DIR / "data" / "output" / "ml" / "tfidf_vectorizer.pkl"
    sel_path = FE_DIR / "data" / "output" / "ml" / "selected_features.pkl"

    model_candidates = [
        ML_DIR / "results" / "baseline_opcode_model.joblib",
        ML_DIR / "data" / "output" / "baseline" / "baseline_opcode_model.joblib",
    ]
    model_path = next((p for p in model_candidates if p.exists()), model_candidates[0])

    if not (vec_path.exists() and sel_path.exists() and model_path.exists()):
        raise RuntimeError("Thiếu artifact mô hình ML Baseline thật (vectorizer/selector/model).")

    ngram_mod = _load_fe_module_isolated("src/ngram_extractor.py", "fe_isolated_ngram_extractor")
    encode_apk_methods = getattr(ngram_mod, "encode_apk_methods", None)
    if not callable(encode_apk_methods):
        raise RuntimeError("Thiếu hàm encode_apk_methods trong anninhmang/src/ngram_extractor.py.")

    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(sel_path, "rb") as f:
        selected = pickle.load(f)

    selector = selected["selector"] if isinstance(selected, dict) and "selector" in selected else selected
    clf = joblib.load(model_path)

    doc = encode_apk_methods(methods)
    X_new = selector.transform(vectorizer.transform([doc]))
    pred = int(clf.predict(X_new)[0])

    calibrated = False
    if hasattr(clf, "predict_proba"):
        classes = list(getattr(clf, "classes_", []))
        idx = classes.index(1) if 1 in classes else 1
        prob = float(clf.predict_proba(X_new)[0][idx])
        calibrated = True
        prob_note = "xác suất predict_proba (chưa hiệu chuẩn độc lập)"
    elif hasattr(clf, "decision_function"):
        score = float(clf.decision_function(X_new)[0])
        prob = float(1.0 / (1.0 + np.exp(-score)))
        prob_note = "điểm thô qua sigmoid (KHÔNG phải xác suất hiệu chuẩn)"
    else:
        prob = float(pred)
        prob_note = "nhãn rời rạc"

    data_status = "UNVERIFIED_TRAINING_DATA"
    status = f"Mô hình ML ({model_path.name}) | {prob_note} | nguồn dữ liệu: {data_status}"
    st.session_state["model_provenance"] = {
        "model": model_path.name,
        "calibrated": calibrated,
        "probability_note": prob_note,
        "verified_real_apk_training": False,
        "data_status": data_status,
    }
    return pred, prob, status

# =========================================================
# 7. DỰ ĐOÁN DEEP LEARNING
# =========================================================

EXPECTED_DL_SPECS = {
    "bilstm": {
        "num_layers": 2,
        "hidden_dim": 128,
        "bidirectional": True,
        "dropout": 0.3,
        "max_length": 128,
        "vocab_size_expected": 33,
    },
    "transformer": {
        "num_layers": 2,
        "nhead": 4,
        "dim_feedforward": 256,
        "dropout": 0.1,
        "positional_encoding": "sin/cos",
        "max_length": 128,
        "vocab_size_expected": 33,
    },
}


def _load_dl_module_isolated(dl_root: Path, rel_file: str, module_alias: str):
    """Nạp trực tiếp file .py từ Android-Malware-DL-Baseline, tránh xung đột package `src`."""
    target = dl_root / rel_file
    if not target.is_file():
        return None
    spec = importlib.util.spec_from_file_location(module_alias, str(target))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_dl_model_from_checkpoint(ckpt, vocab, arch, state_dict=None):
    arch_l = arch.lower()
    spec = EXPECTED_DL_SPECS.get(arch_l, {})
    cfg = ckpt.get("config") if isinstance(ckpt, dict) else {}
    cfg = cfg if isinstance(cfg, dict) else {}

    emb_weight = state_dict.get("embedding.weight") if isinstance(state_dict, dict) else None
    ckpt_vocab_size = int(emb_weight.shape[0]) if emb_weight is not None and emb_weight.ndim == 2 else None
    ckpt_embed_dim = int(emb_weight.shape[1]) if emb_weight is not None and emb_weight.ndim == 2 else None

    vocab_mapping = (
        vocab.get("token_to_id", {})
        if isinstance(vocab, dict)
        else {}
    )

    vocab_size_from_file = (
        len(vocab_mapping)
        if isinstance(vocab_mapping, dict)
        else 0
    )

    vocab_size = int(
        cfg.get("vocab_size")
        or ckpt_vocab_size
        or vocab_size_from_file
        or 0
    )

    if vocab_size_from_file and vocab_size != vocab_size_from_file:
        raise RuntimeError(
            f"Lệch vocabulary: checkpoint/model={vocab_size}, "
            f"vocabulary.json={vocab_size_from_file}."
        )

    if vocab_size <= 0:
        raise RuntimeError("Không xác định được vocab_size hợp lệ cho mô hình DL.")

    embed_dim = int(
        cfg.get("embed_dim")
        or cfg.get("embedding_dim")
        or ckpt_embed_dim
        or 128
    )
    hidden_dim = int(cfg.get("hidden_dim") or cfg.get("d_model") or spec.get("hidden_dim", 128))
    num_layers = int(cfg.get("num_layers") or spec.get("num_layers", 2))
    dropout = float(cfg.get("dropout") or spec.get("dropout", 0.3))

    num_classes = int(cfg.get("num_classes") or 1)
    if isinstance(state_dict, dict):
        for head_key in ("fc.weight", "classifier.weight", "out_proj.weight", "head.weight"):
            if head_key in state_dict and state_dict[head_key].ndim == 2:
                num_classes = int(state_dict[head_key].shape[0])
                break

    module_candidates = (
        [("src/lstm_model.py", "dl_isolated_lstm"), ("src/models.py", "dl_isolated_models")]
        if arch_l == "bilstm"
        else [("src/transformer_model.py", "dl_isolated_transformer"), ("src/models.py", "dl_isolated_models")]
    )
    cls_names = (
        ["BiLSTMClassifier", "BiLSTMModel", "BiLSTM", "OpcodeBiLSTM"]
        if arch_l == "bilstm"
        else ["TransformerClassifier", "TransformerModel", "Transformer", "OpcodeTransformer"]
    )

    for rel_file, alias in module_candidates:
        mod = _load_dl_module_isolated(DL_DIR, rel_file, alias)
        if mod is None:
            continue
        for cls_name in cls_names:
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            for kwargs in (
                {
                    "vocab_size": vocab_size,
                    "embed_dim": embed_dim,
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "num_classes": num_classes,
                },
                {
                    "vocab_size": vocab_size,
                    "embedding_dim": embed_dim,
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                },
                {
                    "vocab_size": vocab_size,
                    "d_model": embed_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                },
                {"vocab_size": vocab_size},
            ):
                try:
                    model = cls(**kwargs)
                    logger.info("Loaded DL class %s from %s", cls_name, rel_file)
                    return model
                except TypeError:
                    continue

    raise RuntimeError(
        f"Không thể nạp kiến trúc {arch} từ {DL_DIR / 'src'} (từ chối fallback sai kiến trúc)."
    )


def _resolve_dl_checkpoint(arch):
    arch_l = arch.lower()
    locked_candidates = [
        DL_DIR / "results" / "models" / f"{arch_l}_best.pt",
        DL_DIR / "models" / f"{arch_l}_best.pt",
    ]
    for path in locked_candidates:
        if path.exists():
            return path, "locked_results"

    fallback_candidates = [
        DL_DIR / "outputs" / "synthetic_demo" / "models" / f"{arch_l}_best.pt",
    ]
    for base in (
        DL_DIR / "results" / "models",
        DL_DIR / "outputs" / "synthetic_demo" / "models",
        DL_DIR / "models",
    ):
        if base.exists():
            fallback_candidates.extend(sorted(base.glob(f"*{arch_l}*.pt")))

    for path in fallback_candidates:
        if path.exists():
            return path, "fallback_demo"
    return None, "missing"


def _load_strict_compatible_state_dict(model, state_dict, ckpt_name="", arch=""):
    """Chỉ chấp nhận checkpoint khớp đủ khóa và đúng shape; thiếu hoặc lệch kích thước sẽ báo lỗi."""
    if not isinstance(state_dict, dict) or not state_dict:
        raise RuntimeError(f"Checkpoint {ckpt_name} không chứa state_dict hợp lệ.")

    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    ckpt_keys = set(state_dict.keys())

    missing_keys = sorted(model_keys - ckpt_keys)
    unexpected_keys = sorted(ckpt_keys - model_keys)
    shape_mismatches = []

    for k in sorted(model_keys & ckpt_keys):
        ckpt_shape = list(state_dict[k].shape)
        model_shape = list(model_sd[k].shape)
        if ckpt_shape != model_shape:
            shape_mismatches.append({"key": k, "ckpt": ckpt_shape, "model": model_shape})

    report = {
        "ckpt": ckpt_name,
        "arch": arch,
        "loaded_count": len(model_keys & ckpt_keys) - len(shape_mismatches),
        "expected_model_keys": len(model_keys),
        "total_ckpt_keys": len(ckpt_keys),
        "missing_count": len(missing_keys),
        "unexpected_count": len(unexpected_keys),
        "shape_mismatch_count": len(shape_mismatches),
        "missing_sample": missing_keys[:8],
        "unexpected_sample": unexpected_keys[:8],
        "shape_mismatch_sample": shape_mismatches[:8],
    }

    if missing_keys or shape_mismatches:
        raise RuntimeError(
            f"Checkpoint {ckpt_name} ({arch}) không tương thích hoàn toàn: "
            f"missing={len(missing_keys)} ({missing_keys[:5]}), "
            f"shape_mismatch={len(shape_mismatches)} ({shape_mismatches[:3]})."
        )

    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"strict=True phát hiện lệch khóa ở {ckpt_name}: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )

    if unexpected_keys:
        logger.warning("Unexpected keys in checkpoint %s: %s", ckpt_name, unexpected_keys[:8])

    return report


def _logits_to_malware_prob(logits_np: np.ndarray) -> np.ndarray:
    """Chuyển logits sang xác suất lớp mã độc (1) theo số chiều đầu ra."""
    if logits_np.ndim == 0:
        logits_2d = logits_np.reshape(1, 1)
    elif logits_np.ndim == 1:
        logits_2d = logits_np.reshape(-1, 1)
    else:
        logits_2d = logits_np

    num_outputs = logits_2d.shape[-1]
    if num_outputs == 1:
        clipped = np.clip(logits_2d[:, 0], -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    if num_outputs == 2:
        shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
        exp_vals = np.exp(np.clip(shifted, -40.0, 0.0))
        probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
        return probs[:, 1]
    raise RuntimeError(f"Số lớp đầu ra DL không được hỗ trợ: {num_outputs}")


def predict_dl_model(methods, arch):
    logging.info("DL ARCH SELECTED: %s", arch)
    vocab_path = FE_DIR / "data" / "output" / "dl" / "vocabulary.json"
    cfg_path = FE_DIR / "data" / "output" / "dl" / "sequence_config.json"

    ckpt_path, ckpt_tier = _resolve_dl_checkpoint(arch)
    logging.info(
        "DL CHECKPOINT SELECTED: %s | tier=%s",
        ckpt_path,
        ckpt_tier,
    )
    if not (vocab_path.exists() and cfg_path.exists() and ckpt_path is not None):
        raise RuntimeError(
            f"Thiếu vocabulary/sequence_config hoặc checkpoint cho {arch} "
            f"(tier={ckpt_tier}). Không dùng kết quả mô phỏng thay thế."
        )

    import torch

    seq_mod = _load_fe_module_isolated("src/sequence_encoder.py", "fe_isolated_sequence_encoder")
    encode_methods = getattr(seq_mod, "encode_methods", None)
    if not callable(encode_methods):
        raise RuntimeError("Thiếu hàm encode_methods trong anninhmang/src/sequence_encoder.py.")

    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    with open(cfg_path, encoding="utf-8") as f:
        seq_cfg = json.load(f)

    data_status = seq_cfg.get("data_status") or seq_cfg.get("status") or "SYNTHETIC_DEMO_ONLY"
    max_length = int(seq_cfg["max_length"])
    windowing = bool(seq_cfg.get("windowing", False))
    truncation = seq_cfg.get("truncation", "head")

    X_new, window_lengths, unknown_count, was_truncated = encode_methods(
        methods,
        vocab,
        max_length=max_length,
        windowing=windowing,
        truncation=truncation,
    )

    device = torch.device("cpu")
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    ckpt_cfg = raw_ckpt.get("config") if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("config"), dict) else {}
    ckpt_max_len = ckpt_cfg.get("max_length")
    if ckpt_max_len is not None and int(ckpt_max_len) != max_length:
        raise RuntimeError(
            f"Lệch max_length giữa sequence_config ({max_length}) và checkpoint ({ckpt_max_len})."
        )

    load_report = {
        "ckpt": ckpt_path.name,
        "tier": ckpt_tier,
        "data_status": data_status,
        "verified_real_apk_training": False,
        "max_length": max_length,
        "windowing": windowing,
        "truncation": truncation,
        "vocab_size_cfg": len(vocab.get("token_to_id", {})) if isinstance(vocab, dict) else None,
        "input_window_count": len(window_lengths),
        "input_token_count": int(sum(window_lengths)),
        "unknown_token_count": int(unknown_count),
        "was_truncated": bool(was_truncated),
        "best_f1": raw_ckpt.get("best_validation_f1") if isinstance(raw_ckpt, dict) else None,
        "expected_report_spec": EXPECTED_DL_SPECS.get(arch.lower(), {}),
    }

    if isinstance(raw_ckpt, dict) and ("model_state_dict" in raw_ckpt or "state_dict" in raw_ckpt):
        state_dict = raw_ckpt.get("model_state_dict") if "model_state_dict" in raw_ckpt else raw_ckpt.get("state_dict")
        model = _build_dl_model_from_checkpoint(raw_ckpt, vocab, arch, state_dict=state_dict)
        sd_report = _load_strict_compatible_state_dict(
            model, state_dict, ckpt_name=ckpt_path.name, arch=arch
        )
        load_report.update(sd_report)
    elif hasattr(raw_ckpt, "eval"):
        model = raw_ckpt
        load_report["strict_check"] = "serialized_module_object"
    else:
        raise RuntimeError(f"Định dạng checkpoint không hỗ trợ: {type(raw_ckpt)}")

    model.to(device)
    model.eval()

    emb_layer = getattr(model, "embedding", None)
    num_embeddings = (
        int(emb_layer.num_embeddings)
        if emb_layer is not None
        else len(vocab.get("token_to_id", {})) if isinstance(vocab, dict) else 0
    )
    x_np = np.asarray(X_new, dtype=np.int64)
    if x_np.size > 0 and (int(x_np.min()) < 0 or int(x_np.max()) >= num_embeddings):
        raise RuntimeError(
            f"Token ID ngoài phạm vi embedding [0, {num_embeddings - 1}] "
            f"(min={int(x_np.min())}, max={int(x_np.max())})."
        )

    x_tensor = torch.tensor(x_np, dtype=torch.long, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_tensor)
        logits_np = logits.detach().cpu().numpy()
        probs = _logits_to_malware_prob(logits_np)
    load_report["forward_only_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    load_report["output_logits_ndim"] = int(logits_np.ndim)

    st.session_state["dl_load_report"] = load_report
    apk_prob = float(np.mean(probs))
    trunc_note = " | chỉ xét 128 token đầu (no windowing)" if (not windowing and max_length == 128) else ""
    status = (
        f"Checkpoint [{ckpt_tier}] ({ckpt_path.name}) | "
        f"data_status={data_status} (THỬ NGHIỆM){trunc_note}"
    )
    return 1 if apk_prob >= 0.5 else 0, apk_prob, status

# =========================================================
# 8. LOGIC PHÂN TÍCH
# =========================================================

MODELS = {
    "ML Baseline (TF-IDF + Chi²)": None,
    "Deep Learning (BiLSTM)": "BiLSTM",
    "Deep Learning (Transformer)": "Transformer",
}


def parse_opcode_text(text):
    """Tách chuỗi Dalvik Opcode đã chuẩn hóa (mỗi dòng 1 method, không dùng cho Smali thô)."""
    return [line.split() for line in text.splitlines() if line.strip()]


def load_from_file(file_name, raw_bytes):
    if file_name.lower().endswith(".apk"):
        return extract_opcode_methods_from_apk(raw_bytes)
    text = raw_bytes.decode("utf-8", errors="ignore")
    return parse_opcode_text(text), "Tệp văn bản Opcode đã chuẩn hóa"


def run_analysis(load_fn, model_label):
    st.session_state.result = None
    st.session_state.dl_load_report = None
    st.session_state.model_provenance = None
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
                "experimental": True,
                "n_methods": len(methods),
                "n_ops": sum(len(method) for method in methods),
                "elapsed": time.perf_counter() - start_time,
            }
    except Exception as error:
        st.error(f"Không thể phân tích: {error}")
        st.code(traceback.format_exc(), language="python")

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
            st.caption("Mỗi dòng là một method Opcode đã chuẩn hóa (không phải mã Smali thô), cách nhau bằng khoảng trắng.")

            if st.button("🔍  Phân tích", type="primary", key="btn_text"):
                if not text.strip():
                    st.session_state.result = None
                    st.warning("Vui lòng nhập chuỗi opcode trước khi phân tích.")
                else:
                    run_analysis(
                        lambda: (parse_opcode_text(text), "Nhập thủ công Opcode đã chuẩn hóa"),
                        model_label,
                    )

        with tab_file:
            uploaded = st.file_uploader(
                "Chọn tệp",
                type=["apk", "txt"],
                label_visibility="collapsed",
                help="APK: phân tích tĩnh qua worker. TXT: mỗi dòng là 1 method Opcode đã chuẩn hóa.",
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
    if result.get("experimental", True):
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
    elif kind == "warn":
        guess = "nghi mã độc (thử nghiệm)" if result["label"] == 1 else "nghi an toàn (thử nghiệm)"
        title = "Kết quả thử nghiệm"
        sub = f"Chưa xác nhận bằng tập APK thật ({guess})"
    elif kind == "bad":
        title = "Mã độc"
        sub = "Phát hiện dấu hiệu mã độc"
    else:
        title = "An toàn"
        sub = "Chương trình không phải là mã độc"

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
    prov = st.session_state.get("model_provenance")
    if not report and not prov:
        return
    with st.expander("Log nạp mô hình & nguồn dữ liệu", expanded=False):
        if report:
            st.json(report)
        if prov:
            st.json(prov)


def render_analysis_page(model_label):
    page_header(
        "Phát hiện mã độc dựa trên chuỗi Opcode",
        "Nhập chuỗi opcode hoặc tải file để phân tích và xác định chương trình có phải là mã độc hay không.",
    )
    st.warning(
        "Cảnh báo thử nghiệm: Chưa có checkpoint được huấn luyện và xác nhận trên tập APK thật. "
        "Mọi kết quả hiển thị chỉ mang tính thử nghiệm; DL dùng max_length=128, windowing=False, truncation=head."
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
    stats_dir = ROOT_DIR / "comparison" / "output_real"
    csv_path = stats_dir / "unified_model_comparison.csv"

    if csv_path.exists():
        return csv_path, stats_dir

    return None, stats_dir

def render_stats_page():
    csv_file, stats_dir = _find_stats_csv()
    rel_dir = stats_dir.relative_to(ROOT_DIR) if stats_dir.is_relative_to(ROOT_DIR) else stats_dir

    page_header(
        "Thống kê và so sánh mô hình",
        "So s\u00e1nh LR, BiLSTM v\u00e0 Transformer tr\u00ean c\u00f9ng b\u1ed9 d\u1eef li\u1ec7u gi\u1ea3 l\u1eadp: 120 chu\u1ed7i opcode (80 train, 20 validation, 20 test).",
    )
    st.caption(f"Thư mục kết quả: `{rel_dir.as_posix()}`.")
    st.info(
        "Nguồn APK kiểm tra: F-Droid.apk chỉ được sử dụng để kiểm tra "
        "quy trình trích xuất tĩnh Dalvik Opcode bằng Androguard. "
        "APK này không phải tập dữ liệu huấn luyện hoặc kiểm thử dùng "
        "để tính các chỉ số LR, BiLSTM và Transformer. "
        "Kết quả DL được đánh giá trên 120 chuỗi opcode giả lập; "
        "nguồn dữ liệu ML chưa được xác minh độc lập."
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
        panel_title(f"K\u1ebft qu\u1ea3 so s\u00e1nh tr\u00ean d\u1eef li\u1ec7u gi\u1ea3 l\u1eadp ({csv_file.name})", "\U0001F4CB")
        st.dataframe(df_comp, hide_index=True, width="stretch")
        st.caption(
            "LR, BiLSTM v\u00e0 Transformer \u0111\u1ec1u \u0111\u01b0\u1ee3c \u0111\u00e1nh gi\u00e1 tr\u00ean c\u00f9ng b\u1ed9 d\u1eef li\u1ec7u \u200bgi\u1ea3 l\u1eadp: "
            "80 train, 20 validation v\u00e0 20 test; m\u1ed7i t\u1eadp c\u00f3 nh\u00e3n benign/malware c\u00e2n b\u1eb1ng. "
            "K\u1ebft qu\u1ea3 ch\u1ec9 mang t\u00ednh minh h\u1ecda, kh\u00f4ng \u0111\u1ea1i di\u1ec7n hi\u1ec7u n\u0103ng tr\u00ean APK th\u1eadt."
        )

    st.write("")

    overview_candidates = [
        ("comparison_metrics.png", "So sánh hiệu năng mô hình (Accuracy, Precision, Recall, F1)"),
        ("metrics_comparison.png", "So sánh Accuracy, Precision, Recall và F1-score"),
        ("inference_time_comparison.png", "So sánh thời gian suy luận trung bình"),
    ]
    cm_candidates = [
        ("bilstm_confusion_matrix.png", "Ma trận nhầm lẫn - BiLSTM"),
        ("transformer_confusion_matrix.png", "Ma trận nhầm lẫn - Transformer"),
    ]
    overview_dirs = [
        ROOT_DIR / "comparison" / "output_real",
    ]

    cm_dirs = [
        ROOT_DIR / "Android-Malware-DL-Baseline" / "results" / "figures",
    ]

    def _collect(candidates, folders):
        found = []
        for folder in folders:
            for fname, caption in candidates:
                fp = folder / fname
                if fp.exists():
                    found.append((fp, caption))
        return found

    overview_charts = _collect(overview_candidates, overview_dirs)
    cm_charts = _collect(cm_candidates, cm_dirs)

    if overview_charts:
        with st.container(border=True, key="panel_stats_charts"):
            panel_title("Biểu đồ so sánh chỉ số & suy luận", "📈")
            cols = st.columns(min(2, len(overview_charts)), gap="large")
            for idx, (fp, caption) in enumerate(overview_charts):
                with cols[idx % len(cols)]:
                    st.image(str(fp), caption=caption, width="stretch")

    if cm_charts:
        st.write("")
        with st.container(border=True, key="panel_stats_cm"):
            panel_title("Ma trận nhầm lẫn trên tập kiểm thử", "🧩")
            cols = st.columns(min(2, len(cm_charts)), gap="large")
            for idx, (fp, caption) in enumerate(cm_charts):
                with cols[idx % len(cols)]:
                    st.image(str(fp), caption=caption, width="stretch")

    if not overview_charts and not cm_charts:
        st.info("Chưa có biểu đồ so sánh trong thư mục kết quả.")

    ml_val_csv = ML_DIR / "results" / "baseline_validation.csv"
    st.write("")
    with st.expander(
        "Kết quả validation ML (nguồn dữ liệu chưa xác minh độc lập)",
        expanded=False
    ):
        if ml_val_csv.exists():
            try:
                st.dataframe(pd.read_csv(ml_val_csv), hide_index=True, width="stretch")
                st.caption(f"Nguồn: `{ml_val_csv.relative_to(ROOT_DIR).as_posix()}`")
            except Exception as error:
                st.warning(f"Không đọc được {ml_val_csv.name}: {error}")
        else:
            st.info("Chưa có file `Android-Malware-ML-Baseline/results/baseline_validation.csv` (đã loại bỏ bảng viết cứng).")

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
1. **Đầu vào:** tệp APK hoặc chuỗi Dalvik Opcode đã chuẩn hóa (mỗi dòng là một method).
2. **Trích xuất:** chạy worker riêng để lấy chuỗi opcode từ DEX bằng Androguard.
3. **Mã hóa:** chuyển chuỗi opcode thành đặc trưng cho từng mô hình.
4. **Phân loại:** trả về kết quả thử nghiệm kèm độ tin cậy và metadata nạp mô hình.

**Các mô hình:** ML Baseline (TF-IDF + Chi²), BiLSTM và Transformer.

**Lưu ý:** hệ thống chỉ phân tích tĩnh, không cài đặt hay thực thi APK.
Khi chưa có checkpoint huấn luyện và kiểm chứng trên tập APK thật, mọi kết quả đều là **thử nghiệm**.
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
