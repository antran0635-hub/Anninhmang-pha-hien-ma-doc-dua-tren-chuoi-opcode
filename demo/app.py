import hashlib
import hmac
import io
import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import deque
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

COMP_OUT = ROOT_DIR / "comparison" / "output_real"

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
    padding-left: 3rem;
    padding-right: 3rem;
    max-width: 1750px;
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
    padding: 14px 0 18px;
}

.brand-name {
    color: #ffffff;
    font-size: 28px;
    font-weight: 800;
    line-height: 1.2;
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

[data-testid="stElementContainer"]:has([data-testid="stButton"]) {
    width: 100% !important;
}

.stButton > button {
    width: 100%;
    min-height: 58px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 19px;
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
    padding: 0 18px;
    min-height: 54px;
    font-size: 19px;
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
    margin-bottom: 30px;
}

.hero-title {
    color: var(--text);
    font-size: 40px;
    font-weight: 800;
    line-height: 1.2;
}

.hero-sub {
    color: var(--muted);
    font-size: 18px;
    margin-top: 8px;
}

/* KHUNG NỘI DUNG */

[class*="st-key-panel"] {
    background: #ffffff;
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 14px rgba(27, 52, 112, 0.06);
    padding: 16px 24px 24px;
}

.st-key-panel_input,
.st-key-panel_output {
    min-height: 740px;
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
    font-size: 25px;
    font-weight: 800;
    padding-bottom: 16px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--line);
}

/* TAB DẠNG NÚT */

[data-testid="stTabs"] [role="tablist"],
[data-baseweb="tab-list"] {
    gap: 12px;
}

[data-testid="stTabs"] [role="tablist"]::after {
    display: none;
}

[data-testid="stTab"] .react-aria-SelectionIndicator,
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
}

[data-testid="stTab"],
button[data-baseweb="tab"] {
    background: #eef2f9 !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    padding: 12px 26px !important;
    height: auto !important;
}

[data-testid="stTab"] p,
button[data-baseweb="tab"] p {
    color: #334155 !important;
    font-size: 19px;
    font-weight: 700;
}

[data-testid="stTab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--blue) !important;
    border-color: var(--blue) !important;
}

[data-testid="stTab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #ffffff !important;
}

[data-testid="stTabPanel"],
[data-baseweb="tab-panel"] {
    padding-top: 18px;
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
    font-size: 17px;
    line-height: 1.6;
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
    gap: 36px;
    padding: 14px 6px 34px;
}

.ring {
    width: 170px;
    height: 170px;
    border-radius: 50%;
    border: 11px solid;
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
    font-size: 54px;
    font-weight: 800;
    line-height: 1.1;
}

.verdict-sub {
    color: #334155;
    font-size: 19px;
    margin-top: 10px;
}

.c-safe { color: #0fa974; }
.c-bad  { color: #e11d48; }
.c-warn { color: #d97706; }
.c-idle { color: #94a3b8; }

.detail {
    border-top: 1px solid var(--line);
    padding-top: 26px;
}

.detail-title {
    color: var(--text);
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 14px;
}

.detail-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    align-items: center;
    padding: 13px 0;
    color: #334155;
    font-size: 20px;
}

.detail-row b {
    color: var(--text);
    font-weight: 600;
}

.pill {
    display: inline-block;
    padding: 4px 18px;
    border-radius: 999px;
    font-weight: 700;
}

.pill-safe { background: #d9f5e8; color: #0b8a5f; }
.pill-bad  { background: #fde4e9; color: #be123c; }
.pill-warn { background: #fdefc9; color: #b45309; }
.pill-idle { background: #eef2f6; color: #64748b; }

.detail-note {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    margin-top: 14px;
    overflow-wrap: anywhere;
}

.side-user {
    color: #cfdcf5;
    font-size: 13px;
    overflow-wrap: anywhere;
    padding: 0 4px 8px;
}

/* Ô NHẬP MẬT KHẨU */

.stTextInput [data-baseweb="input"],
.stTextInput [data-baseweb="base-input"] {
    background: #ffffff !important;
    border-radius: 10px;
}

.stTextInput [data-baseweb="input"] {
    border: 1px solid #c9d4e6;
}

.stTextInput input {
    background: #ffffff !important;
    color: var(--text) !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HÀM HỖ TRỢ GIAO DIỆN
# =========================================================

SHIELD_PATH = "M32 4 L56 13 V32 C56 46 46 56 32 61 C18 56 8 46 8 32 V13 Z"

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
            <div>
                <div class="hero-title">{title}</div>
                <div class="hero-sub">{subtitle}</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True
    )


def panel_title(text):
    st.markdown(
        f'<div class="panel-title">{text}</div>',
        unsafe_allow_html=True
    )


def stretch_button(*args, **kwargs):
    """Nút rộng hết khung; tương thích cả bản Streamlit cũ lẫn mới."""

    try:
        return st.button(*args, width="stretch", **kwargs)
    except TypeError:
        return st.button(*args, use_container_width=True, **kwargs)


# =========================================================
# 4B. BẢO MẬT: CẤU HÌNH, XÁC THỰC, GIỚI HẠN, KIỂM TRA FILE
# =========================================================

logger = logging.getLogger("malware_app")


class UserFacingError(Exception):
    """Lỗi có thông báo an toàn để hiển thị trực tiếp cho người dùng."""


def get_secret(key, default=None):
    """Đọc .streamlit/secrets.toml; thiếu file hoặc thiếu khóa thì dùng mặc định."""

    try:
        return st.secrets[key]
    except Exception:
        return default


# --- Cấu hình: chỉnh trong secrets.toml, không cần sửa code ---

REQUIRE_AUTH = bool(get_secret("require_auth", True))

USER_LIMIT_PER_HOUR = int(get_secret("user_limit_per_hour", 20))
GLOBAL_LIMIT_PER_HOUR = int(get_secret("global_limit_per_hour", 300))
MAX_CONCURRENT_EXTRACT = int(get_secret("max_concurrent_extract", 2))

EXTRACT_TIMEOUT_S = int(get_secret("extract_timeout_s", 90))
WORKER_MEM_MB = int(get_secret("worker_mem_mb", 2048))

MAX_APK_BYTES = int(float(get_secret("max_upload_mb", 50)) * 1024 * 1024)
MAX_TXT_BYTES = 1 * 1024 * 1024

MAX_ZIP_ENTRIES = 20000
MAX_UNCOMPRESSED_BYTES = 600 * 1024 * 1024
MAX_ZIP_RATIO = 150

MAX_TOKENS = 200_000
MAX_TOKEN_LEN = 64
MAX_RESULT_BYTES = 64 * 1024 * 1024


# --- Giới hạn tần suất ---

class RateLimiter:
    """Cửa sổ trượt trong bộ nhớ, dùng chung cho mọi phiên của một tiến trình."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits = {}

    def _recent(self, key, window_s, now):
        hits = self._hits.setdefault(key, deque())

        while hits and now - hits[0] > window_s:
            hits.popleft()

        return hits

    def allow(self, key, limit, window_s):
        """Ghi nhận một lượt. Trả về 0 nếu được phép, ngược lại là số giây phải chờ."""

        now = time.time()

        with self._lock:

            hits = self._recent(key, window_s, now)

            if len(hits) >= limit:
                return int(window_s - (now - hits[0])) + 1

            hits.append(now)

            return 0

    def retry_after(self, key, limit, window_s):
        """Như allow nhưng không ghi nhận lượt mới."""

        now = time.time()

        with self._lock:

            hits = self._recent(key, window_s, now)

            if len(hits) >= limit:
                return int(window_s - (now - hits[0])) + 1

            return 0

    def record(self, key, window_s):
        now = time.time()

        with self._lock:
            self._recent(key, window_s, now).append(now)


@st.cache_resource
def get_limiter():
    return RateLimiter()


@st.cache_resource
def get_extract_slots():
    """Số APK được trích xuất đồng thời trên toàn hệ thống."""

    return threading.BoundedSemaphore(MAX_CONCURRENT_EXTRACT)


def current_user_id():
    """Định danh dùng để tính hạn mức: email > IP (sau proxy) > phiên."""

    user = getattr(st, "user", None)

    if user is not None and getattr(user, "is_logged_in", False):

        email = str(getattr(user, "email", "") or "").lower()

        if email:
            return f"email:{email}"

    try:
        # Chỉ đáng tin khi app nằm sau reverse proxy tự ghi đè header này (Caddy làm vậy).
        forwarded = st.context.headers.get("X-Forwarded-For", "")

        if forwarded:
            return "ip:" + forwarded.split(",")[0].strip()

    except Exception:
        pass

    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()

        if ctx is not None:
            return f"session:{ctx.session_id}"

    except Exception:
        pass

    return "session:unknown"


def check_quota():
    limiter = get_limiter()

    wait = limiter.allow(
        f"quota:{current_user_id()}",
        USER_LIMIT_PER_HOUR,
        3600
    )

    if wait:
        raise UserFacingError(
            f"Bạn đã dùng hết {USER_LIMIT_PER_HOUR} lượt phân tích trong giờ này. "
            f"Vui lòng thử lại sau khoảng {wait // 60 + 1} phút."
        )

    wait = limiter.allow("quota:global", GLOBAL_LIMIT_PER_HOUR, 3600)

    if wait:
        raise UserFacingError(
            "Hệ thống đang quá tải, vui lòng thử lại sau ít phút."
        )


# --- Kiểm tra dữ liệu đầu vào ---

def validate_apk(raw):
    """Chặn tệp giả APK, tệp hỏng và zip bomb trước khi đưa cho parser."""

    if len(raw) > MAX_APK_BYTES:
        raise UserFacingError(
            f"Tệp APK vượt quá giới hạn {MAX_APK_BYTES // (1024 * 1024)} MB."
        )

    # APK thực chất là tệp ZIP nên phải bắt đầu bằng chữ ký PK\x03\x04.
    if raw[:4] != b"PK\x03\x04":
        raise UserFacingError("Tệp không phải APK hợp lệ.")

    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
    except Exception:
        raise UserFacingError("Tệp APK bị hỏng hoặc không đọc được.") from None

    if len(entries) > MAX_ZIP_ENTRIES:
        raise UserFacingError("APK chứa quá nhiều tệp bên trong.")

    names = [entry.filename for entry in entries]

    if any(
        name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/")
        for name in names
    ):
        raise UserFacingError("APK chứa đường dẫn không an toàn.")

    unpacked = sum(entry.file_size for entry in entries)
    packed = sum(entry.compress_size for entry in entries)

    if unpacked > MAX_UNCOMPRESSED_BYTES or (
        unpacked > 50 * 1024 * 1024 and unpacked > max(packed, 1) * MAX_ZIP_RATIO
    ):
        raise UserFacingError("APK có kích thước giải nén bất thường.")

    has_manifest = "AndroidManifest.xml" in names
    has_dex = any(re.fullmatch(r"classes\d*\.dex", name) for name in names)

    if not (has_manifest and has_dex):
        raise UserFacingError(
            "Không tìm thấy AndroidManifest.xml hoặc classes.dex trong tệp."
        )


# --- Xác thực người dùng ---

def require_login():
    """Chặn toàn bộ app cho tới khi đăng nhập (trừ khi require_auth = false)."""

    if not REQUIRE_AUTH:
        return

    # Cách 1: đăng nhập OIDC (ví dụ Google) bằng st.login, cần Streamlit >= 1.42.
    if get_secret("auth") is not None:

        if not hasattr(st, "login"):

            st.error("Cần Streamlit >= 1.42 (và gói Authlib) để dùng đăng nhập Google.")
            st.stop()

        user = st.user

        if getattr(user, "is_logged_in", False):

            email = str(getattr(user, "email", "") or "").lower()
            allowed = [str(item).lower() for item in (get_secret("allowed_emails") or [])]

            denied = (
                getattr(user, "email_verified", True) is False
                or (allowed and email not in allowed)
            )

            if denied:

                page_header("Đăng nhập", "Tài khoản này chưa được cấp quyền sử dụng hệ thống.")
                stretch_button("Đăng xuất", key="btn_denied_logout", on_click=st.logout)
                st.stop()

            return

        page_header("Đăng nhập", "Đăng nhập để sử dụng hệ thống phát hiện mã độc.")

        provider = get_secret("auth_provider")

        with st.container(border=True, key="panel_login"):

            panel_title("Đăng nhập")

            st.write("Dùng tài khoản Google của bạn để tiếp tục.")

            stretch_button(
                "Đăng nhập bằng Google",
                type="primary",
                key="btn_login_google",
                on_click=st.login,
                args=(provider,) if provider else ()
            )

        st.stop()

    # Cách 2: một mật khẩu chung, chỉ nên dùng khi demo.
    password = get_secret("app_password")

    if password:

        if st.session_state.get("authed"):
            return

        page_header("Đăng nhập", "Nhập mật khẩu để sử dụng hệ thống phát hiện mã độc.")

        limiter = get_limiter()
        who = current_user_id()

        with st.container(border=True, key="panel_login"):

            panel_title("Đăng nhập")

            typed = st.text_input(
                "Mật khẩu",
                type="password",
                placeholder="Mật khẩu",
                label_visibility="collapsed",
                key="login_password"
            )

            if stretch_button("Đăng nhập", type="primary", key="btn_login_password"):

                wait = max(
                    limiter.retry_after(f"pwfail:{who}", 5, 600),
                    limiter.retry_after("pwfail:all", 50, 600)
                )

                if wait:

                    st.error(
                        f"Quá nhiều lần thử sai. Thử lại sau {wait // 60 + 1} phút."
                    )

                elif hmac.compare_digest(
                    typed.encode("utf-8"),
                    str(password).encode("utf-8")
                ):

                    st.session_state.authed = True
                    st.rerun()

                else:

                    limiter.record(f"pwfail:{who}", 600)
                    limiter.record("pwfail:all", 600)

                    time.sleep(1)

                    st.error("Mật khẩu không đúng.")

        st.stop()

    # Chưa cấu hình gì: từ chối thay vì để app mở công khai.
    st.error(
        "Chưa cấu hình xác thực. Thêm mục [auth] hoặc app_password vào "
        ".streamlit/secrets.toml. Khi chạy thử nội bộ có thể đặt require_auth = false."
    )
    st.stop()


def render_account_box():
    """Hiển thị tài khoản đang đăng nhập và nút đăng xuất ở sidebar."""

    user = getattr(st, "user", None)

    if user is not None and getattr(user, "is_logged_in", False):

        email = str(getattr(user, "email", "") or "")

        st.markdown(
            '<div class="nav-sep" style="margin-top:18px"></div>'
            f'<div class="side-user">👤 {escape(email)}</div>',
            unsafe_allow_html=True
        )

        stretch_button("🚪  Đăng xuất", key="btn_logout", on_click=st.logout)

    elif st.session_state.get("authed"):

        st.markdown(
            '<div class="nav-sep" style="margin-top:18px"></div>',
            unsafe_allow_html=True
        )

        if stretch_button("🚪  Đăng xuất", key="btn_logout_password"):

            st.session_state.authed = False
            st.rerun()


# =========================================================
# 5. TRÍCH XUẤT OPCODE
# =========================================================

WORKER_SCRIPT = Path(__file__).resolve().parent / "extract_worker.py"

# Biến môi trường được chuyển cho tiến trình con (không chuyển secrets/API key).
WORKER_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "APPDATA",
    "LOCALAPPDATA",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "LD_LIBRARY_PATH",
)


def extract_opcode_methods_from_apk(apk_bytes):
    """Trích xuất opcode trong tiến trình con tách biệt, có timeout và giới hạn RAM."""

    slots = get_extract_slots()

    if not slots.acquire(blocking=False):

        raise UserFacingError(
            "Hệ thống đang xử lý nhiều tệp APK, vui lòng thử lại sau ít phút."
        )

    work_dir = Path(tempfile.mkdtemp(prefix="apk_"))

    try:

        apk_path = work_dir / "sample.apk"
        out_path = work_dir / "result.json"

        apk_path.write_bytes(apk_bytes)

        env = {
            key: os.environ[key]
            for key in WORKER_ENV_KEYS
            if key in os.environ
        }

        env.update({
            "TMPDIR": str(work_dir),
            "TEMP": str(work_dir),
            "TMP": str(work_dir),
            "PYTHONIOENCODING": "utf-8",
            "WORKER_MEM_MB": str(WORKER_MEM_MB),
            "WORKER_CPU_S": str(EXTRACT_TIMEOUT_S),
        })

        completed = subprocess.run(
            [
                sys.executable,
                str(WORKER_SCRIPT),
                str(FE_DIR),
                str(apk_path),
                str(out_path)
            ],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=EXTRACT_TIMEOUT_S,
            check=False
        )

        data = {}

        if (
            out_path.exists()
            and out_path.stat().st_size <= MAX_RESULT_BYTES
        ):

            data = json.loads(out_path.read_text(encoding="utf-8"))

            methods = [
                method
                for method in data.get("methods", [])
                if method
            ]

            if data.get("ok") and methods:

                source = "Pipeline thật (Androguard)"

                if data.get("truncated"):
                    source += " - đã giới hạn số lượng"

                return methods, source

        logger.warning(
            "Trích xuất opcode thất bại (mã thoát %s, lỗi %s): %s",
            completed.returncode,
            data.get("error"),
            completed.stderr[-1500:]
        )

    except subprocess.TimeoutExpired:

        raise UserFacingError(
            f"Phân tích APK vượt quá {EXTRACT_TIMEOUT_S} giây nên đã bị dừng."
        ) from None

    finally:

        slots.release()

        # Xóa tệp tạm ngay sau khi xử lý xong.
        shutil.rmtree(work_dir, ignore_errors=True)

    raise UserFacingError(
        "Không trích xuất được Opcode từ APK bằng Androguard. "
        "Ứng dụng không tự thay bằng dữ liệu minh họa để tránh đưa ra kết quả sai. "
        "Hãy kiểm tra APK, phiên bản androguard và log máy chủ."
    )


# =========================================================
# 6. DỰ ĐOÁN ML BASELINE
# =========================================================

def predict_ml_baseline(methods):
    """Dự đoán ML khi đủ cả vectorizer, selector và classifier đã huấn luyện."""

    vec_path = FE_DIR / "data" / "output" / "ml" / "tfidf_vectorizer.pkl"
    sel_path = FE_DIR / "data" / "output" / "ml" / "selected_features.pkl"
    model_path = ML_DIR / "results" / "baseline_opcode_model.joblib"

    missing = [path.name for path in (vec_path, sel_path, model_path) if not path.is_file()]
    if missing:
        raise UserFacingError(
            "ML Baseline chưa thể dự đoán vì thiếu thành phần: "
            + ", ".join(missing)
            + ". ZIP hiện có classifier nhưng thiếu vectorizer/selector đã fit. "
            "Không dùng xác suất mô phỏng thay cho kết quả thật."
        )

    from src.ngram_extractor import encode_apk_methods

    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(sel_path, "rb") as f:
        selected = pickle.load(f)
    clf = joblib.load(model_path)

    doc = encode_apk_methods(methods)
    X_new = selected["selector"].transform(vectorizer.transform([doc]))
    if X_new.shape[1] != getattr(clf, "n_features_in_", X_new.shape[1]):
        raise UserFacingError("Số đặc trưng sau tiền xử lý không khớp với mô hình ML.")

    pred = int(clf.predict(X_new)[0])
    if hasattr(clf, "predict_proba"):
        prob = float(clf.predict_proba(X_new)[0][1])
    elif hasattr(clf, "decision_function"):
        score = float(clf.decision_function(X_new)[0])
        prob = float(1.0 / (1.0 + np.exp(-score)))
    else:
        prob = float(pred)

    return pred, prob, "Logistic Regression (classifier + TF-IDF + Chi-square)"


def _load_model_module(module_name, file_path):
    """Nạp module kiến trúc DL theo đường dẫn tuyệt đối, tránh xung đột package src."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Không nạp được module kiến trúc: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict_dl_model(methods, arch):
    """Khởi tạo đúng kiến trúc đã huấn luyện và nạp state_dict từ checkpoint."""
    vocab_path = FE_DIR / "data" / "output" / "dl" / "vocabulary.json"
    cfg_path = FE_DIR / "data" / "output" / "dl" / "sequence_config.json"
    models_dir = DL_DIR / "results" / "models"
    ckpt_path = models_dir / f"{arch.lower()}_best.pt"

    for required in (vocab_path, cfg_path, ckpt_path):
        if not required.is_file():
            raise UserFacingError(f"Thiếu tệp cần thiết cho {arch}: {required}")

    import torch
    from src.sequence_encoder import encode_methods

    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    with open(cfg_path, encoding="utf-8") as f:
        seq_cfg = json.load(f)

    token_to_id = vocab.get("token_to_id", {})
    if not token_to_id:
        raise UserFacingError("Vocabulary không có token_to_id hợp lệ.")

    X_new, _, unknown_count, was_truncated = encode_methods(
        methods,
        vocab,
        max_length=int(seq_cfg["max_length"]),
        windowing=bool(seq_cfg.get("windowing", False)),
        truncation=seq_cfg.get("truncation", "head"),
    )
    if X_new.size == 0:
        raise UserFacingError("Không tạo được chuỗi Opcode đầu vào cho mô hình DL.")

    if arch == "BiLSTM":
        module = _load_model_module("app_bilstm_arch", DL_DIR / "src" / "lstm_model.py")
        model = module.BiLSTMClassifier(vocab_size=len(token_to_id))
    elif arch == "Transformer":
        module = _load_model_module("app_transformer_arch", DL_DIR / "src" / "transformer_model.py")
        model = module.TransformerClassifier(vocab_size=len(token_to_id))
    else:
        raise UserFacingError(f"Kiến trúc DL không được hỗ trợ: {arch}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
    if state_dict is None:
        raise UserFacingError("Checkpoint không chứa model_state_dict đúng định dạng.")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_new, dtype=torch.long))
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

    apk_prob = float(np.mean(probs))
    data_status = str(vocab.get("data_status", "UNKNOWN"))
    status = f"Checkpoint {arch} đã nạp đúng state_dict"
    if data_status == "SYNTHETIC_DEMO_ONLY":
        status += " | DỮ LIỆU HUẤN LUYỆN GIẢ LẬP - CHỈ DÙNG THỬ NGHIỆM"
    if unknown_count:
        status += f" | {unknown_count} opcode ngoài vocabulary"
    if was_truncated:
        status += " | đầu vào đã cắt theo max_length"

    return 1 if apk_prob >= 0.5 else 0, apk_prob, status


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

    methods = [
        line.split()
        for line in text.splitlines()
        if line.strip()
    ]

    if sum(len(method) for method in methods) > MAX_TOKENS:

        raise UserFacingError(
            f"Chuỗi opcode quá dài (tối đa {MAX_TOKENS:,} opcode)."
        )

    if any(
        len(token) > MAX_TOKEN_LEN
        for method in methods
        for token in method
    ):

        raise UserFacingError("Có opcode quá dài hoặc không hợp lệ.")

    return methods


def load_from_file(file_name, raw_bytes):

    if file_name.lower().endswith(".apk"):

        validate_apk(raw_bytes)

        return extract_opcode_methods_from_apk(raw_bytes)

    if len(raw_bytes) > MAX_TXT_BYTES:

        raise UserFacingError(
            f"Tệp văn bản vượt quá giới hạn {MAX_TXT_BYTES // (1024 * 1024)} MB."
        )

    text = raw_bytes.decode("utf-8", errors="ignore")

    return parse_opcode_text(text), "Tệp văn bản Opcode"


def run_analysis(load_fn, model_label):
    """Kiểm tra hạn mức -> nạp dữ liệu -> dự đoán -> lưu kết quả vào session_state."""

    st.session_state.result = None

    start_time = time.perf_counter()

    try:

        check_quota()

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
                    or "DỮ LIỆU HUẤN LUYỆN GIẢ LẬP" in status
                ),
                "n_methods": len(methods),
                "n_ops": sum(len(method) for method in methods),
                "elapsed": time.perf_counter() - start_time,
            }

    except UserFacingError as error:

        st.warning(str(error))

    except Exception:

        # Chi tiết lỗi chỉ ghi vào log máy chủ, không hiển thị cho người dùng.
        logger.exception("Phân tích thất bại")

        st.error(
            "Không thể phân tích dữ liệu này. "
            "Vui lòng thử lại hoặc dùng tệp khác."
        )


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
                <div class="brand-name">Malware<br>Detector</div>
            </div>
            <div class="nav-sep"></div>
            """),
            unsafe_allow_html=True
        )

        for name, icon in NAV_ITEMS:

            is_active = st.session_state.page == name

            if stretch_button(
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

        render_account_box()

    return model_label


# =========================================================
# 10. TRANG PHÂN TÍCH
# =========================================================

def render_input_panel(model_label):

    with st.container(border=True, key="panel_input"):

        panel_title("Dữ liệu đầu vào")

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
                height=380,
                max_chars=10000,
                label_visibility="collapsed",
                key="opcode_text"
            )

            st.caption(
                "Mỗi dòng là một method, các opcode cách nhau bằng khoảng trắng."
            )

            if stretch_button(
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

            if stretch_button(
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
        title = "Kết quả thử nghiệm"
        sub = f"Kết quả từ mô hình thử nghiệm ({guess}); chưa xác nhận trên APK thực tế"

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

        panel_title("Kết quả phân tích")

        st.markdown(
            compact(f"""
            <div class="verdict">
                <div class="ring ring-{kind}">
                    {shield_svg(92, "none", color, verdict_icon(kind, color), 3.5)}
                </div>
                <div>
                    <div class="verdict-title c-{kind}">{title}</div>
                    <div class="verdict-sub">{sub}</div>
                </div>
            </div>
            <div class="detail">
                <div class="detail-title">Thông tin chi tiết</div>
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
        "Bảng và biểu đồ được đọc từ kết quả so sánh thực tế đã lưu trong dự án."
    )

    csv_file = COMP_OUT / "unified_model_comparison.csv"

    if not csv_file.exists():

        with st.container(border=True, key="panel_stats_empty"):

            panel_title("Chưa có kết quả so sánh")

            st.write(
                "Chưa tìm thấy file `unified_model_comparison.csv`. "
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

        panel_title("Bảng kết quả thực nghiệm")

        st.dataframe(df_comp, hide_index=True)

    st.write("")

    charts = [
        (
            COMP_OUT / "comparison_metrics.png",
            "So sánh các chỉ số đánh giá mô hình"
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

        panel_title("Cách hệ thống hoạt động")

        st.markdown(
            """
1. **Đầu vào:** tệp APK hoặc chuỗi Dalvik Opcode (mỗi dòng là một method).
2. **Trích xuất:** lấy chuỗi opcode của từng method từ DEX bằng Androguard.
3. **Mã hóa:** chuyển chuỗi opcode thành đặc trưng cho từng mô hình.
4. **Phân loại:** mô hình trả về nhãn **An toàn** hoặc **Mã độc** kèm độ tin cậy.

**Các mô hình:** ML Baseline (TF-IDF + Chi²), BiLSTM và Transformer.

**Lưu ý:** hệ thống chỉ phân tích tĩnh, không cài đặt hay thực thi APK.
Các checkpoint Deep Learning hiện có được huấn luyện trên dữ liệu giả lập.
Kết quả chỉ phục vụ kiểm thử kỹ thuật, chưa chứng minh khả năng phát hiện mã độc
trên APK thực tế. ML Baseline cần đủ vectorizer và selector đã fit.
            """
        )

        st.caption("Bài tập lớn An ninh mạng - HAUI")


# =========================================================
# 13. ĐIỀU HƯỚNG
# =========================================================

require_login()

selected_model = render_sidebar()

current_page = st.session_state.page

if current_page == "Phân tích":
    render_analysis_page(selected_model)

elif current_page == "Thống kê":
    render_stats_page()

else:
    render_about_page()