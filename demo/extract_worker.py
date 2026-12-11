"""Tiến trình con trích xuất opcode từ APK.

app.py chạy file này bằng subprocess (có timeout, môi trường rút gọn) để
Androguard xử lý tệp không đáng tin ở một tiến trình riêng. Nếu parser bị
treo, ngốn RAM hoặc crash thì chỉ tiến trình này bị ảnh hưởng, app vẫn sống.

Cách gọi:
    python extract_worker.py <FE_DIR> <apk_path> <out_json_path>
"""

import json
import os
import sys
import traceback
from pathlib import Path

MAX_METHODS = 50_000
MAX_OPCODES = 3_000_000


def limit_resources():
    """Giới hạn RAM/CPU của tiến trình (chỉ có trên Linux/macOS)."""

    try:
        import resource
    except ImportError:  # Windows không có module resource
        return

    mem_bytes = int(os.environ.get("WORKER_MEM_MB", "2048")) * 1024 * 1024
    cpu_seconds = int(os.environ.get("WORKER_CPU_S", "90"))

    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class ApkRecordStub:
    """Thay cho ApkRecord của dự án.

    extract_apk chỉ cần đường dẫn APK và (tuỳ chọn) danh sách tên DEX. Các thuộc
    tính khác nếu có được trả về chuỗi rỗng để không phát sinh AttributeError.
    """

    def __init__(self, path):
        self.path = path
        self.dex_names = ()

    def __getattr__(self, name):
        return ""


def min_opcode_length():
    """Độ dài tối thiểu của method theo config.py của pipeline (0 nếu không lọc)."""

    try:
        import config
    except ImportError:
        return 0

    if getattr(config, "FILTER_SHORT_METHODS", False):
        return int(getattr(config, "MIN_OPCODE_LENGTH", 0) or 0)

    return 0


def write_result(out_path, payload):
    Path(out_path).write_text(json.dumps(payload), encoding="utf-8")


def main():
    fe_dir, apk_path, out_path = sys.argv[1:4]

    limit_resources()

    try:

        sys.path.insert(0, fe_dir)

        from src.opcode_extractor import extract_apk
        from src.opcode_normalizer import normalize_sequence

        # extract_apk trả về ExtractionResult; mỗi method nằm trong result.sequences.
        result = extract_apk(ApkRecordStub(Path(apk_path)))

        min_length = max(min_opcode_length(), 1)

        methods = []
        total_ops = 0
        truncated = False

        for sequence in getattr(result, "sequences", None) or []:

            opcodes = getattr(sequence, "opcodes", None)

            if not opcodes:
                continue

            # Cùng bước chuẩn hóa và cùng ngưỡng lọc như khi tạo dữ liệu huấn luyện.
            opcodes = normalize_sequence(list(opcodes))

            if len(opcodes) < min_length:
                continue

            methods.append(opcodes)
            total_ops += len(opcodes)

            if len(methods) >= MAX_METHODS or total_ops >= MAX_OPCODES:
                truncated = True
                break

        if not methods:

            # Ví dụ status = no_dex hoặc APK không có method nào chứa mã.
            write_result(
                out_path,
                {"ok": False, "error": f"status={getattr(result, 'status', '?')}"}
            )

            sys.exit(1)

        write_result(
            out_path,
            {"ok": True, "methods": methods, "truncated": truncated}
        )

    except SystemExit:

        raise

    except BaseException as error:  # kể cả MemoryError

        # Chi tiết lỗi chỉ in ra stderr (app ghi vào log máy chủ, không hiện cho người dùng).
        traceback.print_exc()

        write_result(out_path, {"ok": False, "error": type(error).__name__})

        sys.exit(1)


if __name__ == "__main__":
    main()
