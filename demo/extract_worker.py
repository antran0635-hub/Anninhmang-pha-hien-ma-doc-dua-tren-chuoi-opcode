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


def write_result(out_path, payload):
    Path(out_path).write_text(json.dumps(payload), encoding="utf-8")


def main():
    fe_dir, apk_path, out_path = sys.argv[1:4]

    limit_resources()

    try:

        sys.path.insert(0, fe_dir)

        from src.opcode_extractor import extract_apk_opcodes

        records = extract_apk_opcodes(apk_path)

        methods = []
        total_ops = 0
        truncated = False

        for record in records:

            opcodes = record.get("opcodes")

            if not opcodes:
                continue

            opcodes = [str(op) for op in opcodes]

            methods.append(opcodes)
            total_ops += len(opcodes)

            if len(methods) >= MAX_METHODS or total_ops >= MAX_OPCODES:
                truncated = True
                break

        write_result(
            out_path,
            {"ok": True, "methods": methods, "truncated": truncated}
        )

    except BaseException as error:  # kể cả MemoryError

        # Chỉ ghi tên loại lỗi, không ghi nội dung để tránh lộ đường dẫn.
        write_result(out_path, {"ok": False, "error": type(error).__name__})

        sys.exit(1)


if __name__ == "__main__":
    main()
