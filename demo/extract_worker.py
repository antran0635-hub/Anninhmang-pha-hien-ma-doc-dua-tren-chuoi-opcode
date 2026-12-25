
"""
Tiến trình con trích xuất opcode từ APK.

APK được xử lý trong subprocess riêng để cô lập lỗi parser.
Worker áp dụng giới hạn ngay trong quá trình duyệt method.
"""

import json
import os
import sys
import traceback
from pathlib import Path


MAX_METHODS = 50_000
MAX_OPCODES = 3_000_000


def limit_resources():
    """Giới hạn tài nguyên trên Linux/macOS."""
    try:
        import resource
    except ImportError:
        # Windows không hỗ trợ module resource.
        return

    mem_bytes = (
        int(os.environ.get("WORKER_MEM_MB", "2048"))
        * 1024
        * 1024
    )

    cpu_seconds = int(
        os.environ.get("WORKER_CPU_S", "90")
    )

    resource.setrlimit(
        resource.RLIMIT_AS,
        (mem_bytes, mem_bytes),
    )

    resource.setrlimit(
        resource.RLIMIT_CPU,
        (cpu_seconds, cpu_seconds),
    )

    resource.setrlimit(
        resource.RLIMIT_FSIZE,
        (
            256 * 1024 * 1024,
            256 * 1024 * 1024,
        ),
    )

    resource.setrlimit(
        resource.RLIMIT_CORE,
        (0, 0),
    )


class ApkRecordStub:
    """Đối tượng tương thích với extract_apk."""

    def __init__(self, path):
        self.path = path
        self.dex_names = ()

    def __getattr__(self, name):
        return ""


def min_opcode_length():
    """Lấy ngưỡng lọc method từ config.py."""
    try:
        import config
    except ImportError:
        return 0

    if getattr(config, "FILTER_SHORT_METHODS", False):
        return int(
            getattr(config, "MIN_OPCODE_LENGTH", 0) or 0
        )

    return 0


def write_result(out_path, payload):
    """Ghi kết quả JSON."""
    Path(out_path).write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def parse_apk_without_analysis(apk_path):
    """Đọc APK và DEX mà không tạo XREF/decompiler."""
    from androguard.core.apk import APK
    from androguard.core.dex import DEX

    apk = APK(
        str(apk_path),
        skip_analysis=True,
    )

    dex_objects = [
        DEX(dex_bytes)
        for dex_bytes in apk.get_all_dex()
    ]

    return apk, dex_objects, None


def main():
    if len(sys.argv) != 4:
        print(
            "Usage: python extract_worker.py "
            "<FE_DIR> <apk_path> <out_json_path>",
            file=sys.stderr,
        )
        sys.exit(2)

    fe_dir, apk_path, out_path = sys.argv[1:4]

    limit_resources()

    try:
        sys.path.insert(0, fe_dir)

        from src.opcode_extractor import extract_apk
        from src.opcode_normalizer import normalize_sequence

        # Trích xuất có giới hạn ngay trong vòng duyệt method.
        result = extract_apk(
            ApkRecordStub(Path(apk_path)),
            parser=parse_apk_without_analysis,
            max_methods=MAX_METHODS,
            max_opcodes=MAX_OPCODES,
        )

        if result.status == "parse_error":
            raise RuntimeError(
                result.error or "APK parsing failed"
            )

        min_length = max(min_opcode_length(), 1)

        methods = []
        total_ops = 0

        # Giới hạn từ extractor có thể được bổ sung
        # bởi giới hạn sau chuẩn hóa Opcode.
        truncated = bool(result.truncated)

        for sequence in result.sequences:
            opcodes = getattr(sequence, "opcodes", None)

            if not opcodes:
                continue

            opcodes = normalize_sequence(list(opcodes))

            if len(opcodes) < min_length:
                continue

            if (
                len(methods) >= MAX_METHODS
                or total_ops + len(opcodes) > MAX_OPCODES
            ):
                truncated = True
                break

            methods.append(opcodes)
            total_ops += len(opcodes)

        if not methods:
            write_result(
                out_path,
                {
                    "ok": False,
                    "error": (
                        f"status={result.status}; "
                        f"detail={result.error}"
                    ),
                },
            )
            sys.exit(1)

        write_result(
            out_path,
            {
                "ok": True,
                "methods": methods,
                "truncated": truncated,
            },
        )

    except SystemExit:
        raise

    except BaseException as error:
        error_traceback = traceback.format_exc()

        print(error_traceback, file=sys.stderr)

        try:
            write_result(
                out_path,
                {
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": error_traceback,
                },
            )
        except Exception:
            traceback.print_exc()

        sys.exit(1)


if __name__ == "__main__":
    main()
