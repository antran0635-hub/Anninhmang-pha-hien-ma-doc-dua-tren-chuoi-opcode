from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.apk_manager import ApkRecord


# Một bản ghi đại diện cho một method; Opcode của các method không bị ghép chung.
@dataclass
class MethodSequence:
    class_name: str
    method_name: str
    method_descriptor: str
    method_id: str
    opcodes: list[str]
    extraction_status: str
    error: str = ""


# Kết quả tổng hợp của một APK, bao gồm cả trạng thái và lỗi phân tích.
@dataclass
class ExtractionResult:
    status: str
    class_count: int = 0
    method_count: int = 0
    opcode_count: int = 0
    sequences: list[MethodSequence] = field(default_factory=list)
    error: str = ""


# Tạo parser Androguard tại thời điểm chạy để các kiểm thử có thể thay parser.
def _androguard_parser(apk_path: Path) -> Any:
    try:
        from androguard.misc import AnalyzeAPK
    except ImportError as error:
        raise RuntimeError(
            "Androguard is required for APK extraction. Install requirements.txt first."
        ) from error
    return AnalyzeAPK(str(apk_path))


def _method_descriptor(method: Any) -> str:
    getter = getattr(method, "get_descriptor", None)
    return str(getter()) if callable(getter) else ""


def extract_apk(
    record: ApkRecord,
    parser: Callable[[Path], Any] | None = None,
) -> ExtractionResult:
    """Extract mnemonic opcodes from all DEX files; APK contents are never executed."""
    analyze = parser or _androguard_parser
    try:
        parsed = analyze(record.path)
        if not isinstance(parsed, tuple) or len(parsed) < 2:
            raise ValueError("Androguard parser returned an unexpected result")
        dex_objects = parsed[1]
        if dex_objects is None:
            dex_list: list[Any] = []
        elif isinstance(dex_objects, (list, tuple)):
            dex_list = list(dex_objects)
        else:
            dex_list = [dex_objects]
        if not dex_list:
            return ExtractionResult(status="no_dex")

        # Duyệt riêng từng DEX rồi từng class/method để giữ đúng thứ tự và ranh giới.
        class_count = 0
        method_count = 0
        sequences: list[MethodSequence] = []
        method_errors = 0
        for dex in dex_list:
            for class_def in dex.get_classes():
                class_count += 1
                class_name = str(class_def.get_name())
                for method in class_def.get_methods():
                    method_count += 1
                    method_name = str(method.get_name())
                    descriptor = _method_descriptor(method)
                    method_id = f"{class_name}->{method_name}{descriptor}"
                    try:
                        code = method.get_code()
                        if code is None:
                            sequences.append(
                                MethodSequence(
                                    class_name, method_name, descriptor, method_id, [], "no_code"
                                )
                            )
                            continue
                        bytecode = code.get_bc()
                        opcodes = [str(instruction.get_name()) for instruction in bytecode.get_instructions()]
                        sequences.append(
                            MethodSequence(
                                class_name,
                                method_name,
                                descriptor,
                                method_id,
                                opcodes,
                                "extracted" if opcodes else "empty",
                            )
                        )
                    except Exception as error:
                        method_errors += 1
                        sequences.append(
                            MethodSequence(
                                class_name,
                                method_name,
                                descriptor,
                                method_id,
                                [],
                                "method_error",
                                f"{type(error).__name__}: {error}",
                            )
                        )

        # APK vẫn được báo cáo thành công một phần nếu chỉ một số method gặp lỗi.
        opcode_count = sum(len(sequence.opcodes) for sequence in sequences)
        if method_errors:
            status = "partial"
        elif method_count == 0:
            status = "no_methods"
        elif opcode_count == 0:
            status = "empty_sequences"
        else:
            status = "success"
        return ExtractionResult(
            status=status,
            class_count=class_count,
            method_count=method_count,
            opcode_count=opcode_count,
            sequences=sequences,
            error=f"{method_errors} method(s) could not be analyzed" if method_errors else "",
        )
    except Exception as error:
        return ExtractionResult(status="parse_error", error=f"{type(error).__name__}: {error}")
