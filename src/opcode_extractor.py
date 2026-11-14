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
    dex_name: str = ""
    dex_index: int = 0


# Kết quả tổng hợp của một APK, bao gồm cả trạng thái và lỗi phân tích.
@dataclass
class ExtractionResult:
    status: str
    class_count: int = 0
    method_count: int = 0
    opcode_count: int = 0
    sequences: list[MethodSequence] = field(default_factory=list)
    error: str = ""
    package_name: str = ""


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
        apk_object = parsed[0]
        package_getter = getattr(apk_object, "get_package", None)
        package_name = (str(package_getter() or "") if callable(package_getter) else "")
        dex_name_getter = getattr(apk_object, "get_dex_names", None)
        dex_names_value = dex_name_getter() if callable(dex_name_getter) else ()
        parsed_dex_names = (
            tuple(str(name) for name in (dex_names_value or ()))
        )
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
        for dex_index, dex in enumerate(dex_list, start=1):
            dex_name = (
                parsed_dex_names[dex_index - 1]
                if dex_index <= len(parsed_dex_names)
                else record.dex_names[dex_index - 1]
                if dex_index <= len(record.dex_names)
                else "classes.dex"
                if dex_index == 1
                else f"classes{dex_index}.dex"
            )
            for class_def in dex.get_classes():
                class_count += 1
                class_name = str(class_def.get_name())
                for method_index, method in enumerate(class_def.get_methods()):
                    method_count += 1
                    method_name = "<unknown>"
                    descriptor = ""
                    method_id = f"{class_name}-><method-{method_index}>"
                    try:
                        method_name = str(method.get_name())
                        descriptor = _method_descriptor(method)
                        method_id = f"{class_name}->{method_name}{descriptor}"
                        code = method.get_code()
                        if code is None:
                            sequences.append(
                                MethodSequence(
                                    class_name,
                                    method_name,
                                    descriptor,
                                    method_id,
                                    [],
                                    "no_code",
                                    dex_name=dex_name,
                                    dex_index=dex_index,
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
                                dex_name=dex_name,
                                dex_index=dex_index,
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
                                dex_name=dex_name,
                                dex_index=dex_index,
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
            package_name=package_name,
        )
    except Exception as error:
        return ExtractionResult(status="parse_error", error=f"{type(error).__name__}: {error}")
