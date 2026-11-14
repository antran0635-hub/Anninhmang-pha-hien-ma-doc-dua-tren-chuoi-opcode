from __future__ import annotations

import csv
import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

LABEL_DIRECTORIES = {"malware": "malware", "benign": "benign"}


# Thông tin nguồn và trạng thái được giữ kèm từng APK để truy vết dữ liệu.
@dataclass(frozen=True)
class ApkRecord:
    path: Path
    name: str
    sha256: str
    label: str
    source: str
    validation_status: str
    validation_error: str = ""
    dex_names: tuple[str, ...] = ()


# Đọc theo từng khối để tính hash ổn định mà không nạp cả APK vào bộ nhớ.
def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as apk_file:
        for chunk in iter(lambda: apk_file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_sources(metadata_csv: Path | None) -> dict[str, str]:
    if metadata_csv is None or not metadata_csv.exists():
        return {}
    with metadata_csv.open("r", encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        if not reader.fieldnames or "apk_path" not in reader.fieldnames:
            raise ValueError("metadata CSV must contain an 'apk_path' column")
        return {
            str(Path(row["apk_path"]).resolve()).casefold(): (row.get("source") or "").strip()
            for row in reader
            if row.get("apk_path")
        }


def _dex_sort_key(name: str) -> int:
    match = re.fullmatch(r"classes([0-9]*)\.dex", name)
    if match is None or not match.group(1):
        return 1
    return int(match.group(1))


def _validate_archive(path: Path) -> tuple[str, str, tuple[str, ...]]:
    if not path.is_file():
        return "missing_file", "APK file does not exist", ()
    try:
        with zipfile.ZipFile(path) as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                return "invalid_archive", f"Corrupt ZIP member: {corrupt_member}", ()
            dex_names = tuple(
                sorted(
                    (
                        name
                        for name in archive.namelist()
                        if re.fullmatch(r"classes(?:[2-9]|[1-9][0-9]+)?\.dex", name)
                    ),
                    key=_dex_sort_key,
                )
            )
            if not dex_names:
                return "no_dex", "APK archive contains no classes*.dex file", ()
    except (OSError, zipfile.BadZipFile) as error:
        return "invalid_archive", str(error), ()
    return "valid", "", dex_names


# Chỉ chấp nhận nhãn từ thư mục đã quy ước, không suy luận nhãn từ APK.
def discover_apks(
    raw_data_dir: Path,
    metadata_csv: Path | None = None,
) -> list[ApkRecord]:
    """Discover APKs under explicitly labeled directories and validate their ZIP containers."""
    sources = _read_sources(metadata_csv)
    records: list[ApkRecord] = []
    for directory_name, label in LABEL_DIRECTORIES.items():
        label_dir = raw_data_dir / directory_name
        if not label_dir.exists():
            continue
        for path in sorted(label_dir.rglob("*.apk"), key=lambda item: str(item).casefold()):
            try:
                sha256 = compute_sha256(path)
                status, error, dex_names = _validate_archive(path)
            except OSError as exception:
                sha256 = ""
                status, error = "unreadable_file", str(exception)
                dex_names = ()
            records.append(
                ApkRecord(
                    path=path,
                    name=path.name,
                    sha256=sha256,
                    label=label,
                    source=sources.get(str(path.resolve()).casefold(), "unspecified"),
                    validation_status=status,
                    validation_error=error,
                    dex_names=dex_names,
                )
            )
    return records
