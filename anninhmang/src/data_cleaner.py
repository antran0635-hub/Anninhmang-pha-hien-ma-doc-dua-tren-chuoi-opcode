from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.opcode_normalizer import normalize_sequence

VALID_LABELS = {"malware", "benign"}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def clean_sequences(
    records: list[dict[str, Any]],
    min_opcode_length: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Validate method records, optionally filter short methods, and report removals."""
    if min_opcode_length < 0:
        raise ValueError("min_opcode_length must be non-negative")
    # Phát hiện xung đột nhãn theo hash trước để loại nhất quán mọi method của APK đó.
    labels_by_sha: dict[str, set[str]] = defaultdict(set)
    for record in records:
        sha256 = str(record.get("apk_sha256", "")).lower()
        label = record.get("label")
        if SHA256_PATTERN.fullmatch(sha256) and label in VALID_LABELS:
            labels_by_sha[sha256].add(label)
    conflicting_hashes = {
        sha256 for sha256, labels in labels_by_sha.items() if len(labels) > 1
    }

    # Chỉ giữ method có định danh và Opcode hợp lệ; mọi lý do loại đều được lưu.
    cleaned: list[dict[str, Any]] = []
    removed: list[dict[str, str]] = []
    seen_methods: set[tuple[str, str, str]] = set()
    for record in records:
        sha256 = str(record.get("apk_sha256", "")).lower()
        reason = ""
        if record.get("label") not in VALID_LABELS:
            reason = "invalid_label"
        elif not SHA256_PATTERN.fullmatch(sha256):
            reason = "invalid_sha256"
        elif sha256 in conflicting_hashes:
            reason = "inconsistent_labels_for_sha256"
        elif record.get("extraction_status") == "method_error":
            reason = "method_error"
        elif not isinstance(record.get("opcodes"), list):
            reason = "invalid_opcode_sequence"
        else:
            opcodes = normalize_sequence(record["opcodes"])
            if not opcodes:
                reason = "empty_opcode_sequence"
            elif len(opcodes) < min_opcode_length:
                reason = "short_opcode_sequence"
            else:
                method_id = str(record.get("method_id", "")).strip()
                dex_name = str(record.get("dex_name", ""))
                if not method_id:
                    reason = "missing_method_id"
                elif (sha256, dex_name, method_id) in seen_methods:
                    reason = "duplicate_method_record"
                else:
                    cleaned_record = dict(record)
                    cleaned_record["apk_sha256"] = sha256
                    cleaned_record["opcodes"] = opcodes
                    cleaned_record["opcode_count"] = len(opcodes)
                    seen_methods.add((sha256, dex_name, method_id))
                    cleaned.append(cleaned_record)
        if reason:
            removed.append(
                {
                    "apk_name": str(record.get("apk_name", "")),
                    "apk_sha256": sha256,
                    "method_id": str(record.get("method_id", "")),
                    "reason": reason,
                    "detail": str(record.get("method_error") or record.get("error", "")),
                }
            )
    return cleaned, removed
