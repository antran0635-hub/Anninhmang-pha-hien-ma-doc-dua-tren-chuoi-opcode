from __future__ import annotations

from typing import Any

import numpy as np

from src.vocabulary_builder import METHOD_SEPARATOR_TOKEN, PAD_TOKEN, UNK_TOKEN


def flatten_method_ids(
    methods: list[list[str]],
    vocabulary: dict[str, Any],
) -> list[int]:
    """Mã hóa từng method rồi chèn separator riêng giữa các method của cùng APK."""
    token_to_id = vocabulary["token_to_id"]
    separator_id = token_to_id[METHOD_SEPARATOR_TOKEN]
    unknown_id = token_to_id[UNK_TOKEN]
    sequence: list[int] = []
    for method_index, opcodes in enumerate(methods):
        if method_index:
            sequence.append(separator_id)
        sequence.extend(token_to_id.get(opcode, unknown_id) for opcode in opcodes)
    if any(token_id == token_to_id[PAD_TOKEN] for token_id in sequence):
        raise ValueError("Opcode hợp lệ không được ánh xạ thành PAD")
    return sequence


def encode_sequence(
    sequence: list[int],
    max_length: int,
    windowing: bool = False,
    truncation: str = "head",
) -> tuple[np.ndarray, list[int], bool]:
    """Pad chuỗi hoặc tạo cửa sổ không chồng lấp; trả về độ dài hữu hiệu từng cửa sổ."""
    if max_length < 1:
        raise ValueError("max_length phải lớn hơn 0")
    if truncation not in {"head", "tail"}:
        raise ValueError("truncation phải là 'head' hoặc 'tail'")

    was_truncated = len(sequence) > max_length and not windowing
    if windowing and sequence:
        chunks = [
            sequence[start : start + max_length]
            for start in range(0, len(sequence), max_length)
        ]
    elif was_truncated:
        chunks = [sequence[:max_length] if truncation == "head" else sequence[-max_length:]]
    else:
        chunks = [sequence]

    pad_id = 0
    windows = [
        chunk + [pad_id] * (max_length - len(chunk))
        for chunk in chunks
    ]
    if not windows:
        return np.empty((0, max_length), dtype=np.int32), [], was_truncated
    return (
        np.asarray(windows, dtype=np.int32),
        [len(chunk) for chunk in chunks],
        was_truncated,
    )


def encode_methods(
    methods: list[list[str]],
    vocabulary: dict[str, Any],
    max_length: int,
    windowing: bool = False,
    truncation: str = "head",
) -> tuple[np.ndarray, list[int], int, bool]:
    """Mã hóa các method của một APK và trả về cửa sổ, độ dài và số token UNK."""
    sequence = flatten_method_ids(methods, vocabulary)
    windows, window_lengths, was_truncated = encode_sequence(
        sequence,
        max_length=max_length,
        windowing=windowing,
        truncation=truncation,
    )
    unk_id = vocabulary["token_to_id"][UNK_TOKEN]
    unknown_count = int(np.count_nonzero(windows == unk_id))
    return windows, window_lengths, unknown_count, was_truncated
