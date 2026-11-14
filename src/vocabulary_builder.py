from __future__ import annotations

from collections.abc import Iterable
from typing import Any


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
METHOD_SEPARATOR_TOKEN = "<METHOD_SEP>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, METHOD_SEPARATOR_TOKEN)


def build_vocabulary(training_methods: Iterable[list[str]]) -> dict[str, Any]:
    """Tạo ánh xạ hai chiều chỉ từ Opcode trong các method Training."""
    opcode_set: set[str] = set()
    for method in training_methods:
        for opcode in method:
            if not isinstance(opcode, str) or not opcode:
                raise ValueError("Vocabulary chỉ nhận mnemonic Opcode dạng chuỗi không rỗng")
            if opcode in SPECIAL_TOKENS:
                raise ValueError(f"Mnemonic {opcode!r} trùng tên token đặc biệt")
            opcode_set.add(opcode)

    tokens = [*SPECIAL_TOKENS, *sorted(opcode_set)]
    token_to_id = {token: token_id for token_id, token in enumerate(tokens)}
    return {
        "format_version": 1,
        "token_to_id": token_to_id,
        "id_to_token": tokens,
        "special_tokens": {
            "PAD": {"token": PAD_TOKEN, "id": token_to_id[PAD_TOKEN]},
            "UNK": {"token": UNK_TOKEN, "id": token_to_id[UNK_TOKEN]},
            "METHOD_SEP": {
                "token": METHOD_SEPARATOR_TOKEN,
                "id": token_to_id[METHOD_SEPARATOR_TOKEN],
            },
        },
        "vocabulary_size": len(tokens),
        "training_opcode_count": len(opcode_set),
        "fit_on": ["train"],
    }


def validate_vocabulary(vocabulary: dict[str, Any]) -> None:
    """Bảo đảm ID liên tục, duy nhất và các token dành riêng không bị chiếm."""
    token_to_id = vocabulary.get("token_to_id")
    id_to_token = vocabulary.get("id_to_token")
    if not isinstance(token_to_id, dict) or not isinstance(id_to_token, list):
        raise ValueError("Vocabulary phải chứa token_to_id và id_to_token")
    if len(token_to_id) != len(id_to_token) or len(set(token_to_id.values())) != len(token_to_id):
        raise ValueError("Vocabulary có ID bị thiếu hoặc trùng")
    if sorted(token_to_id.values()) != list(range(len(token_to_id))):
        raise ValueError("ID Vocabulary phải liên tục bắt đầu từ 0")
    if any(token_to_id.get(token) != token_id for token_id, token in enumerate(id_to_token)):
        raise ValueError("Ánh xạ xuôi và ngược của Vocabulary không khớp")
    for index, token in enumerate(SPECIAL_TOKENS):
        if token_to_id.get(token) != index:
            raise ValueError(f"ID của token đặc biệt {token} không hợp lệ")
