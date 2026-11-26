from __future__ import annotations


# Chuẩn hóa mnemonic về chữ thường và chỉ giữ tên Opcode, không giữ operand.
def normalize_opcode(value: object) -> str:
    """Normalize mnemonic casing and remove accidental trailing operands."""
    if not isinstance(value, str):
        return ""
    token = value.strip().split(maxsplit=1)[0] if value.strip() else ""
    return token.lower()


def normalize_sequence(opcodes: list[object]) -> list[str]:
    return [opcode for value in opcodes if (opcode := normalize_opcode(value))]
