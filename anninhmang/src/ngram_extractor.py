from __future__ import annotations

import json
from collections.abc import Iterable, Iterator


def extract_method_ngrams(opcodes: list[str], n: int) -> list[str]:
    """Tạo N-gram liền kề trong đúng một method, không sửa mnemonic."""
    if n < 1:
        raise ValueError("N phải là số nguyên dương")
    if any(not isinstance(opcode, str) or not opcode for opcode in opcodes):
        raise ValueError("Mỗi Opcode phải là chuỗi mnemonic không rỗng")
    return [" ".join(opcodes[index : index + n]) for index in range(len(opcodes) - n + 1)]


def extract_apk_ngrams(methods: Iterable[list[str]], n: int) -> list[str]:
    """Tổng hợp N-gram của APK nhưng khởi tạo cửa sổ riêng cho từng method."""
    return [
        ngram
        for method_opcodes in methods
        for ngram in extract_method_ngrams(method_opcodes, n)
    ]


class MethodNgramAnalyzer:
    """Analyzer cho TfidfVectorizer; đầu vào là JSON chứa danh sách Opcode theo method."""

    def __init__(self, n: int) -> None:
        if n not in (1, 2, 3, 4):
            raise ValueError("Chỉ hỗ trợ Unigram, Bigram, Trigram và Four-gram (N=1..4)")
        self.n = n

    def __call__(self, document: str) -> Iterator[str]:
        methods = json.loads(document)
        if not isinstance(methods, list) or any(not isinstance(method, list) for method in methods):
            raise ValueError("Tài liệu phải là JSON list các chuỗi Opcode theo method")
        return iter(extract_apk_ngrams(methods, self.n))


def encode_apk_methods(methods: Iterable[list[str]]) -> str:
    """Tuần tự hóa các method để truyền an toàn vào analyzer tùy chỉnh."""
    return json.dumps(list(methods), ensure_ascii=False, separators=(",", ":"))
