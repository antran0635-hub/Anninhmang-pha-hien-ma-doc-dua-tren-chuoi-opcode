from __future__ import annotations

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from src.ngram_extractor import MethodNgramAnalyzer


def parse_document_frequency(value: str) -> int | float:
    """Đọc số nguyên như số tài liệu, số thập phân như tỷ lệ tài liệu."""
    return float(value) if any(character in value.lower() for character in (".", "e")) else int(value)


def create_tfidf_vectorizer(
    n: int = 2,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    max_features: int | None = None,
) -> TfidfVectorizer:
    """Cấu hình TF-IDF với analyzer giữ nguyên mnemonic và ranh giới method."""
    if n not in (1, 2, 3, 4):
        raise ValueError("n phải thuộc {1, 2, 3, 4}")
    return TfidfVectorizer(
        analyzer=MethodNgramAnalyzer(n),
        lowercase=False,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        dtype=np.float32,
    )


def get_feature_names(vectorizer: TfidfVectorizer) -> list[str]:
    """Trả về tên cột theo đúng thứ tự trong ma trận TF-IDF."""
    return list(vectorizer.get_feature_names_out())
