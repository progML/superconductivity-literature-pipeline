"""Lazily load a sentence-transformers encoder, prefix E5 passages and queries, normalize vectors, and serialize pgvector literals.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "intfloat/multilingual-e5-base"
    device: str = "cuda"
    batch_size: int = 16
    normalize_embeddings: bool = True


class TextEmbedder:
    """Ленивая обертка над sentence-transformers.

    Важно: sentence-transformers импортируется только при создании объекта,
    чтобы обычный parser pipeline не требовал RAG-зависимости.
    """

    def __init__(self, config: EmbeddingConfig):
        self.config = config

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(config.model_name, device=config.device)

    # def encode_passages(self, passages: list[str]) -> np.ndarray:
    #     """Считает embeddings для chunks.
    #
    #     Для E5-моделей документы должны иметь префикс `passage:`.
    #     """
    #
    #     prefixed = ["passage: " + passage for passage in passages]
    #     return self.model.encode(
    #         prefixed,
    #         batch_size=self.config.batch_size,
    #         normalize_embeddings=self.config.normalize_embeddings,
    #         show_progress_bar=True,
    #     )

    def encode_passages(self, passages: list[str]):
        return self.model.encode(
            ["passage: " + passage for passage in passages],
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    # def encode_query(self, query: str) -> np.ndarray:
    #     """Считает embedding пользовательского вопроса.
    #
    #     Для E5-моделей запросы должны иметь префикс `query:`.
    #     """
    #
    #     return self.model.encode(
    #         "query: " + query,
    #         normalize_embeddings=self.config.normalize_embeddings,
    #     )

    def encode_query(self, query: str):
        return self.model.encode(
            "query: " + query,
            batch_size=1,
            normalize_embeddings=True,
        )


def vector_to_pg(value: Iterable[float]) -> str:
    """Преобразует numpy/list embedding в строку формата pgvector."""

    return "[" + ",".join(f"{float(x):.8f}" for x in value) + "]"
