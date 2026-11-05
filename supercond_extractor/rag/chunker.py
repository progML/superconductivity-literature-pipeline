"""Clean extracted text and split it into overlapping character windows near sentence and paragraph boundaries.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re


def normalize_chunk_text(text: str) -> str:
    """Легко нормализует текст chunk-а без удаления HTML-тегов <sub>/<sup>."""

    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text_for_rag(text: str) -> str:
    if not text:
        return ""

    # PostgreSQL text/jsonb cannot contain NUL bytes.
    text = text.replace("\x00", "")

    # Remove most ASCII control characters except useful whitespace.
    allowed = {"\n", "\r", "\t"}
    text = "".join(
        ch for ch in text
        if ch in allowed or ord(ch) >= 32
    )

    return text


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1600,
    overlap: int = 250,
    min_chunk_size: int = 200,
) -> list[str]:
    """Режет текст на перекрывающиеся chunks.

    Для MVP используется символная нарезка, но с попыткой резать по границам
    предложений/абзацев, чтобы не разрывать текст слишком грубо.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = normalize_chunk_text(text)
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        hard_end = min(start + chunk_size, text_len)
        end = hard_end

        # Если это не конец текста, попробуем найти хорошую границу рядом с концом.
        if hard_end < text_len:
            window = text[start:hard_end]
            boundary_candidates = [
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("; "),
                window.rfind(", "),
                window.rfind(" "),
            ]
            boundary = max(boundary_candidates)
            if boundary >= min_chunk_size and boundary + 1 > overlap:
                end = start + boundary + 1

        chunk = normalize_chunk_text(text[start:end])
        if len(chunk) >= min_chunk_size or hard_end == text_len:
            chunks.append(chunk)

        if end >= text_len:
            break

        # The selected span is strictly longer than overlap, so progress is guaranteed.
        start = end - overlap

    return chunks
