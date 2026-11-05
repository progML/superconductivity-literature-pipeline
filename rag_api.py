"""Original interactive FastAPI application, including structured SQL answers, dense metadata-aware retrieval, session authentication, generic-document extensions, and legacy language-model prompts. Its generation settings are not the historical evaluation configuration stated in the manuscript. Use review_api.py for the new English review interface.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import psycopg2
import requests
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from supercond_extractor.rag.answer_context import build_answer_context
from supercond_extractor.rag.embeddings import EmbeddingConfig, TextEmbedder
from supercond_extractor.rag.generic_documents import (
    DocumentSource,
    build_document_answer_context,
    detect_requested_document,
    list_generic_corpora,
    retrieve_document_rows,
)
from supercond_extractor.rag.retrieval import filters_to_public_dict, retrieve_rag_rows


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=12, ge=1, le=50)
    max_papers: int = Field(default=5, ge=1, le=10)
    max_chunks_per_paper: int = Field(default=2, ge=1, le=5)
    use_llm: bool = True
    include_context: bool = False
    corpus_id: str = "superconductors"


class SourceChunk(BaseModel):
    chunk_index: int
    distance: float


class SourceItem(BaseModel):
    source_id: str
    source_kind: str = "arxiv"
    arxiv_id: str | None = None
    document_id: str | None = None
    corpus_id: str | None = None
    title: str | None = None
    authors: str | None = None
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    source_url: str | None = None
    material: list[str] = Field(default_factory=list)
    tc_K: float | None = None
    dimensionality: str | None = None
    paper_type: str | None = None
    unconventional: bool | None = None
    s3_key: str | None = None
    article_url: str | None = None
    chunks: list[SourceChunk] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    detected_filters: dict[str, Any]
    used_fallback: bool
    context: str | None = None


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class AuthUser(BaseModel):
    username: str
    auth_enabled: bool = True


class AppState:
    conn = None
    embedder: TextEmbedder | None = None


@dataclass(frozen=True)
class TcCondition:
    """Структурное условие по Tc для deterministic SQL-ответов."""

    tc_min: float | None = None
    tc_max: float | None = None
    min_inclusive: bool = False
    max_inclusive: bool = False

    @property
    def label(self) -> str:
        if self.tc_min is not None and self.tc_max is not None:
            return f"с Tc от {_format_number(self.tc_min)} до {_format_number(self.tc_max)} K"
        if self.tc_min is not None:
            return f"с Tc выше {_format_number(self.tc_min)} K"
        if self.tc_max is not None:
            return f"с Tc ниже {_format_number(self.tc_max)} K"
        return "с указанным Tc"

    def to_public_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.tc_min is not None:
            result["tc_min"] = self.tc_min
        if self.tc_max is not None:
            result["tc_max"] = self.tc_max
        return result


state = AppState()


SUPERCONDUCTOR_CORPUS_IDS = {"superconductors", "supercond_main", "superconductivity", "default"}


def _normalize_corpus_id(value: str | None) -> str:
    corpus_id = (value or "superconductors").strip()
    return corpus_id or "superconductors"


def _is_superconductors_corpus(value: str | None) -> bool:
    return _normalize_corpus_id(value).lower() in SUPERCONDUCTOR_CORPUS_IDS


def _get_env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or value == "":
        raise RuntimeError(f"Не задана переменная окружения {name}")
    return value


def _connect_db():
    """Создает подключение к PostgreSQL.

    Для локального MVP держим одно подключение на приложение. Для полноценного
    сервера позже лучше заменить это на пул соединений.
    """

    return psycopg2.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=_get_env("PGDATABASE"),
        user=_get_env("PGUSER"),
        password=_get_env("PGPASSWORD"),
    )


def _load_embedder() -> TextEmbedder:
    """Загружает embedding-модель один раз при старте API."""

    return TextEmbedder(
        EmbeddingConfig(
            model_name=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
            device=os.getenv("EMBEDDING_DEVICE", "cuda"),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
        )
    )


# CJK-диапазоны: китайские, японские, корейские символы и часть восточноазиатской пунктуации.
# Не проверяем "все не русское/английское", потому что в формулах нужны δ, μ, ₂, ₃, − и т.п.
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef\uac00-\ud7af]"
)

# Признаки явно сломанного ответа LLM: markdown-мусор, пустые numbered-пункты, длинные линии.
_GARBAGE_RE = re.compile(r"(\*{3,}|_{6,}|-{8,}|={8,}|^\s*\d+\.\s*$)", re.MULTILINE)

_SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()xXn",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₓₓₙ",
)
_SUPERSCRIPT_MAP = str.maketrans(
    "0123456789+-=()n",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ",
)


def _format_number(value: float) -> str:
    """Форматирует число без лишних нулей после точки."""

    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _plural_materials_ru(count: int) -> str:
    """Возвращает корректную форму слова 'материал' для русского текста."""

    count_abs = abs(count) % 100
    count_last = count_abs % 10
    if 11 <= count_abs <= 14:
        return "материалов"
    if count_last == 1:
        return "материал"
    if 2 <= count_last <= 4:
        return "материала"
    return "материалов"


def _build_article_url(arxiv_id: str, s3_key: str | None = None) -> str:
    """Собирает ссылку на статью для ответа и карточек.

    В БД достаточно хранить объектный ключ S3. Полный публичный URL собирается
    из S3_PUBLIC_BASE_URL. Если публичная база не задана, используем arXiv.
    """

    clean_id = (arxiv_id or "").strip()
    if not clean_id:
        return ""

    public_base = os.getenv("S3_PUBLIC_BASE_URL") or os.getenv("S3_BASE_URL")
    if public_base:
        key = (s3_key or f"pdf/{clean_id}.pdf").strip()
        return f"{public_base.rstrip('/')}/{key.lstrip('/')}"

    return f"https://arxiv.org/abs/{clean_id}"


def _format_arxiv_link(arxiv_id: str, s3_key: str | None = None) -> str:
    """Возвращает markdown-ссылку на статью."""

    clean_id = (arxiv_id or "").strip()
    if not clean_id:
        return "arXiv:unknown"
    return f"[arXiv:{clean_id}]({_build_article_url(clean_id, s3_key)})"


def _source_s3_key(source: Any) -> str | None:
    if isinstance(source, dict):
        value = source.get("s3_key")
    else:
        value = getattr(source, "s3_key", None)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _source_arxiv_id(source: Any) -> str | None:
    if isinstance(source, dict):
        value = source.get("arxiv_id")
    else:
        value = getattr(source, "arxiv_id", None)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _source_source_id(source: Any) -> str | None:
    if isinstance(source, dict):
        value = source.get("source_id")
    else:
        value = getattr(source, "source_id", None)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _answer_html_to_display_text(text: str) -> str:
    """Чистит HTML/LaTeX-следы в финальном ответе.

    Физические обозначения оставляем в привычном виде через underscore:
    j<sub>c</sub> -> j_c, H<sub>c2</sub> -> H_c2. Химические формулы переводим
    в Unicode-индексы: MgB<sub>2</sub> -> MgB₂.
    """

    if not text:
        return ""

    result = str(text)

    # Сначала обрабатываем распространенные физические обозначения, чтобы они не
    # превратились в Unicode-формулы там, где удобнее j_c / H_c2 / Tc.
    result = re.sub(r"\bT\s*<sub>\s*c\s*</sub>", "Tc", result, flags=re.IGNORECASE)
    result = re.sub(r"\bj\s*<sub>\s*c\s*</sub>", "j_c", result, flags=re.IGNORECASE)
    result = re.sub(r"\bJ\s*<sub>\s*c\s*</sub>", "J_c", result, flags=re.IGNORECASE)
    result = re.sub(r"\bH\s*<sub>\s*c\s*2\s*</sub>", "H_c2", result, flags=re.IGNORECASE)
    result = re.sub(r"\bH\s*<sub>\s*c2\s*</sub>", "H_c2", result, flags=re.IGNORECASE)

    def repl_sub(match: re.Match[str]) -> str:
        return match.group(1).translate(_SUBSCRIPT_MAP)

    def repl_sup(match: re.Match[str]) -> str:
        return match.group(1).translate(_SUPERSCRIPT_MAP)

    result = re.sub(r"<sub>(.*?)</sub>", repl_sub, result, flags=re.IGNORECASE)
    result = re.sub(r"<sup>(.*?)</sup>", repl_sup, result, flags=re.IGNORECASE)
    result = re.sub(r"<[^>]+>", "", result)

    # Убираем простые LaTeX-индексы из формул вида La$_{2-x}$Sr$_x$CuO$_4$.
    result = re.sub(r"\$_\{([^{}]+)\}\$", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), result)
    result = re.sub(r"\$_([A-Za-z0-9+\-=()xXn]+)\$", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), result)
    result = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), result)
    result = result.replace("$", "")

    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = re.sub(r"\s+([,.!?;:])", r"\1", result)
    return result.strip()


def _replace_arxiv_mentions(answer: str, sources: list[Any]) -> str:
    """Нормализует ссылки на arXiv в финальном ответе.

    - [0704.2739] заменяется на [S3], если этот arXiv ID есть среди источников ответа.
    - arXiv:0704.2739 превращается в кликабельную markdown-ссылку.
    - Если ID не найден среди источников, все равно делаем ссылку через S3_PUBLIC_BASE_URL
      или fallback на arXiv.
    """

    if not answer:
        return ""

    by_arxiv: dict[str, dict[str, str | None]] = {}
    for source in sources or []:
        arxiv_id = _source_arxiv_id(source)
        if not arxiv_id:
            continue
        by_arxiv[arxiv_id] = {
            "source_id": _source_source_id(source),
            "s3_key": _source_s3_key(source),
        }

    def replace_bracket_id(match: re.Match[str]) -> str:
        arxiv_id = match.group(1)
        source_info = by_arxiv.get(arxiv_id)
        source_id = source_info.get("source_id") if source_info else None
        if source_id:
            return f"[{source_id}]"
        return _format_arxiv_link(arxiv_id, source_info.get("s3_key") if source_info else None)

    result = re.sub(r"\[(\d{4}\.\d{4,5})(?:v\d+)?\]", replace_bracket_id, answer)

    def replace_arxiv_text(match: re.Match[str]) -> str:
        arxiv_id = match.group(1)
        source_info = by_arxiv.get(arxiv_id)
        return _format_arxiv_link(arxiv_id, source_info.get("s3_key") if source_info else None)

    # Не трогаем уже готовые markdown-ссылки вида [arXiv:0704.1544](...).
    result = re.sub(
        r"(?<!\[)\barxiv\s*:?\s*(\d{4}\.\d{4,5})(?:v\d+)?",
        replace_arxiv_text,
        result,
        flags=re.IGNORECASE,
    )

    return result


def _postprocess_answer_for_display(answer: str, sources: list[Any]) -> str:
    """Финальная постобработка ответа перед отправкой на frontend."""

    cleaned = _answer_html_to_display_text(answer)
    cleaned = _replace_arxiv_mentions(cleaned, sources)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _contains_cjk(text: str) -> bool:
    """Проверяет, есть ли в тексте китайские/японские/корейские символы."""

    return bool(_CJK_RE.search(text or ""))


def _looks_like_garbage_answer(text: str) -> bool:
    """Ищет явный форматный мусор в ответе локальной LLM."""

    if not text:
        return False

    if _GARBAGE_RE.search(text):
        return True

    short_lines = [line.strip() for line in text.splitlines() if 1 <= len(line.strip()) <= 8]
    repeated_short_lines = len(short_lines) - len(set(short_lines))
    return repeated_short_lines >= 3


def _clean_cjk_symbols(text: str) -> str:
    """Аварийно удаляет CJK-символы, если повторная генерация не помогла."""

    if not text:
        return ""

    text = _CJK_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    return text.strip()


def _ollama_generate_raw(
    prompt: str,
    *,
    model: str,
    url: str,
    temperature: float = 0.1,
    timeout: int = 180,
) -> str:
    """Выполняет один низкоуровневый вызов Ollama и возвращает текст ответа."""

    response = requests.post(
        url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()

    data = response.json()
    return (data.get("response") or "").strip()


def _repair_answer(answer: str, *, rag_context: str, model: str, url: str) -> str:
    """Переписывает ответ, если LLM вставила CJK-текст или форматный мусор."""

    repair_prompt = f"""
Ты получил RAG-контекст и неудачный ответ научного ассистента.
В ответе могут быть китайские/японские/корейские фрагменты, markdown-мусор, повторяющиеся строки или сломанное форматирование.

Задача:
1. Сформируй исправленный ответ полностью на русском языке.
2. Используй только RAG-контекст ниже. Не добавляй новые факты.
3. Сохрани ссылки на источники вида [S1], [S2], [S3].
4. Не используй ссылки вида [7], [8], [12] из PDF.
5. Не упоминай chunk_index, distance и внутренние технические детали.
6. Убери мусорные маркеры вроде ****, длинные линии, пустые пункты и повторы.
7. Химические формулы, arXiv ID, названия статей и аббревиатуры материалов можно оставить как есть.
8. Не используй китайский, японский или корейский язык.

RAG-контекст:
{rag_context}

Неудачный ответ:
{answer}
""".strip()

    try:
        repaired = _ollama_generate_raw(
            repair_prompt,
            model=model,
            url=url,
            temperature=0.0,
        )
    except (requests.RequestException, ValueError):
        return _clean_cjk_symbols(answer)

    if not repaired:
        return _clean_cjk_symbols(answer)

    if _contains_cjk(repaired):
        repaired = _clean_cjk_symbols(repaired)

    repaired = re.sub(r"\*{3,}", "", repaired)
    repaired = re.sub(r"^\s*[-_=]{6,}\s*$", "", repaired, flags=re.MULTILINE)
    repaired = re.sub(r"\n{3,}", "\n\n", repaired)

    return repaired.strip()


def _call_ollama(prompt: str) -> str:
    """Отправляет готовый RAG-контекст в локальную LLM через Ollama."""

    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

    # Инструкция намеренно строгая: модель должна отвечать только по RAG-контексту,
    # перечислять все релевантные источники и не превращать ответ в длинный пересказ.
    generation_prompt = f"""
Ты — научный ассистент для поиска по базе статей о сверхпроводниках.

Ниже дан RAG-контекст: вопрос пользователя, найденные источники и фрагменты статей.
Ответь на русском языке, аккуратно и научно, но без лишней воды.

Правила ответа:
1. Используй только предоставленные источники. Не придумывай материалы, значения Tc и выводы.
2. Если найдено несколько релевантных источников, перечисли основные, а не только один.
3. Обязательно ссылайся на источники в формате [S1], [S2], [S3].
4. Не используй ссылки вида [7], [8], [12] из текста PDF — это номера библиографии внутри статьи, а не источники ответа.
5. Не упоминай chunk_index, distance и другие внутренние технические детали.
6. Если данных недостаточно, прямо напиши, чего именно не хватает.
7. Не делай широких выводов по маленькому числу статей.
8. Если в вопросе пользователя указан числовой порог, используй именно этот порог. Например, "Tc выше 80 K" означает "материалы с Tc выше 80 K"; не заменяй 80 K на 90 K, 103 K или другое найденное значение.
9. Если в metadata и фрагменте текста есть реальное расхождение, явно отметь это как возможную ошибку извлечения. Близкие значения вроде 40 K и 40.05 K не считаются расхождением.
10. Не цитируй большие фрагменты. Достаточно короткого evidence или пересказа.

Язык и термины:
1. Используй русский язык во всем ответе.
2. Не используй китайский язык и не смешивай языки.
3. Английский допускается только для названий статей, arXiv ID, химических формул, аббревиатур материалов и устойчивых научных терминов.
4. Если не уверен в красивом русском переводе научного термина, лучше оставь английский термин.
5. Не делай неудачные буквальные переводы вроде "спина-локуса conduction electrons".

Химические формулы:
1. Не используй LaTeX-разметку вида $_{{...}}$, $...$, \\(...\\), \\[...\\].
2. Формулы пиши обычным текстом или Unicode-индексами: MgB2 или MgB₂, CuO2 или CuO₂, YBa2Cu3O7 или YBa₂Cu₃O₇.
3. Не копируй формулы из источника в виде La$_{{2-x}}$Sr$_x$CuO$_4$.

Словарь предпочтительных терминов:
- spin-lattice relaxation → спин-решеточная релаксация
- conduction electrons → электроны проводимости
- spin-lattice relaxation of conduction electrons → спин-решеточная релаксация электронов проводимости
- vortex glass → вихревое стекло
- vortex liquid → вихревая жидкость
- flux line pinning → пиннинг вихревых линий
- critical current density → критическая плотность тока
- critical current → критический ток
- superconducting transition temperature → критическая температура перехода
- thin films → тонкие пленки
- high-temperature superconductor → высокотемпературный сверхпроводник
- pseudogap → псевдощель
- underdoped → недодопированный
- overdoped → передопированный

Стиль:
- Начни с краткого вывода в 1 предложении.
- Затем дай 2–5 пунктов с найденными источниками или материалами.
- Пиши естественно, как научный ассистент, а не как шаблонная анкета.
- Для запроса "найди статьи" укажи arXiv ID, название, материал, Tc при наличии и коротко почему источник подходит.
- Для запроса "какие материалы имеют Tc выше ..." перечисли материалы, Tc и источники.
- В конце добавляй замечание о качестве данных только если есть реальная проблема.

RAG-контекст:
{prompt}
""".strip()

    try:
        answer = _ollama_generate_raw(
            generation_prompt,
            model=model,
            url=url,
            temperature=0.1,
        )
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка вызова Ollama: {exc}",
        ) from exc

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="Ollama вернула пустой ответ",
        )

    if _contains_cjk(answer) or _looks_like_garbage_answer(answer):
        answer = _repair_answer(answer, rag_context=prompt, model=model, url=url)

    return answer


def _repair_document_answer_english(answer: str, *, rag_context: str, model: str, url: str) -> str:
    """Repairs a generic-document answer without translating it into Russian."""

    repair_prompt = f"""
You received a RAG context and a flawed answer from a scientific assistant.
The answer may contain CJK text, formatting garbage, repeated lines, or unsupported claims.

Task:
1. Rewrite the answer in English only.
2. Use only the RAG context below. Do not add new facts.
3. Preserve source citations such as [S1], [S2], [S3].
4. Do not use bibliography references from papers such as [7], [18], [44] as answer sources.
5. Do not mention chunk_index, distance, retrieval internals, or database details.
6. Remove garbage markers, repeated fragments, and broken formatting.
7. Keep scientific terms exactly as they appear in the context when possible.
8. Do not translate terms into Russian.
9. Do not use Chinese, Japanese, or Korean.
10. If the context is insufficient, say: "The retrieved context does not contain enough information to answer this reliably."

RAG context:
{rag_context}

Flawed answer:
{answer}
""".strip()

    try:
        repaired = _ollama_generate_raw(
            repair_prompt,
            model=model,
            url=url,
            temperature=0.0,
        )
    except (requests.RequestException, ValueError):
        return _clean_cjk_symbols(answer)

    if not repaired:
        return _clean_cjk_symbols(answer)

    if _contains_cjk(repaired):
        repaired = _clean_cjk_symbols(repaired)

    repaired = re.sub(r"\*{3,}", "", repaired)
    repaired = re.sub(r"^\s*[-_=]{6,}\s*$", "", repaired, flags=re.MULTILINE)
    repaired = re.sub(r"\n{3,}", "\n\n", repaired)

    return repaired.strip()


def _call_ollama_document(prompt: str) -> str:
    """Strict generation for generic English scientific documents."""

    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

    generation_prompt = f"""
You are a scientific assistant answering questions over a small corpus of English research papers.

Critical grounding rules:
1. Answer in English only, even if the user asks in Russian.
2. Use only the RAG context below. Do not use model memory, outside knowledge, or plausible-sounding physics.
3. If the retrieved context does not contain the answer, say exactly: "The retrieved context does not contain enough information to answer this reliably."
4. Do not infer mechanisms unless they are explicitly stated in the retrieved context.
5. Every substantive claim must be supported by a source citation such as [S1], [S2], [S3].
6. Do not use bibliography references from the papers, such as [7], [18], [44], as answer citations.
7. Do not mention chunk_index, distance, retrieval internals, database fields, or implementation details.
8. If the user asks about a specific paper, answer only from that paper. Do not mix in nearby papers, even if they are topically related.
9. If the context does not contain fragments from the explicitly requested paper, do not answer from another paper.
10. Keep scientific terms in English as they appear in the context. Do not translate them into Russian.
11. Do not replace physical entities with different ones: holes are not atoms, quasiparticles are not quarks, phasons are not generic phonons unless the context says so.
12. Do not add a final caveat unless there is a real lack of evidence or a conflict in the retrieved context.

Style rules:
- Start with a short direct answer.
- Then give 2–4 concise bullet points.
- Prefer exact terms from the paper: interlayer excitons, Mott-insulating state, generalized Wigner crystal, moiré potential, valence holes, conduction electrons, phasons, diffusivity.
- Keep the answer compact and evidence-based.

RAG context:
{prompt}
""".strip()

    try:
        answer = _ollama_generate_raw(
            generation_prompt,
            model=model,
            url=url,
            temperature=0.0,
        )
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка вызова Ollama: {exc}",
        ) from exc

    if not answer:
        raise HTTPException(status_code=502, detail="Ollama вернула пустой ответ")

    if _contains_cjk(answer) or _looks_like_garbage_answer(answer):
        answer = _repair_document_answer_english(answer, rag_context=prompt, model=model, url=url)

    return answer


def _extract_tc_condition_from_question(question: str) -> TcCondition | None:
    """Извлекает числовое условие Tc из вопроса пользователя.

    Эта ветка нужна для структурных запросов вида:
    - "Какие материалы имеют Tc выше 80 K"
    - "Покажи материалы с Tc ниже 10 K"
    - "Какие материалы имеют Tc от 30 до 50 K"

    Важно: вопросы вида "около 40 K" не превращаем в SQL-фильтр, чтобы не ломать
    поисковые запросы по статьям и материалам.
    """

    q = (question or "").lower().replace(",", ".")
    has_tc_marker = "tc" in q or "t_c" in q or "критичес" in q
    if not has_tc_marker:
        return None

    range_patterns = [
        r"(?:tc|t_c|критичес\w*\s+температур\w*)[^\d]{0,30}от\s*(\d+(?:\.\d+)?)\s*(?:до|[-–—])\s*(\d+(?:\.\d+)?)",
        r"от\s*(\d+(?:\.\d+)?)\s*(?:до|[-–—])\s*(\d+(?:\.\d+)?)\s*(?:k|к)?",
        r"между\s*(\d+(?:\.\d+)?)\s*(?:и|-)\s*(\d+(?:\.\d+)?)\s*(?:k|к)?",
    ]
    for pattern in range_patterns:
        match = re.search(pattern, q)
        if match:
            left = float(match.group(1))
            right = float(match.group(2))
            tc_min, tc_max = sorted((left, right))
            return TcCondition(tc_min=tc_min, tc_max=tc_max, min_inclusive=True, max_inclusive=True)

    below_patterns = [
        r"(?:tc|t_c|критичес\w*\s+температур\w*)[^\d]{0,30}(?:<=|<|ниже|меньше|менее|до)\s*(\d+(?:\.\d+)?)",
        r"(?:ниже|меньше|менее)\s*(\d+(?:\.\d+)?)\s*(?:k|к)",
    ]
    for pattern in below_patterns:
        match = re.search(pattern, q)
        if match:
            return TcCondition(tc_max=float(match.group(1)), max_inclusive=False)

    above_patterns = [
        r"(?:tc|t_c|критичес\w*\s+температур\w*)[^\d]{0,30}(?:>=|>|выше|больше|более|свыше)\s*(\d+(?:\.\d+)?)",
        r"(?:выше|больше|более|свыше)\s*(\d+(?:\.\d+)?)\s*(?:k|к)",
    ]
    for pattern in above_patterns:
        match = re.search(pattern, q)
        if match:
            return TcCondition(tc_min=float(match.group(1)), min_inclusive=False)

    return None


def _extract_tc_min_from_question(question: str) -> float | None:
    """Backward-compatible helper: возвращает нижний порог, если он есть."""

    condition = _extract_tc_condition_from_question(question)
    return condition.tc_min if condition else None


def _is_tc_material_query(question: str) -> bool:
    """Определяет, нужно ли отвечать SQL-веткой по материалам и Tc."""

    q = (question or "").lower()
    if _extract_tc_condition_from_question(q) is None:
        return False

    material_words = (
        "материал",
        "материалы",
        "веществ",
        "систем",
        "сверхпроводник",
        "сверхпроводники",
        "superconductor",
        "superconductors",
    )
    search_article_words = ("стать", "article", "paper", "arxiv")

    return any(word in q for word in material_words) and not any(word in q for word in search_article_words)


def _html_formula_to_unicode(value: str) -> str:
    """Преобразует простую HTML/LaTeX-разметку формул в читаемый Unicode-текст."""

    if not value:
        return ""

    text = str(value)

    def repl_sub(match: re.Match[str]) -> str:
        return match.group(1).translate(_SUBSCRIPT_MAP)

    def repl_sup(match: re.Match[str]) -> str:
        return match.group(1).translate(_SUPERSCRIPT_MAP)

    text = re.sub(r"<sub>(.*?)</sub>", repl_sub, text, flags=re.IGNORECASE)
    text = re.sub(r"<sup>(.*?)</sup>", repl_sup, text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\$_\{([^{}]+)\}\$", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), text)
    text = re.sub(r"\$_([A-Za-z0-9+\-=()xXn]+)\$", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), text)
    text = text.replace("$", "")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _material_list(value: Any) -> list[str]:
    """Нормализует поле material из JSONB payload в список строк."""

    if value is None:
        return []

    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                return [_html_formula_to_unicode(stripped)] if stripped else []
        else:
            return [_html_formula_to_unicode(stripped)] if stripped else []

    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            if item is None:
                continue
            cleaned = _html_formula_to_unicode(str(item))
            if cleaned:
                result.append(cleaned)
        return result

    if isinstance(value, dict):
        result = []
        for item in value.values():
            if item is None:
                continue
            cleaned = _html_formula_to_unicode(str(item))
            if cleaned:
                result.append(cleaned)
        return result

    cleaned = _html_formula_to_unicode(str(value))
    return [cleaned] if cleaned else []


def _material_key(material: str) -> str:
    """Ключ для дедупликации материалов без учета регистра и HTML/Unicode-индексов."""

    plain = material.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₓₙ", "0123456789+-=()xn"))
    plain = plain.lower()
    plain = re.sub(r"[^a-zа-я0-9]+", "", plain)
    return plain or material.lower()


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    lowered = str(value).strip().lower()
    if lowered in {"true", "t", "1", "yes"}:
        return True
    if lowered in {"false", "f", "0", "no"}:
        return False
    return None


def _fetch_tc_material_records(conn, *, condition: TcCondition, row_limit: int = 1000) -> list[dict[str, Any]]:
    """Получает статьи из arxiv_paper по структурному условию payload.tc_K."""

    where_parts = [
        "p.payload IS NOT NULL",
        "COALESCE(p.is_deleted, false) = false",
        "p.payload->>'tc_K' IS NOT NULL",
        "p.payload->>'tc_K' <> 'null'",
        "p.payload->>'tc_K' ~ '^-?[0-9]+(\\.[0-9]+)?$'",
    ]
    params: list[Any] = []

    tc_expr = "(p.payload->>'tc_K')::double precision"
    if condition.tc_min is not None:
        op = ">=" if condition.min_inclusive else ">"
        where_parts.append(f"{tc_expr} {op} %s")
        params.append(condition.tc_min)
    if condition.tc_max is not None:
        op = "<=" if condition.max_inclusive else "<"
        where_parts.append(f"{tc_expr} {op} %s")
        params.append(condition.tc_max)

    params.append(row_limit)

    sql = f"""
        SELECT
            p.arxiv_id,
            p.title,
            p.payload->'material' AS material,
            {tc_expr} AS tc_k,
            p.payload->>'dimensionality' AS dimensionality,
            p.payload->>'type' AS paper_type,
            p.payload->>'unconventional' AS unconventional,
            ris.s3_key
        FROM arxiv_paper p
        LEFT JOIN rag_index_status ris ON ris.arxiv_id = p.arxiv_id
        WHERE {' AND '.join(where_parts)}
        ORDER BY {tc_expr} ASC, p.arxiv_id
        LIMIT %s
    """

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    records: list[dict[str, Any]] = []
    for arxiv_id, title, material, tc_k, dimensionality, paper_type, unconventional, s3_key in rows:
        materials = _material_list(material)
        if not materials:
            materials = ["unknown"]

        records.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "materials": materials,
                "material_display": ", ".join(materials),
                "tc_K": float(tc_k),
                "dimensionality": dimensionality,
                "paper_type": paper_type,
                "unconventional": _as_bool(unconventional),
                "s3_key": s3_key,
            }
        )

    return records


def _deduplicate_tc_material_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Группирует SQL-результаты по материалу и оставляет максимальное Tc внутри условия."""

    grouped: dict[str, dict[str, Any]] = {}

    for record in records:
        material_display = record["material_display"]
        key = _material_key(material_display)
        existing = grouped.get(key)

        if existing is None:
            grouped[key] = {
                "material": material_display,
                "materials": record["materials"],
                "tc_K": record["tc_K"],
                "sources": [record],
            }
            continue

        # Для одного материала показываем наиболее высокое извлеченное Tc в рамках заданного условия,
        # а источники с тем же Tc объединяем.
        if record["tc_K"] > existing["tc_K"]:
            grouped[key] = {
                "material": material_display,
                "materials": record["materials"],
                "tc_K": record["tc_K"],
                "sources": [record],
            }
        elif abs(record["tc_K"] - existing["tc_K"]) < 1e-9:
            existing["sources"].append(record)

    return sorted(grouped.values(), key=lambda item: (item["tc_K"], _material_key(item["material"])))


def _make_tc_source_items(material_groups: list[dict[str, Any]], *, max_sources: int = 12) -> list[SourceItem]:
    """Создает карточки источников для SQL-ответа по Tc."""

    items: list[SourceItem] = []
    seen_arxiv_ids: set[str] = set()

    for group in material_groups:
        for source in group["sources"]:
            if source["arxiv_id"] in seen_arxiv_ids:
                continue
            if len(items) >= max_sources:
                return items

            seen_arxiv_ids.add(source["arxiv_id"])
            items.append(
                SourceItem(
                    source_id=f"S{len(items) + 1}",
                    arxiv_id=source["arxiv_id"],
                    title=source["title"],
                    material=source["materials"],
                    tc_K=source["tc_K"],
                    dimensionality=source["dimensionality"],
                    paper_type=source["paper_type"],
                    unconventional=source["unconventional"],
                    s3_key=source.get("s3_key"),
                    article_url=_build_article_url(source["arxiv_id"], source.get("s3_key")),
                    chunks=[],
                )
            )

    return items


def _source_id_by_arxiv(sources: list[SourceItem]) -> dict[str, str]:
    return {source.arxiv_id: source.source_id for source in sources}


def _format_refs_for_sources(records: list[dict[str, Any]], source_ids: dict[str, str], *, max_refs: int = 4) -> str:
    """Форматирует ссылки на источники так, чтобы arXiv ID не терялся без карточки."""

    refs: list[str] = []
    seen: set[str] = set()

    for source in records:
        arxiv_id = source["arxiv_id"]
        if arxiv_id in seen:
            continue
        seen.add(arxiv_id)

        sid = source_ids.get(arxiv_id)
        arxiv_link = _format_arxiv_link(arxiv_id, source.get("s3_key"))
        if sid is None:
            refs.append(arxiv_link)
        else:
            refs.append(f"[{sid}] ({arxiv_link})")

        if len(refs) >= max_refs:
            break

    extra = max(0, len(seen) - len(refs))
    refs_text = ", ".join(refs)
    if extra > 0:
        refs_text += f", еще {extra}"
    return refs_text or "источник не указан"


def _build_tc_material_answer(
    *,
    condition: TcCondition,
    material_groups: list[dict[str, Any]],
    sources: list[SourceItem],
    max_materials_in_answer: int = 12,
) -> str:
    """Формирует deterministic-ответ для структурных запросов по Tc."""

    if not material_groups:
        return f"В базе не найдено материалов {condition.label} по извлеченным данным."

    total = len(material_groups)
    displayed_groups = material_groups[:max_materials_in_answer]
    displayed_count = len(displayed_groups)
    source_ids = _source_id_by_arxiv(sources)

    if total == displayed_count:
        intro = f"По извлеченным данным в базе найдено {total} {_plural_materials_ru(total)} {condition.label}:"
    else:
        intro = (
            f"По извлеченным данным в базе найдено {total} {_plural_materials_ru(total)} {condition.label}. "
            f"Ниже показаны первые {displayed_count} по возрастанию Tc:"
        )

    lines = [intro, ""]
    suspicious_cuo2 = False

    for idx, group in enumerate(displayed_groups, start=1):
        refs_text = _format_refs_for_sources(group["sources"], source_ids)
        material = group["material"]
        tc_value = _format_number(group["tc_K"])
        lines.append(f"{idx}. {material} — Tc = {tc_value} K; источники: {refs_text}.")

        if _material_key(material) == "cuo2":
            suspicious_cuo2 = True

    # Максимум полезен именно для запросов "выше X". Для "ниже" и диапазона он выглядит лишним.
    if condition.tc_min is not None and condition.tc_max is None:
        max_group = max(material_groups, key=lambda item: item["tc_K"])
        lines.append("")
        lines.append(
            f"Максимальное извлеченное значение среди всех {total} найденных материалов: "
            f"{max_group['material']} — Tc = {_format_number(max_group['tc_K'])} K."
        )

    # if suspicious_cuo2 or any(_material_key(group["material"]) == "cuo2" for group in material_groups):
    if suspicious_cuo2:
        lines.append("")
        lines.append(
            "Отдельно стоит перепроверить CuO₂ по исходному PDF: в извлеченных данных он может быть "
            "структурным фрагментом купратной системы, а не полной формулой материала."
        )

    return "\n".join(lines)


def _build_tc_sql_context(condition: TcCondition, material_groups: list[dict[str, Any]]) -> str:
    """Короткий технический контекст для include_context в SQL-ветке."""

    lines = [f"SQL-фильтр: {condition.label}", ""]
    for group in material_groups:
        arxiv_ids = ", ".join(source["arxiv_id"] for source in group["sources"])
        lines.append(f"{group['material']} | Tc={_format_number(group['tc_K'])} | arxiv_id={arxiv_ids}")
    return "\n".join(lines)


def _extract_dimensionality_from_question(question: str) -> str | None:
    """Определяет структурный фильтр размерности из вопроса пользователя."""

    q = (question or "").lower()
    if re.search(r"\b2\s*[- ]?d\b", q) or "2д" in q or "двумер" in q:
        return "2D"
    return None


def _is_dimensionality_material_query(question: str) -> bool:
    """Определяет, нужно ли отвечать SQL-веткой по dimensionality."""

    if _extract_dimensionality_from_question(question) is None:
        return False

    q = (question or "").lower()
    material_words = (
        "материал",
        "материалы",
        "веществ",
        "систем",
        "сверхпроводник",
        "сверхпроводники",
        "superconductor",
        "superconductors",
    )
    search_article_words = ("стать", "article", "paper", "arxiv")

    return any(word in q for word in material_words) and not any(word in q for word in search_article_words)


def _fetch_dimensionality_material_records(conn, *, dimensionality: str = "2D", row_limit: int = 1000) -> list[dict[str, Any]]:
    """Получает статьи из arxiv_paper по структурному условию payload.dimensionality."""

    sql = """
        SELECT
            p.arxiv_id,
            p.title,
            p.payload->'material' AS material,
            CASE
                WHEN p.payload->>'tc_K' ~ '^-?[0-9]+(\\.[0-9]+)?$'
                THEN (p.payload->>'tc_K')::double precision
                ELSE NULL
            END AS tc_k,
            p.payload->>'dimensionality' AS dimensionality,
            p.payload->>'type' AS paper_type,
            p.payload->>'unconventional' AS unconventional,
            ris.s3_key
        FROM arxiv_paper p
        LEFT JOIN rag_index_status ris ON ris.arxiv_id = p.arxiv_id
        WHERE p.payload IS NOT NULL
          AND COALESCE(p.is_deleted, false) = false
          AND lower(p.payload->>'dimensionality') = lower(%s)
        ORDER BY p.arxiv_id
        LIMIT %s
    """

    with conn.cursor() as cur:
        cur.execute(sql, (dimensionality, row_limit))
        rows = cur.fetchall()

    records: list[dict[str, Any]] = []
    for arxiv_id, title, material, tc_k, dimensionality_value, paper_type, unconventional, s3_key in rows:
        materials = _material_list(material)
        if not materials:
            materials = ["unknown"]

        records.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "materials": materials,
                "material_display": ", ".join(materials),
                "tc_K": float(tc_k) if tc_k is not None else None,
                "dimensionality": dimensionality_value,
                "paper_type": paper_type,
                "unconventional": _as_bool(unconventional),
                "s3_key": s3_key,
            }
        )

    return records


def _deduplicate_dimensionality_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Группирует записи по материалу для SQL-ответа по dimensionality."""

    grouped: dict[str, dict[str, Any]] = {}

    for record in records:
        material_display = record["material_display"]
        key = _material_key(material_display)
        existing = grouped.get(key)

        if existing is None:
            grouped[key] = {
                "material": material_display,
                "materials": record["materials"],
                "tc_values": [],
                "sources": [],
                "dimensionality": record["dimensionality"],
                "paper_type": record["paper_type"],
                "unconventional": record["unconventional"],
            }
            existing = grouped[key]

        if record["tc_K"] is not None and record["tc_K"] not in existing["tc_values"]:
            existing["tc_values"].append(record["tc_K"])
        existing["sources"].append(record)

    for item in grouped.values():
        item["tc_values"] = sorted(item["tc_values"])

    return sorted(grouped.values(), key=lambda item: _material_key(item["material"]))


def _make_dimensionality_source_items(material_groups: list[dict[str, Any]], *, max_sources: int = 12) -> list[SourceItem]:
    """Создает карточки источников для SQL-ответа по dimensionality."""

    items: list[SourceItem] = []
    seen_arxiv_ids: set[str] = set()

    for group in material_groups:
        for source in group["sources"]:
            if source["arxiv_id"] in seen_arxiv_ids:
                continue
            if len(items) >= max_sources:
                return items

            seen_arxiv_ids.add(source["arxiv_id"])
            items.append(
                SourceItem(
                    source_id=f"S{len(items) + 1}",
                    arxiv_id=source["arxiv_id"],
                    title=source["title"],
                    material=source["materials"],
                    tc_K=source["tc_K"],
                    dimensionality=source["dimensionality"],
                    paper_type=source["paper_type"],
                    unconventional=source["unconventional"],
                    s3_key=source.get("s3_key"),
                    article_url=_build_article_url(source["arxiv_id"], source.get("s3_key")),
                    chunks=[],
                )
            )

    return items


def _format_tc_values(values: list[float]) -> str:
    """Форматирует список извлеченных Tc для одного материала."""

    if not values:
        return "Tc не указана"
    if len(values) == 1:
        return f"Tc = {_format_number(values[0])} K"
    joined = ", ".join(f"{_format_number(value)} K" for value in values[:4])
    if len(values) > 4:
        joined += ", ..."
    return f"Tc = {joined}"


def _build_dimensionality_material_answer(
    *,
    dimensionality: str,
    material_groups: list[dict[str, Any]],
    sources: list[SourceItem],
    max_materials_in_answer: int = 12,
) -> str:
    """Формирует deterministic-ответ для структурных запросов по dimensionality."""

    if not material_groups:
        return f"В базе не найдено материалов с размерностью {dimensionality} по извлеченным данным."

    total = len(material_groups)
    displayed_groups = material_groups[:max_materials_in_answer]
    displayed_count = len(displayed_groups)
    source_ids = _source_id_by_arxiv(sources)

    if total == displayed_count:
        intro = f"По извлеченным данным в базе найдено {total} {_plural_materials_ru(total)} с размерностью {dimensionality}:"
    else:
        intro = (
            f"По извлеченным данным в базе найдено {total} {_plural_materials_ru(total)} с размерностью {dimensionality}. "
            f"Ниже показаны первые {displayed_count} по названию материала:"
        )

    lines = [intro, ""]
    suspicious_cuo2 = False

    for idx, group in enumerate(displayed_groups, start=1):
        refs_text = _format_refs_for_sources(group["sources"], source_ids)
        material = group["material"]
        tc_text = _format_tc_values(group["tc_values"])
        lines.append(f"{idx}. {material} — {tc_text}; источники: {refs_text}.")

        if _material_key(material) == "cuo2":
            suspicious_cuo2 = True

    lines.append("")
    lines.append(
        "Tc указана только там, где она была извлечена из статьи; если значения нет, материал все равно может быть релевантен по размерности."
    )

    if suspicious_cuo2:
        lines.append("")
        lines.append(
            "Отдельно стоит перепроверить CuO₂ по исходному PDF: в извлеченных данных он может быть "
            "структурным фрагментом купратной системы, а не полной формулой материала."
        )

    return "\n".join(lines)


def _build_dimensionality_sql_context(dimensionality: str, material_groups: list[dict[str, Any]]) -> str:
    """Короткий технический контекст для include_context в SQL-ветке dimensionality."""

    lines = [f"SQL-фильтр: payload.dimensionality = {dimensionality}", ""]
    for group in material_groups:
        arxiv_ids = ", ".join(source["arxiv_id"] for source in group["sources"])
        lines.append(f"{group['material']} | {_format_tc_values(group['tc_values'])} | arxiv_id={arxiv_ids}")
    return "\n".join(lines)


def _source_to_api(source: Any) -> SourceItem:
    """Преобразует source из answer_context.py в JSON-модель API."""

    s3_key = getattr(source, "s3_key", None)
    return SourceItem(
        source_id=source.source_id,
        source_kind="arxiv",
        arxiv_id=source.arxiv_id,
        title=source.title,
        material=source.material,
        tc_K=source.tc_K,
        dimensionality=source.dimensionality,
        paper_type=source.paper_type,
        unconventional=source.unconventional,
        s3_key=s3_key,
        article_url=_build_article_url(source.arxiv_id, s3_key),
        chunks=[
            SourceChunk(
                chunk_index=chunk.chunk_index,
                distance=chunk.distance,
            )
            for chunk in source.chunks
        ],
    )


def _document_source_to_api(source: DocumentSource) -> SourceItem:
    """Преобразует generic-документ в общую модель источника API."""

    return SourceItem(
        source_id=source.source_id,
        source_kind="document",
        document_id=source.document_id,
        corpus_id=source.corpus_id,
        title=source.title,
        authors=source.authors,
        year=source.year,
        venue=source.venue,
        doi=source.doi,
        source_url=source.source_url,
        article_url=source.source_url,
        chunks=[
            SourceChunk(
                chunk_index=chunk.chunk_index,
                distance=chunk.distance,
            )
            for chunk in source.chunks
        ],
    )



_AUTH_COOKIE_NAME = "rag_session"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _auth_enabled() -> bool:
    # Для текущего закрытого стенда логин включен по умолчанию.
    # На время локальной отладки можно поставить RAG_AUTH_ENABLED=false.
    return _env_bool("RAG_AUTH_ENABLED", True)


def _auth_username() -> str:
    return _get_env("RAG_LOGIN_USER")


def _auth_password() -> str:
    # Обязательно поменяй в .env / PowerShell перед публичным тестом.
    return _get_env("RAG_LOGIN_PASSWORD")


def _auth_secret() -> bytes:
    return _get_env("RAG_AUTH_SECRET").encode("utf-8")


def _session_ttl_seconds() -> int:
    return int(os.getenv("RAG_SESSION_TTL_SECONDS", str(12 * 60 * 60)))


def _cookie_secure() -> bool:
    # Для http://IP:18082 должно быть false. После HTTPS можно поставить true.
    return _env_bool("RAG_COOKIE_SECURE", False)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def _make_session_token(username: str) -> str:
    payload = {
        "sub": username,
        "exp": int(time.time()) + _session_ttl_seconds(),
    }
    payload_part = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(_auth_secret(), payload_part.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_part}.{_b64url_encode(signature)}"


def _verify_session_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None

    payload_part, signature_part = token.split(".", 1)
    expected_signature = hmac.new(
        _auth_secret(),
        payload_part.encode("ascii"),
        hashlib.sha256,
    ).digest()

    try:
        provided_signature = _b64url_decode(signature_part)
    except Exception:
        return None

    if not hmac.compare_digest(expected_signature, provided_signature):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_part).decode("utf-8"))
    except Exception:
        return None

    if int(payload.get("exp", 0)) < int(time.time()):
        return None

    username = str(payload.get("sub") or "")
    if not username:
        return None

    return username


def require_auth(request: Request) -> str:
    if not _auth_enabled():
        return "auth_disabled"

    username = _verify_session_token(request.cookies.get(_AUTH_COOKIE_NAME))
    if not username:
        raise HTTPException(status_code=401, detail="Нужно войти в систему")

    return username

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация ресурсов приложения."""

    state.conn = _connect_db()
    state.embedder = _load_embedder()

    try:
        yield
    finally:
        if state.conn is not None:
            state.conn.close()


app = FastAPI(
    title="Superconductivity RAG API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/corpora")
def corpora() -> list[dict[str, Any]]:
    """Список доступных поисковых корпусов для frontend."""

    base = [
        {
            "corpus_id": "superconductors",
            "title": "Сверхпроводники",
            "description": "Основной индекс arXiv/cond-mat.supr-con с извлеченными Tc, материалами и размерностью.",
            "kind": "superconductors",
        }
    ]

    if state.conn is None:
        return base

    generic = [
        {
            "corpus_id": item.corpus_id,
            "title": item.title,
            "description": item.description,
            "kind": item.kind,
        }
        for item in list_generic_corpora(state.conn)
        if item.corpus_id not in SUPERCONDUCTOR_CORPUS_IDS
    ]
    return base + generic



@app.post("/api/login", response_model=AuthUser)
def login(request: LoginRequest, response: Response) -> AuthUser:
    if not _auth_enabled():
        return AuthUser(username="auth_disabled", auth_enabled=False)

    valid_username = hmac.compare_digest(request.username, _auth_username())
    valid_password = hmac.compare_digest(request.password, _auth_password())
    if not (valid_username and valid_password):
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")

    response.set_cookie(
        key=_AUTH_COOKIE_NAME,
        value=_make_session_token(request.username),
        max_age=_session_ttl_seconds(),
        httponly=True,
        secure=_cookie_secure(),
        samesite="lax",
        path="/",
    )
    return AuthUser(username=request.username, auth_enabled=True)


@app.post("/api/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(key=_AUTH_COOKIE_NAME, path="/")
    return {"status": "ok"}


@app.get("/api/me", response_model=AuthUser)
def me(username: str = Depends(require_auth)) -> AuthUser:
    return AuthUser(username=username, auth_enabled=_auth_enabled())


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "embedding_model": os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        "embedding_device": os.getenv("EMBEDDING_DEVICE", "cuda"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
    }


@app.post("/api/ask", response_model=AskResponse)
def ask(request: AskRequest, username: str = Depends(require_auth)) -> AskResponse:
    """Главный endpoint для сайта.

    Пользователь отправляет обычный вопрос, а backend выполняет retrieval,
    собирает RAG-контекст и при необходимости вызывает локальную LLM.
    """

    if state.conn is None or state.embedder is None:
        raise HTTPException(status_code=503, detail="API еще не инициализировано")

    corpus_id = _normalize_corpus_id(request.corpus_id)

    if not _is_superconductors_corpus(corpus_id):
        requested_document = None
        detected_filters: dict[str, Any] = {"corpus_id": corpus_id}

        try:
            detection = detect_requested_document(
                state.conn,
                question=request.question,
                corpus_id=corpus_id,
            )
        except Exception as exc:
            if state.conn is not None:
                state.conn.rollback()
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка определения указанной статьи в корпусе {corpus_id}: {exc}",
            ) from exc

        if detection.requested and detection.document is None:
            detected_filters.update(
                {
                    "requested_document_query": detection.query,
                    "requested_document_found": False,
                    "requested_document_reason": detection.reason,
                }
            )
            return AskResponse(
                answer=(
                    "Не удалось надежно найти указанную статью в выбранном корпусе. "
                    "Ответ не сформирован, чтобы не подмешать фрагменты из похожих, но других статей."
                ),
                sources=[],
                detected_filters=detected_filters,
                used_fallback=False,
                context=None,
            )

        if detection.document is not None:
            requested_document = detection.document
            detected_filters.update(
                {
                    "requested_document_found": True,
                    "requested_document_id": requested_document.document_id,
                    "requested_document_title": requested_document.title,
                    "requested_document_match_kind": requested_document.match_kind,
                    "requested_document_query": requested_document.match_query,
                }
            )

        try:
            rows = retrieve_document_rows(
                conn=state.conn,
                embedder=state.embedder,
                question=request.question,
                corpus_id=corpus_id,
                top_k=request.top_k,
                max_chunks_per_document=request.max_chunks_per_paper,
                document_id=requested_document.document_id if requested_document is not None else None,
            )
        except Exception as exc:
            if state.conn is not None:
                state.conn.rollback()
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Ошибка retrieval по корпусу {corpus_id}: {exc}. "
                    "Проверь, что выполнен sql/generic_rag_schema.sql или import_text_corpus.py."
                ),
            ) from exc

        if not rows:
            if requested_document is not None:
                answer = (
                    f"В статье '{requested_document.title or requested_document.document_id}' "
                    "не найдено релевантных фрагментов по текущему индексу."
                )
            else:
                answer = f"В корпусе {corpus_id} не найдено релевантных фрагментов по текущему индексу."
            return AskResponse(
                answer=answer,
                sources=[],
                detected_filters=detected_filters,
                used_fallback=False,
                context=None,
            )

        answer_context = build_document_answer_context(
            rows,
            question=request.question,
            max_documents=request.max_papers,
            max_chunks_per_document=request.max_chunks_per_paper,
        )

        if request.use_llm:
            answer = _call_ollama_document(answer_context.context_text)
        else:
            answer = (
                "LLM отключена. Ниже доступны найденные фрагменты документов; "
                "для генерации ответа отправь запрос с use_llm=true."
            )
        answer = _postprocess_answer_for_display(answer, answer_context.sources)

        return AskResponse(
            answer=answer,
            sources=[_document_source_to_api(source) for source in answer_context.sources],
            detected_filters=detected_filters,
            used_fallback=False,
            context=answer_context.context_text if request.include_context else None,
        )

    tc_condition = _extract_tc_condition_from_question(request.question)
    if tc_condition is not None and _is_tc_material_query(request.question):
        try:
            sql_records = _fetch_tc_material_records(
                state.conn,
                condition=tc_condition,
                row_limit=int(os.getenv("TC_SQL_ROW_LIMIT", "1000")),
            )
        except Exception as exc:
            if state.conn is not None:
                state.conn.rollback()
            raise HTTPException(status_code=500, detail=f"Ошибка SQL-поиска по Tc: {exc}") from exc

        material_groups = _deduplicate_tc_material_records(sql_records)
        display_limit = min(request.top_k, int(os.getenv("TC_SQL_DISPLAY_LIMIT", "12")))
        source_items = _make_tc_source_items(material_groups[:display_limit], max_sources=display_limit)
        answer = _build_tc_material_answer(
            condition=tc_condition,
            material_groups=material_groups,
            sources=source_items,
            max_materials_in_answer=display_limit,
        )
        answer = _postprocess_answer_for_display(answer, source_items)

        return AskResponse(
            answer=answer,
            sources=source_items,
            detected_filters=tc_condition.to_public_dict(),
            used_fallback=False,
            context=_build_tc_sql_context(tc_condition, material_groups) if request.include_context else None,
        )

    dimensionality = _extract_dimensionality_from_question(request.question)
    if dimensionality is not None and _is_dimensionality_material_query(request.question):
        try:
            sql_records = _fetch_dimensionality_material_records(
                state.conn,
                dimensionality=dimensionality,
                row_limit=int(os.getenv("DIMENSIONALITY_SQL_ROW_LIMIT", "1000")),
            )
        except Exception as exc:
            if state.conn is not None:
                state.conn.rollback()
            raise HTTPException(status_code=500, detail=f"Ошибка SQL-поиска по dimensionality: {exc}") from exc

        material_groups = _deduplicate_dimensionality_records(sql_records)
        display_limit = min(request.top_k, int(os.getenv("DIMENSIONALITY_SQL_DISPLAY_LIMIT", "12")))
        source_items = _make_dimensionality_source_items(material_groups[:display_limit], max_sources=display_limit)
        answer = _build_dimensionality_material_answer(
            dimensionality=dimensionality,
            material_groups=material_groups,
            sources=source_items,
            max_materials_in_answer=display_limit,
        )
        answer = _postprocess_answer_for_display(answer, source_items)

        return AskResponse(
            answer=answer,
            sources=source_items,
            detected_filters={"dimensionality": dimensionality},
            used_fallback=False,
            context=_build_dimensionality_sql_context(dimensionality, material_groups) if request.include_context else None,
        )

    try:
        rows, filters, used_fallback = retrieve_rag_rows(
            conn=state.conn,
            embedder=state.embedder,
            question=request.question,
            top_k=request.top_k,
        )
    except Exception as exc:
        # После ошибки транзакции psycopg2 соединение нужно вернуть в чистое состояние.
        if state.conn is not None:
            state.conn.rollback()
        raise HTTPException(status_code=500, detail=f"Ошибка retrieval: {exc}") from exc

    if not rows:
        return AskResponse(
            answer="По текущему индексу не найдено релевантных фрагментов.",
            sources=[],
            detected_filters=filters_to_public_dict(filters),
            used_fallback=used_fallback,
            context=None,
        )

    answer_context = build_answer_context(
        rows,
        question=request.question,
        max_papers=request.max_papers,
        max_chunks_per_paper=request.max_chunks_per_paper,
    )

    if request.use_llm:
        answer = _call_ollama(answer_context.context_text)
    else:
        answer = (
            "LLM отключена. Ниже доступны найденные источники; "
            "для генерации ответа запусти Ollama и отправь запрос с use_llm=true."
        )
    answer = _postprocess_answer_for_display(answer, answer_context.sources)

    return AskResponse(
        answer=answer,
        sources=[_source_to_api(source) for source in answer_context.sources],
        detected_filters=filters_to_public_dict(filters),
        used_fallback=used_fallback,
        context=answer_context.context_text if request.include_context else None,
    )
