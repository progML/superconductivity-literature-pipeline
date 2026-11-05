"""Capture PyMuPDF warning buffers and stderr while preserving successful text and identifying fatal conversion errors.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import io
import re
import sys
from contextlib import redirect_stderr
from typing import Iterable

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from supercond_extractor.pdf.pdf_to_text import convert_pdf_to_text


_MUPDF_ERROR_RE = re.compile(r"MuPDF error:\s*([^\r\n]+)")
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class PdfTextExtractionError(RuntimeError):
    """Ошибка извлечения текста из PDF.

     Используется, когда convert_pdf_to_text падает с исключением.
     В объект дополнительно сохраняются предупреждения MuPDF, которые удалось
     собрать до момента падения.
     """

    def __init__(self, original_exception: Exception, pdf_parse_errors: list[str]):
        super().__init__(str(original_exception))
        self.original_exception = original_exception
        self.pdf_parse_errors = pdf_parse_errors


class TeeStderr:
    """Дублирует stderr одновременно в консоль и во внутренний буфер.

    Это нужно, чтобы:
    1. не скрывать tqdm и сообщения MuPDF из консоли;
    2. сохранить копию stderr и потом вытащить из нее предупреждения MuPDF;
    3. не использовать низкоуровневое перенаправление файловых дескрипторов,
       которое на Windows ломает tqdm.
    """

    def __init__(self, real_stderr, buffer: io.StringIO):
        self.real_stderr = real_stderr
        self.buffer = buffer
        self.encoding = getattr(real_stderr, "encoding", "utf-8")
        self.errors = getattr(real_stderr, "errors", "replace")

    def write(self, text: str):
        self.buffer.write(text)
        return self.real_stderr.write(text)

    def flush(self):
        self.buffer.flush()
        return self.real_stderr.flush()

    def isatty(self):
        return self.real_stderr.isatty()

    def fileno(self):
        return self.real_stderr.fileno()

    def __getattr__(self, name: str):
        return getattr(self.real_stderr, name)


def _normalize_error_line(line: str) -> str:
    """Нормализует строку ошибки перед сохранением.

    Убирает ANSI escape-последовательности, лишние пробелы и переносы.
    """

    line = _ANSI_RE.sub("", line)
    line = line.strip()
    line = re.sub(r"\s+", " ", line)
    return line


def _dedupe_keep_order(items: Iterable[str]) -> list[str]:
    """Удаляет дубли, сохраняя исходный порядок строк."""

    seen: set[str] = set()
    result: list[str] = []

    for item in items:
        item = _normalize_error_line(item)
        if not item:
            continue

        if item in seen:
            continue

        seen.add(item)
        result.append(item)

    return result


def _reset_mupdf_warning_buffer() -> None:
    """Очищает внутренний буфер предупреждений PyMuPDF.

    Это не должно мешать основному извлечению текста из PDF.
    """

    try:
        pymupdf.TOOLS.reset_mupdf_warnings()
    except Exception:
        pass

    try:
        pymupdf.TOOLS.mupdf_warnings(reset=1)
    except Exception:
        pass


def _read_mupdf_warning_buffer() -> str:
    """Читает внутренний буфер предупреждений PyMuPDF и очищает его."""

    try:
        return pymupdf.TOOLS.mupdf_warnings(reset=1) or ""
    except Exception:
        return ""


def extract_pdf_parse_errors(raw_text: str) -> list[str]:
    """Извлекает предупреждения и ошибки MuPDF из сырого текста stderr.

    Поддерживаются два источника:
    1. строки из stderr вида `MuPDF error: ...`;
    2. строки из внутреннего буфера PyMuPDF, где префикса `MuPDF error:` может не быть.
    """

    if not raw_text:
        return []

    raw_text = raw_text.replace("\r", "\n")

    errors: list[str] = []

    # Формат из stderr:
    # MuPDF error: syntax error: ...
    for match in _MUPDF_ERROR_RE.finditer(raw_text):
        msg = match.group(1).strip()
        if msg:
            errors.append(f"MuPDF error: {msg}")

    # Формат из pymupdf.TOOLS.mupdf_warnings():
    # syntax error: ...
    # format error: ...
    # limit error: ...
    for line in raw_text.splitlines():
        line = _normalize_error_line(line)
        if not line:
            continue

        if line.startswith("MuPDF error:"):
            continue

        lower = line.lower()

        if (
            lower.startswith("syntax error:")
            or lower.startswith("format error:")
            or lower.startswith("limit error:")
            or lower.startswith("warning:")
            or lower.startswith("error:")
            or "exception stack overflow" in lower
            or "icc profile" in lower
            or "no default layer config" in lower
            or "cannot find extgstate" in lower
            or "could not parse color space" in lower
            or "unknown keyword" in lower
        ):
            errors.append(f"MuPDF error: {line}")

    return _dedupe_keep_order(errors)


def convert_pdf_to_text_with_error_capture(pdf_bytes: bytes):
    """Извлекает текст из PDF и возвращает найденные предупреждения MuPDF.

    Возвращает:
        text, pdf_parse_errors

    Важные детали:
    - основной парсер текста - convert_pdf_to_text;
    - tqdm и предупреждения MuPDF остаются видны в консоли;
    - stderr дополнительно копируется в буфер;
    - предупреждения MuPDF также читаются из внутреннего буфера PyMuPDF;
    - если извлечение текста падает, выбрасывается PdfTextExtractionError.
    """

    _reset_mupdf_warning_buffer()

    stderr_buffer = io.StringIO()
    tee_stderr = TeeStderr(sys.stderr, stderr_buffer)

    try:
        with redirect_stderr(tee_stderr):
            text = convert_pdf_to_text(pdf_bytes)

    except Exception as exc:
        raw_stderr = stderr_buffer.getvalue()
        raw_mupdf_warnings = _read_mupdf_warning_buffer()

        pdf_parse_errors = extract_pdf_parse_errors(
            raw_stderr + "\n" + raw_mupdf_warnings
        )

        pdf_parse_errors.append(f"FATAL: {type(exc).__name__}: {exc}")
        pdf_parse_errors = _dedupe_keep_order(pdf_parse_errors)

        raise PdfTextExtractionError(exc, pdf_parse_errors) from exc

    raw_stderr = stderr_buffer.getvalue()
    raw_mupdf_warnings = _read_mupdf_warning_buffer()

    pdf_parse_errors = extract_pdf_parse_errors(
        raw_stderr + "\n" + raw_mupdf_warnings
    )

    return text, pdf_parse_errors