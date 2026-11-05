"""Write deduplicated PDF conversion warnings and fatal failures by arXiv identifier.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

from pathlib import Path
from collections.abc import Iterable


class PdfParseErrorWriter:
    """Потоковая запись ворнингов и ошибок PDF-парсинга.

    Формат файла:

        arxiv_id
        строка ошибки 1
        строка ошибки 2

        следующий_arxiv_id
        строка ошибки 1

    Ошибки записываются сразу после обработки конкретного PDF.
    Они не накапливаются в памяти и не теряются,
    если основной процесс будет остановлен позже.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def reset(self) -> None:
        """Очищает файл ошибок перед новым запуском"""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def write_errors(self, arxiv_id: str, errors: Iterable[str]) -> None:
        """Записывает ошибки конкретного PDF в файл.

        Повторяющиеся строки ошибок внутри одного PDF удаляются,
        но порядок первых появлений сохраняется.
        """

        unique_errors = self._dedupe_keep_order(errors)
        if not unique_errors:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.path.open("a", encoding="utf-8") as file:
            file.write(f"{arxiv_id}\n")
            for error in unique_errors:
                file.write(f"{error}\n")
            file.write("\n")

    def write_fatal(self, arxiv_id: str, exc: Exception) -> None:
        """Записывает критическую ошибку, из-за которой PDF не был обработан."""

        self.write_errors(arxiv_id, [f"FATAL: {type(exc).__name__}: {exc}"])

    @staticmethod
    def _dedupe_keep_order(errors: Iterable[str]) -> list[str]:
        """Удаляет дубликаты строк ошибок с сохранением исходного порядка."""

        seen: set[str] = set()
        result: list[str] = []

        for error in errors:
            for raw_line in str(error).splitlines():
                line = raw_line.strip()

                if not line or line in seen:
                    continue

                seen.add(line)
                result.append(line)

        return result
