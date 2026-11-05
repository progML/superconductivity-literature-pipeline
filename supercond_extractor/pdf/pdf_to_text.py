"""Convert PDF bytes with PyMuPDF block and span geometry, restoring reading order and lightweight formula subscript and superscript markup.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re
from statistics import median

import fitz  # PyMuPDF
from tqdm import tqdm

# ---------------------------- Константы под эвристики ----------------------------
SUP_OFFSET_FACTOR = 0.28  # порог для определения надстрочных относительно базы
SUB_OFFSET_FACTOR = 0.25  # порог для определения подстрочных
COLUMN_GAP_RATIO = 0.18  # относительная ширина разрыва между для определения двух колонок


# ---------------------------- Утилиты ----------------------------------------------
def _normalize_numbers_in_text(text: str) -> str:
    """
    Лёгкая нормализация чисел:
    - удаляем NBSP,
    - удаляем запятые, похожие на тысячные (1,000 -> 1000).
    Не пытаемся менять локали/десятичные запятые сложно
    """
    t = text.replace("\u00A0", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return t


def _join_lines_preserve_words(lines: list[str]) -> str:
    """
        Соединяем строки, сохраняя переносы слов через дефис
    """
    out: list[str] = []
    prev = ""
    for L in lines:
        Ls = (L or "").strip()
        if not Ls:
            if prev:  # это нашли разделитель параграфов
                out.append(prev)
                prev = ""
            continue
        if prev.endswith("-"):  # перенос слова через дефис, убираем дефис и сцепляем в одно слово
            prev = prev[:-1] + Ls
        else:
            if prev:
                prev = prev + " " + Ls  # склеиваем с пробелом
            else:
                prev = Ls  # начинаем новый
    if prev:
        out.append(prev)
    return "\n\n".join(out)


def _group_spans_by_type(spans: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """
    Группирует соседние span-ы одного типа.
    """

    grouped: list[tuple[str, str]] = []
    current: list[str] = []
    current_type: str | None = None

    for text, span_type in spans:
        if span_type == current_type:
            current.append(text)
        else:
            if current and current_type is not None:
                grouped.append((current_type, "".join(current)))

            current = [text]
            current_type = span_type

    if current and current_type is not None:
        grouped.append((current_type, "".join(current)))

    return grouped


def _fix_sub_sequences(groups: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Склеивает части подстрочного индекса, которые PyMuPDF мог разбить.

    Например, помогает сохранить формулы вида:
    - O7-δ как O<sub>7-δ</sub>;
    - Pr2-x как Pr<sub>2-x</sub>;
    - O6+x как O<sub>6+x</sub>.
    """

    fixed: list[tuple[str, str]] = []
    i = 0

    while i < len(groups):
        span_type, content = groups[i]

        if span_type == "sub":
            combined = content
            j = i + 1

            while j < len(groups):
                next_type, next_content = groups[j]

                if next_content in {"-", "−", "+", "δ", "x", "y"}:
                    combined += next_content
                    j += 1
                    continue

                if next_type == "sub":
                    combined += next_content
                    j += 1
                    continue

                break

            fixed.append(("sub", combined))
            i = j
        else:
            fixed.append((span_type, content))
            i += 1

    return fixed


def _render_grouped_spans(groups: list[tuple[str, str]]) -> str:
    """
    Преобразует группы span-ов в строку с HTML-разметкой индексов.
    """

    result = ""

    for i, (span_type, content) in enumerate(groups):
        if not content.strip():
            continue

        if span_type == "sup" and not re.search(r"[0-9+\-δ]", content):
            continue

        if span_type == "sub":
            part = f"<sub>{content}</sub>"
        elif span_type == "sup":
            part = f"<sup>{content}</sup>"
        else:
            part = content

        # Пробел добавляем только между обычными текстовыми span-ами.
        # Между частью формулы и индексом пробел не нужен.
        if i > 0:
            previous_type = groups[i - 1][0]
            if previous_type == "normal" and span_type == "normal":
                result += " "

        result += part

    return result


# ---------------------------- Основной конвертер pdf -> text ----------------------------
def convert_pdf_to_text(pdf_input) -> str:
    """
    Главная функция конвертации PDF -> текст
    Возвращает full_text

    pdf_input — bytes PDF-файла или путь к PDF.
    Возвращает полный текст PDF после восстановления порядка чтения,
    разметки <sub>/<sup> и базовой нормализации пробелов.
    """

    if isinstance(pdf_input, (bytes, bytearray)):
        doc = fitz.open(stream=pdf_input, filetype="pdf")
    else:
        doc = fitz.open(pdf_input)

    pages_output: list[str] = []  # хранит готовый текст по страницам

    for p in tqdm(range(len(doc)), desc="Parsing pages"):
        page = doc.load_page(p)
        w, h = page.rect.width, page.rect.height
        j = page.get_text("dict")  # получаем словарное представление страницы
        blocks_all = [b for b in j.get("blocks", []) if b.get("type", 0) == 0]

        # разделим full-width (не менее 85% ширины) и кандидатов для колоночного анализа
        full_width_thresh = 0.85 * w
        full_blocks = []
        candidates = []
        for b in blocks_all:
            bw = b["bbox"][2] - b["bbox"][0]
            if bw >= full_width_thresh:
                full_blocks.append(b)
            else:
                candidates.append(b)

        """
        Пытаемся найти наибольший промежуток между средними X центрами блоков,
        если он достаточно большой (по отношению к ширине страницы), то это разделитель колонок

        split_x, средняя координата между соседними x-центрами
        """
        x_centers = [((b["bbox"][0] + b["bbox"][2]) / 2) for b in candidates]
        two_columns = False
        split_x = None
        if len(x_centers) >= 2:
            sorted_x = sorted(x_centers)
            gaps = [sorted_x[i + 1] - sorted_x[i] for i in range(len(sorted_x) - 1)]
            if gaps:
                max_gap = max(gaps)
                max_gap_idx = gaps.index(max_gap)
                if max_gap > COLUMN_GAP_RATIO * w:
                    two_columns = True
                    split_x = (sorted_x[max_gap_idx] + sorted_x[max_gap_idx + 1]) / 2

        """
        Если найдено split_x, делим кандидатов на лево/право по x-центру, затем сортируем по вертикали (bbox[1]) в каждой колонке

        full_blocks тоже сортируем по вертикали, они будут вставлены между колонками для логичного порядка чтения
        """
        if two_columns and split_x is not None:
            left = []
            right = []
            for b in candidates:
                xc = (b["bbox"][0] + b["bbox"][2]) / 2
                if xc <= split_x:
                    left.append(b)
                else:
                    right.append(b)
            columns = [sorted(left, key=lambda b: b["bbox"][1]), sorted(right, key=lambda b: b["bbox"][1])]
        else:
            columns = [sorted(candidates, key=lambda b: b["bbox"][1])]

        full_blocks = sorted(full_blocks, key=lambda b: b["bbox"][1])

        page_lines: list[tuple[int, float, str]] = []

        def _process_block(block: dict, col_order: int):
            """
            Проход по линиям блока: формируем line_with_tags (с <sup>/<sub>) и собираем в page_lines
            """
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                # базовый уровень и медианный размер шрифта этого line/spans
                centers = [(s["bbox"][1] + s["bbox"][3]) / 2 for s in spans]
                baseline = median(centers) if centers else 0.0
                font_sizes = [s.get("size", 0) for s in spans]
                font_sizes_nonzero = [fs for fs in font_sizes if fs and fs > 0]
                median_font = median(font_sizes_nonzero) if font_sizes_nonzero else 0.0

                assembled_parts = []
                prev_span = None
                for s in spans:
                    txt = (s.get("text", "") or "").strip()
                    if not txt:
                        continue

                    # мусорные маркеры авторов/сносок не хотим тащить в формулы
                    if txt in {"*", "†", "‡", "§"}:
                        continue

                    center = (s["bbox"][1] + s["bbox"][3]) / 2
                    size = s.get("size", median_font) or median_font or 0.0
                    x0, y0, x1, y1 = s["bbox"]

                    # символ должен быть реально меньше обычного текста строки
                    is_small = median_font > 0 and size <= median_font * 0.92

                    # и должен быть реально прилеплен к предыдущему токену
                    close_to_prev = False
                    if prev_span is not None:
                        px0, py0, px1, py1 = prev_span["bbox"]
                        gap = x0 - px1
                        close_to_prev = -1.0 <= gap <= max(3.0, size * 0.35)

                    if (
                            prev_span is not None
                            and is_small
                            and close_to_prev
                            and (baseline - center) > SUP_OFFSET_FACTOR * size
                    ):
                        typ = "sup"
                    elif (
                            prev_span is not None
                            and is_small
                            and close_to_prev
                            and (center - baseline) > SUB_OFFSET_FACTOR * size
                    ):
                        typ = "sub"
                    else:
                        typ = "normal"

                    assembled_parts.append((txt, typ))
                    prev_span = s
                if not assembled_parts:
                    continue

                groups = _group_spans_by_type(assembled_parts)
                groups = _fix_sub_sequences(groups)
                line_with_tags = _render_grouped_spans(groups)

                page_lines.append((col_order, line["bbox"][1], line_with_tags))

        # Порядок чтения:
        # - для чисто одноколоночных страниц: сверху вниз;
        # - для двухколоночных: full-width блоки сверху страницы -> левая колонка -> правая колонка -> full-width блоки снизу.
        # Главный дефект прежней версии был в том, что ВСЕ full-width блоки вставлялись между левой и правой колонками,
        # из-за чего текст "прыгал" на страницах с рисунками/формулами/подписями на всю ширину.
        if len(columns) == 2:
            left_blocks = columns[0]
            right_blocks = columns[1]
            col_blocks = left_blocks + right_blocks
            if col_blocks:
                min_col_top = min(b["bbox"][1] for b in col_blocks)
                max_col_bottom = max(b["bbox"][3] for b in col_blocks)
            else:
                min_col_top = 0.0
                max_col_bottom = h

            top_full = []
            bottom_full = []
            middle_full = []
            tol = 8.0
            for b in full_blocks:
                y0, y1 = b["bbox"][1], b["bbox"][3]
                if y1 <= min_col_top + tol:
                    top_full.append(b)
                elif y0 >= max_col_bottom - tol:
                    bottom_full.append(b)
                else:
                    middle_full.append(b)

            for b in sorted(top_full, key=lambda b: b["bbox"][1]):
                _process_block(b, col_order=0)
            for b in left_blocks:
                _process_block(b, col_order=1)
            for b in right_blocks:
                _process_block(b, col_order=2)
            for b in sorted(middle_full + bottom_full, key=lambda b: b["bbox"][1]):
                _process_block(b, col_order=3)
        else:
            merged_blocks = sorted(columns[0] + full_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
            for b in merged_blocks:
                _process_block(b, col_order=0)

        # Сортируем по сегменту чтения, затем по вертикали.
        page_lines_sorted = sorted(page_lines, key=lambda t: (t[0], t[1]))
        lines_text = [tup[2] for tup in page_lines_sorted]
        page_text = _join_lines_preserve_words(lines_text)
        pages_output.append(page_text)

    # объединяем страницы и делаем базовую нормализацию пробелов/переносов
    full_text = "\n\n".join(pages_output)
    full_text = re.sub(r"(?<!\n)\n(?!\n)", " ", full_text)
    full_text = re.sub(r" {2,}", " ", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)

    # Нормализуем только технические варианты записи чисел:
    # - убираем неразрывные пробелы;
    # - убираем запятые-разделители тысяч, например 1,000 -> 1000.
    # Десятичные разделители специально не трогаем, чтобы не исказить научные значения.
    full_text = _normalize_numbers_in_text(full_text)

    return full_text