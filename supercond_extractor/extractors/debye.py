"""Extract Debye-related parameters independently of superconducting Tc and preserve unit and contextual information.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re


# Число: целое, десятичное или экспоненциальная запись.
NUMBER_RE = r"""
[+-]?
(?:
    \d+(?:\.\d+)?
    |
    \.\d+
)
(?:[eE][+-]?\d+)?
"""


# Единицы, в которых в статьях может задаваться дебаевская частота или связанная с ней энергетическая шкала.
UNIT_RE = r"""
(?:
    K
    |
    meV
    |
    eV
    |
    THz
    |
    GHz
    |
    Hz
    |
    cm\s*(?:\^?\s*-?1|-1)
)
"""


# Debye frequency / Debye frequencies.
DEBYE_WORD_RE = r"""
\bDebye\s+frequenc(?:y|ies)\b
"""


# Формульный знак дебаевской частоты:
# \omega_D, \omega_{D}, ω_D, omega_D, ω<sub>D</sub>, Db-варианты.
OMEGA_DEBYE_RE = r"""
(?:
    \\omega
    |
    ω
    |
    omega
)
\s*
(?:
    _
    |
    \s*
)
\s*
(?:
    \{\s*(?:D|Db)\s*\}
    |
    (?:D|Db)\b
    |
    <sub>\s*(?:D|Db)\s*</sub>
)
"""


DEBYE_CUE_RE = re.compile(
    rf"""
    (?:
        {DEBYE_WORD_RE}
        |
        {OMEGA_DEBYE_RE}
    )
    """,
    re.X | re.I,
)


# Значение после маркера:
# omega_D = 60 meV
# omega_D is 60 meV
# Debye frequency was 60 meV
# Debye frequency taken as 60 meV
VALUE_AFTER_CUE_RE = re.compile(
    rf"""
    ^\s*
    (?:
        =|≈|≃|~|:
        |
        \bis\b
        |
        \bare\b
        |
        \bwas\b
        |
        \bwere\b
        |
        \bof\b
        |
        \bas\b
        |
        \bto\b
        |
        \bequals?\b
        |
        \btaken\s+as\b
        |
        \bset\s+to\b
    )
    \s*
    (?P<value>{NUMBER_RE})
    \s*
    (?P<unit>{UNIT_RE})?
    """,
    re.X | re.I,
)


# Значение сразу после:
# Debye frequency 60 meV
VALUE_IMMEDIATE_AFTER_WORD_RE = re.compile(
    rf"""
    ^\s+
    (?P<value>{NUMBER_RE})
    \s*
    (?P<unit>{UNIT_RE})
    """,
    re.X | re.I,
)


VALUE_BEFORE_CUE_RE = re.compile(
    rf"""
    (?P<value>{NUMBER_RE})
    \s*
    (?P<unit>{UNIT_RE})
    \s*
    (?:
        =|≈|≃|~|:
    )?
    \s*$
    """,
    re.X | re.I,
)


# Нужно, чтобы не извлекать номера страниц, томов, ссылок и DOI как Debye frequency.
BIBLIOGRAPHY_NOISE_RE = re.compile(
    r"""
    \b(
        Phys\.\s*Rev\.|
        Rev\.\s*[A-Z]|
        J\.\s*Phys\.|
        et\s+al\.?|
        doi|
        arxiv|
        references|
        bibliography|
        vol\.|
        pp\.|
        pages?
    )\b
    """,
    re.X | re.I,
)


# Контекст отношения, например omega_D / E_F.
# Такие выражения не являются самим значением.
RATIO_CONTEXT_RE = re.compile(
    r"""
    (?:
        (?:\\omega|ω|omega)
        \s*_?\s*\{?\s*(?:D|Db)\s*\}?
        \s*/\s*
        (?:E\s*_?\s*F|EF|[A-Za-z])
    )
    |
    (?:
        (?:E\s*_?\s*F|EF|[A-Za-z])
        \s*/\s*
        (?:\\omega|ω|omega)
        \s*_?\s*\{?\s*(?:D|Db)\s*\}?
    )
    """,
    re.X | re.I,
)


def _normalize_debye_text(text: str) -> str:
    # Нормализует варианты записи Debye frequency перед поиском.

    if not text:
        return ""

    text = text.replace("−", "-").replace("–", "-").replace("—", "-")

    text = re.sub(
        r"<sub>\s*(D|Db)\s*</sub>",
        r"_\1",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\\omega\s*_\s*\{\s*(D|Db)\s*\}",
        r"\\omega_{\1}",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\\omega\s*_\s*(D|Db)\b",
        r"\\omega_\1",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"(ω)\s+(D|Db)\b",
        r"\1_\2",
        text,
        flags=re.I,
    )

    return text


def _is_ratio_context(text: str, start: int, end: int) -> bool:
    """
    Проверяет, находится ли маркер Debye frequency внутри отношения.
    """

    local = text[max(0, start - 30): min(len(text), end + 30)]

    if RATIO_CONTEXT_RE.search(local):
        return True

    after = text[end: min(len(text), end + 10)]
    before = text[max(0, start - 10): start]

    if after.lstrip().startswith("/"):
        return True

    if before.rstrip().endswith("/"):
        return True

    return False


def _is_bad_context(text: str, start: int, end: int) -> bool:
    """
    Отбрасывает контексты, где число рядом с Debye marker скорее всего шум.
    """

    local = text[max(0, start - 80): min(len(text), end + 120)]

    if BIBLIOGRAPHY_NOISE_RE.search(local):
        return True

    if _is_ratio_context(text, start, end):
        return True

    return False


def _valid_debye_value(value: float, unit: str | None, explicit_assignment: bool) -> bool:
    """
    Проверяет, похоже ли найденное число на физически осмысленное значение.
    """

    if value <= 0:
        return False

    # Очень большие значения почти всегда оказываются номерами страниц,
    # томов, ссылок или артефактами библиографии.
    if value >= 10000:
        return False

    # Если единицы нет, большое число подозрительно.
    if not unit and value > 1000:
        return False

    # Маленькие числа без единиц часто являются номерами ссылок или формул.
    # Исключение: явное присваивание вида omega_D = 2.
    if not unit and not explicit_assignment and value in {1.0, 2.0, 3.0, 4.0, 5.0}:
        return False

    return True


def _add_value(
    values: list[float],
    seen: set[float],
    raw_value: str,
    unit: str | None,
    explicit_assignment: bool,
) -> None:
    """
    Добавляет значение в результат, если оно валидно и еще не встречалось.
    """

    try:
        value = float(raw_value)
    except ValueError:
        return

    if not _valid_debye_value(value, unit, explicit_assignment):
        return

    if value not in seen:
        seen.add(value)
        values.append(value)


def extract_debye_frequency(text: str) -> list[float]:
    """Извлекает значения Debye frequency из текста статьи.

    Функция ищет только явные контексты Debye frequency / omega_D и возвращает
    список числовых значений без единиц измерения.
    """

    text = _normalize_debye_text(text)

    values: list[float] = []
    seen: set[float] = set()

    for cue in DEBYE_CUE_RE.finditer(text):
        start, end = cue.span()

        if _is_bad_context(text, start, end):
            continue

        cue_text = cue.group(0)
        is_word_cue = bool(re.search(r"Debye\s+frequenc", cue_text, re.I))

        after = text[end: min(len(text), end + 50)]
        before = text[max(0, start - 40): start]

        # 1. omega_D = 400 K / Debye frequency is 80 meV
        m_after = VALUE_AFTER_CUE_RE.match(after)
        if m_after:
            _add_value(
                values=values,
                seen=seen,
                raw_value=m_after.group("value"),
                unit=m_after.group("unit"),
                explicit_assignment=True,
            )
            continue

        # 2. Debye frequency 80 meV
        # Только для словесного обозначения и только при наличии единицы.
        if is_word_cue:
            m_immediate = VALUE_IMMEDIATE_AFTER_WORD_RE.match(after)
            if m_immediate:
                _add_value(
                    values=values,
                    seen=seen,
                    raw_value=m_immediate.group("value"),
                    unit=m_immediate.group("unit"),
                    explicit_assignment=False,
                )
                continue

        # 3. 80 meV Debye frequency
        m_before = VALUE_BEFORE_CUE_RE.search(before)
        if m_before:
            _add_value(
                values=values,
                seen=seen,
                raw_value=m_before.group("value"),
                unit=m_before.group("unit"),
                explicit_assignment=False,
            )

    return values