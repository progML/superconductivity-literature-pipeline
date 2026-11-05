"""Identify and rank chemical formula candidates, normalize formula typography, choose primary materials, and refine the choice using Tc evidence. Rules and aliases are supplied research logic; a heuristic score is not a calibrated probability.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import math
import re

from .formula_postprocess import repair_formula_subscripts, repair_material_with_text_context

# ------------------------ REGEX / BASIC EXTRACTORS ------------------------
TITLE_RE = re.compile(r"<TITLE>(.*?)</TITLE>", re.I | re.S)

TAGS_RE = re.compile(r"<[^>]+>")

# ------------------------ TITLE / ARXIV / METADATA ------------------------
def extract_title(text: str) -> str | None:
    matches = TITLE_RE.findall(text)
    cleaned_parts = []
    for m in matches:
        t = TAGS_RE.sub("", m).strip()
        if t:
            cleaned_parts.append(t)
    if cleaned_parts:
        return " ".join(cleaned_parts)

    # fallback: берем первые строки, похожие на заголовок, до Abstract/Introduction
    lines = [TAGS_RE.sub("", ln).strip() for ln in text.splitlines()[:40]]
    lines = [ln for ln in lines if ln]
    if not lines:
        return None
    stop_words = ("abstract", "introduction", "pacs", "keywords", "arxiv:")
    candidate = []
    for ln in lines:
        lower = ln.lower()
        if lower.startswith(stop_words):
            break
        # Пропускаем строки, похожие на авторов или аффилиации
        if "@" in ln or re.search(r"\b(university|department|institut|laboratory|center|centre|faculty)\b", lower):
            continue
        if len(ln) < 6:
            continue
        candidate.append(ln)
        if len(" ".join(candidate)) > 180:
            break
    title = " ".join(candidate[:4]).strip()
    return title or None

# ------------------------ MATERIAL ------------------------
CHEM_ELEMENTS = {
    "H","He","Li","Be","B","C","N","O","F","Ne",
    "Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy",
    "Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    "Tl","Pb","Bi","Po","At","Rn",
    "Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf",
    "Es","Fm","Md","No","Lr",
    "Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn",
    "Nh","Fl","Mc","Lv","Ts","Og",
}
ELEMENT_PATTERN = "|".join(sorted(CHEM_ELEMENTS, key=len, reverse=True))
ELEMENT_TOKEN_RE = re.compile(ELEMENT_PATTERN)

TAG_RE = re.compile(r"</?(sub|sup)>", re.I)
ROMAN_LIKE_RE = re.compile(r"^(?:[IVX]+)(?:\d+(?:\.\d+)?)?$", re.I)
SYMMETRY_GROUP_RE = re.compile(
    r"""^(?:(?:S(?:U|O|p))|U|O|SL|PSU|PSL|GL)\s*\([^()]{1,20}\)$""",
    re.I,
)
SYMMETRY_GROUP_INLINE_RE = re.compile(
    r"""\b(?:(?:S(?:U|O|p))|U|O|SL|PSU|PSL|GL)\s*\([^()]{1,20}\)""",
    re.I,
)
BAD_SLASH_PREFIX_RE = re.compile(r"^(?:At|at)[A-Za-z0-9<>()\[\].+\-]*\/[A-Za-z0-9<>()\[\].+\-]+$")
BAD_DASH_PAIR_RE = re.compile(r"^[A-Za-z]{1,3}-[A-Za-z]{1,3}$")
BROKEN_TAG_RE = re.compile(r"(?:</(?:sub|sup)>\.|\.<(?:sub|sup)>)", re.I)

TEMP_ARTIFACT_RE = re.compile(r"^(?:At|at)\d+(?:\.\d+)?K$", re.I)
ELEMENT_TEMP_ARTIFACT_RE = re.compile(r"^(?:[A-Z][a-z]?|At|at)\d+(?:\.\d+)?K(?:\d+(?:\.\d+)?K)?$", re.I)
OXIDE_ORDERING_ROMAN_RE = re.compile(r"^O(?:I|V|X)+$", re.I)
DASH_FAMILY_RE = re.compile(r"^(?:[A-Z][a-z]?)(?:-(?:[A-Z][a-z]?)){2,}$")
DASH_SHORT_SEGMENTS_RE = re.compile(r"^(?:[A-Z][a-z]?(?:<sub>[^<]+</sub>)?)(?:-(?:[A-Z][a-z]?(?:<sub>[^<]+</sub>)?)){2,}$", re.I)
ALLOWED_PHASE_PREFIX_RE = re.compile(r"^(?:\d+[HTMR]|[TMO]\d?)-[A-Z]", re.I)
INCOMPLETE_END_RE = re.compile(r"(?:[+-]$|<sub>[^<]*[+-]</sub>$)")
SUBSCRIPT_ZERO_RE = re.compile(r"<sub>0(?:\.0+)?</sub>", re.I)
DASH_LARGE_INDEX_STACK_RE = re.compile(r"(?:<sub>(?:[1-9]\d(?:\.\d+)?)</sub>.*-)|(?:-.*<sub>(?:[1-9]\d(?:\.\d+)?)</sub>)", re.I)


PAREN_ONLY_SPECIES_RE = re.compile(r"^[\(\[](?:[A-Z][a-z]?(?:\s*,\s*[A-Z][a-z]?)+)[\)\]]$")
TRAILING_FOOTNOTE_SUP_RE = re.compile(r"(.*?)<sup>(\d{1,3})</sup>$", re.I)
SHORT_CODE_NUM_RE = re.compile(r"^[A-Z]{2,6}-\d{3,}$")
ACRONYM_PAREN_NUM_RE = re.compile(r"^[A-Z]{2,6}\(\d{1,4}\)$")
TRAILING_ACRONYM_PAREN_RE = re.compile(r"^[A-Z][a-z]?\([A-Z]{1,4}\)$")
STACK_THICKNESS_RE = re.compile(r"^(?:[A-Z][A-Za-z0-9]*\(\d+(?:\.\d+)?\))(?:-(?:[A-Z][A-Za-z0-9]*\(\d+(?:\.\d+)?\)))+$")
SIGNED_PAIR_RE = re.compile(r"^[A-Za-z]\d*(?:\.\d+)?[+-][A-Za-z]\d*(?:\.\d+)?$")
TITLE_CONTEXT_RE = re.compile(r"\b(compound|metal|oxide|film|films|superconductor|superconductivity|trilayer|trilayers|junction|phase|crystal|crystals|layers?|semiconductor|semiconductors)\b", re.I)

BAD_FORMULA_WORDS = {
    "BCS", "DMFT", "DCA", "ME", "VC", "DOS", "EDOS", "PDOS",
    "ARPES", "STM", "NMR", "ESR", "XRD", "XPS", "RIXS",
    "FIG", "TABLE", "EQUATION", "SC", "CDW", "SDW", "AFM", "FM",
    "LDA", "GGA", "QMC", "DFT", "EPI", "DOS", "TCS", "NCS",
    "SU", "SO", "SP", "PSU", "PSL", "SL", "GL",
}
BAD_SINGLE_LETTER_VARS = {"F", "G", "Q", "K", "D", "T", "X", "Y", "Z", "U", "W"}
BAD_THEORY_ELEMENTS = {"U", "V", "F", "G", "Q", "K", "T", "X", "Y", "W"}

MATERIAL_CONTEXT = {
    "system", "compound", "material", "crystal", "film", "sample", "superconductor",
    "phase", "alloy", "ceramic", "powder", "grown", "doped", "stoichiometry",
}
BAD_CONTEXT = {
    "plane", "layer", "surface", "interface", "brillouin", "hamiltonian", "matsubara",
    "self-energy", "green", "propagator", "vertex", "equation", "figure", "table",
}

ALIAS_FORMULAS = {
    "YBCO", "BSCCO", "TBCCO", "HBCCO", "LSCO", "PCCO", "NCCO", "BKBO",
    "LBCO", "PLCCO", "Y124", "Y123", "Bi2212", "Bi2201", "Bi2223", "Hg1201",
    "Hg1212", "Hg1223", "Tl2201", "Tl2212", "La1111", "Sm1111", "Nd1111",
    "FeSe", "FeSe11", "FeTe", "FeTeSe", "NbSe2", "TaS2", "MoS2", "NbN",
}
# Оставляем только короткие алиасы, а не длинные полные формулы
ALIAS_RE = re.compile(
    r"\b(?:YBCO|BSCCO|TBCCO|HBCCO|LSCO|PCCO|NCCO|BKBO|LBCO|PLCCO|"
    r"Y124|Y123|Bi2212|Bi2201|Bi2223|Hg1201|Hg1212|Hg1223|Tl2201|Tl2212|"
    r"La1111|Sm1111|Nd1111)\b"
)

PHASE_PREFIX_RE = re.compile(r"^(?:\d+[HTMR]|[TMO])-", re.I)

UNICODE_SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₍₎", "0123456789+-()")
UNICODE_SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾", "0123456789+-()")


RAW_CANDIDATE_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])
    (
        (?:\d+[HTMR]-)?                               # optional phase prefix: 2H-, 1T-, 3R-
        (?:
            [\(\[]?[A-Z][A-Za-z0-9<>\(\)\[\],.+\-−–/·δxyzn]*   # starts with element-like token
            |
            [\(\[][A-Za-z0-9<>\(\)\[\],.+\-−–/·δxyzn]*[A-Z][A-Za-z0-9<>\(\)\[\],.+\-−–/·δxyzn]*
        )
    )
    (?![a-z])
    """,
    re.X,
)


def strip_tags(s: str) -> str:
    return TAG_RE.sub("", s).replace(" ", "").strip()


def normalize_unicode_formula_chars(text: str) -> str:
    text = text.translate(UNICODE_SUB_MAP).translate(UNICODE_SUP_MAP)
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("⋅", "·").replace("•", "·")
    return text


def normalize_text(text: str) -> str:
    text = normalize_unicode_formula_chars(text)
    text = re.sub(r"<(sub|sup)>\s*(.*?)\s*</\1>", r"<\1>\2</\1>", text)
    text = re.sub(r"([A-Za-z])\s+(<sub>[^<]+</sub>)", r"\1\2", text)
    text = re.sub(r"(</sub>|</sup>)\s+([A-Z])", r"\1\2", text)
    text = re.sub(r"([A-Z][a-z]?)\s+(\d+(?:\.\d+)?)", r"\1\2", text)
    text = re.sub(r"(\d)\s+([A-Z])", r"\1\2", text)
    text = re.sub(r"([0-9])\s*[-]\s*([a-zA-Zδ])", r"\1-\2", text)
    text = re.sub(r"([A-Z][a-z]?)\s+([xyzδ])(?=\b)", r"\1\2", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\[\s+", "[", text)
    text = re.sub(r"\s+\]", "]", text)
    text = re.sub(r"\s*·\s*", "·", text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s+", " ", text)
    return text


def is_symmetry_group_notation(s: str) -> bool:
    plain = strip_tags(s)
    plain = re.sub(r"\s+", "", plain)
    return bool(SYMMETRY_GROUP_RE.fullmatch(plain))


def parse_formula_parts(formula: str):
    s = strip_tags(formula)
    if not s:
        return None
    parts = []
    i = 0
    n = len(s)
    while i < n:
        m = ELEMENT_TOKEN_RE.match(s, i)
        if not m:
            return None
        el = m.group(0)
        i = m.end()
        suffix = ""
        if i < n and s[i] in "([{":
            depth = 1
            j = i + 1
            close = { "(": ")", "[": "]", "{": "}" }[s[i]]
            while j < n and depth > 0:
                if s[j] == s[i]:
                    depth += 1
                elif s[j] == close:
                    depth -= 1
                j += 1
            suffix += s[i:j]
            i = j
        while i < n and (s[i].isdigit() or s[i] in ".xyzXYZδ+-"):
            suffix += s[i]
            i += 1
        parts.append((el, suffix))
        if i < n and s[i] in "·/":
            parts.append((s[i], ""))
            i += 1
    return parts


def numeric_suffix_count(parts) -> int:
    return sum(1 for el, suffix in parts if el not in {"·", "/"} and re.search(r"\d", suffix))


def looks_like_single_material_token(s: str) -> bool:
    plain = strip_tags(s).replace(" ", "")
    if not plain or len(plain) < 3:
        return False
    if is_symmetry_group_notation(plain):
        return False
    if "/" in plain:
        return False
    if BAD_SLASH_PREFIX_RE.fullmatch(plain):
        return False
    if BROKEN_TAG_RE.search(plain):
        return False
    if plain in ALIAS_FORMULAS:
        return True
    parts = parse_formula_parts(plain)
    if not parts:
        return False
    elems = [el for el, _ in parts if el not in {"·", "/"}]
    uniq = set(elems)
    if len(uniq) < 2:
        return False
    if all(el in BAD_THEORY_ELEMENTS for el in uniq):
        return False
    if all(len(el) == 1 for el in uniq):
        if len(uniq) > 2:
            return False
        if numeric_suffix_count(parts) == 0:
            return False
    tokens = tokenise_formula_like(plain)
    if not tokens:
        return False
    if is_borderline_formula(plain, tokens, parts, uniq):
        return False
    return True


def is_valid_heterostructure(expr: str) -> bool:
    plain = strip_tags(expr).replace(" ", "")
    if plain.count("/") != 1:
        return False
    if BAD_SLASH_PREFIX_RE.fullmatch(plain):
        return False
    left, right = plain.split("/")
    if len(left) < 3 or len(right) < 3:
        return False
    return looks_like_single_material_token(left) and looks_like_single_material_token(right)


def tokenise_formula_like(formula: str):
    s = strip_tags(formula)
    if not s:
        return None
    token_re = re.compile(rf"{ELEMENT_PATTERN}|δ|[xyz]|\d+(?:\.\d+)?|[()\[\],/·.+-]")
    pos = 0
    tokens = []
    for m in token_re.finditer(s):
        if m.start() != pos:
            return None
        tok = m.group(0)
        tokens.append(tok)
        pos = m.end()
    if pos != len(s):
        return None
    return tokens


def count_element_tokens(tokens: list[str]) -> int:
    return sum(1 for t in tokens if t in CHEM_ELEMENTS)


def has_parenthetical_doping(tokens: list[str]) -> bool:
    joined = "".join(tokens)
    return bool(re.search(r"\(([A-Z][a-z]?,){1,}[A-Z][a-z]?\)", joined))


def has_stoichiometric_signal(tokens: list[str]) -> bool:
    joined = "".join(tokens)
    if re.search(r"\d", joined):
        return True
    if re.search(r"[xyzδ]", joined):
        return True
    if "·" in joined:
        return True
    if has_parenthetical_doping(tokens):
        return True
    # Разрешаем химию в скобках только если она несет информацию о составе
    if re.search(r"\((?=[^)]*(?:,|\d|[xyzδ]))(?:[A-Z][a-z]?\d*(?:[+-][xyzδ])?|,)+\)", joined):
        return True
    return False


def has_structural_signal(clean: str, tokens: list[str], parts) -> bool:
    if clean in ALIAS_FORMULAS:
        return True
    if "/" in clean and is_valid_heterostructure(clean):
        return True
    if PHASE_PREFIX_RE.match(clean):
        return True
    if has_parenthetical_doping(tokens):
        return True
    if has_stoichiometric_signal(tokens):
        return True
    if clean.count("-") >= 2:
        return True
    if any(re.search(r"\d", suffix) for el, suffix in parts if el not in {"·", "/"}):
        return True
    return False


def is_borderline_formula(clean: str, tokens: list[str], parts, unique_elements: set[str]) -> bool:
    if has_structural_signal(clean, tokens, parts):
        return False
    if clean in ALIAS_FORMULAS:
        return False
    if len(clean) <= 4:
        return True
    if len(unique_elements) == 2:
        return True
    return False


def title_supports_short_formula(title_text: str) -> bool:
    return bool(TITLE_CONTEXT_RE.search(title_text or ""))


def position_score(start: int, text_len: int) -> float:
    return 1.0 - (start / max(1, text_len))


def _collect_formula_candidates(text: str):
    for m in RAW_CANDIDATE_RE.finditer(text):
        yield m.group(1), m.span(1)
    for m in ALIAS_RE.finditer(text):
        yield m.group(0), m.span(0)



# ------------------------ Улучшенный выбор основного материала ------------------------
POLYATOMIC_ION_RE = re.compile(r'^(?:ClO4|NO3|SO4|CO3|PO4|BO3|BF4|PF6)(?:[+-]\d*|<sub>[^<]+</sub>)?$', re.I)
THICKNESS_SINGLE_LAYER_RE = re.compile(r'^[A-Z][A-Za-z0-9]{0,8}\(\d+(?:\.\d+)?\)$')
SUPERCONDUCTIVITY_CONTEXT = {
    'superconduct', 'transition temperature', 'critical temperature', 'tc',
    'pairing', 'energy gap', 'gap', 'cooper', 'condensate'
}
NON_MAIN_MATERIAL_CONTEXT = {
    'substrate', 'barrier', 'buffer', 'capping', 'cap layer', 'dielectric',
    'insulator', 'gate oxide', 'electrode', 'contact', 'interface',
    'junction', 'layer', 'layers', 'plane', 'planes', 'surface'
}


def _material_window(text: str, start: int, end: int, radius: int = 140) -> str:
    return text[max(0, start - radius): min(len(text), end + radius)].lower()


def context_features(text: str, start: int, end: int):
    window = _material_window(text, start, end)
    has_good = any(k in window for k in MATERIAL_CONTEXT) or any(k in window for k in SUPERCONDUCTIVITY_CONTEXT)
    has_bad = any(k in window for k in BAD_CONTEXT) or any(k in window for k in NON_MAIN_MATERIAL_CONTEXT)
    return has_good, has_bad


def is_incomplete_formula_fragment(formula: str) -> bool:
    clean = formula.strip()
    compact = strip_tags(clean)
    if compact in ALIAS_FORMULAS:
        return False
    if '/' in compact or '·' in compact:
        return False
    parts = parse_formula_parts(clean)
    if not parts:
        return False
    elems = [(el, suffix) for el, suffix in parts if el not in {'·', '/'}]
    if len(elems) < 3:
        return False
    # Числа в скобках чаще обозначают толщину/слой устройства, а не химический состав
    if any(re.fullmatch(r'\(\d+(?:\.\d+)?\)', suffix) for _, suffix in elems):
        return True
    # Обрезанные oxide/cuprate-фрагменты часто заканчиваются после электроположительного блока и содержат переменные
    if re.search(r'[xyzδ]', compact):
        terminal = elems[-1][0]
        if terminal in {'Y', 'La', 'Nd', 'Pr', 'Sm', 'Eu', 'Gd', 'Ca', 'Sr', 'Ba', 'K', 'Na', 'Mg'}:
            return True
    return False


def looks_like_short_title_formula(formula: str, title_text: str) -> bool:
    clean = strip_tags(formula)
    if not clean or len(clean) < 2 or len(clean) > 12:
        return False
    if clean in ALIAS_FORMULAS:
        return True
    if any(ch in clean for ch in '<>'):
        return False
    if is_symmetry_group_notation(clean):
        return False
    if clean in BAD_FORMULA_WORDS:
        return False
    if SHORT_CODE_NUM_RE.fullmatch(clean) or ACRONYM_PAREN_NUM_RE.fullmatch(clean):
        return False
    if PAREN_ONLY_SPECIES_RE.fullmatch(clean):
        return False
    if not title_supports_short_formula(title_text):
        return False
    parts = parse_formula_parts(clean)
    if not parts:
        return False
    elems = [el for el, _ in parts if el not in {'·','/'}]
    uniq = set(elems)
    if len(uniq) < 2:
        return False
    if all(el in BAD_THEORY_ELEMENTS for el in uniq):
        return False
    if len(uniq) == 2 and not re.search(r'\d|[xyzδ]', clean):
        return False
    return True


def extract_title_materials(title_text: str) -> list[str]:
    if not title_text:
        return []
    title_norm = normalize_text(title_text)
    mats = []
    seen = set()

    def _add_candidate(raw_formula: str):
        formula = canonicalize_formula(raw_formula)
        ok = looks_like_real_formula(formula) or looks_like_short_title_formula(formula, title_text)
        if ok and formula not in seen:
            seen.add(formula)
            mats.append(formula)

    for raw_formula, _span in _collect_formula_candidates(title_norm):
        _add_candidate(raw_formula)

    return mats

ACRONYM_ONLY_RE = re.compile(r'^[A-Z]{2,6}$')

def _is_weak_alloy_like_binary(formula: str) -> bool:
    plain = strip_tags(formula)
    if plain in KNOWN_VALID_FORMULAS or plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
        return False
    parts = _formula_parts_safe(formula)
    elems = [(el, suffix) for el, suffix in parts if el not in {'·', '/'}]
    uniq = {el for el, _ in elems}
    if len(uniq) != 2:
        return False
    if not all(len(el) == 1 for el in uniq):
        return False
    if not _has_decimal_stoich(formula):
        return False
    # Слабые OCR  срабатывания вроде B0.8V
    if any(re.search(r'\d+\.\d+', suffix) for _, suffix in elems):
        return True
    return False

def looks_like_real_formula(formula: str) -> bool:
    """
    Проверяет, похожа ли строка на реальную химическую формулу материала.
    """

    plain = _plain(formula)

    # Сначала пропускаем заранее известные корректные формулы и алиасы
    # Это соответствует верхнему слою старой цепочки проверок
    if plain in KNOWN_VALID_FORMULAS or plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
        return True

    # Финальные быстрые фильтры для коротких ложных кандидатов
    if ACRONYM_ONLY_RE.fullmatch(plain):
        return False
    if _is_weak_alloy_like_binary(formula):
        return False

    # Дополнительные фильтры артефактов
    if STARTS_WITH_DIGIT_RE.search(plain):
        return False
    if LEADING_JUNK_RE.search(plain):
        return False
    if ROMAN_PREFIX_RE.search(plain):
        return False
    if COMMA_IN_SUBSCRIPT_RE.search(formula):
        return False
    if BAD_DOT_MIX_RE.fullmatch(plain):
        return False
    if BAD_LOWERCASE_SUBSCRIPT_RE.search(formula):
        return False
    if SIMPLE_OXYDE_FRAGMENT_RE.fullmatch(plain):
        return False
    if UNLIKELY_NUMERIC_SHORT_RE.fullmatch(plain) and plain not in KNOWN_SC_ALIASES:
        return False
    if plain.startswith("CuO") and re.fullmatch(r"CuO\d{2,}", plain):
        return False
    if plain.startswith("Cu-O"):
        return False

    # Ниже идет базовая большая проверка формулы.
    clean = strip_tags(formula)
    if not clean:
        return False

    if formula.count("<sub>") != formula.count("</sub>"):
        return False
    if formula.count("<sup>") != formula.count("</sup>"):
        return False

    if is_symmetry_group_notation(clean):
        return False
    if SYMMETRY_GROUP_INLINE_RE.search(clean):
        return False
    if BAD_SLASH_PREFIX_RE.fullmatch(clean):
        return False
    if BROKEN_TAG_RE.search(clean):
        return False
    if "<sup>" in formula or "</sup>" in formula:
        return False

    compact = re.sub(r"\s+", "", clean)

    if INCOMPLETE_END_RE.search(formula):
        return False
    if SUBSCRIPT_ZERO_RE.search(formula):
        return False
    if POLYATOMIC_ION_RE.fullmatch(compact):
        return False
    if THICKNESS_SINGLE_LAYER_RE.fullmatch(compact):
        return False

    if TEMP_ARTIFACT_RE.fullmatch(compact):
        return False
    if ELEMENT_TEMP_ARTIFACT_RE.fullmatch(compact):
        return False
    if OXIDE_ORDERING_ROMAN_RE.fullmatch(compact):
        return False
    if SHORT_CODE_NUM_RE.fullmatch(compact):
        return False
    if ACRONYM_PAREN_NUM_RE.fullmatch(compact):
        return False
    if TRAILING_ACRONYM_PAREN_RE.fullmatch(compact):
        return False
    if STACK_THICKNESS_RE.fullmatch(compact):
        return False

    if DASH_LARGE_INDEX_STACK_RE.search(formula) and "-" in compact and not ALLOWED_PHASE_PREFIX_RE.match(compact):
        return False

    if PAREN_ONLY_SPECIES_RE.fullmatch(compact):
        return False
    if SIGNED_PAIR_RE.fullmatch(compact):
        return False

    if "." in clean and "·" not in clean and not re.search(r"\d\.\d", clean):
        return False

    if "+" in compact and not re.search(r"[xyzδ]", compact):
        if SIGNED_PAIR_RE.fullmatch(compact):
            return False

    if "-" in compact:
        if DASH_FAMILY_RE.fullmatch(compact) and not ALLOWED_PHASE_PREFIX_RE.match(compact):
            return False
        if DASH_SHORT_SEGMENTS_RE.fullmatch(formula) and not ALLOWED_PHASE_PREFIX_RE.match(compact):
            return False
        if not PHASE_PREFIX_RE.match(compact) and BAD_DASH_PAIR_RE.fullmatch(compact):
            return False

    if clean in ALIAS_FORMULAS:
        return True

    upper_clean = clean.upper()

    if upper_clean in BAD_FORMULA_WORDS:
        return False
    if ROMAN_LIKE_RE.fullmatch(clean):
        return False
    if "=" in clean or ("," in clean and "(" not in clean):
        return False
    if re.search(r"\b(FIG|TABLE|EQUATION|APPENDIX|SECTION)\b", clean, re.I):
        return False
    if re.search(r"(?:[A-Z]\.\s*){2,}", clean):
        return False
    if clean.count("(") != clean.count(")"):
        return False
    if clean.count("[") != clean.count("]"):
        return False
    if len(clean) > 80:
        return False

    if "/" in clean:
        return is_valid_heterostructure(clean)

    phase_free = PHASE_PREFIX_RE.sub("", clean)
    tokens = tokenise_formula_like(phase_free)

    if not tokens:
        return False

    elem_count = count_element_tokens(tokens)
    unique_elements = {t for t in tokens if t in CHEM_ELEMENTS}

    if elem_count < 2 or len(unique_elements) < 2:
        return False

    joined = "".join(tokens)
    parts = parse_formula_parts(phase_free)

    if not parts and not has_parenthetical_doping(tokens):
        return False
    if not parts:
        parts = []

    if unique_elements and all(el in BAD_SINGLE_LETTER_VARS for el in unique_elements):
        return False
    if unique_elements and all(el in BAD_THEORY_ELEMENTS for el in unique_elements):
        return False

    if re.fullmatch(r"[A-Z]{2,6}", clean) and clean not in ALIAS_FORMULAS:
        return False

    has_two_letter = any(len(el) == 2 for el in unique_elements)
    numeric_count = numeric_suffix_count(parts)

    large_numeric_suffix = False
    for el, suffix in parts:
        if el in {"·", "/"}:
            continue

        for num in re.findall(r"\d+(?:\.\d+)?", suffix):
            try:
                if float(num) >= 100:
                    large_numeric_suffix = True
            except ValueError:
                pass

    if large_numeric_suffix and clean not in ALIAS_FORMULAS:
        return False

    if not has_stoichiometric_signal(tokens):
        if all(len(el) == 1 for el in unique_elements):
            return False
        if not has_two_letter:
            return False

    if all(len(el) == 1 for el in unique_elements):
        if len(unique_elements) > 2:
            return False
        if numeric_count == 0:
            return False

    if not has_two_letter and len([el for el, _ in parts if el not in {"·", "/"}]) >= 4 and numeric_count <= 1:
        return False

    if re.search(r"[a-z]{3,}", joined):
        return False

    if re.fullmatch(r"[A-Z][A-Z](?:\d+(?:\.\d+)?)?", clean):
        return False

    if re.fullmatch(r"(?:Γ|Δ|Λ|Ω|K|M|X|R)(?:[+-]?\d+)?", clean):
        return False

    if is_borderline_formula(clean, tokens, parts, unique_elements):
        return False
    if is_incomplete_formula_fragment(clean):
        return False

    return True


def expand_formula(text: str, start: int, end: int) -> str:
    left = start
    right = end
    allowed = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789<>()[]/·.+-−–δxyz,')
    while left > 0 and text[left - 1] in allowed:
        left -= 1
    while right < len(text) and text[right] in allowed:
        right += 1
    s = text[left:right]
    s = s.strip(' \n\t.,;:')
    s = re.sub(r'^[,;:/]+', '', s)
    s = re.sub(r'[,;:/]+$', '', s)
    return s


_prev_looks_like_real_formula = looks_like_real_formula


# ------------------------ Дополнительные фильтры ложных материалов ------------------------
# Усиливаем отсечение ложных кандидатов и смещаем выбор к изучаемому сверхпроводнику
STARTS_WITH_DIGIT_RE = re.compile(r'^\d')
LEADING_JUNK_RE = re.compile(r'^(?:0\(|IN[A-Z]|At[A-Z]|at[A-Z]|IV(?:<sub>|\d)|VI(?:<sub>|\d)|VII(?:<sub>|\d)|VIII(?:<sub>|\d))')
COMMA_IN_SUBSCRIPT_RE = re.compile(r'<sub>[^<]*,[^<]*</sub>', re.I)
BAD_DOT_MIX_RE = re.compile(r'^[A-Z](?:<sub>[^<]+</sub>|\d+)?·[A-Z][a-z]?$', re.I)
BAD_LOWERCASE_SUBSCRIPT_RE = re.compile(r'<sub>(?![0-9+\-xyzδ.]+</sub>)[a-wA-W][^<]*</sub>')
SIMPLE_OXYDE_FRAGMENT_RE = re.compile(r'^(?:CuO\d{2,}|Cu-O\d+|NdCeCuO|InMgIrB|NMc\d+)$', re.I)
ROMAN_PREFIX_RE = re.compile(r'^(?:IV|VI|VII|VIII|IX|XI|XII)(?:<sub>\d+</sub>|\d+)?[A-Z]')
UNLIKELY_NUMERIC_SHORT_RE = re.compile(r'^(?:[A-Z][a-z]?){1,2}(?:<sub>\d{2,}</sub>|\d{2,})$')
NON_SC_CONTEXT = {
    'substrate', 'barrier', 'buffer', 'capping', 'cap layer', 'dielectric', 'insulator',
    'gate oxide', 'electrode', 'contact', 'interface', 'junction', 'ferromagnet',
    'manganite', 'normal metal', 'counterelectrode', 'underlayer', 'overlayer', 'template'
}
SC_CONTEXT_STRONG = {
    'superconduct', 'critical temperature', 'transition temperature', 'tc',
    'superconductor', 'superconducting', 'energy gap', 'pairing', 'order parameter'
}
KNOWN_SC_ALIASES = ALIAS_FORMULAS | {'123', '2212', '2201', '2223'}

def _plain(s: str) -> str:
    return strip_tags(s).replace(' ', '')

def _window_counts(text: str, start: int, end: int, radius: int = 180):
    window = text[max(0, start-radius):min(len(text), end+radius)].lower()
    sc = sum(1 for k in SC_CONTEXT_STRONG if k in window)
    non = sum(1 for k in NON_SC_CONTEXT if k in window)
    return window, sc, non

# Ранжирование кандидата чем выше score тем вероятнее что это основной материал статьи
def score_formula(
    formula: str,
    matches,
    text: str,
    *,
    in_title: bool = False,
    title_hits: int = 0,
) -> float:
    """Считает итоговый рейтинг кандидата материала

    Оценка учитывает:
    - положение упоминания в статье
    - наличие хорошего или плохого контекста рядом с формулой
    - близость к сверхпроводящим терминам
    - наличие индексов, переменных x/y/δ и чисел
    - дополнительные штрафы для acronym- и слабых бинарных alloy- кандидатов
    """

    total_score = 0.0
    plain = _plain(formula)

    for start, end in matches:
        score = 0.0

        # Чем раньше материал встречается в статье, тем выше его вес
        pos = position_score(start, len(text))
        score += 1.0 * pos

        # Локальный контекст вокруг кандидата
        window, sc, non = _window_counts(text, start, end)
        has_good, has_bad = context_features(text, start, end)

        if has_good:
            score += 2.2
        if has_bad:
            score -= 1.4

        # Усиливаем кандидатов рядом со сверхпроводящим контекстом
        # и ослабляем кандидатов рядом с неосновными материалами
        score += 2.0 * sc
        score -= 1.5 * non

        # Формулы с индексами, переменными состава и числами обычно надежнее
        if re.search(r"[xyzδ]|<sub>", formula):
            score += 0.8
        if re.search(r"\d", plain):
            score += 0.6

        # Известные алиасы слегка усиливаем
        if formula in ALIAS_FORMULAS:
            score += 0.3

        # Слоистые материалы без сверхпроводящего контекста часто всплывают
        # как фоновые или сравнительные объекты
        if plain in {"NbSe2", "TaSe2", "TaS2", "MoS2"} and sc == 0:
            score -= 1.5

        total_score += score

    # Бонус за повторяемость кандидата
    total_score += 0.8 * math.log(1 + len(matches))

    # Отдельный бонус, если кандидат найден в заголовке
    if in_title:
        total_score += 3.0 + 0.5 * title_hits

    # Финальные штрафы из бывшего слоя
    if ACRONYM_ONLY_RE.fullmatch(plain):
        total_score -= 6.0

    if _is_weak_alloy_like_binary(formula):
        # Слабые бинарные alloy- кандидаты допускаются только при
        # действительно сильном локальном сверхпроводящем контексте
        sc_hits = 0

        for start, end in matches:
            window = _material_window(text, start, end)
            sc_hits += sum(1 for k in SC_CONTEXT_STRONG if k in window)

        if sc_hits < 2:
            total_score -= 4.0

    return total_score


# ---------------------- Расширение recall для известных материалов ------------------------
# Возвращаем валидные материалы, сохраняя сильные фильтры ложных срабатываний
KNOWN_VALID_FORMULAS = {
    'Sr2RuO4', 'CeCu2Si2', '2H-TaSe2', 'NbSe2', '2H-NbSe2', 'TaSe2',
    'CeCoIn5', 'PrOs4Sb12', 'UGe2', 'V3Si', 'MgB2', 'YNi2B2C', 'HoNi2B2C',
    'CaC6', 'NbN', 'PuRhGa5', 'Ir2Ga9', 'MgCNi3', 'YBa2Cu3O7-x', 'YBa2Cu3O6+x',
    'YBa2Cu3Ox', 'YBa2Cu4O8', 'Bi2Sr2CaCu2O8+δ', 'Bi2Sr2CaCu2O8', 'Bi2212',
    'La2-xSrxCuO4', 'Pr2-xCexCuO4', 'Nd2-xCexCuO4', 'PLCCO', 'PCCO', 'NCCO',
    'LSCO', 'YBCO', 'BSCCO', 'Y123', '123'
}
TRAILING_UNIT_LETTER_RE = re.compile(r'^(.*?)([KC])$')


def normalize_formula_indices(s: str) -> str:
    plain = strip_tags(s)
    if plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
        return plain
    # Не превращаем алиасы вроде Y123 в Y<sub>123</sub>
    if re.fullmatch(r'(?:Y123|Y124|Bi2212|Bi2201|Bi2223|Hg1201|Hg1212|Hg1223|Tl2201|Tl2212|La1111|Sm1111|Nd1111)', plain):
        return plain
    s = re.sub(r'([A-Z][a-z]?)(\d+(?:\.\d+)?)', r'\1<sub>\2</sub>', s)
    s = re.sub(r'([A-Z][a-z]?)([xyzδ])(?![a-z])', r'\1<sub>\2</sub>', s)
    s = re.sub(r'<sub>(\d+(?:\.\d+)?)</sub>([+-]δ)', r'<sub>\1\2</sub>', s)
    s = re.sub(r'([0-9])([+-][xyzδ])', r'\1\2', s)
    return s


def _strip_trailing_unit_letter_if_noise(s: str) -> str:
    m = TRAILING_UNIT_LETTER_RE.fullmatch(s)
    if not m:
        return s
    base, letter = m.groups()
    if letter not in {'K', 'C'}:
        return s
    # Может это OCR-шум или прилипшая единица температуры, а не часть химии
    if re.search(r'(?:\d|</sub>)$', base):
        base_plain = strip_tags(base)
        parts = parse_formula_parts(base) or []
        elems = [el for el, _ in parts if el not in {'·', '/'}]
        if len(elems) >= 3:
            base_ok = _prev_looks_like_real_formula(base) or base_plain in KNOWN_VALID_FORMULAS or base_plain in ALIAS_FORMULAS
            if base_ok:
                return base
    return s


def _balance_formula_tags(s: str) -> str:
    if s.count('<sub>') > s.count('</sub>'):
        s += '</sub>' * (s.count('<sub>') - s.count('</sub>'))
    if s.count('<sup>') > s.count('</sup>'):
        s += '</sup>' * (s.count('<sup>') - s.count('</sup>'))
    return s


def _restore_known_formula_tails(s: str) -> str:
    plain = strip_tags(s)
    if plain in {'YNi2B2', 'HoNi2B2'}:
        return s + 'C'
    if plain == 'CeCu2Si':
        return s + '<sub>2</sub>' if '</sub>' in s else s + '2'
    if plain == 'MgCNi':
        return s + '<sub>3</sub>' if '</sub>' in s else s + '3'
    return s

# Приводит найденный фрагмент к единому виду HTML-индексы, исправление хвостов и известных OCR-ошибок
def canonicalize_formula(raw: str) -> str:
    s = raw.strip().strip('.,;:')
    plain0 = strip_tags(s)
    if plain0 in KNOWN_SC_ALIASES or plain0 in ALIAS_FORMULAS:
        return plain0
    s = normalize_formula_indices(s)
    s = repair_formula_subscripts(s)
    s = re.sub(r'\s+', '', s)
    s = s.replace('[', '(').replace(']', ')')
    s = re.sub(r'(?i)^IN(?=La<sub>2</sub>-xSr<sub>x</sub>CuO<sub>4</sub>$)', '', s)
    s = re.sub(r'(?i)^IN(?=La2-xSrxCuO4$)', '', s)
    s = re.sub(r'O<sub>(\d+)</sub>([+-][xyδ])$', r'O<sub>\1\2</sub>', s)
    s = re.sub(r'O<sub>(\d+)</sub>δ$', r'O<sub>\1+δ</sub>', s)
    s = re.sub(r'([A-Z][a-z]?)([xyδ])(?![a-z])', r'\1<sub>\2</sub>', s)
    while True:
        m = TRAILING_FOOTNOTE_SUP_RE.fullmatch(s)
        if not m:
            break
        s = m.group(1)
    s = re.sub(r'[+-]$', '', s)
    s = _strip_trailing_unit_letter_if_noise(s)
    s = _balance_formula_tags(s)
    s = _restore_known_formula_tails(s)
    s = repair_formula_subscripts(s)
    plain = strip_tags(s)
    if plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
        return plain
    return s


def is_non_main_material_context(formula: str, text: str, start: int, end: int) -> bool:
    window = _material_window(text, start, end)
    plain = strip_tags(formula)
    if plain in KNOWN_VALID_FORMULAS or plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
        return False
    if plain == 'CuO2' and re.search(r'\b(plane|planes|site|sites|layer|layers)\b', window):
        return True
    if plain in {'La0.7Ca0.3MnO3', 'La<sub>0.7</sub>Ca<sub>0.3</sub>MnO<sub>3</sub>', 'TiO1.0', 'TiO<sub>1.0</sub>', 'B14I', 'NbSe2'}:
        if not any(k in window for k in SUPERCONDUCTIVITY_CONTEXT):
            return True
    if any(k in window for k in NON_MAIN_MATERIAL_CONTEXT) and not any(k in window for k in SUPERCONDUCTIVITY_CONTEXT):
        return True
    return False


KNOWN_EARLY_ALIAS_PATTERNS = [
    (re.compile(r'\bBi[- ]?2212\b', re.I), 'Bi2212'),
    (re.compile(r'\bY123\b', re.I), 'Y123'),
    (re.compile(r'\bYBCO\b', re.I), 'YBCO'),
    (re.compile(r'\bBSCCO\b', re.I), 'BSCCO'),
    (re.compile(r'\bLSCO\b', re.I), 'LSCO'),
    (re.compile(r'\bNCCO\b', re.I), 'NCCO'),
    (re.compile(r'\bPCCO\b', re.I), 'PCCO'),
    (re.compile(r'\bPLCCO\b', re.I), 'PLCCO'),
    (re.compile(r'\bCeCoIn\s*5\b', re.I), 'CeCoIn<sub>5</sub>'),
    (re.compile(r'\bMgB\s*2\b', re.I), 'MgB<sub>2</sub>'),
    (re.compile(r'\bYNi\s*2\s*B\s*2\s*C\b', re.I), 'YNi<sub>2</sub>B<sub>2</sub>C'),
    (re.compile(r'\bHoNi\s*2\s*B\s*2\s*C\b', re.I), 'HoNi<sub>2</sub>B<sub>2</sub>C'),
    (re.compile(r'\bPrOs\s*4\s*Sb\s*12\b', re.I), 'PrOs<sub>4</sub>Sb<sub>12</sub>'),
    (re.compile(r'\bPrOs\s*4\s*As\s*12\b', re.I), 'PrOs<sub>4</sub>As<sub>12</sub>'),
    (re.compile(r'\bMgCNi\s*3\b', re.I), 'MgCNi<sub>3</sub>'),
    (re.compile(r'\bV\s*3\s*Si\b', re.I), 'V<sub>3</sub>Si'),
    (re.compile(r'\bCaC\s*6\b', re.I), 'CaC<sub>6</sub>'),
    (re.compile(r'\bInO\s*x\b', re.I), 'InO<sub>x</sub>'),
    (re.compile(r'\bNbSe\s*2\b', re.I), 'NbSe2'),
    (re.compile(r'\b2H[- ]?NbSe\s*2\b', re.I), '2H-NbSe<sub>2</sub>'),
    (re.compile(r'\b2H[- ]?TaSe\s*2\b', re.I), '2H-TaSe<sub>2</sub>'),
    (re.compile(r'\bPuRhGa\s*5\b', re.I), 'PuRhGa<sub>5</sub>'),
    (re.compile(r'\bLi\s*2\s*Pt\s*3\s*B\b', re.I), 'Li<sub>2</sub>Pt<sub>3</sub>B'),
    (re.compile(r'\bCePt\s*3\s*Si\b', re.I), 'CePt<sub>3</sub>Si'),
    (re.compile(r'\bLa\s*0\.?7\s*Ca\s*0\.?3\s*MnO\s*3\b', re.I), 'La<sub>0.7</sub>Ca<sub>0.3</sub>MnO<sub>3</sub>'),
    (re.compile(r'\bNa\s*[x0-9\.]+\s*CoO\s*2\b', re.I), 'Na<sub>x</sub>CoO<sub>2</sub>'),
]

KNOWN_EARLY_FORMULA_SNIPPETS = [
    ('Bi<sub>2</sub>Sr<sub>2</sub>CaCu<sub>2</sub>O<sub>8', 'Bi<sub>2</sub>Sr<sub>2</sub>CaCu<sub>2</sub>O<sub>8+δ</sub>'),
    ('Pb-Bi<sub>2</sub>Sr<sub>2</sub>CuO<sub>6+x</sub>', 'Pb-Bi<sub>2</sub>Sr<sub>2</sub>CuO<sub>6+x</sub>'),
    ('YBa<sub>2</sub>Cu<sub>3</sub>O<sub>6+x</sub>', 'YBa<sub>2</sub>Cu<sub>3</sub>O<sub>6+x</sub>'),
    ('YBa<sub>2</sub>Cu<sub>3</sub>O<sub>7-y</sub>', 'YBa<sub>2</sub>Cu<sub>3</sub>O<sub>7-y</sub>'),
    ('Nd<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4', 'Nd<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4</sub>'),
    ('Pr<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4', 'Pr<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4</sub>'),
    ('Ba<sub>2</sub>Ca<sub>3</sub>Cu<sub>4</sub>O<sub>8</sub>F<sub>2</sub>', 'Ba<sub>2</sub>Ca<sub>3</sub>Cu<sub>4</sub>O<sub>8</sub>F<sub>2</sub>'),
    ('Y<sub>2</sub>Pd<sub>1-x</sub>Pt<sub>x</sub>Ge<sub>3</sub>', 'Y<sub>2</sub>Pd<sub>1-x</sub>Pt<sub>x</sub>Ge<sub>3</sub>'),
]

# Основной шаг, он собирает формулы-кандидаты, канонизирует их, фильтрует шум и ранжирует
def extract_materials(text: str, with_counts: bool = True, main_only: bool = False):
    raw_text = re.sub(r'</?TITLE>', '', text)
    text = normalize_text(raw_text)

    material_matches: dict[str, list[tuple[int, int]]] = {}

    for raw_formula, (start, end) in _collect_formula_candidates(text):
        formula = canonicalize_formula(expand_formula(text, start, end))
        formula = repair_material_with_text_context(formula, text, start, end)
        if not formula or not looks_like_real_formula(formula):
            continue

        plain = strip_tags(formula)
        has_good, has_bad = context_features(text, start, end)
        early_text = start < 4200
        strong_known = plain in KNOWN_VALID_FORMULAS or plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS

        if is_non_main_material_context(formula, text, start, end) and not strong_known:
            continue

        if formula in ALIAS_FORMULAS and not has_good and start > 6500:
            continue

        phase_free = PHASE_PREFIX_RE.sub('', formula)
        tokens = tokenise_formula_like(phase_free) or []
        parts = parse_formula_parts(phase_free) or []
        unique_elements = {t for t in tokens if t in CHEM_ELEMENTS}
        has_digit = bool(re.search(r'\d', plain))
        has_var_only = bool(re.search(r'[xyzδ]', plain)) and not has_digit

        if not strong_known:
            if unique_elements and is_borderline_formula(formula, tokens, parts, unique_elements) and not has_good and not early_text:
                continue
            if has_var_only and not has_good and not early_text:
                continue
            if formula.count('-') >= 2 and not has_good and not PHASE_PREFIX_RE.match(formula) and not early_text:
                continue
            if has_bad and not has_good and formula not in ALIAS_FORMULAS and not PHASE_PREFIX_RE.match(formula) and not early_text:
                continue

        material_matches.setdefault(formula, []).append((start, end))

    if not material_matches:
        fallback = _scan_known_early_material(raw_text, text)
        if fallback:
            return {fallback: 1} if with_counts else [fallback]
        return {} if with_counts else []

    scores = {}
    for formula, matches in material_matches.items():
        plain = strip_tags(formula)
        s = score_formula(formula, matches, text, in_title=False, title_hits=0)
        first_pos = min(st for st, _ in matches)
        if first_pos < 2500:
            s += 1.4
        elif first_pos < 5000:
            s += 0.7
        window = _material_window(text, matches[0][0], matches[0][1])
        if any(k in window for k in SUPERCONDUCTIVITY_CONTEXT):
            s += 1.0
        if plain in KNOWN_VALID_FORMULAS or plain in KNOWN_SC_ALIASES or plain in ALIAS_FORMULAS:
            s += 1.2
        if PHASE_PREFIX_RE.match(formula):
            s += 0.4
        scores[formula] = s

    sorted_items = sorted(scores.items(), key=lambda x: (-x[1], -len(material_matches[x[0]]), x[0]))

    if main_only:
        main_material = sorted_items[0][0]
        early_fallback = _scan_known_early_material(raw_text, text)
        if early_fallback and early_fallback in material_matches:
            early_pos = min(st for st, _ in material_matches[early_fallback])
            if early_pos < 4500 and scores.get(early_fallback, -1e9) >= scores.get(main_material, -1e9) - 1.25:
                main_material = early_fallback
        return {main_material: len(material_matches[main_material])} if with_counts else [main_material]

    if with_counts:
        return {formula: len(material_matches[formula]) for formula, _ in sorted_items}
    return [formula for formula, _ in sorted_items]


# ------------------------ Определение статуса материала ------------------------
_GENERIC_MATERIALLESS_RE = re.compile(
    r"\b(?:type[-\s]?ii\s+superconductors?|superconducting\s+strip|superconducting\s+strips|thin\s+films?|junctions?|"
    r"hubbard\s+model|holstein\s+model|spin[-\s]?fermion\s+model|theory|mechanism|phase\s+diagram|pseudogap|"
    r"heavy[-\s]?fermion\s+metals?|generic\s+properties|pairing\s+mechanism|vortex\s+dynamics|review)\b",
    re.I,
)

_FAMILY_PATTERNS = [
    (re.compile(r"\belectron[-\s]?doped\s+cuprates?\b", re.I), "electron-doped cuprates"),
    (re.compile(r"\bhole[-\s]?doped\s+cuprates?\b", re.I), "hole-doped cuprates"),
    (re.compile(r"\bhigh[-\s]?T(?:emperature)?\s+cuprates?\b|\bhigh[-\s]?temperature\s+superconductors?\b", re.I), "high-Tc cuprates"),
    (re.compile(r"\bA2-xCexCuO4\b|\bA\s*=\s*La,?\s*Nd,?\s*Pr,?\s*Sm,?\s*Eu\b", re.I), "A2-xCexCuO4 family"),
    (re.compile(r"\bYBCO\s+family\b|\bY[- ]?Ba[- ]?Cu[- ]?O\b", re.I), "YBCO family"),
]

_STRONG_MULTI_CUES_RE = re.compile(r"\b(?:comparison\s+of|compared\s+with|versus|vs\.?|between)\b", re.I)

_ALIAS_TO_CANONICAL = {
    'YBCO': 'YBCO', 'Y123': 'YBCO',
    'BSCCO': 'Bi2212', 'Bi2212': 'Bi2212',
    'LSCO': 'LSCO',
    'PCCO': 'PCCO', 'PLCCO': 'PLCCO', 'NCCO': 'NCCO',
    'NbSe2': 'NbSe2', '2H-NbSe2': 'NbSe2',
    'TaSe2': 'TaSe2', '2H-TaSe2': 'TaSe2',
}

_CANONICAL_FULL_RE = [
    (re.compile(r'Bi(?:<sub>2</sub>)?Sr(?:<sub>2</sub>)?CaCu(?:<sub>2</sub>)?O(?:<sub>8(?:[+\-]δ)?</sub>)?', re.I), 'Bi2212'),
    (re.compile(r'YBa(?:<sub>2</sub>)?Cu(?:<sub>3</sub>)?O(?:<sub>6(?:\.[0-9]+)?[+\-]?[xyδ]?</sub>|<sub>7(?:[+\-]δ|[+\-]x)?</sub>|x)', re.I), 'YBCO'),
    (re.compile(r'La(?:<sub>2</sub>)?-xSr(?:<sub>x</sub>)?CuO(?:<sub>4</sub>)?', re.I), 'LSCO'),
    (re.compile(r'Pr(?:<sub>2</sub>)?-xCe(?:<sub>x</sub>)?CuO(?:<sub>4(?:[+\-]δ)?</sub>)?', re.I), 'PCCO'),
    (re.compile(r'Nd(?:<sub>2</sub>)?-xCe(?:<sub>x</sub>)?CuO(?:<sub>4(?:[+\-]δ)?</sub>)?', re.I), 'NCCO'),
    (re.compile(r'Pr(?:<sub>0\.88</sub>)?LaCe(?:<sub>0\.12</sub>)?CuO(?:<sub>4</sub>)?', re.I), 'PLCCO'),
]

def _plain_search_haystack(text: str) -> str:
    return strip_tags(normalize_text(text)).replace(' ', '')


def _material_first_pos(material: str, haystack_plain: str) -> int:
    needle = strip_tags(material).replace(' ', '')
    if not needle:
        return 10**9
    m = re.search(re.escape(needle), haystack_plain, re.I)
    return m.start() if m else 10**9


def _is_family_label(material: str) -> bool:
    m = (material or '').lower()
    return 'cuprate' in m or 'superconductor' in m or 'family' in m


def _is_specific_material(material: str) -> bool:
    if not material or _is_family_label(material):
        return False
    plain = strip_tags(material)
    if plain in ALIAS_FORMULAS:
        return True
    return bool(re.search(r'<sub>|\d|[xyzδ]', material))


def _strong_specific_materials(materials: list[str], haystack_plain: str, max_pos: int = 4500) -> list[str]:
    mats = []
    for m in _dedupe_ranked_materials(materials):
        if not _is_specific_material(m):
            continue
        if _material_first_pos(m, haystack_plain) < max_pos:
            mats.append(m)
    return mats


def _title_generic_only(title_text: str) -> bool:
    title_plain = strip_tags(normalize_text(title_text or ''))
    if not title_plain:
        return False
    return bool(_GENERIC_MATERIALLESS_RE.search(title_plain))


def detect_material_family_label(text: str) -> str | None:
    early = text[:7000]
    for pat, label in _FAMILY_PATTERNS:
        if pat.search(early):
            return label
    return None


# ------------------------ Финальные правила выбора основного материала ------------------------
# Предпочитаем ранние упоминания сверхпроводящего материала,
# схлопываем алиасы и избегаем семейства, если доступен конкретный материал

_EXTRA_KNOWN_EARLY_PATTERNS = [
    (re.compile(r'\bBi\s*2212\b', re.I), 'Bi2212'),
    (re.compile(r'\bBSCCO\b', re.I), 'BSCCO'),
    (re.compile(r'\bHoBa\s*2\s*Cu\s*3\s*O\s*7(?:\+δ)?\b', re.I), 'HoBa<sub>2</sub>Cu<sub>3</sub>O<sub>7+δ</sub>'),
    (re.compile(r'\bPb[- ]?Bi\s*2\s*Sr\s*2\s*CuO\s*6(?:\+x)?\b', re.I), 'Pb-Bi<sub>2</sub>Sr<sub>2</sub>CuO<sub>6+x</sub>'),
]

_EXTRA_EARLY_SNIPPETS = [
    ('Bi2212', 'Bi2212'),
    ('BSCCO', 'BSCCO'),
    ('HoBa<sub>2</sub>Cu<sub>3</sub>O<sub>7+δ</sub>', 'HoBa<sub>2</sub>Cu<sub>3</sub>O<sub>7+δ</sub>'),
    ('Pb-Bi<sub>2</sub>Sr<sub>2</sub>CuO<sub>6+x</sub>', 'Pb-Bi<sub>2</sub>Sr<sub>2</sub>CuO<sub>6+x</sub>'),
]

# Расширяем схлопывание алиасов
_ALIAS_TO_CANONICAL = dict(_ALIAS_TO_CANONICAL)
_ALIAS_TO_CANONICAL.update({
    'HoBa2Cu3O7+δ': 'HoBa2Cu3O7+δ',
    'HoBa2Cu3O7': 'HoBa2Cu3O7+δ',
    'Pb-Bi2Sr2CuO6+x': 'Pb-Bi2Sr2CuO6+x',
    'Bi2Sr2CaCu2O8+δ': 'Bi2212',
    'Bi2Sr2CaCu2O8': 'Bi2212',
    'BSCCO': 'Bi2212',
    'Bi2212': 'Bi2212',
})


def _canonical_material_key(material: str) -> str:
    plain = strip_tags(material).replace(' ', '')
    plain = plain.replace('</sub><sub>', '')
    if plain in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[plain]
    upper = plain.upper()
    if upper in {'BSCCO', 'BI2212'}:
        return 'Bi2212'
    if upper in {'YBCO', 'Y123'}:
        return 'YBCO'
    if upper == 'NBSE2':
        return 'NbSe2'
    for pat, key in _CANONICAL_FULL_RE:
        if pat.search(material) or pat.search(plain):
            return key
    return plain


def _is_noise_material(material: str) -> bool:
    plain = strip_tags(material).strip()
    if re.search(r'(?:CoO0\.3|MgB3|KOs2O6Y|Na0\.5CoO|Cu1-O1|.*CuO4Y|.*CuO7I)$', plain):
        return True
    if re.search(r'\bBCS\d', plain, re.I):
        return True
    if '/' in plain:
        return True
    if re.search(r'(?:U\.S|USA)$', plain):
        return True
    if re.search(r'(?:\+δ11|167|\d{4,})$', plain):
        return True
    if len(plain) <= 2:
        return True
    return False


def _dedupe_ranked_materials(materials: list[str]) -> list[str]:
    out = []
    seen = set()
    for m in materials or []:
        if not m or _is_noise_material(m):
            continue
        # убираем семейства если дальше есть конкретный материал
        key = _canonical_material_key(m)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


# fallback по курируемым паттернам, ищет известные материалы в заголовке и начале статьи
def _scan_known_early_material(raw_text: str, text: str):
    title_text = extract_title(raw_text) or ''
    early_raw = (title_text + '\n' + raw_text[:25000]).strip()
    early_norm = normalize_text(early_raw)
    for pat, formula in KNOWN_EARLY_ALIAS_PATTERNS + _EXTRA_KNOWN_EARLY_PATTERNS:
        if pat.search(early_raw) or pat.search(early_norm):
            return formula
    for needle, formula in KNOWN_EARLY_FORMULA_SNIPPETS + _EXTRA_EARLY_SNIPPETS:
        if needle in early_norm:
            return formula
    return None


def _prefer_specific_over_family(materials: list[str]) -> list[str]:
    mats = _dedupe_ranked_materials(materials)
    specifics = [m for m in mats if _is_specific_material(m)]
    return specifics if specifics else mats



_INCIDENTAL_CUE_RE = re.compile(
    r"\b(?:for\s+example|e\.g\.|such\s+as|including|compared\s+with|compared\s+to|in\s+contrast\s+to|similar\s+to|"
    r"previous\s+stud(?:y|ies)\s+on|earlier\s+work\s+on|reference\s+sample|test\s+sample|demonstrated\s+on|shown\s+for|"
    r"data\s+for|using|used\s+for|example\s+of)\b",
    re.I,
)

_PRIMARY_MULTI_CUE_RE = re.compile(
    r"\b(?:we\s+(?:study|investigate|measure|compare)\s+.+?\b(?:and|,)|comparison\s+between|both\s+.+?\s+and\s+.+?|"
    r"in\s+(?:compounds|materials|systems)\s+.+?\b(?:and|,)|series\s+of\s+compounds)\b",
    re.I,
)


def _extract_abstract_like(raw_text: str) -> str:
    txt = raw_text or ''
    m = re.search(r'\babstract\b', txt, re.I)
    if not m:
        return txt[:4000]
    start = m.end()
    tail = txt[start:start + 8000]
    stop = re.search(r'\b(?:introduction|i\.\s*introduction|1\.\s*introduction|keywords?)\b', tail, re.I)
    if stop:
        tail = tail[:stop.start()]
    return tail[:4000]


def _material_context_windows(material: str, haystack_plain: str, radius: int = 120) -> list[str]:
    plain = strip_tags(material).strip()
    if not plain:
        return []
    tokens = sorted(set([re.escape(plain), re.escape(_canonical_material_key(material))]))
    wins = []
    for tok in tokens:
        for m in re.finditer(tok, haystack_plain, re.I):
            s = max(0, m.start() - radius)
            e = min(len(haystack_plain), m.end() + radius)
            wins.append(haystack_plain[s:e])
    return wins


def _has_incidental_context(material: str, haystack_plain: str) -> bool:
    wins = _material_context_windows(material, haystack_plain)
    return any(_INCIDENTAL_CUE_RE.search(w) for w in wins)


def _target_material_score(material: str, *, title_plain: str, abstract_plain: str, early_plain: str) -> float:
    score = 0.0
    pos_title = _material_first_pos(material, title_plain)
    pos_abs = _material_first_pos(material, abstract_plain)
    pos_early = _material_first_pos(material, early_plain)

    if pos_title < 10**9:
        score += 7.0
    if pos_abs < 10**9:
        score += 4.0
        if pos_abs < 400:
            score += 1.5
    if pos_early < 1800:
        score += 2.5
    elif pos_early < 3500:
        score += 1.0
    elif pos_early < 10**9:
        score -= 1.0

    if _has_incidental_context(material, abstract_plain):
        score -= 3.0
    if _has_incidental_context(material, early_plain):
        score -= 1.5
    return score


# ------------------------ Обобщенные правила ранжирования и статуса ------------------------

_CUPRATE_FAMILY_LABELS = {
    'high-Tc cuprates',
    'electron-doped cuprates',
    'hole-doped cuprates',
}
_CUPRATE_ALIAS_KEYS = {
    'YBCO', 'Y123', 'BSCCO', 'Bi2212', 'LSCO', 'NCCO', 'PCCO', 'PLCCO',
    'Bi2201', 'Bi2223', 'Y124'
}
_CUPRATE_REVIEW_CUES_RE = re.compile(
    r'\b(?:review|overview|survey|famil(?:y|ies)|cuprate\s+superconductors?|high[-\s]?t[ -]?c\s+superconductors?|'
    r'electron[-\s]?doped\s+cuprates?|hole[-\s]?doped\s+cuprates?|various\s+cuprates|different\s+cuprates|'
    r'classes\s+of\s+cuprates?)\b',
    re.I,
)
_LATE_RESCUE_TRIGGER_RE = re.compile(
    r'\b(?:T\s*_?\s*c|Tc|critical\s+temperature|transition\s+temperature|superconduct(?:ing|ivity)|'
    r'gap|energy\s+gap|sample|crystal|pairing|condensate)\b',
    re.I,
)
_PAIRED_SYSTEM_GROUPS = [
    {'CeCoIn<sub>5</sub>', 'CeRhIn<sub>5</sub>'},
    {'Sr<sub>2</sub>RuO<sub>4</sub>', 'UPt<sub>3</sub>'},
    {'NCCO', 'PCCO'},
    {'Pr<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4-δ</sub>', 'La<sub>2</sub>-xCe<sub>x</sub>CuO<sub>4-δ</sub>'},
]


def _split_sentences_rough(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    return [p.strip() for p in parts if p and p.strip()]


def _is_cuprate_like(material: str) -> bool:
    if not material:
        return False
    key = _canonical_material_key(material)
    plain = strip_tags(material).lower()
    if key in _CUPRATE_ALIAS_KEYS:
        return True
    if 'cuprate' in plain:
        return True
    return ('cu' in plain and 'o' in plain and any(tok in plain for tok in ['ba', 'sr', 'la', 'nd', 'pr', 'sm', 'bi', 'hg', 'tl']))


def _cuprate_alias_hits(text: str) -> int:
    low = strip_tags(normalize_text(text or '')).lower()
    hits = 0
    seen = set()
    for alias in _CUPRATE_ALIAS_KEYS:
        a = alias.lower()
        if a in low and a not in seen:
            hits += 1
            seen.add(a)
    extra = [
        'yba2cu3o', 'la2-xsrxcuo4', 'nd2-xcexcuo4', 'pr2-xcexcuo4',
        'sm2-xcexcuo4', 'bi2sr2cacu2o8', 'cuprate'
    ]
    for tok in extra:
        if tok in low and tok not in seen:
            hits += 1
            seen.add(tok)
    return hits


def _should_prefer_cuprate_family(text: str, ranked_materials: list[str], title_text: str = '') -> bool:
    head = (title_text + '\n' + (text or '')[:7000]).strip()
    low = strip_tags(normalize_text(head)).lower()
    alias_hits = _cuprate_alias_hits(head)
    review_hits = len(_CUPRATE_REVIEW_CUES_RE.findall(low))
    if alias_hits >= 3:
        return True
    if alias_hits >= 2 and review_hits >= 1:
        return True
    if ranked_materials:
        top = ranked_materials[0]
        if _is_cuprate_like(top) and alias_hits >= 2 and review_hits >= 1:
            return True
    return False


def _locality_bonus(material: str, text: str) -> float:
    plain = strip_tags(material).strip()
    if not plain or not text:
        return 0.0
    low = strip_tags(normalize_text(text)).lower()
    mat = plain.lower()
    bonus = 0.0
    for m in _LATE_RESCUE_TRIGGER_RE.finditer(low):
        s = max(0, m.start() - 180)
        e = min(len(low), m.end() + 180)
        chunk = low[s:e]
        if mat in chunk:
            bonus += 0.7
    return min(bonus, 2.1)


def _choose_target_ranked_materials(materials: list[str], *, title_text: str, abstract_text: str, early_text: str) -> list[tuple[str, float]]:
    title_plain = _plain_search_haystack(title_text or '')
    abstract_plain = _plain_search_haystack(abstract_text or '')
    early_plain = _plain_search_haystack(early_text or '')
    scored = []
    for m in _dedupe_ranked_materials(materials):
        if _is_noise_material(m) or _is_family_label(m):
            continue
        score = _target_material_score(m, title_plain=title_plain, abstract_plain=abstract_plain, early_plain=early_plain)
        score += _locality_bonus(m, (title_text or '') + '\n' + (abstract_text or '') + '\n' + (early_text or ''))
        scored.append((m, score))
    scored.sort(key=lambda x: (-x[1], _material_first_pos(x[0], early_plain), strip_tags(x[0])))
    return scored


def _restore_balanced_multi(scored_ranked: list[tuple[str, float]], title_text: str, abstract_text: str, early_text: str):
    if len(scored_ranked) < 2:
        return None
    m1, s1 = scored_ranked[0]
    m2, s2 = scored_ranked[1]
    if s1 <= 0 or s2 <= 0:
        return None
    close_enough = s2 >= 0.78 * max(s1, 1e-9)
    early_plain = _plain_search_haystack((title_text or '') + '\n' + (abstract_text or '') + '\n' + (early_text or ''))
    both_early = _material_first_pos(m1, early_plain) < 5000 and _material_first_pos(m2, early_plain) < 5000
    cue_text = _plain_search_haystack((title_text or '') + '\n' + (abstract_text or '')[:3000])
    has_multi_cue = bool(_PRIMARY_MULTI_CUE_RE.search(cue_text) or _STRONG_MULTI_CUES_RE.search(cue_text))
    if close_enough and both_early and has_multi_cue:
        out = _dedupe_ranked_materials([m1, m2])
        if len(out) >= 2:
            return out[:3], 'material_multi_primary'
    return None


def _restore_paired_systems(scored_ranked: list[tuple[str, float]], title_text: str, abstract_text: str, early_text: str):
    if not scored_ranked:
        return None
    present_keys = {_canonical_material_key(m) for m, _ in scored_ranked[:6]}
    plain = _plain_search_haystack((title_text or '') + '\n' + (abstract_text or '') + '\n' + (early_text or ''))
    for group in _PAIRED_SYSTEM_GROUPS:
        canonical_group = {_canonical_material_key(x) for x in group}
        found = []
        for raw in group:
            key = _canonical_material_key(raw)
            if key in present_keys or _material_first_pos(raw, plain) < 10**9:
                found.append(raw)
        if len({_canonical_material_key(x) for x in found}) >= 2:
            out = _dedupe_ranked_materials(found)
            if len(out) >= 2:
                return out[:3], 'material_multi_primary'
    return None


def _late_rescue_material(raw_text: str, candidate_materials: list[str]) -> str | None:
    if not raw_text or not candidate_materials:
        return None
    sents = _split_sentences_rough(raw_text)
    scores = {}
    for i, sent in enumerate(sents):
        if not _LATE_RESCUE_TRIGGER_RE.search(sent):
            continue
        window = ' '.join(sents[max(0, i - 1): min(len(sents), i + 2)])
        wplain = _plain_search_haystack(window)
        slow = window.lower()
        for mat in candidate_materials:
            needle = strip_tags(mat).replace(' ', '').lower()
            if not needle:
                continue
            if needle in wplain.lower():
                scores[mat] = scores.get(mat, 0.0) + 1.5
                if needle in slow:
                    scores[mat] += 1.0
    if not scores:
        return None
    best, best_score = sorted(scores.items(), key=lambda x: (-x[1], strip_tags(x[0])))[0]
    if best_score >= 1.5:
        return best
    return None


def detect_material_status(text: str, materials: list[str]) -> tuple[list[str], str]:
    raw_text = re.sub(r'</?TITLE>', '', text)
    title_text = extract_title(raw_text) or ''
    abstract_text = _extract_abstract_like(raw_text)
    early = raw_text[:7000]
    title_early = (title_text + "\n" + raw_text[:2500]).strip()
    family_title = detect_material_family_label(title_text + "\n" + abstract_text[:1500])
    family_early = detect_material_family_label(title_early + "\n" + raw_text[:5000])
    family = family_title or family_early

    title_plain = _plain_search_haystack(title_text)
    abstract_plain = _plain_search_haystack(abstract_text)
    early_plain = _plain_search_haystack(early)

    title_candidates = _prefer_specific_over_family(extract_title_materials(title_text))
    title_strong = _strong_specific_materials(title_candidates, title_plain, max_pos=10**9)

    ranked = _prefer_specific_over_family(list(materials or []))
    ranked = _dedupe_ranked_materials(ranked)
    strong_specific = _strong_specific_materials(ranked, early_plain)
    early_specific = [m for m in strong_specific if _material_first_pos(m, early_plain) < 1800]

    generic_title = _title_generic_only(title_text)
    generic_early = bool(_GENERIC_MATERIALLESS_RE.search(strip_tags(normalize_text(title_early))))
    theory_like = bool(re.search(r'\b(?:theory|model|mechanism|phase\s+diagram|pseudogap)\b', strip_tags(normalize_text(title_early)), re.I))

    if generic_title and family_title and not title_strong:
        ranked = [m for m in ranked if not _has_incidental_context(m, abstract_plain)]
        strong_specific = [m for m in strong_specific if not _has_incidental_context(m, abstract_plain)]
        early_specific = [m for m in early_specific if not _has_incidental_context(m, abstract_plain)]

    dedup_title = _dedupe_ranked_materials(title_strong)
    if len(dedup_title) >= 2:
        if _PRIMARY_MULTI_CUE_RE.search(title_plain) or _STRONG_MULTI_CUES_RE.search(title_plain):
            return dedup_title[:3], 'material_multi_primary'
        return [dedup_title[0]], 'done'
    if len(dedup_title) == 1:
        return [dedup_title[0]], 'done'

    if len(title_candidates) == 1 and _is_specific_material(title_candidates[0]):
        return [title_candidates[0]], 'done'

    early_fallback = _scan_known_early_material(raw_text, normalize_text(raw_text))
    if early_fallback and not generic_title and early_fallback not in ranked:
        ranked = [early_fallback] + ranked

    scored_ranked = _choose_target_ranked_materials(ranked, title_text=title_text, abstract_text=abstract_text, early_text=early)

    balanced_multi = _restore_balanced_multi(scored_ranked, title_text, abstract_text, early)
    if balanced_multi is not None:
        return balanced_multi

    paired_multi = _restore_paired_systems(scored_ranked, title_text, abstract_text, early)
    if paired_multi is not None:
        return paired_multi

    if _should_prefer_cuprate_family(raw_text, [m for m, _ in scored_ranked], title_text=title_text):
        if family in _CUPRATE_FAMILY_LABELS:
            top_score = scored_ranked[0][1] if scored_ranked else 0.0
            second_score = scored_ranked[1][1] if len(scored_ranked) > 1 else 0.0
            strong_local_lock = top_score >= 5.2 and (top_score - second_score) >= 1.4
            if not strong_local_lock:
                return [family], 'material_family'
        elif family is None:
            return ['high-Tc cuprates'], 'material_family'

    if family and generic_title:
        if not scored_ranked:
            return [family], 'material_family'
        best_m, best_s = scored_ranked[0]
        if best_s < 4.5:
            return [family], 'material_family'
        if len(scored_ranked) > 1 and scored_ranked[1][1] >= best_s - 0.5 and (_PRIMARY_MULTI_CUE_RE.search(abstract_plain) or _STRONG_MULTI_CUES_RE.search(abstract_plain)):
            tops = [m for m, s in scored_ranked[:3] if s >= best_s - 0.75]
            if len(_dedupe_ranked_materials(tops)) >= 2:
                return _dedupe_ranked_materials(tops)[:3], 'material_multi_primary'
        return [best_m], 'done'

    if len(scored_ranked) >= 2:
        m1, s1 = scored_ranked[0]
        m2, s2 = scored_ranked[1]
        if s1 >= 4.0 and s2 >= 4.0 and abs(s1 - s2) <= 1.0 and (_PRIMARY_MULTI_CUE_RE.search(title_early) or _PRIMARY_MULTI_CUE_RE.search(abstract_plain) or _STRONG_MULTI_CUES_RE.search(title_early) or _STRONG_MULTI_CUES_RE.search(early[:3500])):
            multi = [m for m, s in scored_ranked[:3] if s >= s2 - 0.5]
            multi = _dedupe_ranked_materials(multi)
            if len(multi) >= 2:
                return multi[:3], 'material_multi_primary'

    if scored_ranked:
        best, best_score = scored_ranked[0]
        if best_score >= 3.0:
            return [best], 'done'

    rescue_candidates = _dedupe_ranked_materials(ranked + title_candidates)
    rescued = _late_rescue_material(raw_text, rescue_candidates)
    if rescued:
        return [rescued], 'done'

    if family:
        return [family], 'material_family'
    if ranked:
        ranked = _dedupe_ranked_materials(ranked)
        if ranked:
            return [ranked[0]], 'done'
    if generic_early or theory_like:
        return [], 'material_not_single'
    return [], 'material_not_found'


# ------------------------ Финальная очистка ложных кандидатов ------------------------
def _formula_parts_safe(formula: str):
    try:
        return parse_formula_parts(formula) or []
    except Exception:
        return []


def _has_decimal_stoich(formula: str) -> bool:
    plain = strip_tags(formula)
    return bool(re.search(r'\d+\.\d+', plain))


# ------------------------ Финальная постобработка выбранного материала ------------------------
# Финальные жесткие защиты от мусорных акронимов и чрезмерного схлопывания family & single

VALID_ALIAS_MATERIALS = {
    "YBCO", "BSCCO", "LSCO", "NCCO", "PCCO", "PLCCO", "Bi2212", "Y123"
}

VALID_FAMILY_MATERIALS = {
    "high-Tc cuprates",
    "electron-doped cuprates",
}

BANNED_FAKE_MATERIALS = {
    "BOW", "ISC", "VHS", "DOS", "PDW", "CDW", "SDW", "AFM", "FM", "SC", "HTS", "LTS"
}

LOCAL_EVIDENCE_KEYWORDS = (
    "tc", "t_c", "transition", "superconduct", "gap", "sample", "crystal",
    "film", "single crystal", "polycrystalline", "measured", "measurement",
    "resistivity", "susceptibility", "specific heat", "critical temperature"
)

PAIR_WHITELIST = [
    {"CeCoIn<sub>5</sub>", "CeRhIn<sub>5</sub>"},
    {"PCCO", "NCCO"},
    {"PLCCO", "NCCO"},
    {"PrOs<sub>4</sub>As<sub>12</sub>", "LaOs<sub>4</sub>As<sub>12</sub>"},
    {"HoNi<sub>2</sub>B<sub>2</sub>C", "YNi<sub>2</sub>B<sub>2</sub>C"},
    {"Sr<sub>2</sub>RuO<sub>4</sub>", "UPt<sub>3</sub>"},
]


def _norm_material_token(x: str) -> str:
    if not x:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def _plain_text_basic(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"<sub>(.*?)</sub>", r"\1", text, flags=re.I | re.S)
    t = re.sub(r"<sup>(.*?)</sup>", r"\1", t, flags=re.I | re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _is_obviously_bad_material_token(material: str) -> bool:
    if not material:
        return True
    m = _norm_material_token(material)
    plain = _plain_text_basic(m)
    if not plain:
        return True

    up = plain.upper()
    banned_words = {
        "INTRODUCTION", "CONCLUSION", "CONCLUSIONS", "DISCUSSION", "APPLICATIONS",
        "TRANSITION", "TRANSITIONS", "SCATTERING", "CRITICAL", "SUPERCONDUCTING",
        "DYNAMIC", "INTERACTING", "FLUIDS", "PRAXIS", "RESULTS", "ABSTRACT"
    }
    if up in banned_words:
        return True

    if plain not in VALID_ALIAS_MATERIALS and plain not in ALIAS_FORMULAS and plain not in KNOWN_VALID_FORMULAS:
        if re.fullmatch(r"[A-Z]{2,}(?:[-.][A-Z0-9]+)*", plain):
            return True
        if re.fullmatch(r"[A-Z]+\d+[A-Z\d.-]*", plain):
            return True
        if re.search(r"[+=]", plain):
            return True
        if re.fullmatch(r"[A-Za-z]{1,6}\d{0,2}[A-Za-z]{0,6}", plain) and not re.search(r"[a-z]", plain) and plain.upper() == plain:
            return True

    if plain.endswith('-') or plain.endswith('.'):
        return True
    if len(plain) <= 2 and plain not in VALID_ALIAS_MATERIALS:
        return True

    return False


def _looks_like_formula_or_known_alias(material: str) -> bool:
    if not material:
        return False
    m = _norm_material_token(material)

    if m in VALID_ALIAS_MATERIALS or m in VALID_FAMILY_MATERIALS or m in ALIAS_FORMULAS or m in KNOWN_VALID_FORMULAS:
        return True

    plain = _plain_text_basic(m)
    if not plain or _is_obviously_bad_material_token(plain):
        return False

    if not re.search(r"\d", plain):
        return False
    if not re.search(r"(?:[A-Z][a-z]?){2,}", plain):
        return False
    if re.search(r"[^A-Za-z0-9.\-+δxy/]", plain):
        return False
    if re.fullmatch(r"[A-Z]{2,}\d*", plain):
        return False

    return True


def _is_banned_fake_material(material: str) -> bool:
    if not material:
        return True
    m = _norm_material_token(material)
    plain = _plain_text_basic(m)

    if m in BANNED_FAKE_MATERIALS or plain in BANNED_FAKE_MATERIALS:
        return True
    if m in VALID_ALIAS_MATERIALS or m in ALIAS_FORMULAS or m in KNOWN_VALID_FORMULAS:
        return False
    if re.fullmatch(r"[A-Z]{2,10}", plain):
        return True
    if _is_obviously_bad_material_token(plain):
        return True
    return False


def _material_locality_score(text: str, material: str, window: int = 180) -> int:
    if not text or not material:
        return 0
    score = 0
    plain_text = _plain_text_basic(text).lower()
    mat_l = _plain_text_basic(material).lower()
    if not mat_l:
        return 0

    for m in re.finditer(re.escape(mat_l), plain_text):
        lo = max(0, m.start() - window)
        hi = min(len(plain_text), m.end() + window)
        chunk = plain_text[lo:hi]
        for kw in LOCAL_EVIDENCE_KEYWORDS:
            if kw in chunk:
                score += 1
    return score

def _iter_ranked_candidates(ranked_materials):
    for rm in ranked_materials or []:
        cand = ""
        weight = 0.0
        if isinstance(rm, dict):
            cand = _norm_material_token(rm.get("material") or rm.get("name") or "")
            try:
                weight = float(rm.get("score", 0.0) or 0.0)
            except Exception:
                weight = 0.0
        elif isinstance(rm, (list, tuple)):
            if len(rm) >= 1:
                cand = _norm_material_token(rm[0])
            if len(rm) >= 2:
                try:
                    weight = float(rm[1])
                except Exception:
                    weight = 0.0
        elif isinstance(rm, str):
            cand = _norm_material_token(rm)
            weight = 0.0
        if cand:
            yield cand, weight


# ------------------------ Выборы под одиночные варианты ------------------------

_ALIAS_CANONICAL_MAP_V10 = {
    'YBCO': 'YBCO',
    'Y123': 'YBCO',
    'YBa2Cu3O7': 'YBCO',
    'YBa2Cu3O7-x': 'YBCO',
    'YBa2Cu3O7-y': 'YBCO',
    'YBa2Cu3O7-δ': 'YBCO',
    'YBa2Cu3O6+x': 'YBa<sub>2</sub>Cu<sub>3</sub>O<sub>6+x</sub>',
    'YBa2Cu3O6+y': 'YBa<sub>2</sub>Cu<sub>3</sub>O<sub>6+y</sub>',
    'YBa2Cu4O8': 'YBa<sub>2</sub>Cu<sub>4</sub>O<sub>8</sub>',
    'LSCO': 'LSCO',
    'La2-xSrxCuO4': 'LSCO',
    'BSCCO': 'BSCCO',
    'Bi2212': 'Bi<sub>2</sub>Sr<sub>2</sub>CaCu<sub>2</sub>O<sub>8+δ</sub>',
    'Bi2Sr2CaCu2O8': 'Bi<sub>2</sub>Sr<sub>2</sub>CaCu<sub>2</sub>O<sub>8+δ</sub>',
    'Bi2Sr2CaCu2O8+δ': 'Bi<sub>2</sub>Sr<sub>2</sub>CaCu<sub>2</sub>O<sub>8+δ</sub>',
    'Bi2223': 'Bi<sub>2</sub>Sr<sub>2</sub>Ca<sub>2</sub>Cu<sub>3</sub>O<sub>10+δ</sub>',
    'Bi2Sr2Ca2Cu3O10+δ': 'Bi<sub>2</sub>Sr<sub>2</sub>Ca<sub>2</sub>Cu<sub>3</sub>O<sub>10+δ</sub>',
    'NCCO': 'NCCO',
    'PCCO': 'PCCO',
    'PLCCO': 'PLCCO',
    'CeCoIn5': 'CeCoIn<sub>5</sub>',
    'CeRhIn5': 'CeRhIn<sub>5</sub>',
    'CePt3Si': 'CePt<sub>3</sub>Si',
    'PrOs4Sb12': 'PrOs<sub>4</sub>Sb<sub>12</sub>',
    'PrOs4As12': 'PrOs<sub>4</sub>As<sub>12</sub>',
    'LaOs4As12': 'LaOs<sub>4</sub>As<sub>12</sub>',
    'LaOs4Sb12': 'LaOs<sub>4</sub>Sb<sub>12</sub>',
    'Sr2RuO4': 'Sr<sub>2</sub>RuO<sub>4</sub>',
    'UPt3': 'UPt<sub>3</sub>',
    'YNi2B2C': 'YNi<sub>2</sub>B<sub>2</sub>C',
    'HoNi2B2C': 'HoNi<sub>2</sub>B<sub>2</sub>C',
    'MgB2': 'MgB<sub>2</sub>',
    'NbSe2': 'NbSe2',
    '2H-NbSe2': '2H-NbSe<sub>2</sub>',
    '2H-TaSe2': '2H-TaSe<sub>2</sub>',
    'V3Si': 'V<sub>3</sub>Si',
    'MgCNi3': 'MgCNi<sub>3</sub>',
}

_BACKGROUND_REVIEW_CUES_V10 = re.compile(
    r'\b(?:review|overview|survey|famil(?:y|ies)|various|different\s+materials|comparison\s+of|compared\s+with|'
    r'recent\s+progress|classes\s+of|examples\s+include|for\s+example)\b',
    re.I,
)

_EXPLICIT_PAIR_CUE_RE_V10 = re.compile(r'\b(?:and|vs\.?|versus|compared\s+with|comparison\s+with|comparison\s+between|both)\b', re.I)


def _canonicalize_material_final(material: str) -> str:
    if not material:
        return ''
    m = _norm_material_token(material)
    m = repair_formula_subscripts(m)
    plain = _plain_text_basic(m)
    return _ALIAS_CANONICAL_MAP_V10.get(m) or _ALIAS_CANONICAL_MAP_V10.get(plain) or m


def _material_canonical_key_v10(material: str) -> str:
    m = _canonicalize_material_final(material)
    plain = _plain_text_basic(m)
    plain = plain.replace('−', '-').replace('–', '-').replace('—', '-')
    plain = re.sub(r'\s+', '', plain)
    low = plain.lower()
    alias_map = {
        'ybco': 'ybco', 'y123': 'ybco', 'yba2cu3o7': 'ybco', 'yba2cu3o7-x': 'ybco', 'yba2cu3o7-y': 'ybco', 'yba2cu3o7-δ': 'ybco',
        'lsco': 'lsco', 'la2-xsrxcuo4': 'lsco',
        'bscco': 'bi2212', 'bi2212': 'bi2212', 'bi2sr2cacu2o8+δ': 'bi2212', 'bi2sr2cacu2o8': 'bi2212',
        'bi2223': 'bi2223', 'bi2sr2ca2cu3o10+δ': 'bi2223',
        'ncco': 'ncco', 'nd2-xcexcuo4': 'ncco',
        'pcco': 'pcco', 'pr2-xcexcuo4': 'pcco',
        'plcco': 'plcco', 'pr1-xlacexcuo4': 'plcco',
        'cecoin5': 'cecoin5', 'cerhin5': 'cerhin5', 'cept3si': 'cept3si',
        'sr2ruo4': 'sr2ruo4', 'upt3': 'upt3',
        'mgb2': 'mgb2', 'mgcni3': 'mgcni3', 'v3si': 'v3si', 'nbse2': 'nbse2',
        'pros4sb12': 'pros4sb12', 'pros4as12': 'pros4as12', 'laos4as12': 'laos4as12', 'laos4sb12': 'laos4sb12',
        'yni2b2c': 'yni2b2c', 'honi2b2c': 'honi2b2c',
    }
    return alias_map.get(low, low)


def _dedupe_materials_single_first_v10(materials):
    best = {}
    order = []
    for m in materials or []:
        c = _canonicalize_material_final(m)
        if not c:
            continue
        key = _material_canonical_key_v10(c)
        if key not in best:
            best[key] = c
            order.append(key)
        else:
            old = best[key]
            old_score = int(bool(re.search(r'[A-Z][a-z]?\d', _plain_text_basic(old)))) + len(_plain_text_basic(old))
            new_score = int(bool(re.search(r'[A-Z][a-z]?\d', _plain_text_basic(c)))) + len(_plain_text_basic(c))
            if new_score > old_score:
                best[key] = c
    return [best[k] for k in order]


def _front_sections_v10(text: str):
    raw = text or ''
    title = extract_title(raw) or ''
    abstract = _extract_abstract_like(raw) if '_extract_abstract_like' in globals() else raw[:2500]
    front = raw[:7000]
    return _plain_text_basic(title), _plain_text_basic(abstract), _plain_text_basic(front)


def _is_review_like_background_paper_v10(text: str) -> bool:
    title, abstract, front = _front_sections_v10(text)
    small = ' '.join([title, abstract[:1800], front[:2500]]).lower()
    cuprate_hits = sum(small.count(x) for x in ['cuprate', 'cuprates', 'ybco', 'bscco', 'lsco', 'ncco', 'pcco', 'plcco', 'bi2212'])
    heavy_hits = sum(small.count(x.lower()) for x in ['CeCoIn5', 'CeRhIn5', 'UPt3', 'Sr2RuO4', 'PrOs4Sb12'])
    cue = bool(_BACKGROUND_REVIEW_CUES_V10.search(small))
    return (cuprate_hits >= 3 and cue) or (heavy_hits >= 2 and cue)


def _has_explicit_pair_signal_v10(a: str, b: str, text: str) -> bool:
    title, abstract, front = _front_sections_v10(text)
    a_plain = _plain_text_basic(a)
    b_plain = _plain_text_basic(b)
    if not a_plain or not b_plain:
        return False
    scopes = [title, abstract[:2200], front[:3500]]
    pair_re_1 = re.compile(rf'{re.escape(a_plain)}.{{0,80}}{_EXPLICIT_PAIR_CUE_RE_V10.pattern}.{{0,80}}{re.escape(b_plain)}', re.I | re.S)
    pair_re_2 = re.compile(rf'{re.escape(b_plain)}.{{0,80}}{_EXPLICIT_PAIR_CUE_RE_V10.pattern}.{{0,80}}{re.escape(a_plain)}', re.I | re.S)
    simple_re_1 = re.compile(rf'{re.escape(a_plain)}\s*(?:/|,|and)\s*{re.escape(b_plain)}', re.I)
    simple_re_2 = re.compile(rf'{re.escape(b_plain)}\s*(?:/|,|and)\s*{re.escape(a_plain)}', re.I)
    for scope in scopes:
        if pair_re_1.search(scope) or pair_re_2.search(scope) or simple_re_1.search(scope) or simple_re_2.search(scope):
            return True
    return False


def _pair_allowed(materials, text: str, ranked_materials=None) -> bool:
    mats = _dedupe_materials_single_first_v10(materials)
    if len(mats) != 2:
        return False
    a, b = mats
    s = {a, b}
    for pair in PAIR_WHITELIST:
        if s == pair:
            return True
    # множественное разрешено только при явном раннем парном сигнале и локальности с обеих сторон
    if not _has_explicit_pair_signal_v10(a, b, text):
        return False
    return _material_locality_score(text, a) >= 2 and _material_locality_score(text, b) >= 2


def _background_second_material_blacklist_v10(materials, text: str):
    mats = _dedupe_materials_single_first_v10(materials)
    if len(mats) < 2:
        return mats
    if not _is_review_like_background_paper_v10(text):
        return mats
    a, b = mats[0], mats[1]
    a_key = _material_canonical_key_v10(a)
    b_key = _material_canonical_key_v10(b)
    cuprateish = {'ybco','lsco','bi2212','bi2223','ncco','pcco','plcco'}
    heavyish = {'cecoin5','cerhin5','cept3si','sr2ruo4','upt3','pros4sb12','pros4as12','laos4as12','laos4sb12'}
    if ((a_key in cuprateish and b_key in cuprateish) or (a_key in heavyish and b_key in heavyish)) and not _has_explicit_pair_signal_v10(a, b, text):
        return [a]
    return mats


def _exact_formula_hits_near_anchors_v10(text: str, window: int = 260):
    if not text:
        return []
    plain = _plain_text_basic(text)
    if not plain:
        return []
    anchors = []
    for pat in [r'\bTc\b', r'\bT_c\b', r'critical temperature', r'transition temperature', r'superconduct', r'\bgap\b', r'\btransition\b', r'\bsample\b', r'\bcrystal\b']:
        anchors.extend((m.start(), m.end()) for m in re.finditer(pat, plain, flags=re.I))
    if not anchors:
        return []
    found = []
    for a0, a1 in anchors:
        lo = max(0, a0 - window)
        hi = min(len(plain), a1 + window)
        chunk = plain[lo:hi]
        for raw_formula, _ in _collect_formula_candidates(chunk):
            cand = canonicalize_formula(raw_formula)
            if not cand:
                continue
            if not looks_like_real_formula(cand):
                continue
            cand = _canonicalize_material_final(cand)
            if _is_banned_fake_material(cand) or _is_obviously_bad_material_token(cand):
                continue
            found.append(cand)
    return _dedupe_materials_single_first_v10(found)


def _best_local_exact_formula_v10(text: str):
    cands = _exact_formula_hits_near_anchors_v10(text)
    if not cands:
        return None
    ranked = sorted(cands, key=lambda m: (_material_locality_score(text, m), len(_plain_text_basic(m))), reverse=True)
    best = ranked[0]
    if _material_locality_score(text, best) >= 1:
        return best
    return None


def postprocess_material_selection(text: str, material, material_status: str, ranked_materials=None, tc_value=None):
    ranked_materials = ranked_materials or []
    if material is None:
        material = []
    if isinstance(material, str):
        material = [material]

    # Шаг 1. Очищаем исходный результат
    cleaned = []
    for m in material:
        m = _canonicalize_material_final(_norm_material_token(m))
        if not m:
            continue
        if _is_banned_fake_material(m) or _is_obviously_bad_material_token(m):
            continue
        if not (m in VALID_FAMILY_MATERIALS or _looks_like_formula_or_known_alias(m)):
            continue
        cleaned.append(m)

    # Шаг 2. Добавляем ранжированных кандидатов
    ranked_pool = []
    for cand, weight in _iter_ranked_candidates(ranked_materials):
        cand = _canonicalize_material_final(cand)
        if not cand:
            continue
        if _is_banned_fake_material(cand) or _is_obviously_bad_material_token(cand):
            continue
        if not (cand in VALID_FAMILY_MATERIALS or _looks_like_formula_or_known_alias(cand)):
            continue
        ranked_pool.append((cand, float(weight or 0.0)))

    best_by_cand = {}
    for cand, weight in ranked_pool:
        strength = (
            _material_locality_score(text, cand),
            1 if _plain_text_basic(cand).lower() in _front_sections_v10(text)[2].lower()[:3500] else 0,
            weight,
        )
        if cand not in best_by_cand or strength > best_by_cand[cand]:
            best_by_cand[cand] = strength

    # Шаг 3. Поздний rescue для точной локальной формулы рядом с Tc/transition/gap/sample якорями
    rescue = _best_local_exact_formula_v10(text)
    if rescue:
        cleaned.append(rescue)

    if not cleaned and rescue:
        return [rescue], 'done'
    if not cleaned:
        return [], 'material_not_found'

    # Шаг 4. Дедупликация, формула и алиас одного материала не должны становиться множеством
    cleaned = _dedupe_materials_single_first_v10(cleaned)

    # Шаг 5. family vs exact, где exact побеждает только при локальном подтверждении, иначе сохраняем family
    families = [m for m in cleaned if m in VALID_FAMILY_MATERIALS]
    exacts = [m for m in cleaned if m not in VALID_FAMILY_MATERIALS]
    if families and exacts:
        strong_exacts = [m for m in exacts if _material_locality_score(text, m) >= 2 or best_by_cand.get(m, (0,0,0))[1] >= 1]
        if strong_exacts:
            cleaned = _dedupe_materials_single_first_v10(strong_exacts)
        else:
            fam = 'electron-doped cuprates' if any(_material_canonical_key_v10(m) in {'ncco','pcco','plcco'} for m in exacts) else families[0]
            return [fam], 'material_family'

    # Шаг 6. Блокируем фоновые вторые материалы для review- cuprate статей
    cleaned = _background_second_material_blacklist_v10(cleaned, text)

    # Шаг 7. Одиночки впереди, множество оставляем только для очень явных ранних симметричных пар
    exacts = [m for m in cleaned if m not in VALID_FAMILY_MATERIALS]
    if len(exacts) >= 2:
        ordered = sorted(exacts, key=lambda m: (best_by_cand.get(m, (0,0,0)), _material_locality_score(text, m), len(_plain_text_basic(m))), reverse=True)
        ordered = _dedupe_materials_single_first_v10(ordered)
        top2 = ordered[:2]
        if len(top2) == 2 and _pair_allowed(top2, text, ranked_materials=ranked_materials):
            s1 = best_by_cand.get(top2[0], (0,0,0))
            s2 = best_by_cand.get(top2[1], (0,0,0))
            if s2 >= (max(1, s1[0]) - 1, 0, -1):
                return top2, 'material_multi_primary'
        cleaned = [ordered[0]] if ordered else []
        material_status = 'done'
    elif len(exacts) == 1:
        cleaned = [exacts[0]]
        material_status = 'done'
    else:
        cleaned = [cleaned[0]]
        material_status = 'material_family' if cleaned and cleaned[0] in VALID_FAMILY_MATERIALS else 'done'

    # Шаг 8. Точечные правки, если одиночка exact потерялся, но есть сильный локальный exact, восстанавливаем его
    if rescue and cleaned and cleaned[0] in VALID_FAMILY_MATERIALS and _material_locality_score(text, rescue) >= 2:
        cleaned = [rescue]
        material_status = 'done'

    # Шаг 9. Финальная очистка
    final_clean = []
    seen = set()
    for m in _dedupe_materials_single_first_v10(cleaned):
        m = _canonicalize_material_final(m)
        m = repair_material_with_text_context(m, text)
        m = _canonicalize_material_final(m)
        if not m:
            continue
        if _is_banned_fake_material(m) or _is_obviously_bad_material_token(m):
            continue
        if not (m in VALID_FAMILY_MATERIALS or _looks_like_formula_or_known_alias(m)):
            continue
        key = _material_canonical_key_v10(m)
        if key not in seen:
            final_clean.append(m)
            seen.add(key)

    if not final_clean:
        return [], 'material_not_found'
    if len(final_clean) == 1 and material_status == 'material_multi_primary':
        material_status = 'done'
    return final_clean, material_status


# Публичная обертка, которую вызывает pipeline.py
# Внешняя точка входа для pipeline.py возвращает ранжированный список кандидатов материала
def extract_ranked_materials(text: str) -> list[str]:
    """Возвращает кандидатов материала в порядке, ожидаемом основным пайплайном"""

    return extract_materials(text, with_counts=False, main_only=False)
