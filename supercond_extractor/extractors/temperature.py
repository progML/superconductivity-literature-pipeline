"""Extract superconducting transition temperatures with contextual rejection, material association, evidence text, and a heuristic confidence score. This is the active temperature implementation imported by pipeline.py.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re

from .material import (
    VALID_FAMILY_MATERIALS,
    detect_material_status,
    extract_materials,
)

# --------------------------------------------------------------------------
# Регэкспы для поиска Tc и температурных контекстов
# ---------------------------------------------------------------------------

_TEMP_NUMBER_K_RE = re.compile(r'(?<![A-Za-z0-9])([+-]?\d+(?:\.\d+)?)\s*K\b', re.I)

_DIRECT_TC_PATTERNS = [
    re.compile(r'\bT\s*_?\s*c\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*\d+(?:\.\d+)?\s*K\b', re.I),
    re.compile(r'\bTc\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*\d+(?:\.\d+)?\s*K\b', re.I),
    re.compile(r'\bT\s*_?\s*c\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bTc\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\b(?:critical|transition)\s+temperature(?:\s+is|\s+of|\s*=|\s*:)?\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bsuperconduct(?:ing|ive|ivity)?\s+transition(?:\s+temperature)?(?:\s+is|\s+of|\s+at|\s*=|\s*:)?\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bsuperconductor\s+with\s+(?:a\s+)?T\s*_?\s*c\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bbecomes?\s+superconduct(?:ing)?\s+(?:below|at)\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bonset\s+of\s+superconduct(?:ivity|ing)(?:\s+is|\s+at|\s*=|\s*:)?\s*([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
    re.compile(r'\bT\s*_?\s*c\s+of\s+([+-]?\d+(?:\.\d+)?)\s*K\b', re.I),
]

_TC_CUE_RE = re.compile(
    r'\b(?:T\s*_?\s*c|Tc|critical\s+temperature|transition\s+temperature|'
    r'superconduct(?:ing|ive|ivity)?\s+transition(?:\s+temperature)?|'
    r'becomes?\s+superconduct(?:ing)?\s+(?:below|at)|'
    r'onset\s+of\s+superconduct(?:ivity|ing))\b',
    re.I,
)

_RANGE_CONTEXT_RE = re.compile(r'\b(?:temperature\s+range|range|from|between|within)\b', re.I)
_ROOM_CONTEXT_RE = re.compile(r'\b(?:room\s+temperature|ambient\s+temperature|at\s+room\s+temperature|RT\b)\b', re.I)
_PROCESS_CONTEXT_RE = re.compile(
    r'\b(?:anneal(?:ed|ing)?|heat(?:ed|ing)?\s+treatment|heated\s+to|grown\s+at|grown\b|growth\s+temperature|'
    r'sinter(?:ed|ing)?|calcined|baked|dried|prepared\s+at|preparation\s+temperature|fired\s+at|melted|sealed\s+at)\b',
    re.I,
)
_MEASURED_AT_RE = re.compile(r'\b(?:measured|performed|taken|recorded|obtained|carried\s+out|collected)\s+at\b', re.I)
_PROPERTY_AT_T_RE = re.compile(
    r'\b(?:thermopower|seebeck|resistivity|resistance|conductivity|susceptibility|magnetization|'
    r'specific\s+heat|heat\s+capacity|entropy|hall\s+coefficient|density\s+of\s+states|DOS)\b',
    re.I,
)
_PROPERTY_FUNC_TEMP_RE = re.compile(r'\b(?:S|R|ρ|rho|χ|chi|M|C(?:p)?|κ|kappa)\s*\(\s*\d+(?:\.\d+)?\s*K\s*\)', re.I)
_DERIVATIVE_PROP_RE = re.compile(r'(?:dS/dT|dR/dT|dρ/dT|drho/dT|dχ/dT|dM/dT|dC/dT)', re.I)
_NON_TC_MEASUREMENT_CUES_RE = re.compile(
    r'\b(?:thermopower|seebeck|resistivity|resistance|conductivity|susceptibility|magnetization|'
    r'specific\s+heat|heat\s+capacity|hall\s+coefficient|nernst|transport|curve|slope)\b',
    re.I,
)
_COMPARATIVE_TEMP_RE = re.compile(r'\b(?:above|below|under|over|near|around|up\s+to|down\s+to)\s*\d+(?:\.\d+)?\s*K\b', re.I)
_TEMP_SWEEP_RE = re.compile(r'\b(?:temperature\s+range|range\s+\d+(?:\.\d+)?\s*(?:-|–|—|to)\s*\d+(?:\.\d+)?\s*K|measurements?\s+were\s+performed\s+in\s+the\s+temperature\s+range)\b', re.I)
_BIB_NOISE_RE = re.compile(r'\b(?:phys\.\s+rev\.|et\s+al\.?|vol\.|received|accepted|doi)\b', re.I)
_DEBYE_CONTEXT_RE = re.compile(r'\b(?:Debye\s+(?:temperature|temp\.?|frequency)|Theta\s*_?D|theta\s*_?D|omega\s*_?D)\b|Θ\s*_?D|ω\s*_?D', re.I)
_FREQ_ENERGY_RE = re.compile(r'\b(?:THz|GHz|MHz|meV|eV|cm\^-?1)\b', re.I)
_AT_TEMP_RE = re.compile(r'\bat\s+\d+(?:\.\d+)?\s*K\b', re.I)
_RANGE_NEAR_NUMBER_RE = re.compile(r'\d+(?:\.\d+)?\s*(?:-|–|—|to)\s*\d+(?:\.\d+)?\s*K|\d+(?:\.\d+)?\s*K\s*(?:-|–|—|to)\s*\d+(?:\.\d+)?\s*K', re.I)

def _strip_reference_tail_tc(text: str) -> str:
    if not text:
        return text
    m = re.search(r'\b(?:References|Bibliography)\b', text, re.I)
    return text[:m.start()] if m else text

def _is_bad_context(window: str) -> bool:
    low = window.lower()
    has_property_measure = bool(
        _PROPERTY_FUNC_TEMP_RE.search(window)
        or _DERIVATIVE_PROP_RE.search(window)
        or _NON_TC_MEASUREMENT_CUES_RE.search(window)
        or 'μv/k' in low
        or 'uv/k' in low
    )
    comparative_property_temp = bool(_COMPARATIVE_TEMP_RE.search(window) and has_property_measure)
    temp_sweep_property = bool(_TEMP_SWEEP_RE.search(window) and has_property_measure)
    return bool(
        _ROOM_CONTEXT_RE.search(window)
        or _PROCESS_CONTEXT_RE.search(window)
        or _MEASURED_AT_RE.search(window)
        or _PROPERTY_FUNC_TEMP_RE.search(window)
        or (_PROPERTY_AT_T_RE.search(window) and _AT_TEMP_RE.search(window))
        or _DERIVATIVE_PROP_RE.search(window)
        or _DEBYE_CONTEXT_RE.search(window)
        or _FREQ_ENERGY_RE.search(window)
        or _BIB_NOISE_RE.search(window)
        or comparative_property_temp
        or temp_sweep_property
        or 'μv/k' in low
        or 'uv/k' in low
    )

def _range_context(text: str, start_i: int, end_i: int, window: str) -> bool:
    local = text[max(0, start_i - 40): min(len(text), end_i + 40)]
    if _RANGE_NEAR_NUMBER_RE.search(local):
        return True
    if _COMPARATIVE_TEMP_RE.search(local) and (_DERIVATIVE_PROP_RE.search(window) or _NON_TC_MEASUREMENT_CUES_RE.search(window)):
        return True
    if _RANGE_CONTEXT_RE.search(window) or _TEMP_SWEEP_RE.search(window):
        nearby = re.findall(r'\d+(?:\.\d+)?\s*K', local, re.I)
        if len(nearby) >= 2:
            return True
    return False

def _valid_temp_value(val: float) -> bool:
    if val <= 0:
        return False
    if val > 5000:
        return False
    if abs(val - round(val)) < 1e-9 and 1900 <= int(round(val)) <= 2100:
        return False
    return True


# ---------------------------------------------------------------------------
#  Выбор кандидатов с учетом найденного материала
# ---------------------------------------------------------------------------

_NUM = r"(?:\d{1,3}(?:\.\d+)?)"

# Жесткий верхний предел для Tc при нормальном давлении.
# Более высокие температуры в текущем наборе считаем ложными срабатываниями.
_TC_MAX_K_NORMAL_PRESSURE_V14 = 160.0

def _html_to_plain(text: str | None) -> str:
    """Удаляет HTML-теги из формулы или текста"""

    return re.sub(r"<[^>]+>", "", text or "")


_DIRECT_PATTERNS_LOCAL = [
    re.compile(r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:=|≈|~|of|:)?\s*(" + _NUM + r")\s*K\b", re.I),
    re.compile(r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:=|≈|~|of|:)?\s*(" + _NUM + r")\b", re.I),
    re.compile(r"\bcritical temperature\s*(?:T\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?)?\s*(?:=|≈|~|of|:)?\s*(" + _NUM + r")\s*K\b", re.I),
    re.compile(r"\bcritical temperature\s+of\s+superconduct(?:ing|ive|ivity)?\s+transition[^\.\n;]{0,80}?(" + _NUM + r")\s*K\b", re.I),
    re.compile(r"\bsuperconducting transition temperature\s*(?:=|≈|~|of|:)?\s*(" + _NUM + r")\s*K\b", re.I),
    re.compile(r"\btransition temperature\s*(?:=|≈|~|of|:)?\s*(" + _NUM + r")\s*K\b", re.I),
]


_STRONG_TC_CUE_RE = re.compile(
    r"\b(?:"
    r"T\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?|Tc|"
    r"critical temperature|"
    r"superconducting transition(?: temperature)?|"
    r"transition temperature|"
    r"superconducting critical temperature"
    r")\b",
    re.I,
)

_SOFT_SC_CUE_RE = re.compile(
    r"\b(?:superconduct(?:ing|ive|ivity)?|resistive transition|zero resistance|onset|Meissner|susceptibilit(?:y|ies))\b",
    re.I,
)

_BAD_NON_TC_RE = re.compile(
    r"\b(?:debye|curie|n[ée]el|glass|melting|boiling|room temperature|ambient|"
    r"pseudogap|gap|activation|phonon|mode|binding|Fermi|anneal(?:ed|ing)?|"
    r"grown at|heated to|cooled to|prepared at|sintered at)\b",
    re.I,
)


def _valid_fallback_temp_value(val: float) -> bool:
    return bool(_valid_temp_value(val)) and val <= _TC_MAX_K_NORMAL_PRESSURE_V14


def _material_is_specific(material, material_status: str) -> bool:
    if material_status != "done":
        return False
    if not isinstance(material, list) or len(material) != 1:
        return False
    m = material[0]
    return isinstance(m, str) and bool(m.strip()) and m not in VALID_FAMILY_MATERIALS


def _specific_material_positions(work: str, material):
    out = []
    plain_work = _html_to_plain(work)
    if not isinstance(material, list):
        return out
    for mat in material:
        if not mat:
            continue
        plain_mat = _html_to_plain(mat)
        if not plain_mat:
            continue
        try:
            for mm in re.finditer(re.escape(plain_mat), plain_work, flags=re.I):
                out.append(mm.start())
        except Exception:
            pass
    return out


def _has_strong_tc_cue(text: str) -> bool:
    return bool(_STRONG_TC_CUE_RE.search(text or ""))


def _has_soft_sc_cue(text: str) -> bool:
    return bool(_SOFT_SC_CUE_RE.search(text or ""))


def _context_score(ctx: str) -> float:
    score = 0.0
    if _has_strong_tc_cue(ctx):
        score += 8.0
    if _has_soft_sc_cue(ctx):
        score += 4.0
    if re.search(r"\b(?:observed|found|measured|determined|estimated|reaches|shows|exhibits)\b", ctx, re.I):
        score += 2.5
    if _BAD_NON_TC_RE.search(ctx):
        score -= 7.0
    return score


def _ultralow_allowed(val: float, ctx: str, material_status: str) -> bool:
    strong = _has_strong_tc_cue(ctx)
    if val < 0.5:
        return False
    if val < 1.5:
        return strong and not _BAD_NON_TC_RE.search(ctx)
    if val < 2.0 and material_status != "done":
        return strong and not _BAD_NON_TC_RE.search(ctx)
    return True


def _hard_reject_by_status(val: float, ctx: str, material_status: str, has_specific_material: bool) -> bool:
    strong = _has_strong_tc_cue(ctx)
    soft = _has_soft_sc_cue(ctx)
    bad = bool(_BAD_NON_TC_RE.search(ctx))

    if material_status != "done":
        if not strong:
            return True
        if val < 1.5:
            return True
        if val > 80.0 and not strong:
            return True
        if bad and not strong:
            return True
        return False

    if val < 0.5:
        return True
    if 0.5 <= val < 1.5 and not strong:
        return True
    if val > 140.0 and not strong and not has_specific_material:
        return True
    if bad and not (strong or soft):
        return True
    return False


def _extract_direct_tc_candidates_base(
        work: str,
        material_status: str,
        has_specific_material: bool,
):
    candidates = []
    patterns = list(_DIRECT_TC_PATTERNS)
    patterns.extend(_DIRECT_PATTERNS_LOCAL)

    seen = set()
    for pat in patterns:
        for m in pat.finditer(work):
            span_key = (m.start(), m.end(), m.group(1))
            if span_key in seen:
                continue
            seen.add(span_key)
            try:
                val = float(m.group(1))
            except Exception:
                continue
            if not _valid_fallback_temp_value(val):
                continue
            ctx = work[max(0, m.start() - 140): min(len(work), m.end() + 140)]
            if _range_context(work, m.start(), m.end(), ctx):
                continue
            if _hard_reject_by_status(val, ctx, material_status, has_specific_material):
                continue
            if not _ultralow_allowed(val, ctx, material_status):
                continue
            score = 100.0 + _context_score(ctx)
            if has_specific_material:
                score += 2.0
            candidates.append((score, val, m.start()))

    # Локальный fallback, Tc-маркер рядом с которым идет температура.
    clauses = re.split(r'(?<=[\.\;\:\!\?])\s+|\n+', work)
    offset = 0
    for clause in clauses:
        idx = work.find(clause, offset)
        if idx >= 0:
            offset = idx + len(clause)
        else:
            idx = 0
        if not clause or not _has_strong_tc_cue(clause):
            continue
        if _is_bad_context(clause):
            continue
        cue = _TC_CUE_RE.search(clause)
        if not cue:
            continue
        tail = clause[cue.end(): cue.end() + 80]
        m2 = _TEMP_NUMBER_K_RE.search(tail)
        if not m2:
            continue
        try:
            val = float(m2.group(1))
        except Exception:
            continue
        if not _valid_fallback_temp_value(val):
            continue
        global_start = idx + cue.end() + m2.start()
        global_end = idx + cue.end() + m2.end()
        ctx = work[max(0, global_start - 140): min(len(work), global_end + 140)]
        if _range_context(work, global_start, global_end, ctx):
            continue
        if _hard_reject_by_status(val, ctx, material_status, has_specific_material):
            continue
        if not _ultralow_allowed(val, ctx, material_status):
            continue
        score = 95.0 + _context_score(ctx)
        if has_specific_material:
            score += 2.0
        candidates.append((score, val, global_start))

    candidates.sort(key=lambda x: (-x[0], x[2]))
    return candidates


def _extract_general_candidates_base(
    work: str,
    material,
    material_status: str,
):
    has_specific_material = _material_is_specific(material, material_status)
    material_positions = _specific_material_positions(work, material) if has_specific_material else []
    out = []
    for m in _TEMP_NUMBER_K_RE.finditer(work):
        try:
            val = float(m.group(1))
        except Exception:
            continue
        if not _valid_fallback_temp_value(val):
            continue
        start_i, end_i = m.span()
        ctx = work[max(0, start_i - 160): min(len(work), end_i + 160)]
        if _range_context(work, start_i, end_i, ctx):
            continue
        if _is_bad_context(ctx):
            continue
        if _hard_reject_by_status(val, ctx, material_status, has_specific_material):
            continue
        if not _ultralow_allowed(val, ctx, material_status):
            continue

        score = _context_score(ctx)
        strong = _has_strong_tc_cue(ctx)
        soft = _has_soft_sc_cue(ctx)

        if material_status != "done":
            # строгий fallback
            if not strong:
                continue
            score += 5.0
            if val > 80.0:
                score -= 4.0
        else:
            # Если материал найден точно, допускаем более мягкий вариант
            if strong:
                score += 6.0
            elif soft:
                score += 2.0
            if material_positions:
                dist = min(abs(start_i - mp) for mp in material_positions)
                if dist <= 80:
                    score += 4.0
                elif dist <= 180:
                    score += 2.0

            # Дополнительная защита от слишком малых температур
            if val < 1.5:
                score -= 2.5
            elif val < 2.0:
                score -= 1.0

        out.append((score, val, start_i))

    out.sort(key=lambda x: (-x[0], x[2]))
    return out


def _extract_tc_K_base(text: str, material=None, material_status: str = None):
    if not text:
        return None

    if material_status is None:
        ranked_materials = extract_materials(text, with_counts=False, main_only=False)
        material, material_status = detect_material_status(text, ranked_materials)

    work = _strip_reference_tail_tc(text)
    has_specific_material = _material_is_specific(material, material_status)

    direct = _extract_direct_tc_candidates(work, material_status or "material_not_found", has_specific_material)
    if direct:
        return float(direct[0][1])

    general = _extract_general_candidates(work, material, material_status or "material_not_found")
    if not general:
        return None

    best_score, best_val, _ = general[0]

    if material_status != "done":
        if best_score < 8.0:
            return None
    else:
        if best_score < 1.5:
            return None

    return float(best_val)


# ------------------------ Фильтрация ложных Tc ------------------------

_FALSE_TC_CDW_PSEUDOGAP_RE_V13 = re.compile(
    r"\b(?:CDW|charge[-\s]?density\s+wave|density[-\s]?wave|pseudogap)\b",
    re.I,
)

_FALSE_TC_HC2_FIELD_RE_V13 = re.compile(
    r"\b(?:upper\s+critical\s+field|H\s*[_\-\{\(\[]?\s*c\s*2\s*[\}\)\]]?|Hc2|"
    r"magnetization\s+curves?|field\s+range|"
    r"extrapolat(?:e[sd]?|ing|ion(?:s)?)\s+(?:of\s+[^\.\n]{0,100}\s+)?(?:[^\.\n]{0,100}\s+)?to\s+zero)\b",
    re.I,
)

_FALSE_TC_PARAMETER_RE_V15 = re.compile(
    r"\b(?:"
    r"critical\s+temperature\s+parameter|"
    r"temperature\s+parameter|"
    r"Landau\s*[-–—]?\s*Ott|"
    r"mixed\s+state|"
    r"zero[-\s]+resistivity\s+(?:critical\s+)?temperature"
    r")\b",
    re.I,
)

_FALSE_TC_STAR_RE_V13 = re.compile(
    r"(?:"
    r"\bT\s*(?:\*|∗|⋆|⁎|﹡|\\ast)\s*c\b|"                   # T*c / T∗c
    r"\bT\s*(?:\^\s*(?:\*|∗)|<sup>\s*(?:\*|∗)\s*</sup>)|"  # T^*, T<sup>*</sup>
    r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:\^\s*(?:\*|∗)|(?:\*|∗)|<sup>\s*(?:\*|∗)\s*</sup>)|"  # Tc*, T_c^*
    r"\bT\s*[_\-\{\(\[]?\s*onset\s*[\}\)\]]?"   # T_onset / Tonset
    r")",
    re.I,
)

_EXPLICIT_SC_TC_NEAR_VALUE_RE_V13 = re.compile(
    r"(?:"
    r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:=|≈|~|:)?\s*\d+(?:\.\d+)?\s*(?:±|\+/-)?\s*\d*(?:\.\d+)?\s*K\b|"
    r"\bTc\s*(?:=|≈|~|:)?\s*\d+(?:\.\d+)?\s*(?:±|\+/-)?\s*\d*(?:\.\d+)?\s*K\b|"
    r"\bsuperconduct(?:ing|ive|ivity)?\s+transition(?:\s+temperature)?[^\.\n]{0,50}\d+(?:\.\d+)?\s*K\b|"
    r"\bzero\s+resist(?:ance|ivity)\s+transition\s+temperature[^\.\n]{0,50}\d+(?:\.\d+)?\s*K\b"
    r")",
    re.I,
)


def _false_tc_context_window_v13(work: str, pos: int, radius: int = 260) -> str:
    if not work:
        return ""
    pos = max(0, min(len(work), int(pos or 0)))
    return work[max(0, pos - radius): min(len(work), pos + radius)]


def _false_tc_near_value_window_v13(work: str, pos: int, radius: int = 80) -> str:
    if not work:
        return ""
    pos = max(0, min(len(work), int(pos or 0)))
    return work[max(0, pos - radius): min(len(work), pos + radius)]


def _is_explicit_sc_tc_near_value_v13(work: str, pos: int) -> bool:
    near = _false_tc_near_value_window_v13(work, pos, radius=70)
    return bool(_EXPLICIT_SC_TC_NEAR_VALUE_RE_V13.search(near))


def _is_false_tc_context_v13(work: str, pos: int, value: float | None = None) -> bool:
    ctx = _false_tc_context_window_v13(work, pos)
    near = _false_tc_near_value_window_v13(work, pos, radius=90)
    if not ctx:
        return False

    if _FALSE_TC_STAR_RE_V13.search(ctx):
        return True

    if _FALSE_TC_PARAMETER_RE_V15.search(ctx):
        return True

    if _FALSE_TC_HC2_FIELD_RE_V13.search(ctx):
        if _is_explicit_sc_tc_near_value_v13(work, pos):
            return False
        return True

    if _FALSE_TC_CDW_PSEUDOGAP_RE_V13.search(near):
        if _is_explicit_sc_tc_near_value_v13(work, pos):
            return False
        try:
            if value is None or float(value) >= 20.0:
                return True
        except Exception:
            return True

    return False




# ------------------------ Массовая фильтрация ложных высоких Tc ------------------------

_FALSE_TC_STRUCTURAL_CONTEXT_RE_V16 = re.compile(
    r"\b(?:"
    r"structural(?:\s+phase)?\s+transition|structural\s+transition|"
    r"structural/magnetic|lattice\s+transition|crystallographic\s+transition|"
    r"orthorhombic|tetragonal|cubic|rhombohedral|monoclinic|hexagonal|"
    r"crystal\s+structure|crystallographic|structural\s+phase|"
    r"space\s+group|symmetry\s+change|distortion|structural\s+distortion"
    r")\b",
    re.I,
)

_FALSE_TC_NON_SC_TRANSITION_RE_V18 = re.compile(
    r"\b(?:"
    r"T\s*[_\-\{\(\[]?\s*N\s*[\}\)\]]?|\bTN\b|"
    r"T\s*[_\-\{\(\[]?\s*s\s*[\}\)\]]?|\bTs\b|"
    r"T\s*[_\-\{\(\[]?\s*0\s*[\}\)\]]?|\bT0\b|"
    r"T\s*[_\-\{\(\[]?\s*ms\s*[\}\)\]]?|\bTms\b|\bTSM\b|"
    r"T\s*[_\-\{\(\[]?\s*AF\s*[\}\)\]]?|"
    r"AF\s+transition|AFM|antiferromagnetic|ferromagnetic|magnetic\s+order|"
    r"magnetic\s+transition|magnetic\s+phase|magnetic\s+moment|"
    r"spin[-\s]*density[-\s]*wave|\bSDW\b|density[-\s]*wave|"
    r"stripe[-\s]*type\s+antiferromagnetic|spin\s+modulations?|spin\s+wave|"
    r"nematic|isotropic[-\s]+to[-\s]+nematic|"
    r"N[ée]el|Neel|Curie[-\s]+like|Curie\s+temperature|Curie\s+Weiss|"
    r"M[öo]ssbauer|isomer\s+shift|EXAFS|diffraction|muon|µSR|NMR|EPR|ESR"
    r")\b",
    re.I,
)

_FALSE_TC_MEASUREMENT_CONTEXT_RE_V18 = re.compile(
    r"\b(?:"
    r"measured\s+at|recorded\s+at|performed\s+at|taken\s+at|collected\s+at|"
    r"carried\s+out\s+at|cleaved\s+at|acquired\s+at|anneal(?:ed|ing)?\s+at|"
    r"spectra\s+at|ARPES\s+spectra|STM\s+topography|optical\s+images|"
    r"at\s*T\s*=|atT\s*=|at\s+T\s*≈|"
    r"for\s*T\s*[><]|T\s*[><]\s*|below\s+(?:about\s+|∼\s*|~\s*)?\d+(?:\.\d+)?\s*K|"
    r"above\s+(?:about\s+|∼\s*|~\s*)?\d+(?:\.\d+)?\s*K|"
    r"temperatures?\s*:|temperature\s+dependence|temperature\s+variation|"
    r"Fig\.|Figure|Color\s+online|inset|plot|curve|spectrum|spectra|"
    r"thermal\s+expansion|magnetoresistance|optical\s+conductivity|reflectance|"
    r"A\s*\(\s*k\s*,\s*ω\s*\)|A\s*\(\s*k\s*,\s*omega\s*\)|"
    r"fitting|fitted|background\s+contribution|extrapolation|extrapolat(?:e[sd]?|ing)"
    r")\b",
    re.I,
)

_FALSE_TC_MODEL_CONTEXT_RE_V18 = re.compile(
    r"\b(?:"
    r"computed|calculated|calculation|model(?:ed|ling)?|theoretical|"
    r"estimate|estimated|estimative|assuming|assume|hypothetical|"
    r"would\s+correspond|would\s+be|could\s+be|could\s+correspond|"
    r"produced\s+if|too\s+high|exceeds|exceeding|"
    r"Tc\s*,?\s*max|Tc\s*,?\s*pk|Tc\s*,?\s*cnt|THT|"
    r"Fermi\s+temperature|T\s*[_\-\{\(\[]?\s*F\s*[\}\)\]]?|"
    r"coupling\s+constant|lambda|λ|0\.165\s*J|J\s*[≈~]"
    r")\b",
    re.I,
)

_EXPLICIT_HIGH_SC_TC_NEAR_RE_V18 = re.compile(
    r"(?:"
    r"\bT\s*(?:<sub>\s*c\s*</sub>|[_\-\{\(\[]?\s*c\s*[\}\)\]]?)\s*(?:=|≈|~|:)?\s*\d+(?:\.\d+)?\s*(?:±|\+/-)?\s*\d*(?:\.\d+)?\s*K\b|"
    r"\bTc\s*(?:=|≈|~|:)?\s*\d+(?:\.\d+)?\s*(?:±|\+/-)?\s*\d*(?:\.\d+)?\s*K\b|"
    r"\bsuperconduct(?:ing|ive|ivity)?\s+(?:critical\s+)?transition(?:\s+temperature)?[^\.\n;]{0,80}?\d+(?:\.\d+)?\s*K\b|"
    r"\bcritical\s+temperature\s+of\s+superconduct(?:ing|ive|ivity)?\s+transition[^\.\n;]{0,80}?\d+(?:\.\d+)?\s*K\b|"
    r"\bsuperconducting\s+critical\s+temperature[^\.\n;]{0,80}?\d+(?:\.\d+)?\s*K\b|"
    r"\bonset\s+of\s+superconduct(?:ivity|ing)[^\.\n;]{0,80}?\d+(?:\.\d+)?\s*K\b|"
    r"\bbecomes?\s+superconduct(?:ing)?\s+(?:below|at)\s*\d+(?:\.\d+)?\s*K\b|"
    r"\benters\s+(?:the\s+)?superconducting\s+state\s+at\s*\d+(?:\.\d+)?\s*K\b"
    r")",
    re.I,
)

_GENERIC_HIGH_TRANSITION_TEMP_RE_V18 = re.compile(
    r"\b(?:critical\s+temperature|transition\s+temperature)\b",
    re.I,
)


def _has_explicit_high_sc_tc_near_value_v18(work: str, pos: int) -> bool:
    """Проверяет, что высокое значение действительно привязано к superconducting Tc."""

    near = _false_tc_near_value_window_v13(work, pos, radius=120)
    return bool(_EXPLICIT_HIGH_SC_TC_NEAR_RE_V18.search(near) or _is_explicit_sc_tc_near_value_v13(work, pos))



def _sentence_around_pos_v16(work: str, pos: int, radius: int = 420) -> str:
    """Берет предложение вокруг найденной температуры для локальной проверки контекста."""

    if not work:
        return ""

    pos = max(0, min(len(work), int(pos or 0)))
    left_limit = max(0, pos - radius)
    right_limit = min(len(work), pos + radius)

    left_positions = [work.rfind(sep, left_limit, pos) for sep in (".", "!", "?", "\n", ";")]
    left = max(left_positions)
    left = left + 1 if left >= 0 else left_limit

    right_candidates = [work.find(sep, pos, right_limit) for sep in (".", "!", "?", "\n", ";")]
    right_candidates = [x for x in right_candidates if x >= 0]
    right = min(right_candidates) if right_candidates else right_limit

    return work[left:right].strip()

def _is_false_structural_transition_context_v16(work: str, pos: int, value: float | None = None) -> bool:
    """Отсекает структурные/кристаллографические температуры, если рядом нет явного Tc."""

    sentence = _sentence_around_pos_v16(work, pos) if '_sentence_around_pos_v16' in globals() else _false_tc_context_window_v13(work, pos, radius=220)
    if not sentence:
        return False
    if not _FALSE_TC_STRUCTURAL_CONTEXT_RE_V16.search(sentence):
        return False
    if _has_explicit_high_sc_tc_near_value_v18(work, pos):
        return False
    return True


def _is_false_high_tc_context_v18(work: str, pos: int, value: float | None = None) -> bool:
    """Массово отбрасывает ложные высокие Tc из трех групп:
    1) structural/magnetic/AF/SDW/TN/Ts transitions;
    2) температуры измерений, графиков и температурных рядов;
    3) модельные/теоретические оценки, а не фактический Tc материала.
    """

    try:
        val = float(value) if value is not None else None
    except Exception:
        val = None
    if val is None or val <= 100.0:
        return False

    ctx = _false_tc_context_window_v13(work, pos, radius=300)
    near = _false_tc_near_value_window_v13(work, pos, radius=130)
    sentence = _sentence_around_pos_v16(work, pos) if '_sentence_around_pos_v16' in globals() else near
    if not ctx:
        return False

    explicit_sc = _has_explicit_high_sc_tc_near_value_v18(work, pos)

    # Модельные/гипотетические оценки отбрасываем даже при наличии слова Tc,
    # если плохая формулировка находится локально около выбранного числа.
    if _FALSE_TC_MODEL_CONTEXT_RE_V18.search(near):
        return True

    if not explicit_sc:
        if _FALSE_TC_NON_SC_TRANSITION_RE_V18.search(ctx) or _FALSE_TC_STRUCTURAL_CONTEXT_RE_V16.search(sentence):
            return True
        if _FALSE_TC_MEASUREMENT_CONTEXT_RE_V18.search(ctx):
            return True
        if _FALSE_TC_MODEL_CONTEXT_RE_V18.search(ctx):
            return True
        # Generic critical/transition temperature выше 100 K слишком опасны:
        # часто это TN/Ts/структурный/магнитный переход.
        if _GENERIC_HIGH_TRANSITION_TEMP_RE_V18.search(near):
            return True
        # Одиночные высокие температуры в подписи рисунка/графика без явного Tc.
        if re.search(r"\b(?:Fig\.|Figure|inset|plot|curve|spectrum|spectra|temperature\s+dependence)\b", ctx, re.I):
            return True

    return False




# ------------------------ V19: жесткая чистка ложных высоких температур ------------------------

# Плохие локальные контексты, которые должны побеждать даже наличие "Tc/TC" рядом,
# потому что в статьях часто пишут Curie temperature TC, TN/TS/TLTT/Tnem и т.п.
_FALSE_TC_HARD_LOCAL_NON_SC_RE_V19 = re.compile(
    r"(?:"
    r"\b(?:ferromagnetic|ferri\s*magnetic|weak[-\s]*ferromagnetic|antiferromagnetic|AFM|AF)\b"
    r"|\b(?:Curie|N[ée]el|Neel)\s+(?:temperature|transition)\b"
    r"|\b(?:magnetic\s+(?:ordering\s+)?temperature|magnetic\s+order|magnetic\s+transition|magnetic\s+phase)\b"
    r"|\b(?:ordering\s+of\s+(?:Ru|Fe|Mn|Cu|Co|Ni)\s+(?:ions|moments)|ordered\s+moment)\b"
    r"|\b(?:T\s*[_\-\{\(\[]?\s*(?:N|M|s|S|LTT|TO|IC|CDW|nem|peak|ms|SM|0|p)\s*[\}\)\]]?|TN|TM|Ts|TS|TLTT|TTO|TIC|TCDW|Tnem|Tpeak|Tms|TSM|T0|Tp)\b|\bT\s*(?:\*|∗|⋆|⁎|﹡|\\ast)"
    r"|\b(?:structural|structural/magnetic|orthorhombic|tetragonal|triclinic|crystallographic|lattice)\b"
    r"|\b(?:spin[-\s]*density[-\s]*wave|\bSDW\b|charge[-\s]*density[-\s]*wave|\bCDW\b|IC[-\s]*CDW|density[-\s]*wave)\b"
    r"|\b(?:isomer\s+shift|M[öo]ssbauer|EXAFS|diffraction|Rietveld|neutron\s+scattering|RXS|RIXS|NQR|NMR|µSR|muon|EPR|ESR)\b"
    r")",
    re.I,
)

_FALSE_TC_HARD_LOCAL_MEASUREMENT_RE_V19 = re.compile(
    r"(?:"
    r"\b(?:measured|recorded|performed|taken|collected|acquired|cleaved)\s+(?:from|at|between|near|around)\b"
    r"|\b(?:measured\s+from|from)\s+\d+(?:\.\d+)?\s*K\s+(?:down\s+to|to|up\s+to)\b"
    r"|\b(?:between|range\s+of)\s+\d+(?:\.\d+)?\s*(?:K\s*)?(?:and|to|-)\s+\d+(?:\.\d+)?\s*K\b"
    r"|\b(?:at\s*T\s*=|atT\s*=|T\s*=)\s*\d+(?:\.\d+)?\s*K\b"
    r"|\b(?:for\s+T\s*[><]|T\s*[><]|below|above|down\s+to|up\s+to)\s*(?:about\s+|∼\s*|~\s*)?\d+(?:\.\d+)?\s*K\b"
    r"|\btemperatures?\s*[:=]\s*|\btemperature[-\s]*(?:dependence|variation|evolution|range|dependent)\b"
    r"|\b(?:Fig\.|Figure|inset|panel|plot|curve|spectrum|spectra|topography|image|data\s+set|energy\s+scans?)\b"
    r"|\b(?:thermal\s+expansion|magnetoresistance|Hall\s+coefficient|Seebeck|thermopower|specific\s+heat|heat\s+capacity|resistivity\s+anomaly|susceptibility)\b"
    r"|\b(?:coherence\s+at|coherent\s+at|signal|intensity|peak|maximum|minimum|goes\s+to\s+almost\s+zero)\b"
    r")",
    re.I,
)

_FALSE_TC_HARD_LOCAL_MODEL_RE_V19 = re.compile(
    r"(?:"
    r"\b(?:computed|calculated|calculation|predicted|prediction|predicts|model(?:ed|ling)?|theoretical|simulation|numerical\s+solution)\b"
    r"|\b(?:framework\s+identified|candidate|produced\s+if|if\s+we\s+take|assuming|hypothetical|would|could|exceeds?|too\s+high|unreasonably\s+large)\b"
    r"|\b(?:Tc\s*,?\s*(?:max|pk|cnt)|THT|Fermi\s+temperature|T\s*[_\-\{\(\[]?\s*F\s*[\}\)\]]?|coupling\s+constant|lambda|λ|0\.165\s*J|J\s*[≈~])\b"
    r"|\b(?:predicted\s+by|found\s+to\s+exceed|of\s+the\s+order\s+of|record[-\s]*highest.*under\s+pressure)\b"
    r")",
    re.I,
)

_FALSE_TC_BIBLIOGRAPHY_NOISE_RE_V19 = re.compile(
    r"(?:"
    r"\b\d{2,3}\s*K\.\s+[A-Z][A-Za-z\-]{2,}\s*,"  # 144K. Maeda
    r"|\bPhys\.\s+Rev\.\s+[A-Z]?\s*\d+\s*,\s*\d{3,}\b"
    r"|\barXiv\s*:\s*\d{4}\.\d+\b"
    r"|\b(?:References|REFERENCES|Bibliography)\b"
    r")",
    re.I,
)


def _is_temperature_list_or_figure_noise_v19(work: str, pos: int, value: float | None = None) -> bool:
    """Отсекает температуры из подписей рисунков/таблиц и списков температур.

    Типичные случаи: "250K 150K 50K", "Tc Tc 150K 80 120 145K T*", оси графиков,
    DMDC/MDC/EDC, spectra/panels. Если около самого числа есть явное "Tc=150 K",
    не срабатывает.
    """
    try:
        val = float(value) if value is not None else None
    except Exception:
        val = None
    if val is None:
        return False

    near = _false_tc_near_value_window_v13(work, pos, radius=170)
    if _has_explicit_high_sc_tc_near_value_v18(work, pos):
        # Явное Tc=... около самого числа оставляем, даже если вокруг есть другие температуры.
        return False

    temps = re.findall(r"\d{1,3}(?:\.\d+)?\s*K\b", near, re.I)
    compact = re.sub(r"\s+", " ", near)

    has_plot_noise = re.search(
        r"\b(?:Fig\.?|Figure|panel|PAPERS|DMDC|MDC|EDC|arb\.\s*units|Energy|k-k|no\s+gap|gap\s+present|"
        r"spectra|spectrum|curve|plot|onset|T\s*(?:\*|∗|⋆|⁎|﹡)|Tpeak|Tcdw|Tnem)\b",
        compact,
        re.I,
    )
    if len(temps) >= 3 and has_plot_noise:
        return True

    # Случай, когда вокруг числа много температур без единицы K в каждой позиции,
    # но есть явная подпись графика и маркеры T*/Tpeak/Tc Tc.
    numeric_tokens = re.findall(r"\b\d{2,3}\b", compact)
    if len(numeric_tokens) >= 5 and has_plot_noise and re.search(r"\b(?:Tc\s+Tc|Tpeak|T\s*(?:\*|∗|⋆|⁎|﹡)|DMDC|MDC|EDC)\b", compact, re.I):
        return True

    return False

# Если есть явно хороший Tc, но в этом же локальном окне есть более сильный плохой маркер
# Curie/TN/TS/TLTT/Tnem/measurement/model, то значение нельзя использовать как Tc.
def _is_hard_false_tc_context_v19(work: str, pos: int, value: float | None = None) -> bool:
    try:
        val = float(value) if value is not None else None
    except Exception:
        val = None

    near = _false_tc_near_value_window_v13(work, pos, radius=150)
    ctx = _false_tc_context_window_v13(work, pos, radius=360)
    sentence = _sentence_around_pos_v16(work, pos, radius=520) if '_sentence_around_pos_v16' in globals() else near
    local = " ".join(part for part in (near, sentence) if part)

    if not local:
        return False

    # 1) Библиография / склейка номера ссылки с фамилией: 144K. Maeda и похожее.
    if _FALSE_TC_BIBLIOGRAPHY_NOISE_RE_V19.search(local):
        return True

    # 1.5) Списки температур и подписи графиков/рисунков.
    if _is_temperature_list_or_figure_noise_v19(work, pos, value):
        return True

    # 2) Curie/magnetic/structural обозначения должны побеждать даже explicit TC/Tc.
    if _FALSE_TC_HARD_LOCAL_NON_SC_RE_V19.search(local):
        # Исключение: если в том же предложении прямо есть "superconducting transition temperature Tc=..."
        # И около числа нет Curie/TN/TS/TM. Это защищает нормальные формулировки с двумя Tc в предложении.
        around_number = _false_tc_near_value_window_v13(work, pos, radius=55)
        if re.search(r"\bsuperconduct(?:ing|ive|ivity)?\s+(?:critical\s+)?transition(?:\s+temperature)?\b", sentence, re.I) and not re.search(
            r"\b(?:Curie|ferromagnetic|magnetic\s+order|TN|TM|Ts|TS|T\s*[_\-\{\(\[]?\s*(?:N|M|s|S|LTT|TO|IC|nem|ms|SM|0|p))\b",
            around_number,
            re.I,
        ):
            return False
        return True

    if val is not None and val > 100.0:
        # 3) Температуры измерений/графиков/диапазонов выше 100 K.
        if _FALSE_TC_HARD_LOCAL_MEASUREMENT_RE_V19.search(local) or _FALSE_TC_HARD_LOCAL_MEASUREMENT_RE_V19.search(ctx):
            return True

        # 4) Модельные/теоретические/predicted значения выше 100 K.
        if _FALSE_TC_HARD_LOCAL_MODEL_RE_V19.search(local) or _FALSE_TC_HARD_LOCAL_MODEL_RE_V19.search(ctx):
            return True

        # 5) Generic "critical/transition temperature" без явного superconducting рядом с самим числом.
        if re.search(r"\b(?:critical\s+temperature|transition\s+temperature)\b", local, re.I) and not _has_explicit_high_sc_tc_near_value_v18(work, pos):
            return True

    return False

def _filter_false_tc_candidates_v13(work: str, candidates):
    filtered = []
    for cand in candidates or []:
        try:
            _score, value, pos = cand
        except Exception:
            filtered.append(cand)
            continue
        if _is_false_tc_context_v13(work, pos, value):
            continue
        if _is_hard_false_tc_context_v19(work, pos, value):
            continue
        if _is_false_structural_transition_context_v16(work, pos, value):
            continue
        if _is_false_high_tc_context_v18(work, pos, value):
            continue
        filtered.append(cand)
    return filtered


# ------------------------ Ограничение верхней границы Tc  ------------------------




def _filter_tc_upper_bound_candidates_v14(candidates):
    filtered = []
    for cand in candidates or []:
        try:
            _score, value, _pos = cand
            value_f = float(value)
        except Exception:
            filtered.append(cand)
            continue
        if value_f > _TC_MAX_K_NORMAL_PRESSURE_V14:
            continue
        filtered.append(cand)
    return filtered


def _extract_direct_tc_candidates(
    work: str,
    material_status: str,
    has_specific_material: bool,
):
    """
    Возвращает финальный список прямых-кандидатов Tc
    """

    candidates = _extract_direct_tc_candidates_base(
        work,
        material_status,
        has_specific_material,
    )
    candidates = _filter_false_tc_candidates_v13(work, candidates)
    candidates = _filter_tc_upper_bound_candidates_v14(candidates)

    return candidates


def _extract_general_candidates(work: str, material, material_status: str):
    """
    Возвращает финальный список общих-кандидатов Tc
    """

    candidates = _extract_general_candidates_base(
        work,
        material,
        material_status,
    )
    candidates = _filter_false_tc_candidates_v13(work, candidates)
    candidates = _filter_tc_upper_bound_candidates_v14(candidates)

    return candidates


# ------------------------ Финальная проверка ------------------------

_FALSE_TC_DOC_LANDAU_RE_V15 = re.compile(
    r"\bLandau\s*[-–—]?\s*Ott\b",
    re.I,
)

_FALSE_TC_DOC_FIELD_TOPIC_RE_V15 = re.compile(
    r"\b(?:upper\s+critical\s+field|H\s*[_\-\{\(\[]?\s*c\s*2\s*[\}\)\]]?|Hc2)\b",
    re.I,
)

_FALSE_TC_DOC_TSTAR_RE_V15 = re.compile(
    r"(?:"
    r"\bT\s*(?:\*|∗|⋆|⁎|﹡|\\ast)\s*c\b|"
    r"\bT\s*(?:\^\s*(?:\*|∗)|<sup>\s*(?:\*|∗)\s*</sup>)\s*c?\b|"
    r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:\^\s*(?:\*|∗)|(?:\*|∗)|<sup>\s*(?:\*|∗)\s*</sup>)"
    r")",
    re.I,
)

_FALSE_TC_DOC_PARAMETER_RE_V15 = re.compile(
    r"\b(?:critical\s+temperature\s+parameter|temperature\s+parameter|mixed\s+state|"
    r"zero[-\s]+resistivity\s+(?:critical\s+)?temperature|"
    r"extrapolat(?:e[sd]?|ing|ion(?:s)?)\b|vanish(?:es|ed|ing)?\s+at)\b",
    re.I,
)

_FALSE_TC_DOC_DISAMBIGUATION_RE_V15 = re.compile(
    r"\b(?:above\s+the\s+zero[-\s]+resistivity|not\s+(?:the\s+)?complete\s+suppression|"
    r"not\s+(?:an?\s+)?ordinary\s+Tc|does\s+not\s+correspond|does\s+not\s+coincide|"
    r"mixed\s+state\s+disappears?|disappearance\s+of\s+the\s+mixed\s+state)\b",
    re.I,
)

_EXPLICIT_ORDINARY_TC_VALUE_RE_V15 = re.compile(
    r"(?:"
    r"\bT\s*[_\-\{\(\[]?\s*c\s*[\}\)\]]?\s*(?:=|≈|~|:)?\s*(?P<v1>\d+(?:\.\d+)?)\s*K\b|"
    r"\bTc\s*(?:=|≈|~|:)?\s*(?P<v2>\d+(?:\.\d+)?)\s*K\b|"
    r"\bsuperconduct(?:ing|ive|ivity)?\s+transition(?:\s+temperature)?[^\.\n]{0,80}(?P<v3>\d+(?:\.\d+)?)\s*K\b|"
    r"\btransition\s+temperature[^\.\n]{0,80}(?P<v4>\d+(?:\.\d+)?)\s*K\b|"
    r"\bzero\s+resist(?:ance|ivity)\s+transition\s+temperature[^\.\n]{0,80}(?P<v5>\d+(?:\.\d+)?)\s*K\b"
    r")",
    re.I,
)


def _false_tc_document_head_v15(work: str, chars: int = 9000) -> str:
    if not work:
        return ""
    try:
        work = _strip_reference_tail_tc(work)
    except Exception:
        pass
    return work[:chars]


def _is_false_tc_document_topic_v15(work: str) -> bool:
    head = _false_tc_document_head_v15(work)
    if not head:
        return False

    has_landau = bool(_FALSE_TC_DOC_LANDAU_RE_V15.search(head))
    has_field = bool(_FALSE_TC_DOC_FIELD_TOPIC_RE_V15.search(head))
    has_tstar = bool(_FALSE_TC_DOC_TSTAR_RE_V15.search(head))
    has_param = bool(_FALSE_TC_DOC_PARAMETER_RE_V15.search(head))
    has_disambig = bool(_FALSE_TC_DOC_DISAMBIGUATION_RE_V15.search(head))

    # относятся к T*c или параметрам Hc2 или mixed, а не к обычной Tc.
    if has_landau and (has_field or has_tstar or has_param or has_disambig):
        return True
    if has_field and (has_tstar or has_param or has_disambig):
        return True
    if has_tstar and (has_param or has_disambig):
        return True

    return False


def _is_value_explicit_ordinary_tc_v15(work: str, value: float) -> bool:
    if value is None:
        return False
    try:
        target = float(value)
    except Exception:
        return False

    for m in _EXPLICIT_ORDINARY_TC_VALUE_RE_V15.finditer(work or ""):
        raw = next((m.group(name) for name in ("v1", "v2", "v3", "v4", "v5") if m.group(name)), None)
        if raw is None:
            continue
        try:
            found = float(raw)
        except Exception:
            continue
        if abs(found - target) > 1e-6:
            continue

        local = work[max(0, m.start() - 80): min(len(work), m.end() + 80)]

        if _FALSE_TC_STAR_RE_V13.search(local):
            continue
        if _FALSE_TC_PARAMETER_RE_V15.search(local):
            continue
        if _FALSE_TC_HC2_FIELD_RE_V13.search(local):
            continue
        if _FALSE_TC_DOC_LANDAU_RE_V15.search(local):
            continue
        return True

    return False


def _compact_tc_evidence_text(text: str, max_len: int = 700) -> str:
    """Нормализует предложение/контекст, из которого был выбран Tc."""

    value = re.sub(r"\s+", " ", text or "").strip()
    if len(value) <= max_len:
        return value
    return value[: max_len - 1].rstrip() + "…"


def _tc_sentence_around_pos(work: str, pos: int) -> str:
    """Возвращает предложение вокруг выбранной температуры."""

    try:
        sentence = _sentence_around_pos_v16(work, pos)
    except Exception:
        left = max(work.rfind(sep, 0, pos) for sep in (".", "!", "?", "\n", ";"))
        left = left + 1 if left >= 0 else max(0, pos - 420)
        rights = [work.find(sep, pos, min(len(work), pos + 420)) for sep in (".", "!", "?", "\n", ";")]
        rights = [x for x in rights if x >= 0]
        right = min(rights) if rights else min(len(work), pos + 420)
        sentence = work[left:right]
    return _compact_tc_evidence_text(sentence)


def _tc_context_around_pos(work: str, pos: int, radius: int = 260) -> str:
    """Возвращает более широкий контекст вокруг выбранной температуры."""

    if not work:
        return ""
    pos = max(0, min(len(work), int(pos or 0)))
    context = work[max(0, pos - radius): min(len(work), pos + radius)]
    return _compact_tc_evidence_text(context, max_len=900)


def _make_tc_evidence_result(
    *,
    work: str,
    score: float,
    value: float,
    pos: int,
    candidate_kind: str,
) -> dict:
    """Собирает результат извлечения Tc вместе с предложением-доказательством."""

    return {
        "tc_K": float(value),
        "tc_evidence": _tc_sentence_around_pos(work, pos),
        "tc_evidence_context": _tc_context_around_pos(work, pos),
        "tc_evidence_kind": candidate_kind,
        "tc_evidence_score": round(float(score), 3),
    }


def _extract_tc_K_with_evidence_base(text: str, material=None, material_status: str = None):
    """Базовый выбор Tc с evidence, без финальной документной проверки."""

    if not text:
        return None

    if material_status is None:
        ranked_materials = extract_materials(text, with_counts=False, main_only=False)
        material, material_status = detect_material_status(text, ranked_materials)

    work = _strip_reference_tail_tc(text)
    has_specific_material = _material_is_specific(material, material_status)

    direct = _extract_direct_tc_candidates(work, material_status or "material_not_found", has_specific_material)
    if direct:
        score, value, pos = direct[0]
        return _make_tc_evidence_result(
            work=work,
            score=score,
            value=value,
            pos=pos,
            candidate_kind="direct",
        )

    general = _extract_general_candidates(work, material, material_status or "material_not_found")
    if not general:
        return None

    best_score, best_val, best_pos = general[0]

    if material_status != "done":
        if best_score < 8.0:
            return None
    else:
        if best_score < 1.5:
            return None

    return _make_tc_evidence_result(
        work=work,
        score=best_score,
        value=best_val,
        pos=best_pos,
        candidate_kind="general",
    )


def extract_tc_K_with_evidence(text: str, material=None, material_status: str = None):
    """Возвращает Tc вместе с предложением, из которого температура была выбрана.

    Старый extract_tc_K оставлен совместимым и возвращает только число.
    Эту функцию удобно использовать для записи в JSONB полей:
    tc_K, tc_evidence, tc_evidence_context, tc_evidence_kind, tc_evidence_score.
    """

    if not text:
        return None

    work = _strip_reference_tail_tc(text)
    result = _extract_tc_K_with_evidence_base(
        text,
        material=material,
        material_status=material_status,
    )

    if result is None:
        return None

    if _is_false_tc_document_topic_v15(work) and not _is_value_explicit_ordinary_tc_v15(work, result["tc_K"]):
        return None

    return result


def extract_tc_K(text: str, material=None, material_status: str = None):
    """Возвращает только Tc для обратной совместимости со старым кодом."""

    result = extract_tc_K_with_evidence(
        text,
        material=material,
        material_status=material_status,
    )
    if result is None:
        return None
    return result["tc_K"]
