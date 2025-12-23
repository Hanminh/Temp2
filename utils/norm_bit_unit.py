import re

UNIT_MAP = {
    r"\bki\s*l[ôo]\s*b[ií]t\b": "kb",
    r"\bkilob[ií]t\b": "kb",

    r"\bm[êe]\s*ga\s*b[ií]t\b": "mb",
    r"\bmegab[ií]t\b": "mb",
}

def normalize_bit_unit(text: str) -> str:
    text_norm = text.lower()

    for pattern, repl in UNIT_MAP.items():
        text_norm = re.sub(pattern, repl, text_norm)

    # chuẩn hóa khoảng trắng
    text_norm = re.sub(r"\s+", " ", text_norm).strip()
    return text_norm
