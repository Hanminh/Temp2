import re
from soe_vinorm import SoeNormalizer

normalizer = SoeNormalizer()

def read_number(n: str) -> str:
    """Đọc số sang chữ tiếng Việt"""
    return normalizer.normalize(n)

def normalize_time(text: str) -> str:
    """
    Normalize thời gian trong câu tiếng Việt
    """

    # ---------- 19h30 / 7h15 ----------
    def repl_h_m(match):
        h = match.group(1)
        m = match.group(2)
        return f"{read_number(h)} giờ {read_number(m)} phút"

    text = re.sub(
        r"\b(\d{1,2})h(\d{1,2})\b",
        repl_h_m,
        text,
        flags=re.IGNORECASE
    )

    # ---------- 7h ----------
    def repl_h(match):
        h = match.group(1)
        return f"{read_number(h)} giờ"

    text = re.sub(
        r"\b(\d{1,2})h\b",
        repl_h,
        text,
        flags=re.IGNORECASE
    )

    # ---------- 19:30 / 07:05 ----------
    def repl_colon(match):
        h = match.group(1)
        m = match.group(2)
        return f"{read_number(h)} giờ {read_number(m)} phút"

    text = re.sub(
        r"\b(\d{1,2}):(\d{1,2})\b",
        repl_colon,
        text
    )

    # ---------- 3 giờ 15 ----------
    def repl_gio_phut(match):
        h = match.group(1)
        m = match.group(2)
        return f"{read_number(h)} giờ {read_number(m)} phút"

    text = re.sub(
        r"\b(\d{1,2})\s*giờ\s*(\d{1,2})\b",
        repl_gio_phut,
        text,
        flags=re.IGNORECASE
    )

    # ---------- 15 phút ----------
    def repl_min(match):
        m = match.group(1)
        return f"{read_number(m)} phút"

    text = re.sub(
        r"\b(\d{1,2})\s*phút\b",
        repl_min,
        text,
        flags=re.IGNORECASE
    )

    # ---------- 2 tiếng rưỡi ----------
    def repl_half(match):
        h = match.group(1)
        return f"{read_number(h)} giờ rưỡi"

    text = re.sub(
        r"\b(\d{1,2})\s*(tiếng|giờ)\s*rưỡi\b",
        repl_half,
        text,
        flags=re.IGNORECASE
    )

    return text
