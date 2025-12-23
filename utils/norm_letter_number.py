import re
from soe_vinorm import SoeNormalizer

normalizer = SoeNormalizer()

def normalize_letter_number(text: str) -> str:
    """
    - Chèn dấu cách giữa chữ và số nếu liền nhau
    - Chỉ normalize số
    """

    # 1️⃣ Chèn space giữa chữ và số (2 chiều)
    text = re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', text)
    text = re.sub(r'(?<=\d)(?=[A-Za-z])', ' ', text)

    # 2️⃣ Normalize từng số độc lập
    def repl_num(match):
        return normalizer.normalize(match.group())

    text = re.sub(r'\b\d+\b', repl_num, text)

    # 3️⃣ Chuẩn hoá space
    text = re.sub(r'\s+', ' ', text).strip()

    return text
