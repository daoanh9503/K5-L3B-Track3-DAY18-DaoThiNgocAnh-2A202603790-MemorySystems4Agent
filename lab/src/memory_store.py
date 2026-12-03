from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# Helper cho sẵn trong `vi_text.py` (nếu có). Module này vẫn chạy độc lập nếu không import được,
# vì toàn bộ logic so khớp bên dưới dùng helper nội bộ (giữ nguyên dấu tiếng Việt).
try:  # chạy như một package (vd: `lab.memory`)
    from .vi_text import find_known_locations as _vi_find_known_locations  # type: ignore
except ImportError:  # pragma: no cover - phụ thuộc cấu trúc thư mục
    try:
        from vi_text import find_known_locations as _vi_find_known_locations  # type: ignore
    except ImportError:
        _vi_find_known_locations = None

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


# ---------------------------------------------------------------------------
# Token estimate
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng số token: ~4 ký tự / token, tối thiểu 1 nếu có nội dung."""

    if not text:
        return 0
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Text helpers (nội bộ)
# ---------------------------------------------------------------------------


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    without = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return without.replace("đ", "d").replace("Đ", "D")


def _split_sentences(text: str) -> list[str]:
    text = _nfc(text).replace("\r", "\n")
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


_CLAUSE_SPLIT_RE = re.compile(
    r"\s*[,;:]\s+"
    r"|\s+(?:nhưng mà|nhưng|tuy nhiên|song)\s+"
    r"|\s+mà\s+(?=(?:giờ|bây giờ|hiện|nay|đã|chuyển|đang)\b)"
    r"|\s+chứ\s+(?=(?:không|chẳng|chả|đâu)\b)"
    r"|\s+(?=(?:giờ|bây giờ|hiện giờ|hiện tại|nay)\s+(?:thì\s+)?(?:tôi|mình|em|tớ|đã|đang|chuyển|là|làm|sống|ở)\b)",
    re.IGNORECASE,
)


def _split_clauses(sentence: str) -> list[str]:
    return [c.strip(" .!?…") for c in _CLAUSE_SPLIT_RE.split(sentence) if c and c.strip(" .!?…")]


_QUESTION_RE = re.compile(
    r"\b(?:là gì|là ai|ở đâu|bao nhiêu|mấy giờ|thế nào|như nào|tại sao|vì sao|có nhớ|nhớ không|"
    r"còn nhớ|tên gì|làm gì|thích gì|uống gì|ăn gì|nghề gì|con gì|đúng không|phải không|được không)\b"
    r"|^(?:bạn|cậu)\s+(?:có\s+)?(?:nhớ|biết|còn nhớ)\b",
    re.IGNORECASE,
)

_NOISE_RE = re.compile(
    r"chỉ là\s+(?:một\s+)?(?:câu\s+)?(?:đùa|nói đùa|giỡn)|\bđùa\s+(?:thôi|đấy|đó|chút|tí|chơi)\b"
    r"|\bnói đùa\b|\bgiỡn\s+(?:thôi|chơi)\b|\bchỉ là nơi\b"
    r"|\bchỉ\s+(?:là\s+)?(?:đi|ghé|ra|vào|bay)\s+(?:\w+\s+)?(?:họp|công tác|du lịch|chơi)\b"
    r"|\bđi công tác\b|\bgiả sử\b|\bgiả dụ\b|\bví dụ như\b|\bchẳng hạn\b|^nếu\b|\bnếu như\b"
    r"|\btrong phim\b|\bkhông có thật\b|\bkhông phải thật\b"
    r"|\b(?:bạn|vợ|chồng|anh|chị|em|sếp|bố|mẹ)\s+(?:tôi|mình|tớ|em)\b|\bđồng nghiệp\b",
    re.IGNORECASE,
)

_REFERENTIAL_RE = re.compile(r"\b(?:đó|đấy|vậy|này|câu trên|vừa rồi|lúc nãy|nãy)\b", re.IGNORECASE)

_NEGATION_RE = re.compile(
    r"\b(?:không còn|chẳng còn|chả còn|không phải|thôi không|không\s+(?:\S+\s+){0,4}nữa|"
    r"đã nghỉ|nghỉ làm|bỏ (?:uống|ăn|nghề|nuôi)|không thích|chẳng thích|ghét|"
    r"trước đây|trước kia|hồi trước|ngày trước|ngày xưa|lúc đầu|ban đầu|đã từng|từng\s+(?:sống|ở|làm|là|thích|nuôi|uống|ăn))\b",
    re.IGNORECASE,
)

_KNOWN_LOCATIONS = (
    "TP.HCM", "TP HCM", "TPHCM", "Thành phố Hồ Chí Minh", "Hồ Chí Minh", "Sài Gòn", "Hà Nội",
    "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Huế", "Nha Trang", "Đà Lạt", "Vũng Tàu", "Biên Hòa",
    "Biên Hoà", "Quy Nhơn", "Hội An", "Bắc Ninh", "Thủ Đức", "Bình Dương", "Đồng Nai",
    "Quảng Ninh", "Hạ Long", "Vinh", "Nghệ An", "Thanh Hóa", "Phú Quốc", "Buôn Ma Thuột",
    "Singapore", "Tokyo", "Seoul", "Bangkok", "Sydney", "Melbourne", "Paris", "London",
    "Berlin", "New York", "San Francisco", "Seattle", "Toronto",
)

_PROFESSION_HINTS = (
    "kỹ sư", "kĩ sư", "lập trình viên", "developer", "engineer", "dev ", "giáo viên", "giảng viên",
    "bác sĩ", "y tá", "dược sĩ", "sinh viên", "học sinh", "nghiên cứu sinh", "nhà nghiên cứu",
    "nghiên cứu viên", "researcher", "data scientist", "data analyst", "data engineer",
    "nhà khoa học dữ liệu", "chuyên viên", "nhân viên", "designer", "nhà thiết kế", "tester",
    "qa", "product manager", "product owner", "project manager", "quản lý", "trưởng nhóm",
    "tech lead", "giám đốc", "kế toán", "luật sư", "freelancer", "founder", "ceo", "cto",
    "ml engineer", "mlops engineer", "mlops", "ai engineer", "backend", "frontend", "fullstack", "full-stack", "devops",
    "sre", "marketer", "kiến trúc sư", "nhà báo", "phóng viên", "họa sĩ", "nhiếp ảnh gia",
    "solution architect", "software", "analyst", "consultant", "tư vấn viên", "giáo sư",
)

_TECH_HINTS = (
    "python", "ai", "ml", "llm", "rag", "agent", "machine learning", "deep learning", "nlp",
    "học máy", "học sâu", "trí tuệ nhân tạo", "data", "dữ liệu", "backend", "frontend", "react",
    "rust", "golang", "go ", "java", "typescript", "javascript", "kubernetes", "docker", "cloud",
    "devops", "database", "sql", "langchain", "langgraph", "vector", "embedding", "transformer",
    "prompt", "mlops", "computer vision", "thị giác máy tính", "security", "bảo mật", "blockchain",
    "web", "api", "microservice", "hệ thống phân tán", "distributed", "memory", "fine-tun",
    "kỹ thuật", "lập trình", "thuật toán", "toán", "robot",
)

_DRINK_HINTS = (
    "cà phê", "cafe", "café", "coffee", "trà", "tea", "bạc xỉu", "sinh tố", "nước ép", "bia",
    "rượu", "vang", "matcha", "latte", "cappuccino", "espresso", "americano", "cacao", "ca cao",
    "sữa", "nước dừa", "nước cam", "chanh", "soda", "coca", "pepsi", "smoothie", "kombucha",
    "trà sữa", "milo", "nước mía", "đồ uống",
)

_FOOD_HINTS = (
    "phở", "bún", "cơm", "bánh", "mì", "miến", "hủ tiếu", "lẩu", "gỏi", "nem", "chả", "pizza",
    "sushi", "ramen", "pasta", "burger", "gà", "bò", "heo", "lợn", "cá", "tôm", "cua", "ốc",
    "hải sản", "xôi", "cháo", "chè", "kem", "salad", "nướng", "kimchi", "dimsum", "dim sum",
    "steak", "bít tết", "đồ chay", "món", "rau",
)

_PET_ANIMALS = r"(?:chó|mèo|cún|chim|cá|thỏ|hamster|rùa|vẹt|chuột|husky|corgi|poodle|alaska|shiba|golden)"

_STYLE_HINTS = re.compile(
    r"\b(?:ngắn|gọn|chi tiết|súc tích|dễ hiểu|từng bước|bullet|gạch đầu dòng|ví dụ|tiếng việt|"
    r"tiếng anh|thân thiện|trang trọng|đầy đủ|code|markdown|thẳng vào|trực tiếp|đơn giản)\b",
    re.IGNORECASE,
)

_CUT_RE = re.compile(
    r"\s+(?:vì|bởi vì|bởi|do|nhưng|tuy nhiên|nên|để|mỗi|hằng|hàng ngày|hàng sáng|khi|lúc|"
    r"từ khi|từ năm|được|vào buổi|buổi|hôm nay|hôm qua)\s+.*$",
    re.IGNORECASE,
)
_TRAILING_RE = re.compile(
    r"(?:\s+(?:rồi|nhé|nha|nhá|á|ạ|đó|đấy|nữa|lắm|nhất|thôi|luôn|cả|hết|ấy|vậy|hen|nè|đi|"
    r"cơ|mà|thế|hiện tại|bây giờ))+$",
    re.IGNORECASE,
)


def _has_hint(value: str, hints: tuple[str, ...], at_start: bool = False) -> bool:
    low = f"{value.lower().strip()} "
    if at_start:
        # So khớp trọn từ: "cá" không được khớp "cách"/"các".
        return any(re.match(rf"{re.escape(h.strip())}(?!\w)", low) for h in hints)
    return any(re.search(rf"(?<!\w){re.escape(h.strip())}(?!\w)", low) for h in hints)


def _clean_value(value: str, keep_commas: bool = False, max_len: int = 120) -> str | None:
    value = _nfc(value)
    value = re.split(r"[;!?\n]|\.(?=\s|$)" if keep_commas else r"[;!?\n,]|\.(?=\s|$)", value, maxsplit=1)[0]
    if not keep_commas:
        value = re.split(r"\s+(?:và|với)\s+(?:tôi|mình|em|tớ)\b", value, maxsplit=1)[0]
    value = _CUT_RE.sub("", value)
    value = re.sub(r"^(?:là|nhất là|nhất|:|-)\s+", "", value.strip(), flags=re.IGNORECASE)
    value = _TRAILING_RE.sub("", value)
    value = value.strip(" \t\"'“”‘’()[]-:,")
    value = re.sub(r"\s+", " ", value)
    if not value:
        return None
    return value[:max_len].rstrip()


def _is_capitalized(word: str) -> bool:
    word = word.strip("\"'“”‘’()[],")
    return bool(word) and word[0].isupper()


def _leading_proper_noun(text: str, max_words: int = 5) -> str | None:
    words: list[str] = []
    for raw in text.split():
        word = raw.strip("\"'“”‘’()[],!?;")
        if not word or not _is_capitalized(word):
            break
        words.append(word.rstrip("."))
        if len(words) >= max_words or raw.endswith((",", ";", "!", "?")):
            break
    return " ".join(words) or None


def _find_locations(text: str) -> list[str]:
    found: list[tuple[int, str]] = []
    low = text.lower()
    for loc in _KNOWN_LOCATIONS:
        idx = low.find(loc.lower())
        if idx >= 0:
            found.append((idx, text[idx: idx + len(loc)]))
    if not found and _vi_find_known_locations is not None:
        try:
            extra = _vi_find_known_locations(text)
            if isinstance(extra, (list, tuple, set)):
                found.extend((low.find(str(x).lower()), str(x)) for x in extra if str(x).strip())
        except Exception:  # helper ngoài có thể có chữ ký khác — bỏ qua an toàn
            pass
    found.sort(key=lambda x: (x[0] if x[0] >= 0 else 10**6, -len(x[1])))
    return [loc for _, loc in found]


# ---------------------------------------------------------------------------
# Profile extraction
# ---------------------------------------------------------------------------

_SELF = r"(?:tôi|mình|em|tớ|tao|anh|chị)"
_I = re.IGNORECASE

_NAME_PATTERNS = (
    (re.compile(rf"\btên\s+(?:của\s+)?{_SELF}\s+(?:là\s+)?(?P<v>.+)", _I), True),
    (re.compile(rf"\b{_SELF}\s+tên\s+(?:là\s+)?(?P<v>.+)", _I), True),
    (re.compile(rf"\bgọi\s+{_SELF}\s+là\s+(?P<v>.+)", _I), True),
    (re.compile(r"\bmy name is\s+(?P<v>.+)", _I), True),
    (re.compile(rf"(?:^|\s){_SELF}\s+là\s+(?P<v>.+)", _I), False),
)

_LOCATION_PATTERNS = (
    re.compile(r"\b(?:sống|sinh sống|định cư|cư trú)\s+(?:ở|tại)?\s*(?P<v>.+)", _I),
    re.compile(r"\b(?:chuyển|dọn)\s+(?:nhà\s+)?(?:vào|ra|đến|tới|về|sang|lên|xuống)\s+(?:sống\s+)?(?:ở\s+)?(?P<v>.+)", _I),
    re.compile(rf"\bnhà\s+{_SELF}\s+(?:ở|tại)\s+(?P<v>.+)", _I),
    re.compile(rf"(?:^|\s)(?:{_SELF}|đang|hiện|giờ|nay)\s+(?:đang\s+|hiện\s+|vẫn\s+|hiện đang\s+)*ở\s+(?P<v>.+)", _I),
    re.compile(r"\b(?:nơi ở|chỗ ở)(?:\s+hiện tại)?(?:\s+của\s+\w+)?\s+(?:là|:)\s*(?P<v>.+)", _I),
    re.compile(r"\bi (?:live|am living|'m living) in\s+(?P<v>.+)", _I),
)

_PROFESSION_PATTERNS = (
    (re.compile(r"\b(?:nghề nghiệp|nghề|công việc)(?:\s+(?:hiện tại|hiện nay|bây giờ))?(?:\s+của\s+\w+)?\s+(?:là|:)\s*(?P<v>.+)", _I), False),
    (re.compile(r"\b(?:chuyển|đổi)\s+(?:nghề\s+)?(?:sang|qua)\s+(?:làm\s+)?(?:nghề\s+)?(?:một\s+)?(?P<v>.+)", _I), True),
    (re.compile(r"\b(?:đang|hiện|giờ|nay|hiện đang)\s+làm\s+(?:nghề\s+)?(?:một\s+)?(?P<v>.+)", _I), True),
    (re.compile(rf"\b{_SELF}\s+(?:(?:hiện|giờ|bây giờ|hiện tại|đang|vẫn)\s+)*(?:là|làm)\s+(?:nghề\s+)?(?:một\s+|1\s+)?(?P<v>.+)", _I), True),
    (re.compile(r"^(?:làm|làm nghề|nghề)\s+(?:một\s+)?(?P<v>.+)", _I), True),
    (re.compile(r"\bi(?: am|'m) an?\s+(?P<v>.+)", _I), True),
)

_DRINK_PATTERNS = (
    (re.compile(r"\b(?:đồ uống|thức uống|nước uống)\s*(?:yêu thích|ưa thích|khoái|tủ|ruột)?(?:\s+nhất)?(?:\s+của\s+\w+)?\s*(?:là|:)\s*(?P<v>.+)", _I), False),
    (re.compile(r"\b(?:thích|mê|ghiền|nghiện|khoái|hay|thường|chỉ|ưa)\s+uống\s+(?P<v>.+)", _I), False),
)

_FOOD_PATTERNS = (
    (re.compile(r"\b(?:món ăn|món|đồ ăn)\s*(?:yêu thích|ưa thích|khoái khẩu|tủ|ruột|khoái)(?:\s+nhất)?(?:\s+của\s+\w+)?\s*(?:là|:)\s*(?P<v>.+)", _I), False),
    (re.compile(r"\b(?:thích|mê|ghiền|nghiện|khoái|hay|thường|ưa)\s+ăn\s+(?P<v>.+)", _I), False),
)

_LIKE_RE = re.compile(
    r"\b(?:thích|mê|ghiền|nghiện|khoái|yêu(?!\s+cầu)|ưa)\s+(?:nhất\s+)?(?:là\s+)?(?P<v>.+)", _I
)

_PET_PATTERNS = (
    re.compile(r"\b(?:thú cưng|pet)(?:\s+của\s+\w+)?\s+(?:là|:)\s*(?:một\s+|con\s+|bé\s+)*(?P<v>.+)", _I),
    re.compile(
        rf"\b(?:nuôi|có)\s+(?:(?P<n>một|1|hai|2|ba|3|bốn|4|mấy|vài)\s+)?(?:con|bé|em|chú|cô|chàng|nàng)?\s*"
        rf"(?P<v>{_PET_ANIMALS}\b.*)",
        _I,
    ),
)

_STYLE_PATTERNS = (
    re.compile(r"\b(?:style|phong cách|kiểu|cách)\s+(?:trả lời|phản hồi|viết|giải thích)(?:\s+(?:mong muốn|ưa thích|yêu thích))?(?:\s+của\s+\w+)?\s+(?:là|:)\s*(?P<v>.+)", _I),
    re.compile(
        r"\b(?:thích|muốn|ưu tiên|cần|hãy|cứ|nên|vui lòng|làm ơn)\s+(?:bạn\s+)?(?:được\s+)?(?:các\s+|những\s+)?(?:câu\s+)?"
        r"(?:trả lời|phản hồi|giải thích)\s+(?:của bạn\s+)?(?:cho\s+(?:tôi|mình|em)\s+)?"
        r"(?:một cách\s+|theo kiểu\s+|theo phong cách\s+|kiểu\s+|bằng\s+|thật\s+)?(?P<v>.+)",
        _I,
    ),
    re.compile(r"(?:^|\s)(?:trả lời|phản hồi)\s+(?:(?:tôi|mình|em)\s+)?(?:một cách\s+|theo kiểu\s+|kiểu\s+|thật\s+)?(?P<v>.+)", _I),
)

_INTEREST_PATTERNS = (
    (re.compile(r"\b(?:mối quan tâm|chủ đề yêu thích|lĩnh vực yêu thích|sở thích kỹ thuật|lĩnh vực quan tâm)(?:\s+của\s+\w+)?\s+(?:là|gồm|:)\s*(?P<v>.+)", _I), False),
    (re.compile(r"\b(?:quan tâm|hứng thú|đam mê|thích tìm hiểu|đang tìm hiểu|đang học|đang nghiên cứu|nghiên cứu|tìm hiểu)\s+(?:nhiều\s+|lắm\s+)?(?:đến|tới|về|với)?\s*(?P<v>.+)", _I), False),
    (re.compile(r"\binterested in\s+(?P<v>.+)", _I), False),
)


def _extract_name(text: str) -> str | None:
    for pattern, explicit in _NAME_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        rest = match.group("v").strip()
        if not explicit and _has_hint(rest, _PROFESSION_HINTS, at_start=True):
            continue
        name = _leading_proper_noun(rest, max_words=4)
        if not name and explicit:
            words = (_clean_value(rest) or "").split()[:3]
            name = " ".join(w.capitalize() for w in words) or None
        if name and not _find_locations(name):
            return name
    return None


def _extract_location(text: str) -> str | None:
    for pattern in _LOCATION_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        rest = re.split(r"[;!?\n]|\.(?=\s|$)", match.group("v"), maxsplit=1)[0]
        known = _find_locations(rest)
        if known and rest.lower().find(known[0].lower()) <= 20:
            return known[0]
        proper = _leading_proper_noun(rest.split(",")[0])
        if proper:
            return proper
    return None


def _extract_profession(text: str) -> str | None:
    for pattern, needs_hint in _PROFESSION_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        raw = match.group("v").strip()
        if needs_hint and not _has_hint(raw, _PROFESSION_HINTS, at_start=True):
            continue
        raw = re.split(r"\s+(?:ở|tại|cho|của|với|từ|trong|bên)\s+", raw, maxsplit=1)[0]
        value = _clean_value(raw)
        if value:
            return value
    return None


def _extract_favorite(text: str, patterns, hints) -> str | None:
    for pattern, _ in patterns:
        match = pattern.search(text)
        if match:
            value = _clean_value(match.group("v"))
            if value:
                return value
    match = _LIKE_RE.search(text)
    if match and _has_hint(match.group("v"), hints, at_start=True):
        return _clean_value(match.group("v"))
    return None


def _extract_pet(text: str) -> str | None:
    for pattern in _PET_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        raw = re.split(r"\s+(?:rất|siêu|cực|lắm|đáng yêu|dễ thương|vì|nhưng)\b", match.group("v"), maxsplit=1)[0]
        value = _clean_value(raw)
        if not value:
            continue
        count = match.groupdict().get("n")
        if count and count.lower() not in {"một", "1"}:
            value = f"{count} con {value}"
        return value
    return None


def _extract_style(text: str) -> str | None:
    for idx, pattern in enumerate(_STYLE_PATTERNS):
        match = pattern.search(text)
        if not match:
            continue
        value = _clean_value(match.group("v"), keep_commas=True)
        if not value:
            continue
        if idx == 2 and not _STYLE_HINTS.search(value):  # "trả lời ..." trần cần từ khoá style
            continue
        return value
    return None


def _extract_interests(text: str) -> str | None:
    for pattern, _ in _INTEREST_PATTERNS:
        match = pattern.search(text)
        if match:
            value = _clean_value(match.group("v"), keep_commas=True)
            if value:
                return value
    match = _LIKE_RE.search(text)
    if match and _has_hint(match.group("v"), _TECH_HINTS):
        value = match.group("v")
        if not _has_hint(value, _DRINK_HINTS, at_start=True) and not _has_hint(value, _FOOD_HINTS, at_start=True):
            return _clean_value(value, keep_commas=True)
    return None


def _extract_from_clause(text: str) -> dict[str, str]:
    """Trích fact từ một cụm câu đã được lọc (không phải câu hỏi / phủ định / nhiễu)."""

    facts: dict[str, str] = {}
    extractors = (
        ("pet", _extract_pet),
        ("name", _extract_name),
        ("location", _extract_location),
        ("profession", _extract_profession),
        ("favorite_drink", lambda t: _extract_favorite(t, _DRINK_PATTERNS, _DRINK_HINTS)),
        ("favorite_food", lambda t: _extract_favorite(t, _FOOD_PATTERNS, _FOOD_HINTS)),
        ("response_style", _extract_style),
        ("interests", _extract_interests),
    )
    for key, extractor in extractors:
        value = extractor(text)
        if value:
            facts[key] = value
    # Tránh trùng lặp: một cụm "thích ..." chỉ nên rơi vào đúng một nhóm.
    if "favorite_drink" in facts or "favorite_food" in facts:
        facts.pop("interests", None)
    if "profession" in facts and facts.get("name") and facts["name"].lower() in facts["profession"].lower():
        facts.pop("name")
    # "chuyển sang MLOps engineer" là đổi nghề, không phải chuyển nhà.
    if "profession" in facts and facts.get("location") and facts["location"].lower() in facts["profession"].lower():
        facts.pop("location")
    if facts.get("interests"):
        facts["interests"] = _drop_non_tech_items(facts["interests"])
    return facts


def _drop_non_tech_items(value: str) -> str:
    """Bỏ phần đồ uống/món ăn bị dính vào danh sách mối quan tâm ("Python, AI và cà phê sữa đá")."""

    items = [p.strip() for p in re.split(r",\s*|\s+và\s+", value) if p.strip()]
    kept = [p for p in items if not (_has_hint(p, _DRINK_HINTS, at_start=True) or _has_hint(p, _FOOD_HINTS, at_start=True))]
    if not kept or len(kept) == len(items):
        return value
    return ", ".join(kept)


def _is_question_clause(clause: str) -> bool:
    return bool(_QUESTION_RE.search(clause))


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển tin nhắn thô của user thành các fact ổn định theo `PROFILE_FIELDS`.

    Quy trình:
    1. Tách câu → tách mệnh đề; bỏ câu hỏi (kết thúc bằng "?" hoặc có từ hỏi).
    2. Mệnh đề phủ định / quá khứ ("không còn...", "trước đây...") bị bỏ qua, còn mệnh đề
       đính chính phía sau ("giờ chuyển sang...") được giữ và ghi đè giá trị cũ.
    3. Mệnh đề nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp") bị bỏ qua và, nếu nó nhắc lại
       giá trị vừa trích hoặc tham chiếu ("đó", "vừa rồi"), sẽ huỷ fact của mệnh đề trước.
    4. Chỉ trả về fact chắc chắn có mặt; fact xuất hiện sau ghi đè fact trước.
    """

    if not message or not message.strip():
        return {}

    groups: list[dict[str, object]] = []  # {"text", "facts", "sentence", "revoked": set()}

    for s_idx, sentence in enumerate(_split_sentences(message)):
        clauses = _split_clauses(sentence)
        if not clauses:
            continue
        if sentence.rstrip().endswith("?"):
            clauses = clauses[:-1]  # mệnh đề cuối của câu hỏi luôn là phần hỏi
        for clause in clauses:
            if _is_question_clause(clause):
                continue

            if _NOISE_RE.search(clause):
                low = clause.lower()
                matched = False
                for group in groups:
                    for key, value in group["facts"].items():  # type: ignore[union-attr]
                        if value and value.lower() in low:
                            group["revoked"].add(key)  # type: ignore[union-attr]
                            matched = True
                words = clause.split()
                has_other_entity = any(_is_capitalized(w) for w in words[1:]) or bool(_find_locations(clause))
                if not matched and not has_other_entity and (_REFERENTIAL_RE.search(clause) or len(words) <= 3):
                    for group in reversed(groups):
                        if group["facts"]:
                            group["revoked"].update(group["facts"].keys())  # type: ignore[union-attr]
                            break
                continue

            if _NEGATION_RE.search(clause):
                groups.append({"text": clause, "facts": {}, "sentence": s_idx, "revoked": set(), "closed": True})
                continue

            facts = _extract_from_clause(clause)
            last = groups[-1] if groups else None
            # Mệnh đề nối tiếp ngắn (vd: "Python, RAG và agent") gộp vào nhóm list trước đó.
            if (
                not facts
                and last is not None
                and not last.get("closed")
                and last["sentence"] == s_idx
                and len(clause.split()) <= 10
                and set(last["facts"]) & {"interests", "response_style"}  # type: ignore[arg-type]
            ):
                last["text"] = f"{last['text']}, {clause}"
                merged = _extract_from_clause(str(last["text"]))
                for key in ("interests", "response_style"):
                    if key in last["facts"] and key in merged:  # type: ignore[operator]
                        last["facts"][key] = merged[key]  # type: ignore[index]
                continue

            groups.append({"text": clause, "facts": facts, "sentence": s_idx, "revoked": set()})

    result: dict[str, str] = {}
    for group in groups:
        for key, value in group["facts"].items():  # type: ignore[union-attr]
            if key not in group["revoked"] and value:  # type: ignore[operator]
                result[key] = value
    return {key: result[key] for key in PROFILE_FIELDS if key in result}


# Field mang tính "danh sách sở thích": câu mới bổ sung thay vì ghi đè, trừ khi user đính chính.
ACCUMULATIVE_FIELDS = ("response_style", "interests")
MAX_ACCUMULATED_ITEMS = 3
_CORRECTION_RE = re.compile(
    r"\b(?:không còn|không muốn|không thích|thay vì|đổi sang|chuyển sang|đính chính|thay đổi|"
    r"bỏ|thôi|không cần)\b",
    re.IGNORECASE,
)


def merge_profile_value(key: str, old: str | None, new: str, message: str = "") -> str:
    """Gộp fact mới với fact cũ.

    - Field thường (tên, nơi ở, nghề...): fact mới luôn thay fact cũ (correction).
    - Field tích luỹ (style, mối quan tâm): giữ tối đa `MAX_ACCUMULATED_ITEMS` ý gần nhất,
      bỏ trùng lặp; nếu câu gốc có dấu hiệu đính chính thì thay toàn bộ.
    """

    new = re.sub(r"\s+", " ", str(new)).strip()
    if key not in ACCUMULATIVE_FIELDS or not old or _CORRECTION_RE.search(message or ""):
        return new
    items = [p.strip() for p in str(old).split(" | ") if p.strip()]
    low_new = new.casefold()
    if any(low_new in item.casefold() for item in items):
        return " | ".join(items)
    items = [item for item in items if item.casefold() not in low_new]
    items.append(new)
    return " | ".join(items[-MAX_ACCUMULATED_ITEMS:])


# ---------------------------------------------------------------------------
# User.md storage
# ---------------------------------------------------------------------------

_DEFAULT_PROFILE = "# User Profile\n\n## Facts\n\n## Notes\n"
_FACT_LINE_RE = re.compile(r"^- (?P<key>[a-z_]+)(?: \([^)]*\))?: (?P<value>.*)$")


def _slugify(user_id: str) -> str:
    text = _strip_accents(_nfc(str(user_id))).lower().strip()
    slug = re.sub(r"[^a-z0-9_-]+", "-", text).strip("-_")
    slug = re.sub(r"-{2,}", "-", slug)[:64]
    if not slug:
        slug = "user"
    if slug != str(user_id):  # tránh 2 user id khác nhau bị slugify trùng nhau
        digest = hashlib.sha1(str(user_id).encode("utf-8")).hexdigest()[:8]
        slug = f"{slug}-{digest}"
    return slug


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: mỗi user id ↔ `<root_dir>/<slug>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        return self.root_dir / _slugify(user_id) / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return _DEFAULT_PROFILE

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi atomic: ghi ra file tạm rồi replace, tránh file hỏng nếu bị ngắt giữa chừng.
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".User.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        if updated == content:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helpers có cấu trúc (bonus) ------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        result: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                result[match.group("key")] = match.group("value").strip()
        return result

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        value = re.sub(r"\s+", " ", str(value)).strip()
        if not value:
            return False
        label = PROFILE_FIELDS.get(key)
        new_line = f"- {key} ({label}): {value}" if label else f"- {key}: {value}"

        lines = self.read_text(user_id).splitlines()
        for idx, line in enumerate(lines):
            match = _FACT_LINE_RE.match(line.strip())
            if match and match.group("key") == key:
                if line == new_line:
                    return False
                lines[idx] = new_line
                self.write_text(user_id, "\n".join(lines) + "\n")
                return True

        header = next((i for i, line in enumerate(lines) if line.strip().lower() == "## facts"), None)
        if header is None:
            lines += ["", "## Facts", new_line]
        else:
            insert_at = header + 1
            while insert_at < len(lines) and _FACT_LINE_RE.match(lines[insert_at].strip()):
                insert_at += 1
            lines.insert(insert_at, new_line)
        self.write_text(user_id, "\n".join(lines) + "\n")
        return True

    def apply_updates(self, user_id: str, updates: dict[str, str]) -> list[str]:
        """Ghi một loạt fact; trả về danh sách key thực sự thay đổi."""

        return [key for key, value in updates.items() if self.upsert_fact(user_id, key, value)]

    def remember(self, user_id: str, message: str) -> dict[str, str]:
        """Tiện ích: trích fact từ tin nhắn rồi lưu luôn vào User.md."""

        updates = extract_profile_updates(message)
        self.apply_updates(user_id, updates)
        return updates


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------


def _note_line(message: dict[str, str], max_chars: int = 140) -> str | None:
    content = re.sub(r"\s+", " ", _nfc(str(message.get("content", "")))).strip()
    if not content:
        return None
    sentences = _split_sentences(content)
    first = sentences[0] if sentences else content
    if len(first) > max_chars:
        first = first[: max_chars - 1].rstrip() + "…"
    elif len(sentences) > 1:
        first += " …"
    return f"{message.get('role', 'user')}: {first}"


def _merge_facts(facts: dict[str, str], messages: list[dict[str, str]]) -> dict[str, str]:
    merged = dict(facts)
    for message in messages:
        if message.get("role", "user") == "user":
            merged.update(extract_profile_updates(str(message.get("content", ""))))
    return merged


def _render_summary(facts: dict[str, str], notes: list[str], total: int, omitted: int = 0) -> str:
    if not facts and not notes:
        return ""
    lines = [f"[Tóm tắt {total} tin nhắn trước đó]"]
    if facts:
        lines.append("Hồ sơ người dùng: " + "; ".join(
            f"{PROFILE_FIELDS.get(key, key)}: {facts[key]}" for key in PROFILE_FIELDS if key in facts
        ))
    if notes:
        lines.append("Diễn biến:" + (f" (bỏ qua {omitted} tin cũ hơn)" if omitted else ""))
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: giữ fact hồ sơ (từ tin của user) + câu đầu của `max_items` tin gần nhất."""

    if not messages:
        return ""
    facts = _merge_facts({}, messages)
    notes = [line for line in (_note_line(m) for m in messages) if line]
    max_items = max(0, max_items)
    kept = notes[-max_items:] if max_items else []
    return _render_summary(facts, kept, total=len(messages), omitted=len(notes) - len(kept))


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` tin gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens`, chuyển các tin cũ vào summary.
    - Đếm số lần compaction để benchmark.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_items: int = 6

    def _ensure(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            thread = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "notes": [],
                "summarized_count": 0,
            }
            self.state[thread_id] = thread
        return thread

    def _thread_tokens(self, thread: dict[str, object]) -> int:
        messages = thread["messages"]  # type: ignore[assignment]
        return estimate_tokens(str(thread["summary"])) + sum(
            estimate_tokens(str(m.get("content", ""))) for m in messages  # type: ignore[union-attr]
        )

    def token_count(self, thread_id: str) -> int:
        return self._thread_tokens(self._ensure(thread_id))

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure(thread_id)
        thread["messages"].append({"role": role, "content": content})  # type: ignore[union-attr]
        if self._thread_tokens(thread) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> bool:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return False
        cut = len(messages) - keep
        older, recent = messages[:cut], messages[cut:]

        facts = _merge_facts(thread["facts"], older)  # type: ignore[arg-type]
        notes = list(thread["notes"]) + [n for n in (_note_line(m) for m in older) if n]  # type: ignore[arg-type]
        dropped = max(0, len(notes) - self.max_summary_items)
        notes = notes[-self.max_summary_items:] if self.max_summary_items > 0 else []
        total = int(thread["summarized_count"]) + len(older)  # type: ignore[arg-type]

        thread["facts"] = facts
        thread["notes"] = notes
        thread["summarized_count"] = total
        thread["summary"] = _render_summary(facts, notes, total=total, omitted=dropped)
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]
        return True

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._ensure(thread_id)
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
            "facts": dict(thread["facts"]),  # type: ignore[arg-type]
            "tokens": self._thread_tokens(thread),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]