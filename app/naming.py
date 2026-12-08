"""Map Vietnamese words to detector labels of the catalog (app/grounding_catalog.py).

`resolve` maps a name to a catalog label, a known thing outside the catalog, or
nothing; `head` and `terms` find the things a description or caption names (v4's
caption check compares them with the JSON), and `strip_read_text` removes text the
model read off the image.
"""

import re

from app.grounding_catalog import LABEL_VI

# Everyday Vietnamese names beyond LABEL_VI's one name per label.
SYNONYMS = {
    "person": (
        "người",
        "con người",
        "đàn ông",
        "người đàn ông",
        "phụ nữ",
        "người phụ nữ",
        "cô gái",
        "chàng trai",
        "cậu bé",
        "cô bé",
        "em bé",
        "em gái",
        "em trai",
        "trẻ em",
        "đứa trẻ",
        "học sinh",
        "khách",
        "khách hàng",
        "hành khách",
        "công nhân",
        "người lái",
        "người lái xe",
        "người đi bộ",
        "thanh niên",
        "cụ già",
        "người già",
        "nam giới",
        "nữ giới",
    ),
    "car": ("xe hơi", "xe ô tô", "xe con"),
    "motorcycle": ("xe mô tô", "xe gắn máy", "mô tô", "xe môtô"),
    "cart": ("xe đẩy hàng", "xe kéo", "xe ba bánh"),
    "cargo tricycle": ("ba gác",),
    "phone": ("điện thoại di động", "di động", "điện thoại thông minh"),
    "laptop": ("máy tính", "laptop"),
    "camera": ("máy chụp ảnh",),
    "handbag": ("túi", "túi xách tay", "giỏ xách"),
    "backpack": ("balo", "cặp sách"),
    "shoulder bag": ("túi đeo",),
    "suitcase": ("va li", "hành lý"),
    "plastic bag": ("túi nilon", "túi ni-lông", "túi nylon", "bao ni lông", "túi nhựa"),
    "cardboard box": ("thùng giấy", "thùng carton", "hộp các tông", "thùng hàng"),
    "sack": ("bao", "bao bì"),
    "knife": ("con dao", "lưỡi dao"),
    "stick": ("cây gậy", "gậy gỗ", "gậy sắt"),
    "metal pipe": ("ống sắt", "ống kim loại", "tuýp sắt"),
    "gun": ("khẩu súng",),
    "hoe": ("cái cuốc", "cuốc đất"),
    "notebook": ("vở", "quyển vở", "sổ"),
    "book": ("quyển sách", "cuốn sách"),
    "paper": ("giấy tờ",),
    "badge": ("thẻ", "thẻ tên"),
    "fire": ("đám cháy",),
    "license plate": ("biển số xe",),
    "sign": ("biển quảng cáo", "bảng quảng cáo", "biển tên"),
    "door": ("cửa ra vào", "cửa chính", "cửa kính"),
    "gate": ("cổng sắt",),
}

# Things a caption may name that are outside the catalog. Listed so a longer phrase
# wins over a catalog word inside it ("mũ bảo hiểm" is not "mũ"; "túi quần" is no bag).
OUTSIDE = (
    "áo",
    "quần",
    "váy",
    "mũ",
    "mũ bảo hiểm",
    "nón",
    "giày",
    "dép",
    "kính",
    "kính mắt",
    "khẩu trang",
    "túi quần",
    "túi áo",
    "ghế",
    "bàn",
    "tủ",
    "kệ",
    "chai",
    "cốc",
    "ly",
    "đèn",
    "tivi",
    "màn hình",
    "poster",
    "tranh",
    "thùng rác",
    "cây",
    "cây xanh",
    "hoa",
    "chậu cây",
    "tường",
    "bức tường",
    "cột",
    "cột điện",
    "đèn giao thông",
    "mái nhà",
    "tòa nhà",
    "nhà",
    "đường",
    "vỉa hè",
    "bầu trời",
    "chó",
    "con chó",
    "mèo",
    "con mèo",
    "động vật",
    "bóng",
    "bóng đổ",
    "lan can",
    "quầy",
)

ALIASES = {}
for _label, _name in LABEL_VI.items():
    ALIASES.setdefault(_name, _label)
for _label, _names in SYNONYMS.items():
    for _name in _names:
        ALIASES.setdefault(_name, _label)
_TERMS = {name: ("label", label) for name, label in ALIASES.items()}
for _term in OUTSIDE:
    _TERMS.setdefault(_term, ("outside", _term))
_PATTERN = re.compile(
    "|".join(rf"(?<!\w){re.escape(term)}(?!\w)" for term in sorted(_TERMS, key=len, reverse=True))
)


def resolve(name):
    """("label", catalog_label) | ("outside", term) | (None, None) for a Vietnamese name.

    The longest known phrase anywhere in the name wins: "áo khoác màu xanh" is a
    jacket, "cái cuốc" a hoe, "thùng rác xanh" outside the groups.
    """
    text = " ".join((name or "").lower().split())
    matches = [(m.start(), m.group(0)) for m in _PATTERN.finditer(text)]
    if not matches:
        return None, None
    _, term = max(matches, key=lambda m: (len(m[1]), -m[0]))
    return _TERMS[term]


def head(text, window=3):
    """("label", x) | ("outside", term) | (None, None) for the subject of a description.

    The first known phrase that starts within the first `window` words: "Túi xách màu
    nâu, đeo trên vai người" is a handbag, "Một em gái mặc áo trắng" a person, while
    resolve() would pick the longest phrase anywhere (here "áo" or "túi xách").
    """
    text = " ".join((text or "").lower().split())
    limit = len(" ".join(text.split(" ")[:window]))
    match = _PATTERN.search(text)
    if match is None or match.start() >= limit:
        return None, None
    return _TERMS[match.group(0)]


def terms(text):
    """Every known phrase in `text`, leftmost-longest, as (phrase, kind, value)."""
    text = " ".join((text or "").lower().split())
    return [(m.group(0), *_TERMS[m.group(0)]) for m in _PATTERN.finditer(text)]


# Catalog names that are mostly verbs in a sentence: "kéo" is pull as well as scissors.
VERB_LIKE = frozenset({"kéo", "cưa", "cuốc", "bào", "đục", "giũa"})

# Quoted strings and all-caps words: text read off the photo ("VANS", 'Bakery Cafe').
READ_TEXT = re.compile(r"['\"‘’“”«»]([^'\"‘’“”«»]{2,})['\"‘’“”«»]|\b[A-Z]{3,}\b")


def strip_read_text(text):
    """(text without words read off the photo, the removed words).

    The prompt forbids reading text, which a 2B model does not always obey; a regex
    is stricter. The quoted span becomes "chữ" so the sentence still reads.
    """
    removed = [m.group(1) or m.group(0) for m in READ_TEXT.finditer(text or "")]
    if not removed:
        return text, []
    cleaned = READ_TEXT.sub("chữ", text)
    cleaned = re.sub(r"\bchữ(\s+chữ)+\b", "chữ", cleaned)
    return " ".join(cleaned.split()), removed
