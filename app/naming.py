"""Map the caption model's Vietnamese words to catalog labels.

The staged profile asks the model to name a region in its own words before the
options (app/staged.py); `resolve` maps that name to a catalog label, a known thing
outside the six groups, or nothing. `head` and `terms` find the thing a description
or caption names, and `strip_read_text` removes text the model read off the image.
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
        "thợ",
        "công nhân",
        "nông dân",
        "người lái",
        "người đi bộ",
        "cảnh sát",
        "thanh niên",
        "cụ già",
        "ông",
        "bà",
    ),
    "car": ("xe hơi", "xe ô tô", "xe con", "xe khách nhỏ"),
    "motorcycle": ("xe mô tô", "xe gắn máy", "mô tô"),
    "bicycle": ("xe đạp",),
    "cart": ("xe đẩy hành lý", "xe đẩy hàng", "xe kéo"),
    "phone": ("điện thoại di động", "di động"),
    "laptop": ("máy tính", "laptop"),
    "monitor": ("màn hình",),
    "television": ("ti vi", "tv", "màn hình tivi"),
    "security camera": ("camera", "camera giám sát", "camera an ninh"),
    "headphones": ("tai nghe",),
    "electric lamp": ("đèn", "bóng đèn", "đèn trần"),
    "handbag": ("túi", "túi xách tay", "giỏ xách"),
    "backpack": ("balo", "ba lô", "cặp sách"),
    "suitcase": ("va li", "hành lý", "túi hành lý"),
    "hat": ("nón", "nón lá", "mũ rơm", "mũ len"),
    "shirt": ("áo thun", "áo sơ mi", "áo len", "áo phông", "áo ba lỗ"),
    "jacket": ("áo khoác",),
    "pants": ("quần", "quần jean", "quần short", "quần đùi", "quần kaki"),
    "dress": ("váy", "đầm"),
    "skirt": ("chân váy", "xà rông", "váy quấn"),
    "shoe": ("giày da",),
    "sneaker": ("giày bata", "giày sneaker"),
    "plastic bag": ("túi nilon", "túi ni-lông", "túi nylon", "bao ni lông", "túi nhựa"),
    "face mask": ("khẩu trang y tế", "khẩu trang vải"),
    "welding machine": ("máy hàn điện", "máy hàn que", "máy hàn điện tử"),
    "slipper": ("dép",),
    "glasses": ("kính mắt", "mắt kính"),
    "scarf": ("khăn", "khăn che mặt", "khăn trùm đầu"),
    "glove": ("bao tay",),
    "cup": ("ly cà phê", "cốc cà phê", "tách"),
    "chair": ("ghế cắt tóc", "ghế ngồi", "ghế băng", "ghế dài"),
    "table": ("bàn học", "bàn ăn", "mặt bàn"),
    "shelf": ("giá", "giá đỡ", "kệ hàng"),
    "basket": ("giỏ xe", "rổ"),
    "box": ("thùng giấy", "thùng các tông"),
    "hoe": ("cái cuốc", "cuốc đất"),
    "handsaw": ("cái cưa", "lưỡi cưa", "cưa sắt"),
    "notebook": ("vở", "quyển vở", "sổ"),
    "book": ("quyển sách", "cuốn sách", "sách giáo khoa", "sách vở"),
    "paper": ("tờ giấy", "giấy"),
    "ticket": ("vé xe", "vé máy bay"),
    "badge": ("thẻ", "thẻ tên"),
    "banknote": ("tiền", "tiền mặt"),
}

# Things the model may name that belong to none of the six groups.
OUTSIDE = (
    "poster",
    "áp phích",
    "tranh",
    "bức tranh",
    "tranh ảnh",
    "ảnh",
    "bức ảnh",
    "hình ảnh",
    "quảng cáo",
    "biển quảng cáo",
    "bảng hiệu",
    "biển hiệu",
    "biển báo",
    "bảng thông báo",
    "logo",
    "thùng rác",
    "cây",
    "cây xanh",
    "bụi cây",
    "hoa",
    "chậu cây",
    "cỏ",
    "tường",
    "cửa",
    "cửa sổ",
    "cửa kính",
    "cột",
    "cột điện",
    "đèn giao thông",
    "mái nhà",
    "tòa nhà",
    "nhà",
    "đường",
    "vỉa hè",
    "bầu trời",
    "con chó",
    "chó",
    "con mèo",
    "mèo",
    "chim",
    "con vật",
    "động vật",
    "bóng",
    "bóng đổ",
    "nền",
    "lan can",
    "giàn giáo",
    "băng chuyền",
    "quầy",
    "máy check-in",
    "bức tường",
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
