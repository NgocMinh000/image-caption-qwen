"""Check the caption model's Vietnamese name for a region and set its status.

The model sees each crop with the detector's label as a Vietnamese hint (without a
hint the 2B model lost track of which crop it described). It may keep the hint or
write another name; this module maps the name to a catalog label and decides:

  same label family as the detector  -> confirmed
  another catalog label              -> corrected, category of that label
  a known thing outside the 6 groups -> rejected
  a name the catalog cannot place    -> the model's own status, noted in repairs

so an object the model renamed out of the six groups never stays in them.
"""

import re

from app.grounding_catalog import LABEL_GROUP, LABEL_VI
from app.vision_results import canonical, catalog_label, concept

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

# A "person" region whose description says it is not a real person in the scene.
NOT_REAL_PERSON = re.compile(
    r"phản chiếu|trong gương|qua gương|poster|áp phích|bức tranh|tranh vẽ|ảnh in|"
    r"bức ảnh|hình in|trên màn hình|ma-nơ-canh|manocanh|tượng",
    re.I,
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


def label_hint(detector_label):
    """Vietnamese name for a detector label; merged DINO phrases use the catalog label
    they contain, and text outside the catalog is returned as is."""
    name = canonical(detector_label)
    return LABEL_VI.get(name) or LABEL_VI.get(catalog_label(name), detector_label)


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


def decide(result, rows):
    """Set status, category and verified_label from each object's own name."""
    detector = {row["id"]: row["detector_label"] for row in rows}
    repairs = result["repairs"]
    for obj in result["objects"]:
        identifier = obj["id"]
        if obj["status"] not in ("confirmed", "corrected"):
            continue
        kind, value = resolve(obj["name_vi"])
        detector_label = detector.get(identifier, "")
        person = value == "person" or (kind is None and concept(detector_label) == "person")
        if person and NOT_REAL_PERSON.search(obj.get("description_vi", "")):
            repairs.append(f"not_real_person_to_rejected:{identifier}")
            obj.update(status="rejected", description_vi="Hình người trong ảnh in hoặc phản chiếu.")
            continue
        if kind == "label":
            obj["verified_label"] = value
            if concept(value) == concept(detector_label):
                obj["status"] = "confirmed"
            else:
                repairs.append(f"named_other_label:{identifier}:{detector_label}->{value}")
                obj.update(status="corrected", category=LABEL_GROUP[value])
        elif kind == "outside":
            repairs.append(f"outside_groups_to_rejected:{identifier}")
            obj.update(
                status="rejected",
                description_vi=f"Không thuộc 6 nhóm đối tượng ({value}). {obj['description_vi']}",
            )
        else:
            repairs.append(f"unmapped_name:{identifier}")
    rejected = {o["id"] for o in result["objects"] if o["status"] == "rejected"}
    kept = [
        r
        for r in result["relations"]
        if r["subject_id"] not in rejected and r["object_id"] not in rejected
    ]
    if len(kept) != len(result["relations"]):
        repairs.append("dropped_relations_to_rejected")
    result["relations"] = kept
