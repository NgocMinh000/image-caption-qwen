"""COCO categories: Vietnamese terms for captions, and detector labels that name them.

Matching prefers the phrase with the most words anywhere in the caption, so "ngựa vằn"
is a zebra rather than a horse, and "bàn tay" (a hand) wins over "bàn" (a table). On a
tie a phrase naming an object wins ("ô tô màu đỏ" is a car, not "tô màu"), then the
earlier one. Classifier forms ("con chó", "chiếc ô") are dropped when the bare noun is
listed, since "chiếc ô tô" would otherwise tie between umbrella and car. A term that
can mean several categories names all of them; a mention is wrong only when the image
holds none of them.
"""

import re
import unicodedata

from app.vision_results import canonical

VI_TERMS = {
    "person": (
        "người", "con người", "đàn ông", "người đàn ông", "phụ nữ", "người phụ nữ",
        "cô gái", "chàng trai", "cậu bé", "cô bé", "em bé", "trẻ em", "đứa trẻ",
        "đứa bé", "bé trai", "bé gái", "thanh niên", "thiếu niên", "cụ già", "ông lão",
        "bà lão", "cầu thủ", "vận động viên", "du khách", "khách", "đám đông",
        "nam giới", "nữ giới", "anh ấy", "cô ấy",
    ),
    "bicycle": ("xe đạp",),
    "car": ("ô tô", "xe ô tô", "xe hơi", "xe con", "taxi", "xe taxi", "xe cảnh sát"),
    "motorcycle": ("xe máy", "mô tô", "xe mô tô", "xe tay ga", "xe gắn máy", "xe phân khối lớn"),
    "airplane": ("máy bay", "phi cơ", "máy bay phản lực"),
    "bus": ("xe buýt", "xe bus", "xe khách"),
    "train": ("tàu hỏa", "tàu hoả", "đoàn tàu", "xe lửa", "tàu điện"),
    "truck": ("xe tải", "xe bán tải", "xe cứu hỏa", "xe cứu hoả", "xe container"),
    "boat": (
        "thuyền", "con thuyền", "chiếc thuyền", "tàu thủy", "tàu thuỷ", "ca nô", "xuồng",
        "du thuyền", "thuyền buồm",
    ),
    "traffic light": ("đèn giao thông", "đèn tín hiệu", "cột đèn giao thông"),
    "fire hydrant": ("trụ cứu hỏa", "trụ cứu hoả", "họng cứu hỏa", "vòi cứu hỏa"),
    "stop sign": ("biển dừng", "biển báo dừng", "biển stop"),
    "parking meter": ("đồng hồ đỗ xe", "đồng hồ tính tiền đỗ xe"),
    "bench": ("ghế dài", "ghế băng", "băng ghế", "ghế đá"),
    "bird": (
        "chim", "con chim", "chim bồ câu", "bồ câu", "hải âu", "vịt", "con vịt", "ngỗng",
        "gà", "con gà", "chim sẻ",
    ),
    "cat": ("mèo", "con mèo", "mèo con"),
    "dog": ("chó", "con chó", "chó con", "cún", "cún con"),
    "horse": ("ngựa", "con ngựa"),
    "sheep": ("cừu", "con cừu", "đàn cừu"),
    "cow": ("bò", "con bò", "bò sữa", "đàn bò", "con bê"),
    "elephant": ("voi", "con voi", "đàn voi"),
    "bear": ("gấu", "con gấu", "gấu nâu", "gấu trắng"),
    "zebra": ("ngựa vằn", "con ngựa vằn"),
    "giraffe": ("hươu cao cổ", "con hươu cao cổ"),
    "backpack": ("ba lô", "balo", "cặp sách"),
    "umbrella": ("ô", "ô dù", "dù che"),
    "handbag": ("túi xách", "túi", "chiếc túi", "túi đeo"),
    "tie": ("cà vạt", "caravat"),
    "suitcase": ("vali", "va li", "hành lý"),
    "frisbee": ("đĩa bay", "frisbee"),
    "skis": ("ván trượt tuyết", "đôi ván trượt tuyết", "ván trượt"),
    "snowboard": ("ván trượt tuyết", "ván trượt", "snowboard"),
    "sports ball": (
        "quả bóng", "trái bóng", "bóng đá", "bóng chày", "bóng rổ", "bóng tennis",
        "quả banh", "trái banh", "banh",
    ),
    "kite": ("diều", "cánh diều", "con diều"),
    "baseball bat": ("gậy bóng chày",),
    "baseball glove": ("găng tay bóng chày", "găng bắt bóng"),
    "skateboard": ("ván trượt", "ván trượt ván", "skateboard"),
    "surfboard": ("ván lướt sóng", "ván lướt"),
    "tennis racket": ("vợt", "vợt tennis", "cây vợt"),
    "bottle": ("chai", "cái chai", "chai nước", "chai bia", "chai rượu", "bình nước"),
    "wine glass": ("ly rượu", "ly vang", "cốc rượu", "ly", "ly thủy tinh"),
    "cup": ("cốc", "tách", "ly", "cái cốc", "cốc cà phê", "tách trà"),
    "fork": ("nĩa", "cái nĩa"),
    "knife": ("dao", "con dao", "dao ăn"),
    "spoon": ("thìa", "muỗng", "cái thìa"),
    "bowl": ("bát", "tô", "chén", "cái bát"),
    "banana": ("chuối", "quả chuối", "nải chuối"),
    "apple": ("táo", "quả táo", "trái táo"),
    "sandwich": ("bánh mì kẹp", "sandwich", "bánh sandwich"),
    "orange": ("quả cam", "trái cam", "cam"),
    "broccoli": ("bông cải xanh", "súp lơ xanh", "súp lơ", "bông cải"),
    "carrot": ("cà rốt", "củ cà rốt"),
    "hot dog": ("hot dog", "xúc xích kẹp", "bánh mì xúc xích", "xúc xích"),
    "pizza": ("pizza", "bánh pizza"),
    "donut": ("bánh rán", "bánh donut", "donut", "bánh vòng"),
    "cake": ("bánh kem", "bánh ngọt", "bánh gato", "bánh sinh nhật"),
    "chair": ("ghế", "chiếc ghế", "cái ghế", "ghế tựa"),
    "couch": ("ghế sofa", "sofa", "ghế salon", "trường kỷ", "ghế"),
    "potted plant": ("chậu cây", "cây cảnh", "chậu hoa", "cây trong chậu", "chậu"),
    "bed": ("giường", "chiếc giường"),
    "dining table": ("bàn ăn", "bàn", "chiếc bàn", "cái bàn", "mặt bàn"),
    "toilet": ("bồn cầu", "toilet", "bệ xí"),
    "tv": ("tivi", "ti vi", "tv", "truyền hình", "màn hình"),
    "laptop": ("máy tính xách tay", "laptop", "máy tính", "màn hình"),
    "mouse": ("chuột máy tính", "chuột"),
    "remote": ("điều khiển", "điều khiển từ xa", "remote"),
    "keyboard": ("bàn phím",),
    "cell phone": ("điện thoại", "điện thoại di động", "smartphone", "di động"),
    "microwave": ("lò vi sóng", "lò"),
    "oven": ("lò nướng", "lò"),
    "toaster": ("máy nướng bánh mì", "máy nướng bánh"),
    "sink": ("bồn rửa", "chậu rửa", "bồn rửa mặt", "bồn rửa bát"),
    "refrigerator": ("tủ lạnh",),
    "book": ("sách", "quyển sách", "cuốn sách"),
    "clock": ("đồng hồ", "đồng hồ treo tường", "tháp đồng hồ"),
    "vase": ("bình hoa", "lọ hoa", "bình"),
    "scissors": ("cái kéo", "chiếc kéo", "kéo cắt"),
    "teddy bear": ("gấu bông", "thú nhồi bông", "gấu teddy"),
    "hair drier": ("máy sấy tóc", "máy sấy"),
    "toothbrush": ("bàn chải đánh răng", "bàn chải"),
}

# Phrases that contain a term but name something else; matched and discarded.
NOT_OBJECTS = (
    "bàn tay", "bàn chân", "bàn là", "bàn thờ", "đồng hồ đeo tay", "màu cam", "người ta",
    "ly kỳ", "chim chóc", "lò xo", "bình thường", "bình minh", "bình yên", "chén chú",
    "trái tim", "nhà ga", "ô cửa", "ô vuông", "tô màu", "vằn", "dù sao", "dù vậy",
    "mặc dù", "dù cho", "bò ra", "bò trên", "kéo dài", "kéo theo", "khách sạn",
    "ván gỗ", "chai sạn", "túi tiền", "bánh xe", "bàn đạp",
)

# Detector catalog labels (app/grounding_catalog.py) that name each COCO category.
# Catalog labels with no COCO counterpart (shirt, helmet, document...) are not scored.
DETECTOR_LABELS = {
    "person": ("person",),
    "bicycle": ("bicycle", "electric bicycle"),
    "car": ("car", "taxi", "police car", "van"),
    "motorcycle": ("motorcycle", "scooter"),
    "airplane": ("airplane",),
    "bus": ("bus",),
    "train": ("train", "tram"),
    "truck": ("truck", "pickup truck", "fire truck", "van"),
    "boat": ("boat", "ship", "canoe", "kayak", "jet ski"),
    "backpack": ("backpack",),
    "umbrella": ("umbrella",),
    "handbag": ("handbag", "shoulder bag", "purse", "shopping bag"),
    "suitcase": ("suitcase", "briefcase"),
    "sports ball": ("ball",),
    "baseball bat": ("baseball bat", "baton"),
    "baseball glove": ("glove",),
    "bottle": ("bottle", "water bottle", "perfume bottle"),
    "wine glass": ("glass",),
    "cup": ("cup", "mug", "glass"),
    "fork": ("fork",),
    "knife": ("knife", "kitchen knife", "pocket knife", "utility knife", "cleaver"),
    "spoon": ("spoon", "ladle"),
    "bowl": ("bowl",),
    "chair": ("chair", "wheelchair"),
    "couch": ("sofa",),
    "bed": ("bed",),
    "dining table": ("table", "desk"),
    "tv": ("television", "monitor"),
    "laptop": ("laptop",),
    "mouse": ("computer mouse",),
    "remote": ("remote control",),
    "keyboard": ("keyboard",),
    "cell phone": ("phone", "smartphone"),
    "microwave": ("microwave",),
    "oven": ("electric oven", "electric stove"),
    "toaster": ("toaster",),
    "refrigerator": ("refrigerator", "freezer"),
    "book": ("book", "notebook", "magazine"),
    "vase": ("vase",),
    "scissors": ("scissors",),
    "teddy bear": ("teddy bear",),
    "hair drier": ("hair dryer",),
    "toothbrush": ("toothbrush",),
}

LABEL_TO_COCO = {}
for _category, _labels in DETECTOR_LABELS.items():
    for _label in _labels:
        LABEL_TO_COCO.setdefault(canonical(_label), set()).add(_category)


def coco_categories(label):
    """COCO categories a detector label can name; empty when it names none.

    Grounding DINO can return merged phrases ("knife kitchen knife"); any catalog
    label they contain counts, longest first.
    """
    name = canonical(label)
    if name in LABEL_TO_COCO:
        return set(LABEL_TO_COCO[name])
    found = set()
    for known in sorted(LABEL_TO_COCO, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(known)}(?!\w)", name):
            found |= LABEL_TO_COCO[known]
    return found


def coverage(categories):
    """Which of these categories the detector vocabulary can name at all."""
    return {c: c in DETECTOR_LABELS for c in categories}


CLASSIFIERS = {"con", "chiếc", "cái", "quả", "trái", "cây", "đàn", "đôi", "cuốn", "quyển"}

TERM_TO_COCO = {}
for _category, _terms in VI_TERMS.items():
    for _term in _terms:
        TERM_TO_COCO.setdefault(_term, set()).add(_category)
for _term in list(TERM_TO_COCO):
    _first, _, _rest = _term.partition(" ")
    if _first in CLASSIFIERS and _rest in TERM_TO_COCO:
        del TERM_TO_COCO[_term]
for _phrase in NOT_OBJECTS:
    TERM_TO_COCO.setdefault(_phrase, set())

_PATTERNS = {term: re.compile(rf"(?<!\w){re.escape(term)}(?!\w)") for term in TERM_TO_COCO}


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def mentions(text):
    """[(term, {categories})] for each object mention in a Vietnamese caption."""
    text = normalize(text or "")
    candidates = [
        (m.start(), m.end(), term)
        for term, pattern in _PATTERNS.items()
        for m in pattern.finditer(text)
    ]
    candidates.sort(key=lambda c: (-len(c[2].split()), not TERM_TO_COCO[c[2]], c[0]))
    taken, chosen = [False] * len(text), []
    for start, end, term in candidates:
        if any(taken[start:end]):
            continue
        taken[start:end] = [True] * (end - start)
        chosen.append((start, term))
    return [(term, set(TERM_TO_COCO[term])) for _, term in sorted(chosen) if TERM_TO_COCO[term]]
