"""Detector query labels of the v4 catalog (docs/plans/scope-v4.md) and their v4 class.

Detector labels stay finer than the v4 classes: "machete" and "kitchen knife" find
more blades than "blade-like object" would, and "hoe" finds long tools a stick prompt
misses. Every label maps to one class of app/schema.py (LABEL_CLASS); the labels of
one class form its concept family, so duplicate boxes of one object under two labels
are recognised. Output never shows a detector label: a gun-like object is "gun_like",
not "pistol".
"""

from app.schema import CLASS_GROUP, CLASS_VI, GROUP_COLORS, GROUPS

CATEGORY_COLORS = dict(GROUP_COLORS)

# {group: {detector label: v4 class}}
CATALOG = {
    "person": {"person": "person"},
    "vehicle": {
        "motorcycle": "motorbike",
        "scooter": "motorbike",
        "bicycle": "bicycle",
        "electric bicycle": "bicycle",
        "car": "car",
        "taxi": "car",
        "van": "car",
        "police car": "car",
        "ambulance": "car",
        "pickup truck": "pickup",
        "bus": "bus",
        "truck": "truck",
        "fire truck": "truck",
        "cart": "cart",
        "cargo tricycle": "cart",
        "boat": "boat",
        "canoe": "boat",
        "ship": "boat",
        "tractor": "other_vehicle",
        "forklift": "other_vehicle",
        "excavator": "other_vehicle",
        "wheelchair": "other_vehicle",
    },
    "device": {
        "phone": "phone",
        "laptop": "laptop",
        "tablet": "tablet",
        "camera": "camera",
        "video camera": "camera",
    },
    "personal_item": {
        "backpack": "backpack",
        "handbag": "handbag",
        "purse": "handbag",
        "briefcase": "handbag",
        "shoulder bag": "crossbody_bag",
        "crossbody bag": "crossbody_bag",
        "waist bag": "crossbody_bag",
        "suitcase": "suitcase",
        "plastic bag": "plastic_bag",
        "shopping bag": "plastic_bag",
        "cardboard box": "carton_box",
        "box": "carton_box",
        "sack": "sack",
    },
    "weapon_like": {
        "knife": "blade_like",
        "kitchen knife": "blade_like",
        "machete": "blade_like",
        "sword": "blade_like",
        "dagger": "blade_like",
        "cleaver": "blade_like",
        "axe": "blade_like",
        "sickle": "blade_like",
        "baseball bat": "stick_like",
        "baton": "stick_like",
        "stick": "stick_like",
        "metal pipe": "stick_like",
        "crowbar": "stick_like",
        "hammer": "stick_like",
        "hoe": "stick_like",
        "shovel": "stick_like",
        "gun": "gun_like",
        "pistol": "gun_like",
        "rifle": "gun_like",
        "shotgun": "gun_like",
        "air gun": "gun_like",
    },
    "document": {
        "identity card": "card",
        "driver license": "card",
        "bank card": "card",
        "business card": "card",
        "badge": "card",
        "paper": "sheet",
        "document": "sheet",
        "sheet of paper": "sheet",
        "receipt": "sheet",
        "letter": "sheet",
        "passport": "booklet",
        "notebook": "booklet",
        "book": "booklet",
        "envelope": "envelope",
    },
    "trace": {
        "fire": "fire",
        "flame": "fire",
        "smoke": "smoke",
        "burn mark": "burn_mark",
        "scorch mark": "burn_mark",
        "broken glass": "broken_glass",
        "shattered glass": "broken_glass",
        "broken door": "damaged_door",
        "damaged car": "damaged_vehicle",
        "crashed car": "damaged_vehicle",
        "overturned car": "overturned_vehicle",
        "overturned motorcycle": "overturned_vehicle",
        "fallen object": "object_on_road",
        "stain": "stain",
    },
    "text_region": {
        "license plate": "license_plate",
        "number plate": "license_plate",
        "sign": "sign",
        "signboard": "sign",
        "shop sign": "sign",
        "street sign": "sign",
        "house number": "sign",
        "address plate": "sign",
        "text on clothing": "clothing_text",
        "product label": "document_text",
        "printed text": "document_text",
        "screen with text": "screen_text",
    },
    "entrance": {
        "door": "door",
        "gate": "gate",
        "rolling shutter": "shutter",
        "roller shutter": "shutter",
    },
}
assert tuple(CATALOG) == GROUPS
assert all(CLASS_GROUP[c] == g for g, labels in CATALOG.items() for c in labels.values())

# Labels the detector is still asked for, though their class is out of scope: a box it
# names so is dropped before any check (app/v4.py). Without "window" in the prompt the
# detector named windows "rolling shutter" and "gate", and Qwen confirmed them as
# doors (field-v4h, 09/12/2026).
SINK_LABELS = {"entrance": ("window",)}

GROUP_LABELS = {group: (*labels, *SINK_LABELS.get(group, ())) for group, labels in CATALOG.items()}
LABEL_CLASS = {label: cls for labels in CATALOG.values() for label, cls in labels.items()}
LABEL_GROUP = {label: group for group, labels in GROUP_LABELS.items() for label in labels}


def labels_prompt(labels) -> str:
    """Grounding DINO's input form: short phrases separated by periods."""
    return ". ".join(labels) + "."


def group_prompt(group: str) -> str:
    return labels_prompt(GROUP_LABELS[group])


def labels_for(group, image_type=None):
    """The group's labels; on a CCTV image, close-up-only trace classes are left out."""
    from app.schema import CLOSE_UP_ONLY

    labels = GROUP_LABELS[group]
    if image_type == "cctv":
        labels = tuple(x for x in labels if LABEL_CLASS.get(x) not in CLOSE_UP_ONLY)
    return labels


# Vietnamese name of every detector label. app.naming maps a caption's words back to a
# label with it (plus synonyms); the v4 class gives the name shown in output.
LABEL_VI = {
    "person": "người",
    # vehicle
    "motorcycle": "xe máy",
    "scooter": "xe tay ga",
    "bicycle": "xe đạp",
    "electric bicycle": "xe đạp điện",
    "car": "ô tô",
    "taxi": "taxi",
    "van": "xe van",
    "police car": "xe cảnh sát",
    "ambulance": "xe cứu thương",
    "pickup truck": "xe bán tải",
    "bus": "xe buýt",
    "truck": "xe tải",
    "fire truck": "xe cứu hỏa",
    "cart": "xe đẩy",
    "cargo tricycle": "xe ba gác",
    "boat": "thuyền",
    "canoe": "xuồng",
    "ship": "tàu thủy",
    "tractor": "máy kéo",
    "forklift": "xe nâng",
    "excavator": "máy xúc",
    "wheelchair": "xe lăn",
    # device
    "phone": "điện thoại",
    "laptop": "máy tính xách tay",
    "tablet": "máy tính bảng",
    "camera": "máy ảnh",
    "video camera": "máy quay",
    # personal_item
    "backpack": "ba lô",
    "handbag": "túi xách",
    "purse": "ví cầm tay",
    "briefcase": "cặp công văn",
    "shoulder bag": "túi đeo vai",
    "crossbody bag": "túi đeo chéo",
    "waist bag": "túi đeo hông",
    "suitcase": "vali",
    "plastic bag": "túi ni lông",
    "shopping bag": "túi mua sắm",
    "cardboard box": "thùng các tông",
    "box": "hộp",
    "sack": "bao tải",
    # weapon_like: names used only to find specific weapon words in a caption
    "knife": "dao",
    "kitchen knife": "dao bếp",
    "machete": "dao rựa",
    "sword": "kiếm",
    "dagger": "dao găm",
    "cleaver": "dao chặt",
    "axe": "rìu",
    "sickle": "liềm",
    "baseball bat": "gậy bóng chày",
    "baton": "dùi cui",
    "stick": "gậy",
    "metal pipe": "ống tuýp",
    "crowbar": "xà beng",
    "hammer": "búa",
    "hoe": "cuốc",
    "shovel": "xẻng",
    "gun": "súng",
    "pistol": "súng ngắn",
    "rifle": "súng trường",
    "shotgun": "súng săn",
    "air gun": "súng hơi",
    # document
    "identity card": "căn cước",
    "driver license": "bằng lái xe",
    "bank card": "thẻ ngân hàng",
    "business card": "danh thiếp",
    "badge": "thẻ đeo",
    "paper": "giấy",
    "document": "tài liệu",
    "sheet of paper": "tờ giấy",
    "receipt": "hóa đơn",
    "letter": "thư",
    "passport": "hộ chiếu",
    "notebook": "sổ tay",
    "book": "sách",
    "envelope": "phong bì",
    # trace
    "fire": "lửa",
    "flame": "ngọn lửa",
    "smoke": "khói",
    "burn mark": "vết cháy",
    "scorch mark": "vết cháy xém",
    "broken glass": "kính vỡ",
    "shattered glass": "mảnh kính vỡ",
    "broken door": "cửa bị phá",
    "damaged car": "xe bị hư hỏng",
    "crashed car": "xe bị đâm",
    "overturned car": "ô tô bị lật",
    "overturned motorcycle": "xe máy bị đổ",
    "fallen object": "vật rơi",
    "stain": "vết loang",
    # text_region
    "license plate": "biển số",
    "number plate": "biển kiểm soát",
    "sign": "biển hiệu",
    "signboard": "bảng hiệu",
    "shop sign": "biển cửa hàng",
    "street sign": "biển báo",
    "house number": "số nhà",
    "address plate": "biển địa chỉ",
    "text on clothing": "chữ trên áo",
    "product label": "nhãn sản phẩm",
    "printed text": "chữ in",
    "screen with text": "màn hình có chữ",
    # entrance
    "door": "cửa",
    "gate": "cổng",
    "rolling shutter": "cửa cuốn",
    "roller shutter": "cửa kéo",
}
assert set(LABEL_VI) == set(LABEL_CLASS)


def class_of(label):
    """The v4 class of a detector label, or None outside the catalog."""
    return LABEL_CLASS.get(label)


def class_vi(label):
    cls = LABEL_CLASS.get(label)
    return CLASS_VI[cls] if cls else None


# Labels that name the same physical object: every label of one v4 class. Used to drop
# overlapping duplicate boxes and to count a verified class once. Keys are class names.
CONCEPT_FAMILIES = {}
for _label, _cls in LABEL_CLASS.items():
    CONCEPT_FAMILIES.setdefault(_cls, ())
    CONCEPT_FAMILIES[_cls] += (_label,)
CONCEPT_FAMILIES = {c: labels for c, labels in CONCEPT_FAMILIES.items() if len(labels) > 1}
