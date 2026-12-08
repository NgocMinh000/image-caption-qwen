"""The v4 output schema: one source for every enum, Vietnamese label and validity rule.

docs/plans/scope-v4.md section 4 is the specification. Keys and enum values are fixed
English; every value has a Vietnamese name (`vi`) for display. Every enum the model
fills also accepts "unknown". Fields marked (code) in the scope are computed by
app/geometry.py and never asked.

An object's `class` is one of CLASSES; its `group` follows. Within a group the class
is the type the scope lists as an attribute (`vehicle_type`, `device_type`, ...), so
the model answers it once, as `class`, and `type_attribute` copies it.
"""

import copy

UNKNOWN = "unknown"

# --- scene (scope 4.1) --------------------------------------------------------------
SCENE_FIELDS = {
    "image_type": ("cctv", "close_up"),
    "indoor_outdoor": ("indoor", "outdoor"),
    "place": (
        "street",
        "alley",
        "sidewalk",
        "intersection",
        "parking",
        "shop",
        "bank_atm",
        "home_room",
        "corridor_stairs",
        "yard_gate",
        "warehouse",
        "station",
        "other",
    ),
    "lighting": ("day", "night_lit", "dark"),
    "infrared": ("yes", "no"),
    "backlit": ("yes", "no"),
    "weather": ("rain", "fog", "none_visible"),
    "image_quality": ("clear", "blurry", "noisy", "partly_occluded"),
    "scene_disturbed": ("yes", "no"),
}
# Asked only of close-up indoor photos (scope 4.1); null otherwise.
CONDITIONAL_SCENE = {"scene_disturbed": {"image_type": "close_up", "indoor_outdoor": "indoor"}}

# --- groups and classes -------------------------------------------------------------
GROUPS = (
    "person",
    "vehicle",
    "device",
    "personal_item",
    "weapon_like",
    "document",
    "trace",
    "text_region",
    "entrance",
)
GROUP_VI = {
    "person": "người",
    "vehicle": "phương tiện",
    "device": "thiết bị",
    "personal_item": "đồ cá nhân",
    "weapon_like": "vật giống vũ khí",
    "document": "giấy tờ",
    "trace": "dấu vết",
    "text_region": "vùng chữ",
    "entrance": "cửa, cổng",
}
GROUP_COLORS = {
    "person": "#FF3030",
    "vehicle": "#00C853",
    "device": "#2979FF",
    "personal_item": "#FF9100",
    "weapon_like": "#D500F9",
    "document": "#00B8D4",
    "trace": "#795548",
    "text_region": "#FFD600",
    "entrance": "#607D8B",
}

GROUP_CLASSES = {
    "person": ("person",),
    "vehicle": (
        "motorbike",
        "bicycle",
        "car",
        "pickup",
        "bus",
        "truck",
        "cart",
        "boat",
        "other_vehicle",
    ),
    "device": ("phone", "laptop", "tablet", "camera"),
    "personal_item": (
        "backpack",
        "handbag",
        "crossbody_bag",
        "suitcase",
        "plastic_bag",
        "carton_box",
        "sack",
    ),
    "weapon_like": ("blade_like", "stick_like", "gun_like"),
    "document": ("card", "sheet", "booklet", "envelope"),
    "trace": (
        "fire",
        "smoke",
        "burn_mark",
        "broken_glass",
        "damaged_door",
        "damaged_vehicle",
        "overturned_vehicle",
        "object_on_road",
        "stain",
    ),
    "text_region": (
        "license_plate",
        "sign",
        "place_info",
        "clothing_text",
        "product_label",
        "document_text",
        "screen_text",
    ),
    "entrance": ("door", "gate", "window", "shutter"),
}
CLASS_GROUP = {c: g for g, classes in GROUP_CLASSES.items() for c in classes}
CLASSES = tuple(CLASS_GROUP)

# The scope's type attribute of each group: the object's class, copied by validate.
TYPE_ATTRIBUTE = {
    "vehicle": "vehicle_type",
    "device": "device_type",
    "personal_item": "asset_type",
    "weapon_like": "shape_group",
    "document": "doc_form",
    "text_region": "region_type",
    "entrance": "entrance_type",
}


def type_value(cls):
    """The type attribute's value for a class: vehicle "other_vehicle" is "other"."""
    return "other" if cls == "other_vehicle" else cls


# Trace classes only a close-up photo can show; off when image_type is cctv.
CLOSE_UP_ONLY = frozenset({"burn_mark", "broken_glass", "damaged_door", "stain"})
# Traces whose colour is asked (scope 4.3).
COLORED_TRACES = frozenset({"smoke", "stain"})

COLORS = (
    "black",
    "white",
    "gray",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "brown",
    "pink",
    "purple",
    "beige",
    "silver",
    "multi",
)

# --- attributes per group (scope 4.3) -----------------------------------------------
# Flat field names: the person's upper/lower clothes are upper_type and upper_color
# when asked and nested into {"type", "color"} in the output (NESTED).
PERSON_FIELDS = {
    "apparent_gender": ("male", "female"),
    "age_group": ("child", "adult", "elderly"),
    "upper_type": ("short_sleeve", "long_sleeve", "jacket", "raincoat", "uniform"),
    "upper_color": COLORS,
    "lower_type": ("long_pants", "shorts", "skirt"),
    "lower_color": COLORS,
    "headwear": ("helmet", "cap_hat", "none"),
    "headwear_color": COLORS,
    "mask": ("yes", "no"),
    "face_visibility": ("visible", "partly_covered", "fully_covered", "back_turned"),
    "pose": ("standing", "sitting", "on_vehicle", "lying", "bending_kneeling"),
}
PLACEMENT = ("in_hand", "worn", "on_vehicle", "on_ground", "on_surface")
GROUP_FIELDS = {
    "person": PERSON_FIELDS,
    "vehicle": {"color": COLORS, "has_rider": ("yes", "no")},
    "device": {"color": COLORS, "screen": ("on", "off", "not_visible"), "placement": PLACEMENT},
    "personal_item": {"color": COLORS, "placement": PLACEMENT},
    "weapon_like": {"color": COLORS, "placement": PLACEMENT},
    "document": {"color": COLORS, "placement": PLACEMENT},
    "trace": {"color": COLORS},
    "text_region": {"legibility": ("clear", "blurry", "partly_covered", "fully_covered")},
    "entrance": {"state": ("open", "closed")},
}
NESTED = {"upper": ("upper_type", "upper_color"), "lower": ("lower_type", "lower_color")}
# Legibility the model never chooses: app/geometry.py sets it from the box height.
LEGIBILITY_CODE = ("too_small",)


def is_color_field(name):
    return name == "color" or name.endswith("_color")


def fields_for(cls):
    """{field: allowed values without "unknown"} the model is asked for `cls`."""
    group = CLASS_GROUP[cls]
    fields = dict(GROUP_FIELDS[group])
    if group == "trace" and cls not in COLORED_TRACES:
        fields.pop("color")
    return fields


def options(values):
    """An enum's values as the model may answer them: the listed ones plus unknown."""
    return (*values, UNKNOWN)


# --- Vietnamese names ---------------------------------------------------------------
CLASS_VI = {
    "person": "người",
    "motorbike": "xe máy",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "pickup": "xe bán tải",
    "bus": "xe buýt",
    "truck": "xe tải",
    "cart": "xe đẩy, xe ba gác",
    "boat": "thuyền",
    "other_vehicle": "phương tiện khác",
    "phone": "điện thoại",
    "laptop": "máy tính xách tay",
    "tablet": "máy tính bảng",
    "camera": "máy ảnh",
    "backpack": "ba lô",
    "handbag": "túi xách",
    "crossbody_bag": "túi đeo chéo",
    "suitcase": "vali",
    "plastic_bag": "túi ni lông",
    "carton_box": "thùng các tông",
    "sack": "bao tải",
    "blade_like": "vật giống lưỡi sắc",
    "stick_like": "vật dạng gậy",
    "gun_like": "vật có hình dạng giống súng",
    "card": "thẻ",
    "sheet": "tờ giấy",
    "booklet": "sổ, cuốn",
    "envelope": "phong bì",
    "fire": "lửa",
    "smoke": "khói",
    "burn_mark": "vết cháy",
    "broken_glass": "kính vỡ",
    "damaged_door": "cửa bị hư hỏng",
    "damaged_vehicle": "xe bị hư hỏng",
    "overturned_vehicle": "xe bị lật",
    "object_on_road": "vật rơi trên đường",
    "stain": "vết loang",
    "license_plate": "biển số xe",
    "sign": "biển hiệu",
    "place_info": "biển số nhà, địa chỉ",
    "clothing_text": "chữ trên quần áo",
    "product_label": "nhãn sản phẩm",
    "document_text": "chữ trên giấy tờ",
    "screen_text": "chữ trên màn hình",
    "door": "cửa ra vào",
    "gate": "cổng",
    "window": "cửa sổ",
    "shutter": "cửa cuốn",
}

VALUE_VI = {
    UNKNOWN: "không rõ",
    # scene
    "cctv": "camera giám sát",
    "close_up": "ảnh chụp gần",
    "indoor": "trong nhà",
    "outdoor": "ngoài trời",
    "street": "đường phố",
    "alley": "ngõ hẻm",
    "sidewalk": "vỉa hè",
    "intersection": "ngã tư, giao lộ",
    "parking": "bãi đỗ xe",
    "shop": "cửa hàng",
    "bank_atm": "ngân hàng, cây ATM",
    "home_room": "phòng trong nhà",
    "corridor_stairs": "hành lang, cầu thang",
    "yard_gate": "sân, cổng",
    "warehouse": "kho",
    "station": "bến xe, nhà ga",
    "other": "khác",
    "day": "ban ngày",
    "night_lit": "ban đêm có đèn",
    "dark": "tối",
    "yes": "có",
    "no": "không",
    "rain": "mưa",
    "fog": "sương mù",
    "none_visible": "không thấy",
    "clear": "rõ",
    "blurry": "mờ",
    "noisy": "nhiễu",
    "partly_occluded": "bị che một phần",
    # person
    "male": "nam",
    "female": "nữ",
    "child": "trẻ em",
    "adult": "người lớn",
    "elderly": "người già",
    "short_sleeve": "áo ngắn tay",
    "long_sleeve": "áo dài tay",
    "jacket": "áo khoác",
    "raincoat": "áo mưa",
    "uniform": "đồng phục",
    "long_pants": "quần dài",
    "shorts": "quần ngắn",
    "skirt": "váy",
    "helmet": "mũ bảo hiểm",
    "cap_hat": "mũ, nón",
    "none": "không đội",
    "visible": "nhìn rõ mặt",
    "partly_covered": "bị che một phần",
    "fully_covered": "bị che hoàn toàn",
    "back_turned": "quay lưng",
    "standing": "đứng",
    "sitting": "ngồi",
    "on_vehicle": "trên xe",
    "lying": "nằm",
    "bending_kneeling": "cúi, quỳ",
    # objects
    "on": "đang sáng",
    "off": "tắt",
    "not_visible": "không thấy màn hình",
    "in_hand": "cầm trên tay",
    "worn": "đeo trên người",
    "on_ground": "trên mặt đất",
    "on_surface": "trên bề mặt",
    "too_small": "quá nhỏ",
    "open": "mở",
    "closed": "đóng",
    # colours
    "black": "đen",
    "white": "trắng",
    "gray": "xám",
    "red": "đỏ",
    "orange": "cam",
    "yellow": "vàng",
    "green": "xanh lá",
    "blue": "xanh dương",
    "brown": "nâu",
    "pink": "hồng",
    "purple": "tím",
    "beige": "be",
    "silver": "bạc",
    "multi": "nhiều màu",
}
FIELD_VI = {
    "image_type": "loại ảnh",
    "indoor_outdoor": "trong nhà / ngoài trời",
    "place": "nơi",
    "lighting": "ánh sáng",
    "infrared": "hồng ngoại",
    "backlit": "ngược sáng",
    "weather": "thời tiết",
    "image_quality": "chất lượng ảnh",
    "scene_disturbed": "hiện trường bị xáo trộn",
    "apparent_gender": "giới tính (bề ngoài)",
    "age_group": "nhóm tuổi",
    "upper_type": "áo",
    "upper_color": "màu áo",
    "lower_type": "quần, váy",
    "lower_color": "màu quần, váy",
    "headwear": "mũ",
    "headwear_color": "màu mũ",
    "mask": "khẩu trang",
    "face_visibility": "khuôn mặt",
    "pose": "tư thế",
    "color": "màu",
    "has_rider": "có người trên xe",
    "screen": "màn hình",
    "placement": "vị trí",
    "legibility": "độ đọc được",
    "state": "trạng thái",
    "rider_count": "số người trên xe",
}
# Every class name may be shown as a type attribute's value too.
VALUE_VI.update({type_value(c): v for c, v in CLASS_VI.items() if type_value(c) not in VALUE_VI})


def value_vi(value):
    return None if value is None else VALUE_VI.get(value, value)


# --- validation ---------------------------------------------------------------------
def _clean(value, allowed):
    value = value.strip().lower() if isinstance(value, str) else value
    return value if value in allowed or value == UNKNOWN else UNKNOWN


def validate_scene(scene):
    """A copy of `scene` with every field in its enum (else "unknown") and `*_vi` names.

    A conditional field (scene_disturbed) is null unless its condition holds.
    """
    out = {}
    for field, values in SCENE_FIELDS.items():
        condition = CONDITIONAL_SCENE.get(field)
        if condition and any(out.get(k) != v for k, v in condition.items()):
            out[field] = None
            continue
        out[field] = _clean((scene or {}).get(field), values)
    out.update({f"{field}_vi": value_vi(out[field]) for field in SCENE_FIELDS})
    return out


def infrared(scene):
    return (scene or {}).get("infrared") == "yes"


def validate(obj, scene):
    """A copy of one object with valid attributes (scope section 3, step 6).

    - class outside CLASSES raises ValueError: the pipeline only builds known classes;
    - group and label_vi follow the class; the type attribute copies it;
    - an attribute outside its enum becomes "unknown"; a missing one too, when the
      object's attributes are enabled (otherwise attributes stay empty);
    - on an infrared image every colour is null;
    - a weapon-like object always needs review;
    - person clothes are nested into upper/lower {"type", "color"};
    - every value gets a `*_vi` name next to it.
    """
    out = copy.deepcopy(obj)
    cls = out.get("class")
    if cls not in CLASS_GROUP:
        raise ValueError(f"Unknown v4 class: {cls!r}")
    group = CLASS_GROUP[cls]
    out["group"], out["label_vi"] = group, CLASS_VI[cls]
    raw = out.get("attributes") or {}
    attributes = {}
    if out.get("attributes_enabled", True):
        for field, values in fields_for(cls).items():
            allowed = (*values, *LEGIBILITY_CODE) if field == "legibility" else values
            attributes[field] = _clean(raw.get(field), allowed)
    elif group == "text_region" and raw.get("legibility") in LEGIBILITY_CODE:
        attributes["legibility"] = raw["legibility"]
    if group in TYPE_ATTRIBUTE:
        attributes[TYPE_ATTRIBUTE[group]] = type_value(cls)
    # Code-made values pass through unchanged.
    for field in ("rider_count", "needs_ocr", "crop"):
        if field in raw:
            attributes[field] = raw[field]
    if infrared(scene):
        for field in list(attributes):
            if is_color_field(field):
                attributes[field] = None
    for name, (type_field, color_field) in NESTED.items():
        if type_field in attributes or color_field in attributes:
            attributes[name] = {
                "type": attributes.pop(type_field, UNKNOWN),
                "color": attributes.pop(color_field, UNKNOWN),
            }
    out["attributes"] = attributes
    out["attributes_vi"] = attributes_vi(attributes)
    out["needs_review"] = bool(out.get("needs_review")) or group == "weapon_like"
    return out


def attributes_vi(attributes):
    """{field: Vietnamese value} for display; nested clothes as "loại, màu"."""
    shown = {}
    for field, value in attributes.items():
        if field in ("needs_ocr", "crop", "rider_count"):
            continue
        if isinstance(value, dict):
            parts = [value_vi(value.get("type")), value_vi(value.get("color"))]
            shown[field] = ", ".join(p for p in parts if p)
        else:
            shown[field] = value_vi(value) if isinstance(value, str) else value
    return shown
