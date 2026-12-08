"""G4: verify each object and read its attributes in one constrained JSON answer.

The model sees the overview with the object's red box and a crop of it. The first
field, `class`, is chosen among the object's candidate classes (the detector's or
Qwen's, the classes of its alternative labels) plus "background" and "other" (and,
for a person box, "not_real_person": a poster, a screen, a mirror, a mannequin). The
attributes of the class chosen follow in the same answer, when the box is big enough
(`attributes_enabled`); colours are not asked on an infrared image.

Status (scope 4.2):
  rejected   background, or a person that is not real;
  uncertain  "other", or the class's own probability below `class_min_p`;
  confirmed  a candidate class (the detector's or one of its alternatives').
"""

from app.geometry import class_of
from app.schema import (
    CLASS_GROUP,
    CLASS_VI,
    COLORS,
    FIELD_VI,
    GROUP_FIELDS,
    UNKNOWN,
    VALUE_VI,
    fields_for,
    infrared,
    is_color_field,
    options,
)
from app.views import RED

SYSTEM = "Bạn nhìn ảnh và trả lời ngắn gọn, chính xác."
BACKGROUND, OTHER, NOT_REAL = "background", "other", "not_real_person"
SPECIAL_VI = {
    BACKGROUND: "không có vật nào như vậy, chỉ là nền hoặc một phần của vật khác",
    OTHER: "một vật khác, không có trong danh sách",
    NOT_REAL: "người không có thật: hình vẽ, poster, hình trên màn hình, trong gương, "
    "tượng, ma-nơ-canh",
}
PLACEMENT_GROUPS = frozenset(g for g, fields in GROUP_FIELDS.items() if "placement" in fields)


def candidate_classes(obj, max_classes=5, min_score=0.05):
    """The object's own class first, then its alternatives' classes, without repeats.

    A person is offered only to a person box: a bag's crop often shows its wearer.
    """
    own = class_of(obj["label"])
    classes = [own] if own else []
    for alt in obj.get("alternatives") or []:
        if (alt.get("score") or 0) < min_score:
            continue
        cls = class_of(alt["label"])
        if cls and cls not in classes and (cls != "person" or own == "person"):
            classes.append(cls)
        if len(classes) >= max_classes:
            break
    return classes


def specials(classes):
    person = "person" in classes
    return [NOT_REAL, BACKGROUND, OTHER] if person else [BACKGROUND, OTHER]


def make_next_field(classes, scene, enabled):
    """The EnumTemplate field order: class, then the chosen class's attributes."""
    no_colour = infrared(scene)

    def next_field(chosen):
        if "class" not in chosen:
            return "class", (*classes, *specials(classes))
        cls = chosen["class"]
        if cls not in CLASS_GROUP or not enabled:
            return None
        for field, values in fields_for(cls).items():
            if field in chosen or (no_colour and is_color_field(field)):
                continue
            return field, options(values)
        return None

    return next_field


def describe_values(values):
    shown = [v for v in values if v != UNKNOWN]
    if tuple(shown) == COLORS:
        return "một màu trong bảng: " + " / ".join(COLORS)
    return " / ".join(f"{v} ({VALUE_VI.get(v, v)})" for v in shown)


def question(classes, scene, enabled, hint=None):
    """The prompt: class options, then the attributes of each candidate group."""
    lines = [
        "Xét vật nằm trong khung đỏ. Trả lời bằng JSON.",
        "class: vật trong khung đỏ là gì? Chọn một:",
    ]
    lines += [f"- {c}: {CLASS_VI[c]}" for c in classes]
    lines += [f"- {s}: {SPECIAL_VI[s]}" for s in specials(classes)]
    if enabled:
        groups = list(dict.fromkeys(CLASS_GROUP[c] for c in classes))
        no_colour = infrared(scene)
        lines.append(
            "Nếu class là một vật trong danh sách, trả lời tiếp các trường của nó; "
            "không nhìn rõ thì chọn unknown:"
        )
        seen = set()
        for cls in classes:
            for field, values in fields_for(cls).items():
                if field in seen or (no_colour and is_color_field(field)):
                    continue
                seen.add(field)
                lines.append(f"- {field} ({FIELD_VI[field]}): {describe_values(values)}")
        if hint and PLACEMENT_GROUPS & set(groups):
            lines.append(f"Gợi ý vị trí theo hình học: {hint} ({VALUE_VI[hint]}); hãy kiểm tra.")
    lines.append("Không đọc chữ trong ảnh, không đoán danh tính.")
    return "\n".join(lines)


def decide(cls, p, classes, min_p):
    if cls in (BACKGROUND, NOT_REAL):
        return "rejected", "not_real" if cls == NOT_REAL else BACKGROUND
    if cls == OTHER:
        return "uncertain", OTHER
    if cls not in classes:
        return "uncertain", "outside"  # cannot happen through the template
    if p < min_p:
        return "uncertain", "low"
    return "confirmed", ""


def check_object(backend, views, obj, box, scene, config, record=None):
    """One object's verdict and raw attributes (validated later by schema.validate).

    `obj` carries "id", "label", "alternatives", "attributes_enabled" and maybe
    "placement_hint" (app/geometry.annotate). Returns a dict: class, status, reason,
    class_p, candidates, attributes (raw values), confidence per field, crop_box, crop
    (the PIL crop, for saving).
    """
    classes = candidate_classes(
        obj, config.get("max_classes", 5), config.get("alternatives_min_score", 0.05)
    )
    if not classes:
        raise ValueError(f"{obj['id']}: label {obj['label']!r} has no v4 class")
    enabled = bool(obj.get("attributes_enabled"))
    crop, crop_box = views.crop([(box, RED)])
    pictures = [
        "Ảnh toàn cảnh, vật cần xét nằm trong khung đỏ:",
        views.overview([(box, RED)]),
        "Phóng to vùng có khung đỏ:",
        crop,
    ]
    answer = backend.write(
        [*pictures, question(classes, scene, enabled, obj.get("placement_hint"))],
        SYSTEM,
        config.get("object_tokens", 160),
        template={"next_field": make_next_field(classes, scene, enabled)},
    )
    if record:
        record({"kind": "object", "id": obj["id"], **answer})
    fields = answer.get("fields") or {}
    cls = fields.get("class", {}).get("value", OTHER)
    p = fields.get("class", {}).get("p", 0.0)
    status, reason = decide(cls, p, classes, config.get("class_min_p", 0.5))
    attributes = {k: v["value"] for k, v in fields.items() if k != "class"}
    return {
        "class": cls,
        "status": status,
        "reason": reason,
        "class_p": round(p, 4),
        "candidates": classes,
        "attributes": attributes,
        "confidence": {k: round(v["p"], 4) for k, v in fields.items()},
        "crop_box": crop_box,
        "crop": crop,
        "ms": answer.get("ms"),
    }


def needs_ocr(attributes, too_small):
    """A text region is worth sending to OCR when it is legible at least in part."""
    return not too_small and attributes.get("legibility") in ("clear", "blurry", "partly_covered")
