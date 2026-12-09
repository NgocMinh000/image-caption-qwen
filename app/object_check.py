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

Weapon-like classes (field-20: a phone confirmed as a blade at p 1.00, a hammer and a
pipe as guns): one is offered only when the detector's own label is that class, never
through an alternative label, and a weapon-like verdict must then pass a yes/no
question of its own. "no" rejects the object; "yes" below `weapon_min_p` leaves it
uncertain.

Traces (field-20: sacks, fallen objects and rain puddles confirmed as stains, a
carton in a shop as an object on the road) pass the same kind of question, at
`trace_min_p`, or with `trace_check: "choice"` one choice among the trace and the
ordinary things it is mistaken for: the 4B model said "yes" to nearly every trace.
An object on the road is not offered on an indoor photo; classes in `traces_off`
are never offered. Smoke, fire, stains and burn marks have lookalikes of their own
(steam, lights, shadows and dirt).

A text region is first asked whether it holds text at all (`text_check: "choice"`):
"no_text" rejects it before its class is asked, unless its alternatives name
non-text classes, which are then asked alone; "unclear" leaves it uncertain.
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
OWN_GROUP_ONLY = frozenset({"entrance"})
PLACEMENT_GROUPS = frozenset(g for g, fields in GROUP_FIELDS.items() if "placement" in fields)


def candidate_classes(obj, max_classes=5, min_score=0.05):
    """The object's own class first, then its alternatives' classes, without repeats.

    A person is offered only to a person box: a bag's crop often shows its wearer. A
    weapon-like class is offered only as the box's own class. A door, gate, window or
    shutter is offered through an alternative only to a box of that group: field-20
    turned "broken glass", "broken door" and "metal pipe" boxes into windows (6 of 34
    windows were right).
    """
    own = class_of(obj["label"])
    own_group = CLASS_GROUP[own] if own else None
    classes = [own] if own else []
    for alt in obj.get("alternatives") or []:
        if (alt.get("score") or 0) < min_score:
            continue
        cls = class_of(alt["label"])
        if (
            cls
            and cls not in classes
            and (cls != "person" or own == "person")
            and CLASS_GROUP[cls] != "weapon_like"
            and (CLASS_GROUP[cls] not in OWN_GROUP_ONLY or own_group == CLASS_GROUP[cls])
        ):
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


EXAMPLES = {
    "blade_like": "dao, rựa, mã tấu, kiếm, kéo lớn",
    "stick_like": "gậy, côn, dùi cui, gậy bóng chày, thanh sắt hoặc ống tuýp rời cầm được",
    "gun_like": "súng ngắn, súng dài, súng đồ chơi trông như thật",
    "fire": "ngọn lửa đang cháy",
    "smoke": "khói đang bốc lên",
    "burn_mark": "vết cháy xém, vết đen do lửa trên tường, sàn, đồ vật",
    "broken_glass": "kính vỡ, mảnh kính vỡ, cửa kính nứt vỡ",
    "damaged_door": "cửa bị phá, cạy, móp, bung bản lề",
    "damaged_vehicle": "xe bị móp, vỡ kính, hư hỏng rõ ràng",
    "overturned_vehicle": "xe bị lật, đổ nghiêng",
    "object_on_road": "vật rơi vãi hoặc nằm chắn trên mặt đường",
    "stain": "vết máu, vết dầu, vết chất lỏng loang trên bề mặt",
}
NOT_IT = {
    "weapon_like": "vật khác (điện thoại, máy sấy, dụng cụ cắt tóc, đồ dùng, đồ chơi rõ "
    "ràng), một phần của công trình, đồ đạc, xe hay cây cối",
    "trace": "vật bình thường còn nguyên (bao, túi, thùng, hàng hóa, đồ đạc), vũng nước "
    "mưa, bóng đổ, hoa văn, đất cát, ánh đèn, hay vật nằm đúng chỗ của nó",
}
CHECKED_GROUPS = {"weapon_like": "weapon_min_p", "trace": "trace_min_p"}
YES, NO = "yes", "no"


def confirm_question(cls):
    group = CLASS_GROUP[cls]
    return "\n".join(
        [
            f"Vật trong khung đỏ có đúng là {CLASS_VI[cls]} không?",
            f"Ví dụ: {EXAMPLES[cls]}.",
            f"Trả lời no nếu đó là {NOT_IT[group]}, hoặc nếu không nhìn rõ.",
            'Trả lời bằng JSON {"answer": "yes"} hoặc {"answer": "no"}.',
        ]
    )


def confirm(backend, pictures, obj, cls, min_p, record=None):
    """(status, reason, p of the answer) for a weapon-like or trace verdict."""
    group = CLASS_GROUP[cls]
    answer = backend.write(
        [*pictures, confirm_question(cls)],
        SYSTEM,
        16,
        template={"next_field": lambda chosen: None if chosen else ("answer", (YES, NO))},
    )
    short = "weapon" if group == "weapon_like" else group
    if record:
        record({"kind": f"{short}_check", "id": obj["id"], "class": cls, **answer})
    field = (answer.get("fields") or {}).get("answer", {})
    value, p = field.get("value", NO), field.get("p", 0.0)
    if value != YES:
        return "rejected", f"{short}_not_confirmed", p
    if p < min_p:
        return "uncertain", f"{short}_low", p
    return "confirmed", "", p


LOOKALIKES = {
    "plain_surface": "mặt đường, vỉa hè, sàn, tường hay đất bình thường",
    "ordinary_object": "một đồ vật bình thường còn nguyên (bao, túi, thùng, dụng cụ, đồ đạc)",
    "person_or_vehicle": "người, xe, hoặc một phần của chúng",
    "unclear": "không nhìn rõ",
}


# Lookalikes of one trace class only (field-20: cooking steam confirmed as smoke).
CLASS_LOOKALIKES = {
    "smoke": {"steam": "hơi nước, hơi nóng bốc lên từ nồi, bếp, đồ ăn, cốc nước"},
    "fire": {"light": "ánh đèn, ánh nắng, đồ vật màu đỏ hay cam, hình ngọn lửa in trên vật"},
    "stain": {"shadow_or_dirt": "bóng đổ, vết bẩn, vết ố, hoa văn hay màu sẵn có của bề mặt"},
    "burn_mark": {"shadow_or_dirt": "bóng đổ, vết bẩn, vết ố, hoa văn hay màu sẵn có của bề mặt"},
}


def trace_options(cls):
    """The lookalikes with the trace in the middle, so neither end favours it."""
    plain = [*CLASS_LOOKALIKES.get(cls, {}), *LOOKALIKES]
    middle = len(plain) // 2
    return (*plain[:middle], cls, *plain[middle:])


def choice_question(cls, options):
    lines = ["Vùng trong khung đỏ là gì? Chọn một:"]
    shown = {**LOOKALIKES, **CLASS_LOOKALIKES.get(cls, {})}
    for option in options:
        text = f"{CLASS_VI[cls]} ({EXAMPLES[cls]})" if option == cls else shown[option]
        lines.append(f"- {option}: {text}")
    lines.append('Trả lời bằng JSON {"answer": "..."}.')
    return "\n".join(lines)


def confirm_trace_choice(backend, pictures, obj, cls, min_p, record=None):
    """(status, reason, p) from one choice among the trace and its lookalikes."""
    options = trace_options(cls)
    answer = backend.write(
        [*pictures, choice_question(cls, options)],
        SYSTEM,
        16,
        template={"next_field": lambda chosen: None if chosen else ("answer", options)},
    )
    if record:
        record({"kind": "trace_check", "id": obj["id"], "class": cls, **answer})
    field = (answer.get("fields") or {}).get("answer", {})
    value, p = field.get("value", "unclear"), field.get("p", 0.0)
    if value != cls:
        return "rejected", f"trace_{value}", p
    if p < min_p:
        return "uncertain", "trace_low", p
    return "confirmed", "", p


TEXT_OPTIONS = {
    "no_text": "không có chữ hay số nào: chỉ là hình vẽ, hoa văn, logo không chữ, bề mặt "
    "trơn, đồ vật, người",
    "text": "có chữ, số hoặc ký tự viết (kể cả nhỏ, mờ, bị che một phần, chữ nước ngoài)",
    "unclear": "không nhìn rõ",
}


def text_question():
    lines = ["Trong khung đỏ có chữ hoặc số nhìn thấy được không? Chọn một:"]
    lines += [f"- {k}: {v}" for k, v in TEXT_OPTIONS.items()]
    lines.append('Trả lời bằng JSON {"answer": "..."}.')
    return "\n".join(lines)


def confirm_text(backend, pictures, obj, min_p, record=None):
    """(status, reason, p) for a text region before its class is asked (field-20: Qwen
    grounding found text on 63 boxes, 19 of them right; most had no text at all)."""
    options = tuple(TEXT_OPTIONS)
    answer = backend.write(
        [*pictures, text_question()],
        SYSTEM,
        16,
        template={"next_field": lambda chosen: None if chosen else ("answer", options)},
    )
    if record:
        record({"kind": "text_check", "id": obj["id"], **answer})
    field = (answer.get("fields") or {}).get("answer", {})
    value, p = field.get("value", "unclear"), field.get("p", 0.0)
    if value == "no_text":
        return "rejected", "no_text", p
    if value != "text":
        return "uncertain", "text_unclear", p
    if p < min_p:
        return "uncertain", "text_low", p
    return "confirmed", "", p


def in_scene(cls, scene, off=()):
    if cls in off:
        return False
    return not (cls == "object_on_road" and scene.get("indoor_outdoor") == "indoor")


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
    classes = [c for c in classes if in_scene(c, scene, config.get("traces_off", ()))]

    def stopped(reason, check_p=None, status="rejected"):
        return {
            "class": BACKGROUND if status == "rejected" else OTHER,
            "status": status,
            "reason": reason,
            "class_p": 0.0,
            "check_p": None if check_p is None else round(check_p, 4),
            "candidates": classes,
            "attributes": {},
            "confidence": {},
            "crop_box": crop_box,
            "crop": crop,
            "ms": 0,
        }

    if not classes:
        return stopped("not_in_scene")
    pictures = [
        "Ảnh toàn cảnh, vật cần xét nằm trong khung đỏ:",
        views.overview([(box, RED)]),
        "Phóng to vùng có khung đỏ:",
        crop,
    ]
    text_p = None
    if CLASS_GROUP[classes[0]] == "text_region" and config.get("text_check") == "choice":
        verdict, why, text_p = confirm_text(
            backend, pictures, obj, config.get("text_min_p", 0.5), record
        )
        if verdict != "confirmed":
            # A text box whose alternatives name a thing (field-20: a plastic bag the
            # detector called "text on clothing") is still asked about the thing.
            things = [c for c in classes if CLASS_GROUP[c] != "text_region"]
            if verdict == "uncertain" or not things:
                return stopped(why, text_p, verdict)
            classes = things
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
    check_p = text_p
    group = CLASS_GROUP.get(cls)
    if status != "rejected" and group == "trace" and config.get("trace_check") == "choice":
        verdict, why, check_p = confirm_trace_choice(
            backend, pictures, obj, cls, config.get("trace_min_p", 0.8), record
        )
        if verdict != "confirmed":
            status, reason = verdict, why
    elif status != "rejected" and group in CHECKED_GROUPS:
        verdict, why, check_p = confirm(
            backend,
            pictures,
            obj,
            cls,
            config.get(CHECKED_GROUPS[CLASS_GROUP[cls]], 0.8),
            record,
        )
        if verdict != "confirmed":
            status, reason = verdict, why
    attributes = {k: v["value"] for k, v in fields.items() if k != "class"}
    return {
        "class": cls,
        "status": status,
        "reason": reason,
        "class_p": round(p, 4),
        "check_p": None if check_p is None else round(check_p, 4),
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
