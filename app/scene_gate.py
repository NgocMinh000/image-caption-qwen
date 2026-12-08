"""G3: the scene gate, one constrained JSON answer on the whole image (scope 4.1).

The fields of app/schema.SCENE_FIELDS come in order; each value is forced into its
enum (or "unknown") by constrained.EnumTemplate. `scene_disturbed` is asked only of a
close-up indoor photo, so the template ends before it otherwise. The result decides
what later steps do: `image_type` switches close-up-only traces off on CCTV images,
`infrared` empties every colour.
"""

from app.schema import CONDITIONAL_SCENE, FIELD_VI, SCENE_FIELDS, options, validate_scene

SYSTEM = "Bạn nhìn ảnh và trả lời ngắn gọn, chính xác."

HINTS = {
    "image_type": "cctv = ảnh camera giám sát nhìn từ trên cao hoặc từ xa; "
    "close_up = ảnh chụp gần bằng máy ảnh hay điện thoại",
    "indoor_outdoor": "trong nhà hay ngoài trời",
    "place": "nơi chụp",
    "lighting": "day = ban ngày; night_lit = ban đêm có đèn; dark = tối",
    "infrared": "yes nếu là ảnh hồng ngoại đen trắng của camera ban đêm",
    "backlit": "yes nếu nguồn sáng phía sau làm chủ thể tối",
    "weather": "thời tiết nhìn thấy",
    "image_quality": "chất lượng ảnh",
    "scene_disturbed": "yes nếu đồ đạc bị lục lọi, xô đổ, vương vãi",
}


def asked(chosen):
    """Fields to ask after the values in `chosen`: conditional ones only when they apply."""
    fields = []
    for field in SCENE_FIELDS:
        condition = CONDITIONAL_SCENE.get(field)
        if condition and any(chosen.get(k) != v for k, v in condition.items()):
            continue
        fields.append(field)
    return fields


def next_field(chosen):
    for field in asked(chosen):
        if field not in chosen:
            return field, options(SCENE_FIELDS[field])
    return None


def question():
    lines = [
        f"- {field} ({FIELD_VI[field]}): {' / '.join(options(values))}. {HINTS[field]}."
        for field, values in SCENE_FIELDS.items()
    ]
    return (
        "Phân loại bức ảnh theo các trường dưới đây. Mỗi trường chọn đúng một giá trị trong "
        "danh sách; không chắc thì chọn unknown.\n"
        + "\n".join(lines)
        + "\nscene_disturbed chỉ trả lời với ảnh chụp gần trong nhà. Trả lời bằng JSON."
    )


def gate(backend, picture, config, record=None):
    """(scene, details): the validated scene fields and each field's confidence."""
    answer = backend.write(
        [picture, question()],
        SYSTEM,
        config.get("gate_tokens", 160),
        template={"next_field": next_field},
    )
    if record:
        record({"kind": "gate", **answer})
    fields = answer.get("fields") or {}
    scene = validate_scene({k: v["value"] for k, v in fields.items()})
    confidence = {k: round(v["p"], 4) for k, v in fields.items()}
    return scene, {"confidence": confidence, "ms": answer.get("ms"), "tokens": answer["tokens"]}
