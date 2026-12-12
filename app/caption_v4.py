"""G5: the caption, written from the JSON and checked against it by code.

facts() turns the validated JSON into Vietnamese lines: the scene, each person's
attributes, things with their colour, traces, text regions ("có biển số", never what
it says) and entrances. The model writes 1-3 sentences from them and the overview; it
may relate things to each other in its own words (scope: relations are not asked or
verified).

With `caption_style: "grouped"` (grouped_facts) a person's held and worn things go on
the person's line, other things are counted by name and colour, names lose their
alternatives ("xe đẩy", not "xe đẩy, xe ba gác"), the caption is asked in 2-3
sentences led by the main activity, a caption cut by the token budget ends at its last
full sentence, and the check takes no word the facts use for unsupported.

check() needs no model call. A caption is wrong where it
  - names a catalog thing whose class the JSON does not hold (unsupported),
  - gives a thing or a garment a colour the JSON does not (colour),
  - gives any colour on an infrared image (infrared_colour),
  - counts more of something than the JSON has (count),
  - names a specific weapon ("dao", "súng", "dùi cui") instead of a shape (weapon_name),
  - says a person's gender or age ("phụ nữ", "cô gái", "trẻ em"), which v4 does not
    ask (gender_age),
  - quotes text read off the image (read_text; removed by regex as before).
A wrong caption is rewritten once with the problems listed; what is still wrong is
cut clause by clause (caption_text.drop_clauses), and an empty result falls back to
a caption built from the counts.
"""

import re

from app.caption_text import clean_caption, drop_clauses, joined, number_vi
from app.grounding_catalog import CATALOG, LABEL_CLASS, LABEL_VI
from app.naming import terms
from app.schema import CLASS_VI, UNKNOWN, VALUE_VI

SYSTEM = "Bạn viết mô tả ảnh ngắn gọn, chính xác, chỉ bằng tiếng Việt."

# --- facts --------------------------------------------------------------------------
SCENE_ORDER = ("image_type", "indoor_outdoor", "place", "lighting", "weather")


def known(value):
    return value not in (None, UNKNOWN, "")


def vi(value):
    return VALUE_VI.get(value, value)


def scene_line(scene):
    parts = [vi(scene[f]) for f in SCENE_ORDER if known(scene.get(f)) and scene[f] != "other"]
    if scene.get("infrared") == "yes":
        parts.append("ảnh hồng ngoại đen trắng, không có màu")
    if scene.get("backlit") == "yes":
        parts.append("ngược sáng")
    if known(scene.get("image_quality")) and scene["image_quality"] != "clear":
        parts.append("ảnh " + vi(scene["image_quality"]))
    if scene.get("scene_disturbed") == "yes":
        parts.append("đồ đạc bị xáo trộn")
    return "Bối cảnh: " + ", ".join(parts) + "." if parts else ""


def garment(item, default):
    if not isinstance(item, dict):
        return None
    kind = vi(item["type"]) if known(item.get("type")) else default
    colour = vi(item["color"]) if known(item.get("color")) else None
    if not known(item.get("type")) and colour is None:
        return None
    return f"{kind} {colour}" if colour else kind


def person_line(obj, vehicles):
    a = obj["attributes"]
    parts = []
    clothes = [g for g in (garment(a.get("upper"), "áo"), garment(a.get("lower"), "quần")) if g]
    if clothes:
        parts.append("mặc " + ", ".join(clothes))
    if a.get("headwear") == "none":
        parts.append("không đội mũ")
    elif known(a.get("headwear")):
        colour = a.get("headwear_color")
        parts.append("đội " + vi(a["headwear"]) + (f" {vi(colour)}" if known(colour) else ""))
    if a.get("mask") == "yes":
        parts.append("đeo khẩu trang")
    if known(a.get("face_visibility")) and a["face_visibility"] != "visible":
        parts.append("mặt " + vi(a["face_visibility"]))
    if known(a.get("pose")):
        pose = vi(a["pose"])
        ridden = vehicles.get(obj.get("parent_id"))
        if a["pose"] == "on_vehicle" and ridden:
            pose = "ngồi trên " + CLASS_VI[ridden["class"]]
        parts.append(pose)
    return "; ".join(parts) or "không rõ chi tiết"


def thing_name(obj):
    """Vietnamese name with colour: "xe máy đỏ", "vật dạng gậy đen"."""
    name = CLASS_VI[obj["class"]]
    colour = obj["attributes"].get("color")
    return f"{name} {vi(colour)}" if known(colour) else name


def thing_line(obj, people):
    a = obj["attributes"]
    text = thing_name(obj)
    extra = []
    if obj["group"] == "vehicle" and obj.get("rider_count"):
        extra.append(f"{number_vi(obj['rider_count'])} người trên xe")
    if obj["group"] == "entrance" and known(a.get("state")):
        extra.append("đang " + vi(a["state"]))
    placement = a.get("placement")
    if known(placement):
        owner = people.get(obj.get("parent_id"))
        extra.append(
            vi(placement) + (" của một người" if owner and placement != "on_ground" else "")
        )
    return text + (f" ({', '.join(extra)})" if extra else "")


def facts(scene, objects, text_regions, traces, max_people=8, max_things=12):
    """(lines, counts): the caption prompt's facts and what the check compares with.

    Only confirmed objects count; uncertain ones are left out of the caption.
    """
    kept = [o for o in objects if o["status"] == "confirmed"]
    people = [o for o in kept if o["group"] == "person"]
    people.sort(key=lambda o: -o["area_ratio"])
    vehicles = {o["id"]: o for o in kept if o["group"] == "vehicle"}
    by_person = {o["id"]: o for o in people}
    lines = [scene_line(scene)] if scene_line(scene) else []
    described = [p for p in people if p["attributes_enabled"]][:max_people]
    for k, person in enumerate(described, start=1):
        lines.append(f"- Người {k}: {person_line(person, vehicles)}.")
    far = len(people) - len(described)
    if far:
        lines.append(f"- {number_vi(far)} người khác ở xa hoặc quá nhỏ để tả.")
    things = [o for o in kept if o["group"] != "person"]
    things.sort(key=lambda o: -o["area_ratio"])
    for obj in things[:max_things]:
        lines.append(f"- {thing_line(obj, by_person)}.")
    for trace in [t for t in traces if t["status"] == "confirmed"]:
        lines.append(f"- Dấu vết: {thing_name(trace)}.")
    texts = [t for t in text_regions if t["status"] == "confirmed"]
    if texts:
        tally = {}
        for t in texts:
            tally[CLASS_VI[t["class"]]] = tally.get(CLASS_VI[t["class"]], 0) + 1
        shown = [f"{number_vi(n)} {name}" for name, n in tally.items()]
        lines.append(f"- Có {joined(shown)} (không đọc nội dung).")
    counts = {"people": len(people), "classes": {}}
    for obj in kept + [t for t in traces if t["status"] == "confirmed"] + texts:
        counts["classes"][obj["class"]] = counts["classes"].get(obj["class"], 0) + 1
    return lines, counts


# --- grouped facts (caption_style "grouped") ------------------------------------------
# field-v4j: 6 of 20 captions were cut at the token budget, listing every bag on its own
# line; class names with a comma ("biển hiệu, biển số nhà", place "sân, cổng") were
# copied into the caption and then flagged; who carries what was guessed because the
# owner was never named.
CARRIED_GROUPS = frozenset({"personal_item", "device", "document", "weapon_like"})
CAPTION_PLACE = {"yard_gate": "sân"}
NOT_SHOWN = frozenset({"not_visible", "none_visible", "other"})
HELD = frozenset({"in_hand", "worn"})


def caption_name(cls):
    """The class's first Vietnamese name: "xe đẩy" for "xe đẩy, xe ba gác"."""
    return CLASS_VI[cls].split(",")[0].strip()


def short_name(obj):
    colour = obj["attributes"].get("color")
    name = caption_name(obj["class"])
    return f"{name} {vi(colour)}" if known(colour) else name


def grouped_scene_line(scene):
    parts = []
    for field in SCENE_ORDER:
        value = scene.get(field)
        if not known(value) or value in NOT_SHOWN:
            continue
        text = CAPTION_PLACE.get(value) if field == "place" else None
        parts.append(text or vi(value).replace(", ", " hoặc "))
    if scene.get("infrared") == "yes":
        parts.append("ảnh hồng ngoại đen trắng, không có màu")
    if scene.get("backlit") == "yes":
        parts.append("ngược sáng")
    if scene.get("scene_disturbed") == "yes":
        parts.append("đồ đạc bị xáo trộn")
    return "Bối cảnh: " + ", ".join(parts) + "." if parts else ""


def tally(names):
    """["túi ni lông trắng"] * 3 -> ["ba túi ni lông trắng"], first-seen order."""
    counted = {}
    for name in names:
        counted[name] = counted.get(name, 0) + 1
    return [name if n == 1 else f"{number_vi(n)} {name}" for name, n in counted.items()]


def grouped_facts(scene, objects, text_regions, traces, max_people=8, max_lines=8):
    """(lines, counts) like facts(), with each person's own things on the person's line,
    other things counted by name and colour, and every name without its alternatives."""
    kept = [o for o in objects if o["status"] == "confirmed"]
    people = sorted((o for o in kept if o["group"] == "person"), key=lambda o: -o["area_ratio"])
    vehicles = {o["id"]: o for o in kept if o["group"] == "vehicle"}
    things = sorted((o for o in kept if o["group"] != "person"), key=lambda o: -o["area_ratio"])
    described = [p for p in people if p["attributes_enabled"]][:max_people]
    shown = {p["id"] for p in described}
    carried = {}
    for obj in things:
        if (
            obj["group"] in CARRIED_GROUPS
            and obj.get("parent_id") in shown
            and obj["attributes"].get("placement", "worn") in HELD
        ):
            carried.setdefault(obj["parent_id"], []).append(obj)
    lines = [grouped_scene_line(scene)] if grouped_scene_line(scene) else []
    for k, person in enumerate(described, start=1):
        # "đội mũ, nón đen" -> "đội mũ đen": each value by its first name
        text = re.sub(r"(mũ), nón", r"\1", person_line(person, vehicles))
        ridden = vehicles.get(person.get("parent_id"))
        if ridden and person["attributes"].get("pose") == "on_vehicle":
            text = text.replace(
                "ngồi trên " + CLASS_VI[ridden["class"]], "ngồi trên " + short_name(ridden)
            )
        own = carried.get(person["id"])
        if own:
            text += "; cầm hoặc đeo " + joined(tally(short_name(o) for o in own))
        lines.append(f"- Người {k}: {text}.")
    far = len(people) - len(described)
    if far:
        lines.append(f"- {number_vi(far)} người khác ở xa hoặc quá nhỏ để tả.")
    attached = {o["id"] for own in carried.values() for o in own}
    rest = [o for o in things if o["id"] not in attached]
    names = []
    for obj in rest:
        name = short_name(obj)
        riders = obj.get("rider_count") or obj["attributes"].get("rider_count")
        if obj["group"] == "vehicle" and riders:
            name += f" (có {number_vi(riders)} người trên xe)"
        if obj["group"] == "entrance" and known(obj["attributes"].get("state")):
            name += " đang " + vi(obj["attributes"]["state"])
        names.append(name)
    counted = tally(names)
    lines += [f"- {n}." for n in counted[:max_lines]]
    if len(counted) > max_lines:
        lines.append("- vài đồ vật nhỏ khác.")
    for trace in [t for t in traces if t["status"] == "confirmed"]:
        lines.append(f"- Dấu vết: {short_name(trace)}.")
    texts = [t for t in text_regions if t["status"] == "confirmed"]
    if texts:
        lines.append(
            f"- Có {joined(tally(caption_name(t['class']) for t in texts))} (không đọc nội dung)."
        )
    counts = {"people": len(people), "classes": {}}
    for obj in kept + [t for t in traces if t["status"] == "confirmed"] + texts:
        counts["classes"][obj["class"]] = counts["classes"].get(obj["class"], 0) + 1
    return lines, counts


def grouped_prompt(lines, counts, scene):
    if len(lines) > (1 if lines and lines[0].startswith("Bối cảnh") else 0):
        body = "Các điều đã xác định trong ảnh:\n" + "\n".join(lines)
        if counts["people"]:
            body += f"\nTổng cộng {counts['people']} người."
        rule = (
            "Câu đầu nói bối cảnh và việc chính đang diễn ra mà nhìn thấy rõ trong ảnh. "
            "Không cần kể hết mọi vật: chọn người và vật quan trọng, gộp vật giống nhau. "
            "Chỉ nhắc người và vật có trong danh sách. Chỉ nói ai mang vật gì hay ngồi trên "
            "xe nào khi danh sách ghi như vậy. Màu, chi tiết của dòng nào chỉ thuộc người "
            "hay vật của dòng đó."
        )
    else:
        body = "\n".join(lines) or "Không có người hay vật nào được xác định."
        rule = "Chỉ tả bối cảnh chung nhìn thấy, không nhắc người hay đồ vật cụ thể."
    if scene.get("infrared") == "yes":
        rule += " Ảnh hồng ngoại: không nói màu sắc."
    return (
        f"{body}\n\nViết 2 đến 3 câu tiếng Việt, tổng cộng không quá 70 chữ, mô tả toàn "
        f"cảnh. {rule} Gọi người là 'một người', 'người thứ hai'…, không nói giới tính hay "
        "tuổi (nam, nữ, đàn ông, phụ nữ, cô gái, trẻ em, người già). Vật giống vũ khí chỉ "
        "gọi theo hình dạng như trong danh sách, không gọi là dao, súng hay dùi cui. Không "
        "đọc chữ, biển số hay tên trong ảnh; không đoán danh tính, ý định. Không bắt đầu "
        'bằng "Ảnh" hay "Trong ảnh". Chỉ trả caption.'
    )


# Phrases that hold a catalog word but name no catalog thing ("cửa" in "cửa hàng").
NOT_THINGS = re.compile(
    r"(?<!\w)(?:cửa hàng|cửa tiệm|cửa sổ|cửa kính trưng bày|số nhà|biển số nhà)(?!\w)", re.I
)


def said_in(phrase, text):
    return bool(text) and re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text) is not None


def last_sentence_end(text):
    """`text` up to its last full sentence, when the token budget cut it."""
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
    return text[: ends[-1]].strip() if ends else text


def prompt(lines, counts, scene):
    if len(lines) > (1 if lines and lines[0].startswith("Bối cảnh") else 0):
        body = "Các điều đã xác định trong ảnh:\n" + "\n".join(lines)
        if counts["people"]:
            body += f"\nTổng cộng {counts['people']} người."
        rule = (
            "Chỉ nhắc người và vật có trong danh sách, cộng bối cảnh chung; được tả vị trí "
            "và quan hệ giữa chúng theo những gì nhìn thấy. Màu, chi tiết của dòng nào chỉ "
            "thuộc người hay vật của dòng đó."
        )
    else:
        body = "\n".join(lines) or "Không có người hay vật nào được xác định."
        rule = "Chỉ tả bối cảnh chung nhìn thấy, không nhắc người hay đồ vật cụ thể."
    if scene.get("infrared") == "yes":
        rule += " Ảnh hồng ngoại: không nói màu sắc."
    return (
        f"{body}\n\nViết 1 đến 3 câu tiếng Việt mô tả toàn cảnh. {rule} "
        "Gọi người là 'một người', 'người thứ hai'…, "
        "không nói giới tính hay tuổi (nam, nữ, đàn ông, phụ nữ, cô gái, trẻ em, người già). "
        "Vật giống vũ khí chỉ "
        "gọi theo hình dạng như trong danh sách, không gọi là dao, súng hay dùi cui. Không đọc "
        "chữ, biển số hay tên trong ảnh; không đoán danh tính, ý định. Không bắt đầu bằng "
        '"Ảnh" hay "Trong ảnh". Chỉ trả caption.'
    )


def fallback(counts):
    parts = [f"{number_vi(counts['people'])} người"] if counts["people"] else []
    parts += [
        f"{number_vi(n)} {CLASS_VI[c]}" for c, n in counts["classes"].items() if c != "person"
    ]
    return (
        f"Trong cảnh có {joined(parts)}." if parts else "Không xác định được người hay vật cần tả."
    )


# --- check --------------------------------------------------------------------------
COLOR_WORDS = {
    "đen": ("black",),
    "trắng": ("white",),
    "xám": ("gray", "silver"),
    "ghi": ("gray", "silver"),
    "đỏ": ("red",),
    "cam": ("orange",),
    "vàng": ("yellow", "beige"),
    "xanh lá": ("green",),
    "xanh lục": ("green",),
    "xanh dương": ("blue",),
    "xanh lam": ("blue",),
    "xanh nước biển": ("blue",),
    "xanh": ("green", "blue"),
    "nâu": ("brown", "beige"),
    "hồng": ("pink",),
    "tím": ("purple",),
    "be": ("beige", "white", "brown"),
    "kem": ("beige", "white"),
    "bạc": ("silver", "gray", "white"),
    "nhiều màu": ("multi",),
    "sặc sỡ": ("multi",),
}
_COLOR = re.compile(
    r"(?<!\w)("
    + "|".join(re.escape(w) for w in sorted(COLOR_WORDS, key=len, reverse=True))
    + r")(?!\w)",
    re.I,
)
# Phrases where a colour word is no colour.
NOT_COLOR = re.compile(r"(?<!\w)(?:vàng bạc|tiền bạc|bạc màu|xanh xao)(?!\w)", re.I)
# Garment words and the JSON colour each is compared with.
GARMENTS = {
    "áo": "upper",
    "quần": "lower",
    "váy": "lower",
    "mũ": "headwear_color",
    "nón": "headwear_color",
}
_GARMENT = re.compile(r"(?<!\w)(áo|quần|váy|mũ|nón)(?!\w)", re.I)

# Specific weapon names; the shape names of CLASS_VI ("vật có hình dạng giống súng")
# are removed before searching, so they never count.
WEAPON_WORDS = tuple(
    sorted(
        {LABEL_VI[x] for x in CATALOG["weapon_like"] if x != "stick"}
        | {"dao", "súng", "dùi cui", "mã tấu", "kiếm", "lưỡi lê", "gậy bóng chày", "côn"},
        key=len,
        reverse=True,
    )
)
_WEAPON = re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in WEAPON_WORDS) + r")(?!\w)", re.I)
SHAPE_CLASSES = {c: CLASS_VI[c] for c in ("blade_like", "stick_like", "gun_like")}
SHAPE_NAMES = tuple(SHAPE_CLASSES.values())
NUMBER_WORDS = {
    "một": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "năm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
    "mười": 10,
}
_NUMBER = re.compile(
    r"(?<!\w)(\d+|" + "|".join(NUMBER_WORDS) + r")\s+(?:(?:chiếc|cái|con|người|chiếc xe)\s+)?",
    re.I,
)


def class_of_phrase(value):
    return LABEL_CLASS.get(value)


def json_colors(objects, people):
    """{class: colours} of confirmed things; {"upper"|"lower"|"headwear_color": colours}."""
    colours = {}
    for obj in objects:
        colour = obj["attributes"].get("color")
        if known(colour):
            colours.setdefault(obj["class"], set()).add(colour)
    for person in people:
        a = person["attributes"]
        for key in ("upper", "lower"):
            if isinstance(a.get(key), dict) and known(a[key].get("color")):
                colours.setdefault(key, set()).add(a[key]["color"])
        if known(a.get("headwear_color")):
            colours.setdefault("headwear_color", set()).add(a["headwear_color"])
    return colours


def _shape_free(text):
    for name in SHAPE_NAMES:
        text = re.sub(re.escape(name), " ", text, flags=re.I)
    return text


def problems_in(caption, context):
    """[(kind, phrase)] for every problem in `caption` (see module docstring)."""
    found = []
    text = caption or ""
    present = context["classes"]
    allowed = context.get("allowed", "")
    if allowed:
        text = NOT_THINGS.sub(" ", text)
    shape_free = _shape_free(text)
    for cls, name in SHAPE_CLASSES.items():
        if cls not in present and re.search(re.escape(name), text, re.I):
            found.append(("unsupported", name))
    for match in _WEAPON.finditer(shape_free):
        found.append(("weapon_name", match.group(1)))
    weapon_phrases = {p.lower() for _, p in found}
    for phrase, kind, value in terms(shape_free):
        if kind != "label" or phrase.lower() in weapon_phrases:
            continue
        cls = class_of_phrase(value)
        if cls and cls not in present and not said_in(phrase, allowed):
            found.append(("unsupported", phrase))
    clean = NOT_COLOR.sub(" ", text)
    colours = list(_COLOR.finditer(clean))
    if context["infrared"]:
        found += [("infrared_colour", m.group(1)) for m in colours]
    else:
        found += colour_problems(clean, colours, context)
    found += count_problems(text, context)
    found += [("gender_age", m.group(0)) for m in _GENDER_AGE.finditer(text)]
    seen, unique = set(), []
    for item in found:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def colour_problems(text, colours, context):
    """A colour within three words after a thing or garment the JSON colours otherwise.

    Things with no colour in the JSON (unknown, or never asked) are not judged.
    """
    lowered, nouns = text.lower(), []
    for phrase, kind, value in terms(text):
        cls = class_of_phrase(value) if kind == "label" else None
        if cls is None or cls not in context["classes"]:
            continue  # unknown things are the unsupported check's job
        start = lowered.find(phrase.lower())
        while start >= 0:
            nouns.append((start + len(phrase), cls))
            start = lowered.find(phrase.lower(), start + 1)
    for match in _GARMENT.finditer(text):
        nouns.append((match.end(), GARMENTS[match.group(1).lower()]))
    found = []
    for colour in colours:
        near = [
            n
            for n in nouns
            if n[0] <= colour.start() and len(text[n[0] : colour.start()].split()) <= 3
        ]
        if not near:
            continue
        key = max(near)[1]
        allowed = context["colors"].get(key)
        if allowed and not set(COLOR_WORDS[colour.group(1).lower()]) & allowed:
            found.append(("colour", colour.group(1)))
    return found


def count_problems(text, context):
    found = []
    for match in _NUMBER.finditer(text):
        word = match.group(1).lower()
        number = int(word) if word.isdigit() else NUMBER_WORDS[word]
        if number < 2:
            continue
        rest = text[match.end() : match.end() + 40]
        said = match.group(0) + rest
        if re.match(r"(?:người)(?!\w)", rest, re.I) or "người" in match.group(0).lower():
            have = context["people"]
        else:
            hits = terms(rest)
            if not hits or not rest.lower().startswith(hits[0][0].lower()):
                continue
            cls = class_of_phrase(hits[0][2]) if hits[0][1] == "label" else None
            if not cls:
                continue
            have = context["classes"].get(cls, 0)
        if number > have:
            found.append(("count", said.split(",")[0].split(".")[0].strip()))
    return found


def context_of(scene, objects, text_regions, traces, counts):
    kept = [o for o in objects if o["status"] == "confirmed"]
    people = [o for o in kept if o["group"] == "person"]
    return {
        "classes": dict(counts["classes"]),
        "people": counts["people"],
        "colors": json_colors(kept + [t for t in traces if t["status"] == "confirmed"], people),
        "infrared": scene.get("infrared") == "yes",
    }


# Gender and age words. Bare "anh", "chị", "cô", "ông", "bà" are left alone: they are
# also pronouns and parts of other words.
GENDER_AGE = (
    "đàn ông", "đàn bà", "phụ nữ", "nam giới", "nữ giới", "người nam", "người nữ",
    "cô gái", "chàng trai", "thiếu nữ", "thanh niên", "bé gái", "bé trai", "em bé",
    "cậu bé", "cô bé", "trẻ em", "trẻ nhỏ", "đứa trẻ", "người già", "cụ già", "ông cụ",
    "bà cụ", "người lớn tuổi", "người cao tuổi", "trung niên", "người lớn",
    "anh ấy", "chị ấy", "cô ấy", "ông ấy", "bà ấy",
)  # fmt: skip
_GENDER_AGE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(sorted(map(re.escape, GENDER_AGE), key=len, reverse=True))
    + r"|(?<=người )(?:nam|nữ))(?!\w)",
    re.I,
)

PROBLEM_VI = {
    "unsupported": "không có trong ảnh: {}",
    "colour": "sai màu: {}",
    "infrared_colour": "ảnh hồng ngoại không có màu, bỏ: {}",
    "count": "sai số lượng: {}",
    "weapon_name": "không gọi tên vũ khí cụ thể ({}), chỉ gọi theo hình dạng",
    "gender_age": 'không nói giới tính hay tuổi ({}), chỉ gọi là "người"',
}


def write_and_check(backend, picture, scene, objects, text_regions, traces, config, record=None):
    """(caption, report) for one image."""
    grouped = config.get("caption_style", "legacy") == "grouped"
    if grouped:
        lines, counts = grouped_facts(scene, objects, text_regions, traces)
    else:
        lines, counts = facts(scene, objects, text_regions, traces)
    context = context_of(scene, objects, text_regions, traces, counts)
    if grouped:
        # a word the facts already use is not unsupported ("túi" of "túi ni lông")
        context["allowed"] = " ".join(lines).lower()
    request = (grouped_prompt if grouped else prompt)(lines, counts, scene)

    def ask(text, tag):
        answer = backend.write([picture, text], SYSTEM, config.get("caption_max_tokens", 200))
        if record:
            record({"kind": tag, "prompt": text, **answer})
        body = answer["text"]
        if grouped and answer.get("stop") not in (None, "end_of_turn"):
            body = last_sentence_end(body)
        return clean_caption(body)

    caption, removed = ask(request, "caption")
    report = {
        "facts": lines,
        "draft": caption,
        "read_text_removed": list(removed),
        "problems": [list(p) for p in problems_in(caption, context)],
        "rewritten": False,
        "dropped": [],
    }
    problems = problems_in(caption, context)
    if problems:
        listed = "; ".join(PROBLEM_VI[k].format(p) for k, p in problems)
        caption, more = ask(
            f"{request}\n\nBản nháp: {caption}\nLỗi: {listed}. Viết lại bản nháp, sửa các lỗi "
            "đó, giữ nguyên phần còn lại. Chỉ trả caption.",
            "rewrite",
        )
        report["rewritten"] = True
        report["read_text_removed"] += more
        report["after_rewrite"] = [list(p) for p in problems_in(caption, context)]
        if problems_in(caption, context):
            caption, cut = drop_clauses(caption, lambda part: bool(problems_in(part, context)))
            report["dropped"] = cut
    if not caption:
        caption = fallback(counts)
        report["fallback"] = True
    report["counts"] = counts
    return caption, report
