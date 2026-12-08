"""v3: verify each region on its own, then describe, relate, write and check the caption.

The former v2 profile asked one generation to verify, name and describe up to 12 regions,
find interactions and write the caption, all as one JSON. A 2B model drifts in such
a long answer: an invented entry at R9 shifted every later description onto the
next box, people borrowed the previous person's clothes, relations never came, and
the caption was written before anything was checked (docs/plans/
research-output-quality.md, causes G1-G5). Here every model call is about one thing:

  B1 verify    first an open question: the model names the region in a few words,
               mapped to the catalog by app.naming.resolve. Then scoring forwards
               (x permutations, 4 by default): which of a shuffled list is in the red
               box? Options are the detector's label, the label the open name maps to
               (or the model's own words when the catalog has none), the grounding
               model's and OWLv2's other labels for the box, near-synonyms,
               "background", "something else" (and for people "not a real person").
               The family probability decides the status, but only when most option
               orders pick the same family and the open name does not contradict it;
               otherwise the region is uncertain. No JSON.
  B2 dedup     same verified family and overlapping boxes -> duplicate, by geometry.
  B3 describe  one short generation per accepted region. A sure verdict starts it
               with the verified name (forced prefix); otherwise the name is a hint,
               and a description naming another catalog thing demotes the region.
               People fill a fixed template whose slot names are forced
               (app/constrained.py). Tiny boxes get no details.
  B4 relate    person x object pairs that touch, each scored against the verbs that
               fit the object ("đeo", "cầm", "đi", ...; worn things only "đeo"/"đội")
               plus "no interaction"; confirmed only when the orders agree.
  B5 write     the caption, from the overview and the verified facts only; each fact
               line names its object and details must stay with it.
  B6 check     catalog things the caption names that were not verified are asked
               about (P(yes)); unsupported ones are rewritten out, then dropped.
               Text read off the photo is removed by regex.

Every model call is logged to calls.jsonl in the attempt directory.
"""

import json
import random
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw

from app import crops
from app.constrained import parse_slots
from app.grounding_catalog import CONCEPT_FAMILIES, LABEL_GROUP, LABEL_VI
from app.naming import VERB_LIKE, head, resolve, strip_read_text, terms
from app.selection import APPAREL, contained
from app.vision_results import canonical, catalog_label, concept, iou

STAGED_VERSION = "staged-v2-name-verify-describe-relate-write-check"
SYSTEM = "Bạn nhìn ảnh và trả lời ngắn gọn, chính xác, chỉ bằng tiếng Việt."
LETTERS = "ABCDEFGH"
RED, GREEN = (255, 32, 32), (0, 200, 83)

BACKGROUND, OTHER, DEPICTION = "@background", "@other", "@depiction"
# The model's own name for the region, when the catalog cannot place it; its text is
# that name, set per region.
NAMED = "@named"
SPECIAL_TEXT = {
    BACKGROUND: "không có vật nào như vậy, chỉ là nền hoặc một phần của vật khác",
    OTHER: "một vật khác, không có trong danh sách này",
    # Not "ảnh": every question shows a photo, and the 2B model took any person in it
    # for "a person in a photo".
    DEPICTION: (
        "người không có thật: hình vẽ, poster, hình trên màn hình hay trong gương, "
        "tượng hoặc ma-nơ-canh"
    ),
}
NAME_QUESTION = "Vật nằm trong khung đỏ là gì? Trả lời bằng tên vật, không quá 6 từ."
# Option wording where the catalog name is too narrow for what the label covers.
OPTION_TEXT = {"pants": "quần (dài hoặc ngắn)", "hoe": "cái cuốc", "shoe": "giày"}
NO_INTERACTION = "@none"

PERSON_HINTS = {
    "Người": "đàn ông, phụ nữ, trẻ em hay không rõ",
    "Tóc": "màu và độ dài",
    "Áo": "loại áo và màu",
    "Quần hoặc váy": "loại và màu",
    "Mũ": "loại và màu",
    "Phụ kiện": "túi, ba lô, kính, khẩu trang, đồng hồ",
    "Tư thế": "đứng, ngồi, đi bộ, đi xe hay cúi",
}
PERSON_SLOTS = tuple(PERSON_HINTS)
PERSON_PROMPT = (
    "Tả người nằm trong khung đỏ, chỉ người này, không tả người khác. Trả lời đúng "
    "theo các dòng dưới đây, mỗi dòng vài chữ về điều nhìn thấy; không thấy thì ghi "
    '"không thấy".\n'
    + "\n".join(f"{slot}: ({hint})" for slot, hint in PERSON_HINTS.items())
    + "\nKhông đọc chữ trong ảnh, không đoán danh tính hay ý định."
)


# --- images -------------------------------------------------------------------------
def sized(image, max_tokens, min_tokens=1):
    """`image` resized to a Qwen grid of at most `max_tokens` visual tokens."""
    size = crops.fit(*image.size, min_tokens * crops.FACTOR**2, max_tokens * crops.FACTOR**2)
    return image.resize(size, Image.BICUBIC)


def draw_boxes(image, boxes, scale=(1.0, 1.0), offset=(0, 0)):
    """A copy of `image` with each (box, colour) outlined; boxes in source pixels."""
    marked = image.copy()
    pen = ImageDraw.Draw(marked)
    width = max(2, round(min(marked.size) / 160))
    for box, colour in boxes:
        x1, y1, x2, y2 = (
            (box[0] - offset[0]) * scale[0],
            (box[1] - offset[1]) * scale[1],
            (box[2] - offset[0]) * scale[0],
            (box[3] - offset[1]) * scale[1],
        )
        pen.rectangle([x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)], outline=colour, width=width)
    return marked


class Views:
    """The pictures each question shows, built from one source image."""

    def __init__(self, image, config):
        self.image, self.config = image, config
        self.context = sized(image, config["context_tokens"])
        self.scene = sized(image, config["caption_tokens"])

    def overview(self, boxes, picture=None):
        picture = self.context if picture is None else picture
        scale = (picture.width / self.image.width, picture.height / self.image.height)
        return draw_boxes(picture, boxes, scale)

    def crop(self, boxes, padding=None):
        """The area around every box, enlarged to its own grid, boxes outlined."""
        config = self.config
        union = [
            min(b[0] for b, _ in boxes),
            min(b[1] for b, _ in boxes),
            max(b[2] for b, _ in boxes),
            max(b[3] for b, _ in boxes),
        ]
        area = crops.expand(
            union, self.image.size, config["crop_padding"] if padding is None else padding
        )
        piece = self.image.crop(area)
        size = crops.fit(
            *piece.size,
            config["crop_min_tokens"] * crops.FACTOR**2,
            config["crop_max_tokens"] * crops.FACTOR**2,
        )
        piece = piece.resize(size, Image.BICUBIC)
        scale = (size[0] / max(1, area[2] - area[0]), size[1] / max(1, area[3] - area[1]))
        return draw_boxes(piece, boxes, scale, offset=area[:2]), area


# --- B1: candidate labels and the decision ------------------------------------------
def option_text(key):
    return SPECIAL_TEXT.get(key) or OPTION_TEXT.get(key) or LABEL_VI.get(key, key)


def clean_label(label):
    return catalog_label(canonical(label or ""))


def candidates(row, max_options=8, min_score=0.05, named=None):
    """Ordered option keys for a region: catalog labels, then the special answers.

    `named` is the model's open answer (name_region): a catalog label it maps to is
    offered right after the detector's; a name the catalog cannot place replaces
    "something else" with the model's own words (NAMED), so the list never forces
    the nearest catalog label on an object the model already called something else.

    The detector's label, OWLv2's other labels for the box (score >= min_score), then
    at most two near-synonyms, up to the room the special answers leave. "person" is offered only
    for a box detected as a person: a bag's crop often shows its wearer, and a person
    answer there would count the wearer twice. A person box gets "a picture of a
    person" instead, and at most two other labels.
    """
    detector = clean_label(row.get("detector_label"))
    labels = [detector] if detector in LABEL_GROUP else []
    person = concept(detector) == "person"
    alternatives = [
        clean_label(a["label"])
        for a in row.get("alternatives") or []
        if (a.get("score") or 0) >= min_score
    ]
    alternatives = [a for a in alternatives if concept(a) != "person"]
    family = CONCEPT_FAMILIES.get(concept(detector), ())
    kind, value = (named or {}).get("kind"), (named or {}).get("value")
    free = bool(named and named.get("text") and kind != "label")
    specials = [DEPICTION, BACKGROUND] if person else [BACKGROUND]
    specials.append(NAMED if free else OTHER)
    room = max_options - len(specials)
    texts = {option_text(x) for x in labels}
    if (
        kind == "label"
        and value in LABEL_GROUP
        and (person or concept(value) != "person")
        and option_text(value) not in texts
    ):
        labels.append(value)
        texts.add(option_text(value))
    pool = alternatives[:2] if person else alternatives + list(family)
    siblings = 0
    for label in pool:
        if len(labels) >= room:
            break
        if label not in LABEL_GROUP or label in labels or option_text(label) in texts:
            continue
        if label not in alternatives:
            if siblings >= 2:
                continue
            siblings += 1
        labels.append(label)
        texts.add(option_text(label))
    return labels + specials


def permutations(keys, count, seed, salt):
    """`count` orders of `keys`: a seeded shuffle and its reverse, then rotations of
    the shuffle (and their reverses) spread evenly over the list.

    The 2B model favours some letters (B with three options, never E or H with
    eight). An order and its reverse cancel a first-versus-last bias; the rotations
    move every option through the middle positions as well.
    """
    first = list(keys)
    random.Random(f"{seed}:{salt}").shuffle(first)
    count = max(1, count)
    pairs = (count + 1) // 2
    orders = []
    for k in range(pairs):
        shift = k * len(first) // pairs
        turned = first[shift:] + first[:shift]
        orders += [turned, turned[::-1]]
    return orders[:count]


def family_of(key):
    return key if key.startswith("@") else concept(key)


def family_mass(keys, probs, drop=()):
    """Probability per concept family (special answers are their own), renormalised
    after leaving out the families in `drop`."""
    mass = {}
    for key, p in zip(keys, probs, strict=True):
        family = family_of(key)
        if family not in drop:
            mass[family] = mass.get(family, 0.0) + p
    total = sum(mass.values())
    return {f: p / total for f, p in mass.items()} if total > 0 else mass


def decide(
    keys,
    probs,
    detector_label,
    accept,
    per_order=None,
    agree=0.0,
    depiction_reject=0.0,
    named=None,
    strong=1.0,
):
    """The verdict on one region from its option probabilities, as a dict: status,
    label (the verified one), p (the winning family's mass), choice (its likeliest
    key), agreement (share of option orders whose own winner is that family), reason.

    Probability is summed per concept family first, so near-synonyms in the list
    (car, taxi) do not split the vote. "A depicted person" rejects a person only at
    `depiction_reject` or more; below that the decision is taken again without it.
    Every outcome needs `agree` of the orders (`per_order`, a {key: p} per order) to
    pick the same family, or the region is uncertain: a winner that flips with the
    option order is the letter bias talking. Background and depiction answers that do
    not hold over the orders leave a region uncertain, not rejected. When the model's
    open name (`named`) maps to a catalog family the options' winner contradicts, the
    region is uncertain unless the winner reaches `strong`.
    """
    detector = clean_label(detector_label)
    drop = ()
    mass = family_mass(keys, probs)
    family, p = max(mass.items(), key=lambda item: item[1])
    if family == DEPICTION and p < depiction_reject:
        drop = (DEPICTION,)
        mass = family_mass(keys, probs, drop)
        family, p = max(mass.items(), key=lambda item: item[1])
    choice = max(
        ((k, q) for k, q in zip(keys, probs, strict=True) if family_of(k) == family),
        key=lambda item: item[1],
    )[0]
    tops = []
    for order in per_order or []:
        shares = family_mass(list(order), list(order.values()), drop)
        tops.append(max(shares.items(), key=lambda item: item[1])[0])
    agreement = sum(t == family for t in tops) / len(tops) if tops else 1.0
    steady = agreement >= agree
    verdict = {"label": None, "p": p, "choice": choice, "agreement": agreement, "reason": ""}
    if not steady:
        verdict["reason"] = "order"
    if family in (BACKGROUND, DEPICTION):
        return {**verdict, "status": "rejected" if steady else "uncertain"}
    if family == NAMED:
        outside = (named or {}).get("kind") == "outside"
        verdict["reason"] = verdict["reason"] or ("outside" if outside else "unlisted")
        return {**verdict, "status": "rejected" if outside and steady else "uncertain"}
    if family == OTHER or p < accept or not steady:
        return {**verdict, "status": "uncertain", "reason": verdict["reason"] or "low"}
    # The open name disagrees: it maps to another family, or the catalog cannot place
    # it ("đùi cày" for the hoe the options called a baton, "băng dính" for a welding
    # cable called a plastic bag). Only a strong winner overrules the model's own words.
    if named and named.get("text") and p < strong:
        kind = named.get("kind")
        if kind != "label" or concept(named["value"]) != family:
            return {**verdict, "status": "uncertain", "reason": "named"}
    status = "confirmed" if family == concept(detector) else "corrected"
    return {**verdict, "status": status, "label": choice}


# --- B2: duplicates -----------------------------------------------------------------
def mark_duplicates(objects, boxes, iou_threshold=0.5, contain_threshold=0.8):
    """Accepted objects of one verified family whose boxes overlap: keep the likelier.

    Containment counts only for things: a child in front of an adult sits inside the
    adult's box and is still another person.
    """
    accepted = [o for o in objects if o["status"] in ("confirmed", "corrected")]
    accepted.sort(key=lambda o: -o["verification"]["p"])
    kept = []
    for obj in accepted:
        family = concept(obj["verified_label"])
        box = boxes[obj["id"]]
        twin = next(
            (
                k
                for k in kept
                if concept(k["verified_label"]) == family
                and (
                    iou(boxes[k["id"]], box) >= iou_threshold
                    or (family != "person" and contained(boxes[k["id"]], box) >= contain_threshold)
                )
            ),
            None,
        )
        if twin is None:
            kept.append(obj)
            continue
        obj.update(
            status="duplicate",
            duplicate_of=twin["id"],
            description_vi=f"Cùng một {option_text(obj['verified_label'])} với {twin['id']}.",
        )


# --- B3: descriptions ---------------------------------------------------------------
def first_sentence(text):
    text = " ".join((text or "").split())
    match = re.search(r"^(.+?[.!?])(\s|$)", text)
    sentence = match.group(1) if match else text
    return sentence if sentence.endswith((".", "!", "?")) else sentence.rstrip(",;:") + "."


def with_head(value, heads, head):
    """`value` led by `head` unless it already starts with one of `heads`."""
    return value if value.lower().startswith(heads) else f"{head} {value}"


def person_sentence(values):
    """One Vietnamese sentence from the person template's slot values."""
    who = (values.get("Người") or "").lower()
    subject = next(
        (
            name
            for words, name in (
                (("trẻ em", "em bé", "cậu bé", "cô bé", "bé trai", "bé gái"), "Trẻ em"),
                (("phụ nữ", "cô gái", "bà"), "Người phụ nữ"),
                (("đàn ông", "chàng trai", "ông"), "Người đàn ông"),
            )
            if any(re.search(rf"(?<!\w){w}(?!\w)", who) for w in words)
        ),
        "Người",
    )
    parts = [subject + (f", {values['Tư thế']}" if values.get("Tư thế") else "")]
    if values.get("Tóc"):
        parts.append(with_head(values["Tóc"], ("tóc",), "tóc"))
    clothes = []
    if values.get("Áo"):
        clothes.append(with_head(values["Áo"], ("áo", "đầm", "váy"), "áo"))
    if values.get("Quần hoặc váy"):
        clothes.append(
            with_head(values["Quần hoặc váy"], ("quần", "váy", "chân váy", "đầm"), "quần")
        )
    if clothes:
        parts.append("mặc " + ", ".join(clothes))
    if values.get("Mũ"):
        parts.append("đội " + with_head(values["Mũ"], ("mũ", "nón"), "mũ"))
    if values.get("Phụ kiện"):
        parts.append("mang " + values["Phụ kiện"])
    return "; ".join(parts) + "."


def capitalized(text):
    return text[:1].upper() + text[1:]


def name_of(obj):
    return option_text(obj.get("verified_label") or clean_label(obj.get("detector_label")))


# --- B4: interactions ---------------------------------------------------------------
TWO_WHEELERS = {"bicycle", "electric bicycle", "motorcycle", "scooter"}
PUSHED = {"stroller", "cart", "wheelchair"}
WATERCRAFT = {"boat", "ship", "canoe", "kayak", "jet ski"}
WORN = {
    "glasses",
    "sunglasses",
    "watch",
    "smartwatch",
    "bracelet",
    "necklace",
    "ring",
    "earring",
    "headphones",
    "earbuds",
    "scarf",
    "glove",
    "belt",
    "face mask",
}
READ = {
    "book",
    "notebook",
    "magazine",
    "newspaper",
    "paper",
    "document",
    "sheet of paper",
    "printed page",
    "letter",
    "brochure",
    "leaflet",
    "map",
    "report",
    "form",
}
SCREENS = {"monitor", "television", "desktop computer"}
HANDHELD = {
    "laptop",
    "tablet",
    "keyboard",
    "computer mouse",
    "calculator",
    "camera",
    "remote control",
}


# Installed or overhead appliances: a person near one in the picture is not using it
# in any way a caption should state.
FIXTURES = {
    "electric lamp",
    "air conditioner",
    "refrigerator",
    "freezer",
    "security camera",
    "washing machine",
    "clothes dryer",
    "dishwasher",
}


def predicates(label):
    """Interactions a person can visibly have with `label`; [] = do not ask."""
    group, family = LABEL_GROUP.get(label), concept(label)
    if label in APPAREL or family in APPAREL:
        return []  # the person's own description covers clothes
    if label in FIXTURES:
        return []  # "đang sử dụng đèn điện để chiếu sáng" came from asking
    if label in TWO_WHEELERS:
        return ["đi", "dắt", "ngồi trên"]
    if label in PUSHED:
        return ["đẩy", "ngồi trên"]
    if label in WATERCRAFT:
        return ["chèo", "ngồi trên", "đứng trên"]
    if group == "vehicle":
        return ["lái", "ngồi trong", "dựa vào"]
    # Worn things get the one verb against "no interaction": with "cầm" on offer the
    # 2B model said a farmer held the watch on his wrist.
    if family == "headwear":
        return ["đội"]
    if label in WORN or family == "eyewear":
        return ["đeo"]
    if label == "suitcase":
        return ["kéo", "xách", "ngồi trên"]
    if label == "backpack":
        return ["đeo", "cầm"]
    if family == "bag":
        return ["đeo", "xách", "cầm"]
    if family == "seat" or label in ("bed", "sofa"):
        return ["ngồi trên", "nằm trên"]
    if family == "table":
        return ["ngồi tại", "đặt tay lên"]
    if label in ("phone", "smartphone"):
        return ["cầm", "nghe", "nhìn vào"]
    if label in SCREENS:
        return ["nhìn vào", "dùng"]
    if label in HANDHELD:
        return ["dùng", "cầm"]
    if family in ("drinkware", "bottle"):
        return ["cầm", "uống"]
    if label == "umbrella":
        return ["cầm", "che"]
    if group == "tool_or_weapon_like":
        return ["cầm", "dùng", "vác"]
    if label in READ:
        return ["cầm", "đọc", "viết vào"]
    if group == "document":
        return ["cầm", "đưa"]
    if group == "electronic_device":
        return ["dùng", "cầm"]
    return ["cầm"]


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def pair_score(person, thing):
    """How plausibly a person box and an object box interact, or None.

    Share of the object inside the person's box, or the object's centre within the
    person's box widened by a quarter of its size on every side (a held phone, a
    bicycle under a rider).
    """
    inside = contained_in(thing, person)
    cx, cy = (thing[0] + thing[2]) / 2, (thing[1] + thing[3]) / 2
    pw, ph = person[2] - person[0], person[3] - person[1]
    near = (
        person[0] - pw / 4 <= cx <= person[2] + pw / 4
        and person[1] - ph / 4 <= cy <= person[3] + ph / 4
    )
    if inside < 0.2 and not near:
        return None
    px, py = (person[0] + person[2]) / 2, (person[1] + person[3]) / 2
    distance = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 / max(1.0, (pw * ph) ** 0.5)
    return inside - distance / 10


def contained_in(inner, outer):
    """Share of `inner` that lies inside `outer`."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / area(inner) if area(inner) else 0.0


def propose_pairs(people, things, boxes, per_thing=2, limit=24):
    """(score, person id, thing id) for nearby pairs, best first, at most `limit`."""
    pairs = []
    for thing in things:
        if not predicates(thing["verified_label"]):
            continue
        scored = []
        for person in people:
            score = pair_score(boxes[person["id"]], boxes[thing["id"]])
            if score is not None:
                scored.append((score, person["id"], thing["id"]))
        pairs.extend(sorted(scored, reverse=True)[:per_thing])
    return sorted(pairs, key=lambda item: -item[0])[:limit]


# --- B5/B6: caption facts and checks ------------------------------------------------
def number_vi(count):
    return "một" if count == 1 else str(count)


def joined(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " và " + items[-1]


def scene_facts(objects, relations, boxes, max_people=8, max_things=10):
    """Lines of verified facts for the caption prompt, and the counts behind them."""
    accepted = [o for o in objects if o["status"] in ("confirmed", "corrected")]
    people = [o for o in accepted if concept(o["verified_label"]) == "person"]
    people.sort(key=lambda o: -area(boxes[o["id"]]))
    doing = {}
    for r in relations:
        if r["status"] == "confirmed":
            doing.setdefault(r["subject_id"], []).append(r["phrase_vi"])
    in_relation = {r["object_id"] for r in relations if r["status"] == "confirmed"}
    lines, far = [], 0
    for person in people[:max_people]:
        if person.get("too_small"):
            far += 1
            continue
        line = person["description_vi"].rstrip(".")
        if doing.get(person["id"]):
            line += "; đang " + ", ".join(doing[person["id"]])
        lines.append(f"- {line}.")
    far += max(0, len(people) - max_people)
    if far:
        lines.append(f"- {number_vi(far)} người khác ở xa.")
    things = []
    person_ids = {p["id"] for p in people}
    for obj in accepted:
        if obj["id"] in person_ids or obj["id"] in in_relation:
            continue
        label = obj["verified_label"]
        worn = (label in APPAREL or concept(label) in APPAREL) and any(
            contained_in(boxes[obj["id"]], boxes[p["id"]]) >= 0.5 for p in people
        )
        if not worn:
            things.append(obj)
    things.sort(key=lambda o: -area(boxes[o["id"]]))
    for obj in things[:max_things]:
        name, text = name_of(obj), obj["description_vi"]
        # Every line names its object, so its details stay with it.
        if not text.lower().startswith(name.lower()):
            text = f"{capitalized(name)}: {text}"
        lines.append(f"- {text}")
    return lines, {"people": len(people), "things": [name_of(o) for o in things]}


def fallback_caption(counts):
    """A plain caption from the verified counts, when the model's one did not hold."""
    tally = {}
    for name in counts["things"]:
        tally[name] = tally.get(name, 0) + 1
    parts = [f"{number_vi(counts['people'])} người"] if counts["people"] else []
    parts += [f"{number_vi(n)} {name}" for name, n in tally.items()]
    if not parts:
        return "Không xác định được người hay vật thuộc 6 nhóm trong ảnh."
    return f"Trong cảnh có {joined(parts)}."


# Verbs of handling an object. Wearing verbs are left out: the person template already
# says what someone wears, and "kéo" is also scissors.
ACTION_VERBS = (
    "làm việc với",
    "công việc với",
    "thao tác với",
    "sử dụng",
    "cầm",
    "nắm",
    "giữ",
    "xách",
    "vác",
    "dùng",
    "đẩy",
    "lái",
    "dắt",
)
_ACTION = re.compile(
    r"(?<!\w)("
    + "|".join(re.escape(v) for v in sorted(ACTION_VERBS, key=len, reverse=True))
    + r")(?!\w)(?=((?:\s+[^\s,.;:!?]+){1,6}))",
    re.I,
)


def actions(text):
    """[(phrase, label)] for "verb ... thing" in `text`: a handling verb and the first
    catalog thing within the next six words of its clause ("cầm cưa tay", "làm việc
    với bộ phận lưỡi cưa"). A name that is also a verb ("cưa") is a noun here."""
    found = []
    for match in _ACTION.finditer(text or ""):
        window = match.group(2)
        later = _ACTION.search(window)  # the next verb starts its own action
        if later:
            window = window[: later.start()]
        for phrase, kind, value in terms(window):
            if kind == "label" and concept(value) != "person":
                end = window.lower().find(phrase)
                end = len(window) if end < 0 else end + len(phrase)
                found.append(((match.group(1) + window[:end]).strip(), value))
                break
    return found


def unsupported_actions(caption, allowed):
    """Actions in `caption` on a thing whose family is not in `allowed` (the families
    of confirmed relations' objects and of actions the facts themselves state)."""
    return [(phrase, label) for phrase, label in actions(caption) if concept(label) not in allowed]


def drop_clauses(caption, bad):
    """`caption` without the comma clauses for which `bad(clause)` holds; (text, cut).

    "Người đàn ông áo nâu cúi vào máy, tay cầm cưa tay." keeps its subject and loses
    only ", tay cầm cưa tay". A sentence whose first clause is bad goes whole: the rest
    would have no subject. The 2B model's rewrite tends to copy the draft unchanged,
    so this cut is what removes an unsupported action.
    """
    kept, cut = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", caption.strip()):
        if not bad(sentence):
            kept.append(sentence)
            continue
        end = sentence[-1] if sentence[-1:] in ".!?" else "."
        clauses = [c.strip() for c in sentence.rstrip(".!?").split(",")]
        if bad(clauses[0]):
            cut.append(sentence)
            continue
        good = [c for c in clauses if not bad(c)]
        cut += [c for c in clauses if bad(c)]
        kept.append(", ".join(good) + end)
    return " ".join(kept).strip(), cut


def unsupported_terms(caption, supported):
    """[(phrase, label)] for catalog things the caption names outside `supported`.

    Labels compare exactly, not by family: "vali" for a verified backpack is wrong
    although both are bags. A synonym the check would wrongly flag is asked about,
    which costs a question, not the sentence.
    """
    found, seen = [], set()
    for phrase, kind, value in terms(caption):
        if kind != "label" or phrase in VERB_LIKE or value in supported:
            continue
        if value not in seen:
            seen.add(value)
            found.append((phrase, value))
    return found


def drop_sentences(caption, phrases):
    """`caption` without the sentences naming any of `phrases`; (text, dropped)."""
    sentences = re.split(r"(?<=[.!?])\s+", caption.strip())
    kept, dropped = [], []
    for sentence in sentences:
        found = {p for p, _, _ in terms(sentence)}
        (dropped if found & set(phrases) else kept).append(sentence)
    return " ".join(kept).strip(), dropped


# --- the model calls ----------------------------------------------------------------
class Asker:
    """Scores options and writes text through the backend; logs every call."""

    def __init__(self, backend, directory, config):
        self.backend, self.config = backend, config
        self.log = Path(directory) / "calls.jsonl"
        self.forwards = self.generations = 0

    def record(self, entry):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def choose(self, pictures, question, keys, texts, salt, tag, count=None):
        """Average probability per key over `count` option orders (the configured
        number by default); also {"masses", "per_order"}, a {key: p} per order."""
        totals = dict.fromkeys(keys, 0.0)
        count = count or self.config["permutations"]
        orders = permutations(keys, count, self.config["seed"], salt)
        masses, per_order = [], []
        for order in orders:
            letters = LETTERS[: len(order)]
            lines = "\n".join(
                f"{letter}. {texts[k]}" for letter, k in zip(letters, order, strict=True)
            )
            text = f"{question}\n{lines}\nChỉ trả lời bằng một chữ cái."
            answer = self.backend.letter_probabilities([*pictures, text], letters, SYSTEM)
            self.forwards += 1
            masses.append(round(answer["mass"], 4))
            per_order.append(dict(zip(order, answer["probs"], strict=True)))
            for key, p in zip(order, answer["probs"], strict=True):
                totals[key] += p / len(orders)
            self.record(
                {
                    "kind": "choose",
                    "tag": tag,
                    "prompt": text,
                    "order": order,
                    "probs": [round(p, 4) for p in answer["probs"]],
                    "mass": answer["mass"],
                }
            )
        return [totals[k] for k in keys], {"masses": masses, "per_order": per_order}

    def yes(self, pictures, question, tag):
        # Two options: an order and its reverse already cover every position.
        probs, _ = self.choose(
            pictures, question, ["yes", "no"], {"yes": "có", "no": "không"}, question, tag, 2
        )
        return probs[0]

    def write(self, pictures, prompt, max_new_tokens, tag, answer_prefix="", template=None):
        answer = self.backend.write(
            [*pictures, prompt],
            SYSTEM,
            max_new_tokens,
            answer_prefix=answer_prefix,
            template=template,
            config=self.config,
        )
        self.generations += 1
        self.record({"kind": "write", "tag": tag, "prompt": prompt, **answer})
        return answer["text"]


# --- the stages ---------------------------------------------------------------------
NAME_LEADS = re.compile(
    r"^(?:đây là|đó là|vật (?:nằm )?trong khung đỏ là|vật này là|trong khung đỏ là|là)\s+",
    re.I,
)


def clean_name(text, max_words=6):
    """The model's open answer as a short lower-case name: its first line, without
    lead-ins ("Đây là ..."), quotes or end punctuation, at most `max_words` words."""
    line = next((x for x in (text or "").splitlines() if x.strip()), "")
    line = NAME_LEADS.sub("", line.strip().strip("\"'“”*-•:. "))
    line = re.split(r"[.,;:!?(]", line, maxsplit=1)[0]
    words = line.strip().strip("\"'“”").split()[:max_words]
    return " ".join(words).lower()


def name_region(ask, pictures, region_id, config):
    """Ask the model to name the region before showing any option.

    The answer maps to a catalog label (app.naming.resolve), to a known thing
    outside the six groups, or to nothing; the options then contain that label or
    the model's own words, so a welder it calls "máy hàn" is not forced onto "fan".
    """
    text = clean_name(
        ask.write(pictures, NAME_QUESTION, config["name_tokens"], f"name:{region_id}")
    )
    if not text:
        return None
    kind, value = resolve(text)
    return {"text": text, "kind": kind, "value": value}


UNCERTAIN_WHY = {
    "order": "câu trả lời đổi theo thứ tự đáp án",
    "low": "xác suất thấp",
    "named": "mô hình tự gọi là “{named}”",
    "unlisted": "mô hình gọi là “{named}”, không có trong danh mục",
    "described": "lời tả gọi là “{described}”",
}


def demote(obj, reason, **names):
    """An accepted object whose later evidence contradicts it becomes uncertain."""
    obj.update(status="uncertain", verified_label=None)
    obj.pop("category", None)
    obj["verification"]["reason"] = reason
    obj["verification"].update(names)
    obj["description_vi"] = (
        f"Chưa chắc là {obj['name_vi']}; {UNCERTAIN_WHY[reason].format(**names)}."
    )


def verify(ask, views, rows, config, directory):
    objects = []
    (directory / "crops").mkdir(parents=True, exist_ok=True)
    for row in rows:
        box = row["bbox_pixels"]
        crop, crop_box = views.crop([(box, RED)])
        crop.save(directory / "crops" / f"{row['id']}.jpg", quality=90)
        pictures = [
            "Ảnh toàn cảnh, vật cần xét nằm trong khung đỏ:",
            views.overview([(box, RED)]),
            "Phóng to vùng có khung đỏ:",
            crop,
        ]
        named = name_region(ask, pictures, row["id"], config) if config["open_naming"] else None
        keys = candidates(row, config["max_options"], config["alternatives_min_score"], named=named)
        texts = {k: option_text(k) for k in keys}
        if NAMED in keys:
            texts[NAMED] = named["text"]
        probs, details = ask.choose(
            pictures,
            "Vật nằm trong khung đỏ là gì? Chọn đáp án đúng nhất:",
            keys,
            texts,
            row["id"],
            f"verify:{row['id']}",
        )
        verdict = decide(
            keys,
            probs,
            row["detector_label"],
            config["accept"],
            per_order=details["per_order"],
            agree=config["agree"],
            depiction_reject=config["depiction_reject"],
            named=named,
            strong=config["strong_accept"],
        )
        status, label, p, choice = (verdict[k] for k in ("status", "label", "p", "choice"))
        detector_name = option_text(clean_label(row["detector_label"]))
        obj = {
            "id": row["id"],
            "status": status,
            "duplicate_of": None,
            "verified_label": label,
            "name_vi": option_text(label) if label else detector_name,
            "verification": {
                "open_name": named,
                "options": [
                    {"key": k, "text": texts[k], "p": round(q, 4)}
                    for k, q in zip(keys, probs, strict=True)
                ],
                "choice": choice,
                "p": round(p, 4),
                "agreement": round(verdict["agreement"], 4),
                "per_order_top": [max(order, key=order.get) for order in details["per_order"]],
                "reason": verdict["reason"],
                "letter_mass": details["masses"],
                "crop_box": crop_box,
            },
        }
        why = UNCERTAIN_WHY.get(verdict["reason"], "").format(named=(named or {}).get("text"))
        if status == "rejected" and choice == NAMED:
            obj["name_vi"] = texts[NAMED]
            obj["description_vi"] = f"{capitalized(texts[NAMED])}: không thuộc 6 nhóm (p={p:.2f})."
        elif status == "rejected":
            obj["description_vi"] = f"Không phải {detector_name} thật: {texts[choice]} (p={p:.2f})."
        elif status == "uncertain":
            obj["description_vi"] = (
                f"Chưa chắc là {detector_name}; khả năng cao nhất: {texts[choice]} (p={p:.2f})"
                + (f", {why}." if why else ".")
            )
        objects.append(obj)
    return objects


def describe(ask, views, objects, rows, config):
    by_id = {row["id"]: row for row in rows}
    for obj in objects:
        if obj["status"] not in ("confirmed", "corrected"):
            continue
        box = by_id[obj["id"]]["bbox_pixels"]
        person = concept(obj["verified_label"]) == "person"
        name = obj["name_vi"]
        if min(box[2] - box[0], box[3] - box[1]) < config["describe_min_side"]:
            obj["too_small"] = True
            obj["description_vi"] = (
                "Người ở xa, quá nhỏ để tả chi tiết."
                if person
                else f"{capitalized(name)} nhỏ, không đủ chi tiết để tả."
            )
            continue
        pictures = [
            "Ảnh toàn cảnh, khung đỏ là vùng cần tả:",
            views.overview([(box, RED)]),
            "Phóng to vùng có khung đỏ:",
            views.crop([(box, RED)])[0],
        ]
        if person:
            text = ask.write(
                pictures,
                PERSON_PROMPT,
                len(PERSON_SLOTS) * (config["person_value_tokens"] + 4),
                f"describe:{obj['id']}",
                template={"slots": PERSON_SLOTS, "max_value_tokens": config["person_value_tokens"]},
            )
            values = parse_slots(text, PERSON_SLOTS)
            for slot, value in values.items():
                # A 2B model may copy the hint instead of looking.
                if value and value.strip("() ").lower() == PERSON_HINTS[slot]:
                    values[slot] = None
            obj["attributes_vi"] = values
            description = person_sentence(values)
        else:
            check = obj["verification"]
            sure = (
                check["p"] >= config["describe_prefix_min"] and check.get("agreement", 1.0) >= 1.0
            )
            rule = "Không đọc chữ, không đoán vật liệu, thương hiệu hay chủ sở hữu."
            if sure:
                prompt = (
                    f"Vật trong khung đỏ là {name}. Viết đúng 1 câu ngắn tả {name} này: màu, "
                    f"hình dạng, bộ phận nhìn rõ. {rule}"
                )
            else:
                # Not sure enough to put the name in the model's mouth: a forced
                # "Dùi cui" made it describe a hoe's blade as a baton's.
                prompt = (
                    f"Vật trong khung đỏ có thể là {name}. Viết đúng 1 câu ngắn tả vật này, "
                    "mở đầu bằng tên đúng của vật mà bạn nhìn thấy: màu, hình dạng, bộ phận "
                    f"nhìn rõ. {rule}"
                )
            text = ask.write(
                pictures,
                prompt,
                config["describe_tokens"],
                f"describe:{obj['id']}",
                # Without a trailing space: Qwen's tokens carry the space before a word.
                answer_prefix=capitalized(name) if sure else "",
            )
            description = first_sentence(text)
            # Only another catalog thing counts against the label: "Cây ..." is how
            # Vietnamese names a long tool, and a held tool's crop may start with its user.
            kind, value = head(description)
            if (
                not sure
                and kind == "label"
                and concept(value) not in (concept(obj["verified_label"]), "person")
            ):
                demote(obj, "described", described=option_text(value))
                continue
        description, removed = strip_read_text(description)
        if removed:
            obj["read_text_removed"] = removed
        obj["description_vi"] = description


def relate(ask, views, objects, boxes, config):
    accepted = [o for o in objects if o["status"] in ("confirmed", "corrected")]
    people = [o for o in accepted if concept(o["verified_label"]) == "person"]
    things = [o for o in accepted if concept(o["verified_label"]) != "person"]
    by_id = {o["id"]: o for o in accepted}
    relations, checked = [], []
    for score, subject, target in propose_pairs(
        people, things, boxes, limit=config["relation_max_pairs"]
    ):
        thing = by_id[target]
        verbs = predicates(thing["verified_label"])
        name = thing["name_vi"]
        keys = [*verbs, NO_INTERACTION]
        texts = {v: f"{v} {name}" for v in verbs}
        texts[NO_INTERACTION] = f"không tương tác với {name} này"
        picture, _ = views.crop([(boxes[subject], RED), (boxes[target], GREEN)], padding=0.1)
        question = (
            f"Người trong khung đỏ đang làm gì với {name} trong khung xanh lá? "
            "Chọn đáp án đúng nhất:"
        )
        probs, details = ask.choose(
            ["Người khung đỏ, vật khung xanh lá:", picture],
            question,
            keys,
            texts,
            f"{subject}:{target}",
            f"relate:{subject}:{target}",
        )
        best = max(range(len(keys)), key=lambda i: probs[i])
        tops = [max(order, key=order.get) for order in details["per_order"]]
        agreement = sum(t == keys[best] for t in tops) / len(tops) if tops else 1.0
        record = {
            "subject_id": subject,
            "object_id": target,
            "pair_score": round(score, 4),
            "options": {k: round(q, 4) for k, q in zip(keys, probs, strict=True)},
            "agreement": round(agreement, 4),
        }
        checked.append(record)
        if keys[best] == NO_INTERACTION or probs[best] < config["relation_min"]:
            continue
        # A verb that wins in some orders and loses to "no interaction" in others is
        # not evidence: it stays out of the caption (only confirmed relations go in).
        steady = agreement >= config["agree"]
        status = "confirmed" if probs[best] >= config["relation_accept"] and steady else "uncertain"
        relations.append(
            {
                "subject_id": subject,
                "predicate_vi": keys[best],
                "object_id": target,
                "status": status,
                "evidence_vi": f"Chọn “{texts[keys[best]]}” với xác suất {probs[best]:.2f}.",
                "phrase_vi": texts[keys[best]],
                "p": round(probs[best], 4),
            }
        )
    return relations, checked


def write_caption(ask, views, objects, relations, boxes, config):
    lines, counts = scene_facts(objects, relations, boxes)
    if lines:
        facts = "Các điều đã kiểm chứng trong ảnh:\n" + "\n".join(lines)
        if counts["people"]:
            facts += f"\nTổng cộng {counts['people']} người."
        rule = (
            # No example places here: the model wrote "không có đường phố hay lớp học".
            "Chỉ nhắc người và vật có trong danh sách trên, cộng bối cảnh chung nhìn thấy "
            "trong ảnh; không nêu những gì không có. Mỗi dòng là một người hoặc vật riêng: "
            "màu, vị trí và bộ phận của dòng nào chỉ thuộc người hay vật của dòng đó, không "
            "chuyển sang vật khác."
        )
    else:
        facts = "Không có người hay vật nào trong 6 nhóm được xác nhận."
        rule = "Chỉ tả bối cảnh chung nhìn thấy, không nhắc người hay đồ vật cụ thể."
    prompt = (
        f"{facts}\n\nViết 1 đến 3 câu tiếng Việt mô tả toàn cảnh: bối cảnh, người và vật "
        f"chính, hoạt động. {rule} Không đọc chữ hay tên trong ảnh, không đoán danh tính, "
        'ý định. Không bắt đầu bằng "Ảnh" hay "Trong ảnh". Chỉ trả caption.'
    )
    text = ask.write([views.scene], prompt, config["caption_max_tokens"], "caption")
    caption, removed = clean_caption(text)
    return caption, removed, facts, counts


CAPTION_PREFIX = re.compile(r"^(?:(?:ảnh|hình)\s*\d+|toàn cảnh)\s*[:.\-–]\s*", re.I)


def strip_caption_prefix(caption, repairs):
    """Drop a leading "Ảnh 1:" / "Toàn cảnh:" the model copies from the prompt."""
    cleaned = CAPTION_PREFIX.sub("", caption, count=1)
    if cleaned != caption:
        repairs.append("stripped_caption_prefix")
        cleaned = cleaned[:1].upper() + cleaned[1:]
    return cleaned


def clean_caption(text):
    repairs = []
    caption = strip_caption_prefix(" ".join((text or "").split()), repairs)
    caption = re.sub(r"\bR\d+\b", "", caption)  # an ID the model may still echo
    caption, removed = strip_read_text(caption)
    return " ".join(caption.split()), removed


def check_caption(ask, views, caption, removed, objects, facts, counts, config, relations=()):
    """Ask about unverified things the caption names; rewrite them out, then drop.

    Supported: the verified labels and whatever the facts themselves name (the
    clothes in a person's description). Anything else gets a yes/no question on the
    scene; below `caption_keep` it is rewritten out once, and sentences still naming
    it are dropped. Handling a thing ("cầm cưa tay", "làm việc với lưỡi cưa") needs a
    confirmed relation with a thing of that family, or the facts saying so; B4
    already asked, so an action without one is rewritten out and then dropped the
    same way, with no new question. An empty result falls back to the counts.
    """
    supported = {o["verified_label"] for o in objects if o["status"] in ("confirmed", "corrected")}
    supported |= {value for _, kind, value in terms(facts) if kind == "label"}
    by_id = {o["id"]: o for o in objects}
    allowed = {
        concept(by_id[r["object_id"]]["verified_label"])
        for r in relations
        if r["status"] == "confirmed" and (by_id.get(r["object_id"]) or {}).get("verified_label")
    }
    allowed |= {concept(label) for _, label in actions(facts)}
    report = {
        "draft": caption,
        "read_text_removed": list(removed),
        "checks": [],
        "actions": [],
        "rewritten": False,
        "dropped": [],
    }
    verdicts = {}

    def judge(found):
        bad = []
        for phrase, label in found:
            if label not in verdicts:
                if len(verdicts) >= config["caption_max_checks"]:
                    verdicts[label] = 0.0  # unasked: not allowed through
                else:
                    verdicts[label] = ask.yes(
                        [views.scene],
                        f"Trong ảnh có {option_text(label)} không?",
                        f"check:{label}",
                    )
                report["checks"].append(
                    {"phrase": phrase, "label": label, "p_yes": round(verdicts[label], 4)}
                )
            if verdicts[label] < config["caption_keep"]:
                bad.append((phrase, label))
        return bad

    bad = judge(unsupported_terms(caption, supported))
    acts = unsupported_actions(caption, allowed)
    report["actions"] = [{"phrase": phrase, "label": label} for phrase, label in acts]
    if bad or acts:
        problems = []
        if bad:
            names = ", ".join(sorted({option_text(label) for _, label in bad}))
            problems.append(f"Trong ảnh không có: {names}.")
        if acts:
            doing = ", ".join(dict.fromkeys(phrase for phrase, _ in acts))
            problems.append(f"Không ai đang: {doing}; vật có thể ở đó nhưng không ai cầm hay dùng.")
        prompt = (
            f"{facts}\n\nBản nháp: {caption}\n{' '.join(problems)} Viết lại bản nháp, bỏ các "
            "điều đó, giữ nguyên phần còn lại, sửa ít nhất có thể. Chỉ trả caption."
        )
        caption, more = clean_caption(
            ask.write([views.scene], prompt, config["caption_max_tokens"], "rewrite")
        )
        report["rewritten"] = True
        report["read_text_removed"] += more
        bad = judge(unsupported_terms(caption, supported))
        if bad:
            caption, report["dropped"] = drop_sentences(caption, [p for p, _ in bad])
        if unsupported_actions(caption, allowed):
            caption, cut = drop_clauses(caption, lambda x: unsupported_actions(x, allowed))
            report["dropped"] += cut
    if not caption:
        caption = fallback_caption(counts)
        report["fallback"] = True
    return caption, report


def run(backend, image, rows, directory, config, emit=None):
    """B1-B6 for one image; returns the fields run_image merges into its result."""
    emit = emit or (lambda *a, **k: None)
    directory = Path(directory)
    started, timing = time.perf_counter(), {}
    ask, views = Asker(backend, directory, config), Views(image, config)
    boxes = {row["id"]: row["bbox_pixels"] for row in rows}

    def lap(name, since):
        timing[f"{name}_ms"] = (time.perf_counter() - since) * 1000
        return time.perf_counter()

    tick = time.perf_counter()
    emit("verify", regions=len(rows))
    objects = verify(ask, views, rows, config, directory)
    mark_duplicates(objects, boxes, config["duplicate_iou"], config["duplicate_contain"])
    for obj in objects:
        if obj["status"] in ("confirmed", "corrected"):
            # The group follows the verified label; other boxes keep the detector's,
            # which results.split files under detector_category.
            obj["category"] = LABEL_GROUP[obj["verified_label"]]
    tick = lap("verify", tick)
    emit("describe", regions=sum(o["status"] in ("confirmed", "corrected") for o in objects))
    describe(ask, views, objects, rows, config)
    tick = lap("describe", tick)
    emit("relate")
    relations, pairs = relate(ask, views, objects, boxes, config)
    tick = lap("relate", tick)
    emit("write")
    caption, removed, facts, counts = write_caption(ask, views, objects, relations, boxes, config)
    tick = lap("write", tick)
    emit("check")
    caption, report = check_caption(
        ask, views, caption, removed, objects, facts, counts, config, relations
    )
    lap("check", tick)
    for obj in objects:
        obj.setdefault("description_vi", "")
    timing["total_ms"] = (time.perf_counter() - started) * 1000
    return {
        "caption": caption,
        "objects": objects,
        "relations": relations,
        "repairs": [],
        "caption_check": report,
        "relation_pairs": pairs,
        "usage": {"scoring_forwards": ask.forwards, "generations": ask.generations},
        "timing": timing,
        "visual_blocks": {
            "version": STAGED_VERSION,
            "context_size": list(views.context.size),
            "scene_size": list(views.scene.size),
            "regions": [
                {"id": o["id"], "crop_box": o["verification"]["crop_box"]} for o in objects
            ],
        },
        "qwen_generations": ask.generations,
        "skipped_regions": [],
    }
