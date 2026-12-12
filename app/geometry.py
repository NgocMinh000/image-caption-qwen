"""G2: everything v4 computes from boxes alone, never asking the model.

- merge_sources: Qwen grounding boxes join detector boxes of the same class family
  (IoU >= threshold) or stand as objects of their own;
- region (3x3 cell of the box centre), area_ratio;
- parent_id: the person or vehicle a thing, text region or trace belongs to, and the
  two-wheeler a person rides;
- attributes_enabled: the box is big enough in pixels to ask attributes about;
- too_small: a text region too short to read;
- placement_hint: where a thing probably is, from its parent, for the model to confirm;
- rider_count: people on a two-wheeler;
- select: v3's ranking and caps, with text regions and traces on their own caps.
"""

import copy

from app.grounding_catalog import LABEL_CLASS
from app.schema import CLASS_GROUP
from app.selection import select_regions
from app.vision_results import canonical, catalog_label, concept, iou

ROWS = ("top", "middle", "bottom")
COLS = ("left", "center", "right")
REGION_VI = {
    f"{r}_{c}": f"{rv} {cv}"
    for r, rv in zip(ROWS, ("trên", "giữa", "dưới"), strict=True)
    for c, cv in zip(COLS, ("trái", "giữa", "phải"), strict=True)
}
REGION_VI["middle_center"] = "chính giữa"

TWO_WHEELERS = frozenset({"motorbike", "bicycle"})
# Groups whose objects may belong to a person or a vehicle.
CHILD_GROUPS = frozenset(
    {"device", "personal_item", "weapon_like", "document", "text_region", "trace"}
)
PARENT_GROUPS = frozenset({"person", "vehicle"})
WORN_CLASSES = frozenset({"backpack", "crossbody_bag"})


def class_of(label):
    """The v4 class of a detector or Qwen label (merged DINO phrases included)."""
    name = canonical(label or "")
    return LABEL_CLASS.get(name) or LABEL_CLASS.get(catalog_label(name))


def group_of(label):
    cls = class_of(label)
    return CLASS_GROUP.get(cls) if cls else None


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def inside_share(inner, outer):
    """Share of `inner`'s area that lies inside `outer`."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / area(inner) if area(inner) else 0.0


# --- sources ------------------------------------------------------------------------
def merge_sources(detected, grounded, threshold=0.5, qwen_score=0.35):
    """Detector objects with Qwen grounding boxes folded in: (objects, records).

    A Qwen box with IoU >= threshold to a detector box of the same class family adds
    itself to that object's sources (source "both"); the detector box is kept, being
    tighter (G0: Qwen's extents are coarse). Others become objects of their own, IDs
    "obj-q0001"..., ranked in selection as if scored `qwen_score`.
    """
    objects = copy.deepcopy(detected)
    for obj in objects:
        obj.setdefault("source", "detector")
    records, extra = [], []
    for k, box in enumerate(grounded, start=1):
        family = concept(box["label"])
        best, overlap = None, threshold
        for obj in objects:
            if concept(obj["label"]) != family:
                continue
            value = iou(obj["bbox_2d"], box["bbox_2d"])
            if value >= overlap:
                best, overlap = obj, value
        if best is not None:
            best["source"] = "both"
            best.setdefault("qwen_boxes", []).append(box["bbox_2d"])
            records.append({"qwen": k, "into": best["id"], "iou": round(overlap, 4)})
            continue
        obj = {
            **copy.deepcopy(box),
            "id": f"obj-q{k:04d}",
            "source": "qwen_grounding",
            "score": qwen_score,
            "sources": [{"detector": "qwen_grounding", "bbox_2d": box["bbox_2d"]}],
        }
        extra.append(obj)
        records.append({"qwen": k, "into": None, "id": obj["id"]})
    return objects + extra, records


# --- per-box values -----------------------------------------------------------------
def region(box, size):
    """The 3x3 cell of the box centre: "top_left" ... "bottom_right"."""
    width, height = size
    col = min(2, max(0, int((box[0] + box[2]) / 2 / width * 3)))
    row = min(2, max(0, int((box[1] + box[3]) / 2 / height * 3)))
    return f"{ROWS[row]}_{COLS[col]}"


def area_ratio(box, size):
    return round(area(box) / (size[0] * size[1]), 6) if size[0] * size[1] else 0.0


def attributes_enabled(box, group, thresholds):
    """Short side at least the group's threshold in source pixels."""
    side = min(box[2] - box[0], box[3] - box[1])
    return side >= thresholds.get(group, thresholds.get("default", 0))


def too_small_text(box, min_height):
    return box[3] - box[1] < min_height


def rides(person, vehicle):
    """A person box sits on a two-wheeler box: centre above it, feet within it.

    The rider's box rises well above the vehicle, so containment alone fails; the
    rider's horizontal centre is within the vehicle and the bottom of the person box
    falls between the vehicle's upper third and a little below it.
    """
    cx = (person[0] + person[2]) / 2
    vh = vehicle[3] - vehicle[1]
    return (
        vehicle[0] <= cx <= vehicle[2]
        and vehicle[1] + vh * 0.3 <= person[3] <= vehicle[3] + vh * 0.15
        and inside_share(person, vehicle) >= 0.15
    )


def assign_parents(objects, boxes, min_share=0.5):
    """{object id: parent id} for children (things, text, traces) and riders.

    A child's parent is the person or vehicle holding the largest share of its box,
    at least `min_share`; on a tie the smaller parent wins (a phone in the hand of a
    person on a motorbike belongs to the person). A person's parent is the two-wheeler
    they ride.
    """
    parents = {}
    people = [o for o in objects if o["group"] == "person"]
    vehicles = [o for o in objects if o["group"] == "vehicle"]
    for obj in objects:
        box = boxes[obj["id"]]
        if obj["group"] == "person":
            ridden = [
                v for v in vehicles if v["class"] in TWO_WHEELERS and rides(box, boxes[v["id"]])
            ]
            if ridden:
                best = max(ridden, key=lambda v: inside_share(boxes[v["id"]], box))
                parents[obj["id"]] = best["id"]
            continue
        if obj["group"] not in CHILD_GROUPS:
            continue
        scored = [
            (inside_share(box, boxes[p["id"]]), -area(boxes[p["id"]]), p["id"])
            for p in people + vehicles
            if p["id"] != obj["id"]
        ]
        scored = [s for s in scored if s[0] >= min_share]
        if scored:
            parents[obj["id"]] = max(scored)[2]
    return parents


def placement_hint(obj, parent):
    """in_hand / worn / on_vehicle from the parent, or None to leave it to the model."""
    if parent is None or obj["group"] not in ("device", "personal_item", "weapon_like", "document"):
        return None
    if parent["group"] == "vehicle":
        return "on_vehicle"
    return "worn" if obj["class"] in WORN_CLASSES else "in_hand"


def rider_count(vehicle, objects, parents):
    if vehicle["class"] not in TWO_WHEELERS:
        return None
    return sum(
        1 for o in objects if o["group"] == "person" and parents.get(o["id"]) == vehicle["id"]
    )


def annotate(objects, boxes, size, config):
    """Set region, area_ratio, parent_id, attributes_enabled, placement_hint and, for
    text regions, too_small, on each object (they carry "id", "class", "group")."""
    parents = assign_parents(objects, boxes, config.get("parent_min_share", 0.5))
    by_id = {o["id"]: o for o in objects}
    for obj in objects:
        box = boxes[obj["id"]]
        obj["region"] = region(box, size)
        obj["area_ratio"] = area_ratio(box, size)
        obj["parent_id"] = parents.get(obj["id"])
        obj["attributes_enabled"] = attributes_enabled(
            box, obj["group"], config["attribute_min_side"]
        )
        if obj["group"] == "text_region":
            obj["too_small"] = too_small_text(box, config["text_min_height"])
            if obj["too_small"]:
                obj["attributes_enabled"] = False
        hint = placement_hint(obj, by_id.get(obj["parent_id"]))
        if hint:
            obj["placement_hint"] = hint
    for obj in objects:
        count = rider_count(obj, objects, parents) if obj["group"] == "vehicle" else None
        if count is not None:
            obj["rider_count"] = count
    return objects


# --- selection ----------------------------------------------------------------------
SEPARATE = {"text_region": "max_text_regions", "trace": "max_traces"}
# Traces that are marks on a surface: a box over `mark_max_area` of the image is a
# wall, a shirt or a field, not one mark (field-20).
SURFACE_MARKS = frozenset({"stain", "burn_mark", "broken_glass"})


def select(objects, rules, size):
    """v3's selection on things and people; text regions and traces with own caps.

    Text regions keep boxes below the general minimum side (down to `text_min_side`):
    a short plate is still recorded, as too_small. Stains, burn marks and broken glass
    over `mark_max_area` of the image are skipped as too_large. Returns (selected in
    input order, skipped records).
    """
    parts = {"main": [], **{group: [] for group in SEPARATE}}
    capped = rules.get("label_limit_groups")
    limited = None if capped is None else (lambda o: group_of(o["label"]) in capped)
    kept, skipped = [], []
    largest = rules.get("mark_max_area")
    for obj in objects:
        group = group_of(obj["label"])
        if (
            largest
            and class_of(obj["label"]) in SURFACE_MARKS
            and area_ratio(obj["bbox_2d"], size) > largest
        ):
            skipped.append({"id": obj["id"], "reason": "too_large"})
            continue
        parts[group if group in SEPARATE else "main"].append(obj)
    for key, items in parts.items():
        chosen, left = select_regions(
            items,
            limit=rules["max_regions"] if key == "main" else rules[SEPARATE[key]],
            iou_threshold=rules.get("dedup_iou", 0.5),
            image_size=size,
            min_side=rules.get("text_min_side", 6) if key == "text_region" else rules["min_side"],
            min_area=0.0 if key == "text_region" else rules.get("min_area", 0.0),
            rank_by_area=rules.get("rank_by_area", True),
            # a sign inside a loose box of a shop front is a sign of its own
            contain_threshold=None if key == "text_region" else rules.get("contain_threshold"),
            max_per_label=rules.get("max_per_label"),
            person_weight=rules.get("person_weight", 1.0),
            max_people=rules.get("max_people") if key == "main" else None,
            label_limited=limited,
            one_family=key == "text_region",
            detector_first=key == "text_region",
        )
        kept += chosen
        skipped += left
    order = {id(o): i for i, o in enumerate(objects)}
    kept.sort(key=lambda o: order[id(o)])
    return kept, skipped
