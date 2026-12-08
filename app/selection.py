"""Choose which detector boxes reach the caption model, and merge results back."""

import copy
import math

from app.caption import CaptionError
from app.vision_results import concept, iou

MAX_REGIONS = 31
DEDUP_IOU = 0.6
SELECTION_VERSION = "score-ranked-concept-family-dedup-v4-person-first"

# Worn items: the person's own description already covers them, so they rank lower.
APPAREL = frozenset(
    {
        "shirt",
        "jacket",
        "coat",
        "pants",
        "dress",
        "skirt",
        "sock",
        "shoe",
        "sandal",
        "slipper",
        "boot",
        "glove",
        "scarf",
        "belt",
        "upper clothing",
        "lower clothing",
        "footwear",
    }
)


def kind_weight(obj, person_weight, apparel_weight):
    family = concept(obj["label"])
    if family == "person":
        return person_weight
    if family in APPAREL or obj["label"].strip().lower() in APPAREL:
        return apparel_weight
    return 1.0


def priority(obj, index, image_size=None, person_weight=1.0, apparel_weight=1.0):
    """Higher value first; ties keep detector order.

    With image_size, score is weighted by sqrt(relative area): a confident large object
    outranks a speck that scored a little higher. Kind weights favour people over
    the clothes they wear.
    """
    score = obj.get("score")
    value = score if isinstance(score, (int, float)) else 0.0
    if image_size:
        x1, y1, x2, y2 = obj["bbox_2d"]
        value *= math.sqrt(max(0.0, (x2 - x1) * (y2 - y1)) / (image_size[0] * image_size[1]))
    value *= kind_weight(obj, person_weight, apparel_weight)
    return (-value, index)


def too_small(obj, image_size, min_side, min_area):
    x1, y1, x2, y2 = obj["bbox_2d"]
    width, height = x2 - x1, y2 - y1
    return (
        min(width, height) < min_side or width * height < min_area * image_size[0] * image_size[1]
    )


def contained(a, b):
    """Share of the smaller box that lies inside the other."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def select_regions(
    objects,
    limit=MAX_REGIONS,
    iou_threshold=DEDUP_IOU,
    *,
    image_size=None,
    min_side=0,
    min_area=0.0,
    rank_by_area=False,
    contain_threshold=None,
    max_per_label=None,
    person_weight=1.0,
    apparel_weight=1.0,
    max_people=None,
):
    """Drop overlapping boxes of the same concept family, then keep the top `limit`.

    A family groups near-synonyms (knife/kitchen knife, car/taxi, paper/document), so
    one object reported under two labels reaches the caption model once. With
    contain_threshold, a box mostly inside another of its family is a duplicate too;
    max_per_label keeps eight parked cars from taking every slot. With max_people,
    people do not count toward `limit` and have a cap of their own: a caption model
    that sees each region on its own has no context reason to drop a person.

    Returns (selected objects in original order, skipped records). Runs before any
    caption model loads, so crowded scenes no longer fail after the expensive steps.
    """
    weight = image_size if rank_by_area else None
    order = sorted(
        range(len(objects)),
        key=lambda i: priority(objects[i], i, weight, person_weight, apparel_weight),
    )
    kept, skipped, per_label, people = [], [], {}, 0
    for i in order:
        obj = objects[i]
        if image_size and (min_side or min_area) and too_small(obj, image_size, min_side, min_area):
            skipped.append({"id": obj["id"], "reason": "too_small"})
            continue
        family = concept(obj["label"])
        twin = next(
            (
                k
                for k in kept
                if concept(objects[k]["label"]) == family
                and (
                    iou(objects[k]["bbox_2d"], obj["bbox_2d"]) >= iou_threshold
                    or (
                        contain_threshold is not None
                        and contained(objects[k]["bbox_2d"], obj["bbox_2d"]) >= contain_threshold
                    )
                )
            ),
            None,
        )
        if twin is not None:
            skipped.append(
                {
                    "id": obj["id"],
                    "reason": "duplicate_box",
                    "kept_id": objects[twin]["id"],
                    "label": obj["label"],
                    "kept_label": objects[twin]["label"],
                    "concept": family,
                }
            )
        elif (
            max_per_label is not None
            and family != "person"  # every person matters; the cap is for parked cars
            and per_label.get(family, 0) >= max_per_label
        ):
            skipped.append({"id": obj["id"], "reason": "label_limit"})
        elif (
            people >= max_people
            if max_people is not None and family == "person"
            else len(kept) - (people if max_people is not None else 0) >= limit
        ):
            skipped.append({"id": obj["id"], "reason": "region_limit"})
        else:
            kept.append(i)
            per_label[family] = per_label.get(family, 0) + 1
            people += family == "person"
    kept.sort()
    return [objects[i] for i in kept], skipped


def merge_objects(source_objects, verified, skipped):
    """Every detector object appears once: verified fields, or the reason it was skipped."""
    by_id = {obj["id"]: obj for obj in verified}
    reasons = {row["id"]: row for row in skipped}
    merged = []
    for obj in source_objects:
        if obj["id"] in by_id:
            merged.append({**copy.deepcopy(obj), **by_id[obj["id"]]})
        else:
            merged.append(
                {
                    **copy.deepcopy(obj),
                    "status": "not_captioned",
                    "not_captioned": reasons.get(obj["id"], {"reason": "unknown"}),
                }
            )
    return merged


def evidence(objects, width, height):
    """Rows the caption model works from: one per selected box, in pixels and percent."""
    rows = []
    seen = set()
    for item in objects:
        identifier = item["id"]
        box = item["bbox_2d"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in seen
            or not isinstance(box, list)
            or len(box) != 4
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in box
            )
            or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
        ):
            raise CaptionError("invalid_detection_evidence")
        seen.add(identifier)
        box = [float(v) for v in box]
        col = min(2, int((box[0] + box[2]) / 2 / width * 3))
        row = min(2, int((box[1] + box[3]) / 2 / height * 3))
        position = (
            ("trên trái", "trên giữa", "trên phải"),
            ("giữa trái", "chính giữa", "giữa phải"),
            ("dưới trái", "dưới giữa", "dưới phải"),
        )[row][col]
        rows.append(
            {
                "id": identifier,
                "detector_label": item["label"],
                "score": item.get("score"),
                "bbox_pixels": box,
                "bbox_percent": [
                    round(v / (width if i % 2 == 0 else height) * 100, 4) for i, v in enumerate(box)
                ],
                "position_vi": "Vùng " + position + " trong khung ảnh",
                "category": item.get("category"),
                "alternatives": item.get("alternatives", []),
            }
        )
    return rows
