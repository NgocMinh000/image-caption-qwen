"""Choose which detector boxes reach the caption model, and merge results back."""

import copy
import math

from app.vision_results import concept, iou

MAX_REGIONS = 31
DEDUP_IOU = 0.6
SELECTION_VERSION = "score-ranked-concept-family-dedup-v3-min-size"


def priority(obj, index, image_size=None):
    """Higher score first; ties keep detector order.

    With image_size, score is weighted by sqrt(relative area): a confident large object
    outranks a speck that scored a little higher.
    """
    score = obj.get("score")
    value = score if isinstance(score, (int, float)) else 0.0
    if image_size:
        x1, y1, x2, y2 = obj["bbox_2d"]
        value *= math.sqrt(max(0.0, (x2 - x1) * (y2 - y1)) / (image_size[0] * image_size[1]))
    return (-value, index)


def too_small(obj, image_size, min_side, min_area):
    x1, y1, x2, y2 = obj["bbox_2d"]
    width, height = x2 - x1, y2 - y1
    return (
        min(width, height) < min_side or width * height < min_area * image_size[0] * image_size[1]
    )


def select_regions(
    objects,
    limit=MAX_REGIONS,
    iou_threshold=DEDUP_IOU,
    *,
    image_size=None,
    min_side=0,
    min_area=0.0,
    rank_by_area=False,
):
    """Drop overlapping boxes of the same concept family, then keep the top `limit` by score.

    A family groups near-synonyms (knife/kitchen knife, car/taxi, paper/document), so
    one object reported under two labels reaches the caption model once.

    Returns (selected objects in original order, skipped records). Runs before any
    caption model loads, so crowded scenes no longer fail after the expensive steps.
    """
    weight = image_size if rank_by_area else None
    order = sorted(range(len(objects)), key=lambda i: priority(objects[i], i, weight))
    kept, skipped = [], []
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
                and iou(objects[k]["bbox_2d"], obj["bbox_2d"]) >= iou_threshold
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
        elif len(kept) >= limit:
            skipped.append({"id": obj["id"], "reason": "region_limit"})
        else:
            kept.append(i)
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
