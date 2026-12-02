"""Choose which detector boxes reach the caption model, and merge results back."""

import copy

from app.vision_results import concept, iou

MAX_REGIONS = 31
DEDUP_IOU = 0.6
SELECTION_VERSION = "score-ranked-concept-family-dedup-v2"


def priority(obj, index):
    """Higher score first; ties keep detector order."""
    score = obj.get("score")
    return (-(score if isinstance(score, (int, float)) else 0.0), index)


def select_regions(objects, limit=MAX_REGIONS, iou_threshold=DEDUP_IOU):
    """Drop overlapping boxes of the same concept family, then keep the top `limit` by score.

    A family groups near-synonyms (knife/kitchen knife, car/taxi, paper/document), so
    one object reported under two labels reaches the caption model once.

    Returns (selected objects in original order, skipped records). Runs before any
    caption model loads, so crowded scenes no longer fail after the expensive steps.
    """
    order = sorted(range(len(objects)), key=lambda i: priority(objects[i], i))
    kept, skipped = [], []
    for i in order:
        obj = objects[i]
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
