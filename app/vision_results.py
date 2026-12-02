"""Detector result normalization and cross-detector fusion."""

import copy

from app.grounding import validate_raw
from app.grounding_catalog import CATEGORY_COLORS, CONCEPT_FAMILIES

ALIASES = {
    "cell phone": "phone",
    "smartphone": "phone",
    "mobile phone": "phone",
    "tv": "television",
    "motorbike": "motorcycle",
    "eyeglasses": "glasses",
}


def canonical(label):
    normalized = " ".join(label.lower().strip().split())
    return ALIASES.get(normalized, normalized)


FAMILY_OF = {label: family for family, labels in CONCEPT_FAMILIES.items() for label in labels}


def concept(label):
    """Near-synonym family of a detector label; unknown labels are their own family."""
    name = canonical(label)
    return FAMILY_OF.get(name, name)


def detections(raw, group, source, width, height):
    validate_raw(raw)
    objects, diagnostics = [], {"empty_labels": 0, "invalid_boxes": 0, "clipped_boxes": 0}
    for index, (box, score, label) in enumerate(
        zip(raw["boxes"], raw["scores"], raw["text_labels"], strict=True)
    ):
        if not label.strip():
            diagnostics["empty_labels"] += 1
            continue
        bounded = [
            max(0.0, min(float(v), bound))
            for v, bound in zip(box, (width, height, width, height), strict=True)
        ]
        if bounded[0] >= bounded[2] or bounded[1] >= bounded[3]:
            diagnostics["invalid_boxes"] += 1
            continue
        diagnostics["clipped_boxes"] += int(bounded != box)
        objects.append(
            {
                "id": f"{source}-{group}-{index + 1:04d}",
                "category": group,
                "label": label.strip(),
                "bbox_2d": bounded,
                "score": score,
                "score_source": source,
                "color": CATEGORY_COLORS[group],
                "sources": [
                    {
                        "detector": source,
                        "index": index,
                        "label": label,
                        "bbox_2d": list(box),
                        "score": score,
                    }
                ],
            }
        )
    return objects, diagnostics


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def fuse(dino, owl, threshold=0.6):
    pairs = []
    for i, a in enumerate(dino):
        for j, b in enumerate(owl):
            same_concept = (
                a["concept_id"] == b["concept_id"]
                if "concept_id" in a and "concept_id" in b
                else canonical(a["label"]) == canonical(b["label"])
            )
            if a["category"] == b["category"] and same_concept:
                overlap = iou(a["bbox_2d"], b["bbox_2d"])
                if overlap >= threshold:
                    pairs.append((-overlap, i, j))
    objects = copy.deepcopy(dino)
    matched_dino, matched_owl, history = set(), set(), []
    for negative_overlap, i, j in sorted(pairs):
        if i in matched_dino or j in matched_owl:
            continue
        matched_dino.add(i)
        matched_owl.add(j)
        objects[i]["sources"].extend(copy.deepcopy(owl[j]["sources"]))
        history.append(
            {
                "dino_id": dino[i]["id"],
                "owlv2_id": owl[j]["id"],
                "iou": -negative_overlap,
                "representative": "dino",
            }
        )
    objects.extend(copy.deepcopy(b) for j, b in enumerate(owl) if j not in matched_owl)
    return objects, history
