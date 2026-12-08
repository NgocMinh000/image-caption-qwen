"""G2: Qwen grounding per group of classes, to add boxes the detectors miss.

One generation per enabled group, in the Qwen cookbook's form: "Locate every ... in
the image" with a JSON array of {"bbox_2d", "label"} as the answer. The labels on
offer are catalog detector labels (app/grounding_catalog.py), one per v4 class, so a
Qwen box joins the same concept family as a detector box of the same thing.

Coordinates: Qwen3.5 writes boxes on a 0-1000 scale relative to the image it sees
(scripts/probe_coordinates.py, G0 in docs/plans/v4-plan.md), whatever the image size.
The parser is lenient: code fences, a truncated array, single quotes and stray text
around the JSON are tolerated; items without a usable box or a known label are dropped
and counted.
"""

import json
import re

from app.grounding_catalog import LABEL_CLASS, LABEL_GROUP
from app.schema import CLOSE_UP_ONLY

SYSTEM = "You are a precise visual grounding assistant."
SCALE = 1000.0

# {grounding group: {prompt label: v4 class}}; every prompt label is a catalog label.
GROUNDING_GROUPS = {
    "person": {"person": "person"},
    "vehicle": {
        "motorcycle": "motorbike",
        "bicycle": "bicycle",
        "car": "car",
        "pickup truck": "pickup",
        "bus": "bus",
        "truck": "truck",
        "cart": "cart",
        "boat": "boat",
    },
    "carried": {
        "backpack": "backpack",
        "handbag": "handbag",
        "crossbody bag": "crossbody_bag",
        "suitcase": "suitcase",
        "plastic bag": "plastic_bag",
        "cardboard box": "carton_box",
        "sack": "sack",
    },
    "weapon_like": {"knife": "blade_like", "stick": "stick_like", "gun": "gun_like"},
    "document_device": {
        "phone": "phone",
        "laptop": "laptop",
        "tablet": "tablet",
        "camera": "camera",
        "identity card": "card",
        "paper": "sheet",
        "notebook": "booklet",
        "envelope": "envelope",
    },
    "text_region": {
        "license plate": "license_plate",
        "sign": "sign",
        "house number": "place_info",
        "text on clothing": "clothing_text",
        "product label": "product_label",
        "printed text": "document_text",
        "screen with text": "screen_text",
    },
    "trace": {
        "fire": "fire",
        "smoke": "smoke",
        "burn mark": "burn_mark",
        "broken glass": "broken_glass",
        "broken door": "damaged_door",
        "damaged car": "damaged_vehicle",
        "overturned car": "overturned_vehicle",
        "debris on road": "object_on_road",
        "stain": "stain",
    },
    "entrance": {
        "door": "door",
        "gate": "gate",
        "window": "window",
        "rolling shutter": "shutter",
    },
}
assert all(
    LABEL_CLASS[label] == cls
    for labels in GROUNDING_GROUPS.values()
    for label, cls in labels.items()
)


def prompt_labels(group, image_type=None):
    """The group's prompt labels; close-up-only traces are left out of a CCTV image."""
    labels = GROUNDING_GROUPS[group]
    if image_type == "cctv":
        return [x for x, cls in labels.items() if cls not in CLOSE_UP_ONLY]
    return list(labels)


def prompt(labels):
    names = ", ".join(f'"{x}"' for x in labels)
    return (
        f"Locate every instance of these things in the image: {names}. "
        "Output only a JSON array. Each item: "
        '{"bbox_2d": [x1, y1, x2, y2], "label": one of the names above}. '
        "Only things you can actually see; if there is none, output []."
    )


FENCE = re.compile(r"```(?:json)?\s*(.*?)(?:```|$)", re.S)
ITEM = re.compile(r"\{[^{}]*\}", re.S)
NUMBERS = re.compile(r"-?\d+(?:\.\d+)?")


def _items(text):
    """Dicts the answer holds: the whole array if it parses, else item by item."""
    body = text or ""
    fenced = FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    start = body.find("[")
    if start >= 0:
        end = body.rfind("]")
        try:
            whole = json.loads(body[start : end + 1]) if end > start else None
        except ValueError:
            whole = None
        if isinstance(whole, list):
            return [x for x in whole if isinstance(x, dict)], 0
    items, broken = [], 0
    for chunk in ITEM.findall(body):
        try:
            items.append(json.loads(chunk.replace("'", '"')))
        except ValueError:
            box = re.search(r"bbox_2d['\"]?\s*:\s*\[([^\]]*)\]", chunk)
            label = re.search(r"label['\"]?\s*:\s*['\"]([^'\"]+)", chunk)
            if box and label:
                items.append({"bbox_2d": NUMBERS.findall(box.group(1)), "label": label.group(1)})
            else:
                broken += 1
    return items, broken


def match_label(label, labels):
    """The prompt label an answer's label names: exact, then the longest one inside it."""
    name = " ".join(str(label or "").lower().replace("_", " ").split())
    if name in labels:
        return name
    inside = [x for x in labels if re.search(rf"(?<!\w){re.escape(x)}s?(?!\w)", name)]
    return max(inside, key=len) if inside else None


def parse(text, size, labels, min_side=4):
    """([{"bbox_2d" in pixels, "label"}], diagnostics) from one grounding answer."""
    width, height = size
    items, broken = _items(text)
    boxes, dropped = [], {"broken": broken, "label": 0, "box": 0}
    for item in items:
        label = match_label(item.get("label"), labels)
        if label is None:
            dropped["label"] += 1
            continue
        raw = item.get("bbox_2d") or item.get("bbox")
        try:
            x1, y1, x2, y2 = (float(v) for v in raw)
        except (TypeError, ValueError):
            dropped["box"] += 1
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        box = [
            max(0.0, min(width, x1 / SCALE * width)),
            max(0.0, min(height, y1 / SCALE * height)),
            max(0.0, min(width, x2 / SCALE * width)),
            max(0.0, min(height, y2 / SCALE * height)),
        ]
        if box[2] - box[0] < min_side or box[3] - box[1] < min_side:
            dropped["box"] += 1
            continue
        if any(b["label"] == label and b["bbox_2d"] == box for b in boxes):
            continue  # repeated item
        boxes.append({"bbox_2d": box, "label": label})
    return boxes, {"items": len(items), "kept": len(boxes), "dropped": dropped}


def ground(backend, picture, size, groups, image_type, config, record=None):
    """Qwen boxes for each group in `groups`, as detector-like objects in source pixels.

    `picture` is what the model sees, at any resolution: the 0-1000 coordinates are
    relative, so they convert straight to the source `size`. Each box gets the catalog
    group of its label, no score and source "qwen_grounding". `record(entry)` receives
    every call for the run's log.
    """
    objects, calls = [], []
    for group in groups:
        labels = prompt_labels(group, image_type)
        if not labels:
            continue
        answer = backend.write(
            [picture, prompt(labels)], SYSTEM, config.get("grounding_tokens", 768)
        )
        boxes, diagnostics = parse(answer["text"], size, labels)
        entry = {"kind": "ground", "group": group, **answer, **diagnostics}
        calls.append({k: v for k, v in entry.items() if k != "text"})
        if record:
            record(entry)
        for box in boxes:
            objects.append(
                {
                    "label": box["label"],
                    "category": LABEL_GROUP[box["label"]],
                    "bbox_2d": box["bbox_2d"],
                    "score": None,
                    "score_source": "qwen_grounding",
                    "source": "qwen_grounding",
                    "grounding_group": group,
                }
            )
    return objects, calls
