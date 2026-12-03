"""Detector evidence rows and the object output schema."""

import math

from app.caption import CaptionError

SYSTEM_PROMPT = (
    "Bạn kiểm chứng đối tượng trên ảnh và viết caption, mô tả hoàn toàn bằng tiếng Việt."
)


STATUSES = ("confirmed", "corrected", "uncertain", "rejected", "duplicate")


def evidence(objects, width, height):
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


def output_schema(ids):
    def row_schema(statuses, target):
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "name_vi", "description_vi", "status", "duplicate_of"],
            "properties": {
                "id": {"type": "string", "enum": ids},
                "name_vi": {"type": "string", "minLength": 1},
                "description_vi": {"type": "string", "minLength": 1},
                "status": {"type": "string", "enum": statuses},
                "duplicate_of": target,
            },
        }

    # Whole-object alternatives couple status and target during constrained decoding.
    # References across rows still require validate_output after generation.
    alternatives = [row_schema(list(STATUSES[:-1]), {"type": "null"})]
    if len(ids) > 1:
        alternatives.append(row_schema(["duplicate"], {"type": "string", "enum": ids}))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["caption", "objects"],
        "properties": {
            "caption": {"type": "string"},
            "objects": {
                "type": "array",
                "minItems": len(ids),
                "maxItems": len(ids),
                "items": {"anyOf": alternatives},
            },
        },
    }
