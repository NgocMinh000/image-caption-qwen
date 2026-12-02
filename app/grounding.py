"""Pinned DINO identity and detector result validation."""

import math

from app.caption import CaptionError

MODEL_ID = "IDEA-Research/grounding-dino-base"


MODEL_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"


def validate_raw(raw: dict):
    if not isinstance(raw, dict) or set(raw) != {"boxes", "scores", "text_labels"}:
        raise CaptionError("invalid_detector_output")
    boxes, scores, labels = (raw[key] for key in ("boxes", "scores", "text_labels"))
    if not all(isinstance(value, list) for value in (boxes, scores, labels)):
        raise CaptionError("invalid_detector_output")
    if not (len(boxes) == len(scores) == len(labels)):
        raise CaptionError("invalid_detector_output")
    for box, score, label in zip(boxes, scores, labels, strict=True):
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(v) not in {int, float} or not math.isfinite(v) for v in box)
            or type(score) not in {int, float}
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or not isinstance(label, str)
        ):
            raise CaptionError("invalid_detector_output")
