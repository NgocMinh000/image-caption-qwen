"""Scores for one system's predictions on an evaluation set.

Three questions, each answerable without a human in the loop:

1. Caption objects (CHAIR-style): of the COCO objects a caption names, how many are in
   the image (hallucination), and how many of the image's categories it names (coverage).
2. Detection: of the annotated objects, how many get a box with a label that names
   them (recall, by COCO size), and how many scored boxes are right (precision).
3. Verification: does the caption model keep right boxes and reject wrong ones.
"""

import statistics

from app.vision_results import iou
from evaluation.lexicon import coco_categories, coverage, mentions

MATCH_IOU = 0.5
SMALL, MEDIUM = 32**2, 96**2  # COCO size buckets, in annotated pixel area
KEEP = {"confirmed", "corrected"}
SALIENT_AREA = 0.01  # a category is salient when one instance covers >= 1% of the image


def size_bucket(area):
    return "small" if area < SMALL else "medium" if area < MEDIUM else "large"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def caption_objects(caption, image):
    present = {o["category"] for o in image["objects"]}
    area = image["width"] * image["height"]
    salient = {
        o["category"] for o in image["objects"] if o["area"] >= SALIENT_AREA * area
    }
    found = mentions(caption)
    named = set()
    wrong = []
    for term, categories in found:
        hit = categories & present
        if hit:
            named |= hit
        else:
            wrong.append(term)
    return {
        "mentions": len(found),
        "hallucinated": wrong,
        "named": sorted(named),
        "present": sorted(present),
        "salient": sorted(salient),
        "named_salient": sorted(named & salient),
    }


def ioa(box, region):
    """Share of `box` inside `region` (crowd regions absorb detections)."""
    inter = max(0, min(box[2], region[2]) - max(box[0], region[0])) * max(
        0, min(box[3], region[3]) - max(box[1], region[1])
    )
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / area if area > 0 else 0.0


def match(predictions, image, iou_threshold=MATCH_IOU):
    """Greedy, score-ordered, category-aware matching (COCO style).

    Each prediction gets an outcome:
      tp         matched an unmatched annotated object it names
      duplicate  overlaps an object it names that another box already took
      fp         names a COCO category but matches nothing
      crowd      falls inside a crowd region; ignored
      unscored   its label names no COCO category, so annotations cannot judge it
    """
    truths = [o for o in image["objects"] if not o["iscrowd"]]
    crowds = [o for o in image["objects"] if o["iscrowd"]]
    taken = [False] * len(truths)
    outcomes = {}
    order = sorted(range(len(predictions)), key=lambda i: -(predictions[i].get("score") or 0))
    for i in order:
        pred = predictions[i]
        names = coco_categories(pred["label"])
        if not names:
            outcomes[i] = {"outcome": "unscored"}
            continue
        best, best_iou, overlapped = None, iou_threshold, False
        for j, truth in enumerate(truths):
            if truth["category"] not in names:
                continue
            overlap = iou(pred["bbox"], truth["bbox"])
            if overlap >= iou_threshold:
                overlapped = True
                if not taken[j] and overlap >= best_iou:
                    best, best_iou = j, overlap
        if best is not None:
            taken[best] = True
            outcomes[i] = {"outcome": "tp", "truth": best, "iou": best_iou}
        elif overlapped:
            outcomes[i] = {"outcome": "duplicate"}
        elif any(
            c["category"] in names and ioa(pred["bbox"], c["bbox"]) >= iou_threshold
            for c in crowds
        ):
            outcomes[i] = {"outcome": "crowd"}
        else:
            outcomes[i] = {"outcome": "fp"}
    return [outcomes[i] for i in range(len(predictions))], truths, taken


def agnostic_hits(predictions, truths, iou_threshold=MATCH_IOU):
    """Objects any box localizes, whatever its label: separates finding from naming."""
    return [
        any(iou(p["bbox"], t["bbox"]) >= iou_threshold for p in predictions) for t in truths
    ]


def detection(predictions, image):
    outcomes, truths, taken = match(predictions, image)
    localized = agnostic_hits(predictions, truths)
    nameable = coverage({t["category"] for t in truths})
    rows = []
    for truth, hit, found in zip(truths, taken, localized, strict=True):
        rows.append(
            {
                "category": truth["category"],
                "size": size_bucket(truth["area"]),
                "in_vocabulary": nameable[truth["category"]],
                "detected": hit,
                "localized": found,
            }
        )
    return outcomes, rows


def verification(predictions, outcomes):
    """Caption-model status against whether the detector box was right."""
    table = {}
    for pred, outcome in zip(predictions, outcomes, strict=True):
        status = pred.get("status")
        if status in (None, "not_captioned") or outcome["outcome"] in ("unscored", "crowd"):
            continue
        cell = table.setdefault(outcome["outcome"], {})
        cell[status] = cell.get(status, 0) + 1
    return table


def score_image(image, prediction):
    row = {"id": image["id"], "status": prediction["status"]}
    if prediction.get("caption") is not None:
        row["caption"] = caption_objects(prediction["caption"], image)
    boxes = prediction.get("detections")
    if boxes is not None:
        outcomes, truths = detection(boxes, image)
        row["detections"] = [
            {**o, "label": p["label"], "status": p.get("status"), "selected": p.get("selected")}
            for p, o in zip(boxes, outcomes, strict=True)
        ]
        row["truths"] = truths
        row["verification"] = verification(boxes, outcomes)
    return row


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(rows, predictions):
    """Aggregate per-image rows into one system's scorecard."""
    total = len(rows)
    errors = {}
    for p in predictions:
        if p["status"] != "ok":
            errors[p.get("error") or "unknown"] = errors.get(p.get("error") or "unknown", 0) + 1
    summary = {
        "images": total,
        "ok": sum(r["status"] == "ok" for r in rows),
        "errors": errors,
    }
    latencies = [p["latency_ms"] for p in predictions if p.get("latency_ms") is not None]
    summary["latency_ms"] = {
        "mean": statistics.fmean(latencies) if latencies else None,
        "p50": percentile(latencies, 0.5),
        "p90": percentile(latencies, 0.9),
    }

    captioned = [r["caption"] for r in rows if "caption" in r]
    if captioned:
        mentioned = sum(c["mentions"] for c in captioned)
        wrong = sum(len(c["hallucinated"]) for c in captioned)
        present = sum(len(c["present"]) for c in captioned)
        salient = sum(len(c["salient"]) for c in captioned)
        summary["caption"] = {
            "captions": len(captioned),
            "missing_caption": total - len(captioned),
            "chair_i": ratio(wrong, mentioned),
            "chair_s": ratio(sum(bool(c["hallucinated"]) for c in captioned), len(captioned)),
            "coverage": ratio(sum(len(c["named"]) for c in captioned), present),
            "coverage_salient": ratio(sum(len(c["named_salient"]) for c in captioned), salient),
            "mentions_per_caption": mentioned / len(captioned),
        }

    detected = [r for r in rows if "truths" in r]
    if detected:
        truths = [t for r in detected for t in r["truths"]]
        boxes = [d for r in detected for d in r["detections"]]

        def recall(subset):
            return {
                "objects": len(subset),
                "recall": ratio(sum(t["detected"] for t in subset), len(subset)),
                "localized": ratio(sum(t["localized"] for t in subset), len(subset)),
            }

        nameable = [t for t in truths if t["in_vocabulary"]]
        by_size = {
            size: recall([t for t in nameable if t["size"] == size])
            for size in ("small", "medium", "large")
        }
        counts = {}
        for d in boxes:
            counts[d["outcome"]] = counts.get(d["outcome"], 0) + 1
        scored = counts.get("tp", 0) + counts.get("fp", 0) + counts.get("duplicate", 0)
        missed_categories = {}
        for t in truths:
            if not t["in_vocabulary"]:
                missed_categories[t["category"]] = missed_categories.get(t["category"], 0) + 1
        summary["detection"] = {
            "annotated_objects": len(truths),
            "out_of_vocabulary_share": ratio(len(truths) - len(nameable), len(truths)),
            "out_of_vocabulary_top": sorted(
                missed_categories.items(), key=lambda kv: (-kv[1], kv[0])
            )[:10],
            "all": recall(truths),
            "in_vocabulary": recall(nameable),
            "by_size": by_size,
            "boxes": len(boxes),
            "box_outcomes": counts,
            "precision": ratio(counts.get("tp", 0), scored),
            "images_without_boxes": sum(not r["detections"] for r in detected),
        }
        table = {}
        for r in detected:
            for outcome, statuses in r["verification"].items():
                cell = table.setdefault(outcome, {})
                for status, n in statuses.items():
                    cell[status] = cell.get(status, 0) + n
        if table:

            def share(outcome, keep):
                cell = table.get(outcome, {})
                hits = sum(n for s, n in cell.items() if (s in KEEP) == keep)
                return ratio(hits, sum(cell.values()))

            summary["verification"] = {
                "table": table,
                "kept_true_boxes": share("tp", True),
                "dropped_wrong_boxes": share("fp", False),
                "dropped_duplicates": share("duplicate", False),
            }
    return summary
