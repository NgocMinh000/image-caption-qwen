"""Profile v4 (docs/plans/scope-v4.md): structured JSON of a scene photo, then a caption.

  gate       one constrained JSON on the whole image: scene fields (app/scene_gate.py)
  detect     the detectors, close-up-only traces off on CCTV (the pipeline's callable)
  ground     Qwen grounding for the configured class groups (app/qwen_grounding.py)
  merge      Qwen boxes join detector boxes of their class, or stand alone
  select     v3's caps on things and people; text regions and traces on their own
  geometry   region, area_ratio, parent_id, attributes_enabled, too_small (app/geometry.py)
  check      one constrained JSON per object: class, then its attributes
             (app/object_check.py); schema.validate; overlapping boxes of one
             confirmed class are duplicates
  caption    written from the JSON and checked against it by code (app/caption_v4.py)

Every model call is logged to calls.jsonl in the attempt directory.
"""

import copy
import json
import time
from pathlib import Path

from app import caption_v4, geometry, object_check, qwen_grounding, scene_gate
from app.geometry import class_of
from app.schema import CLASS_GROUP, validate
from app.selection import contained
from app.views import Views, sized
from app.vision_results import iou

V4_VERSION = "v4-gate-detect-ground-check-caption"
RESULT_LAYOUT = "v4"
SEPARATE_GROUPS = {"text_region": "text_regions", "trace": "traces"}


class CallLog:
    def __init__(self, directory):
        self.path = Path(directory) / "calls.jsonl"
        self.counts = {}

    def record(self, entry):
        entry = {k: v for k, v in entry.items() if k != "fields" or v}
        self.counts[entry["kind"]] = self.counts.get(entry["kind"], 0) + 1
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def grounding_groups(config):
    """The configured Qwen grounding groups (G0: Qwen's boxes are coarse, so only the
    groups the detectors find poorly are asked by default)."""
    return [g for g in config.get("qwen_grounding", []) if g in qwen_grounding.GROUNDING_GROUPS]


def mark_duplicates(objects, boxes, iou_threshold, contain_threshold):
    """Confirmed objects of one class whose boxes overlap: the likelier one stays.

    Containment counts only for things: a child in front of an adult is another person.
    """
    kept = []
    for obj in sorted(
        (o for o in objects if o["status"] == "confirmed"), key=lambda o: -o["class_p"]
    ):
        box = boxes[obj["id"]]
        twin = next(
            (
                k
                for k in kept
                if k["class"] == obj["class"]
                and (
                    iou(boxes[k["id"]], box) >= iou_threshold
                    or (
                        obj["group"] != "person"
                        and contained(boxes[k["id"]], box) >= contain_threshold
                    )
                )
            ),
            None,
        )
        if twin is None:
            kept.append(obj)
        else:
            obj.update(status="duplicate", duplicate_of=twin["id"])


def base_object(row):
    """The v4 object a selected box starts as, before the model sees it."""
    cls = class_of(row["label"])
    return {
        "id": row["id"],
        "class": cls,
        "group": CLASS_GROUP[cls],
        "label": row["label"],
        "alternatives": row.get("alternatives", []),
        "source": row.get("source", "detector"),
        "score": row.get("score"),
        "score_source": row.get("score_source"),
    }


def run(backend, image, detect, directory, config, emit=None):
    """v4 for one image. `detect(image_type)` returns the detection archive (objects
    with id, label, bbox_2d, score, alternatives). Returns the result fields."""
    emit = emit or (lambda *a, **k: None)
    directory = Path(directory)
    (directory / "crops").mkdir(parents=True, exist_ok=True)
    caption_config, rules = config["caption"], config["selection"]
    log = CallLog(directory)
    views = Views(image, caption_config)
    started, timing = time.perf_counter(), {}

    def lap(name, since):
        timing[f"{name}_ms"] = round((time.perf_counter() - since) * 1000, 1)
        return time.perf_counter()

    tick = time.perf_counter()
    emit("gate")
    scene, gate_details = scene_gate.gate(backend, views.scene, caption_config, log.record)
    tick = lap("gate", tick)

    emit("detect")
    source = detect(scene["image_type"])
    tick = lap("detect", tick)

    groups = grounding_groups(caption_config)
    emit("ground", groups=len(groups))
    picture = sized(image, caption_config.get("grounding_picture_tokens", 1024))
    grounded, grounding_calls = qwen_grounding.ground(
        backend, picture, image.size, groups, scene["image_type"], caption_config, log.record
    )
    merged, merge_records = geometry.merge_sources(
        source["objects"],
        grounded,
        caption_config.get("grounding_merge_iou", 0.5),
        caption_config.get("qwen_score", 0.35),
    )
    tick = lap("ground", tick)

    emit("select", objects=len(merged))
    # a sink label (app/grounding_catalog.SINK_LABELS) or a phrase outside the catalog
    # takes no selection slot; it is listed as not_checked, outside_catalog
    in_catalog = [row for row in merged if class_of(row["label"])]
    selected, skipped = geometry.select(in_catalog, rules, image.size)
    boxes = {row["id"]: row["bbox_2d"] for row in merged}
    objects = [base_object(row) for row in selected if class_of(row["label"])]
    geometry.annotate(objects, boxes, image.size, caption_config)
    tick = lap("select", tick)

    emit("verify", regions=len(objects))
    for obj in objects:
        verdict = object_check.check_object(
            backend, views, obj, boxes[obj["id"]], scene, caption_config, log.record
        )
        crop = verdict.pop("crop")
        crop_path = f"crops/{obj['id']}.jpg"
        crop.save(directory / crop_path, quality=90)
        obj["detector_class"] = obj["class"]
        obj["verification"] = {
            k: verdict[k]
            for k in ("candidates", "class_p", "check_p", "reason", "confidence", "crop_box")
        }
        obj.update(status=verdict["status"], class_p=verdict["class_p"])
        if verdict["class"] in CLASS_GROUP:
            obj["class"] = verdict["class"]
            obj["group"] = CLASS_GROUP[obj["class"]]
        obj["attributes"] = verdict["attributes"]
        if obj["group"] == "text_region":
            obj["attributes"]["legibility"] = (
                "too_small" if obj.get("too_small") else obj["attributes"].get("legibility")
            )
            obj["attributes"]["needs_ocr"] = object_check.needs_ocr(
                obj["attributes"], obj.get("too_small")
            )
            obj["attributes"]["crop"] = crop_path
    tick = lap("check", tick)

    mark_duplicates(
        objects,
        boxes,
        caption_config.get("duplicate_iou", 0.5),
        caption_config.get("duplicate_contain", 0.8),
    )
    # Parents and rider counts again, among the objects that stayed.
    alive = [o for o in objects if o["status"] in ("confirmed", "uncertain")]
    for obj in alive:
        obj.pop("rider_count", None)
    enabled = {o["id"]: o["attributes_enabled"] for o in alive}
    geometry.annotate(alive, boxes, image.size, caption_config)
    for obj in alive:
        obj["attributes_enabled"] = enabled[obj["id"]]
        if obj["group"] == "text_region":
            obj["attributes_enabled"] = enabled[obj["id"]] and not obj.get("too_small")
    final = []
    for obj in objects:
        if obj["status"] in ("confirmed", "uncertain"):
            out = validate({**obj, "bbox": [round(v, 1) for v in boxes[obj["id"]]]}, scene)
            if out.get("rider_count") is not None:
                out["attributes"]["rider_count"] = out["rider_count"]
            out["region_vi"] = geometry.REGION_VI[out["region"]]
            final.append(out)
    layout = split(final)

    emit("write")
    caption, report = caption_v4.write_and_check(
        backend,
        views.scene,
        scene,
        layout["objects"],
        layout["text_regions"],
        layout["traces"],
        caption_config,
        log.record,
    )
    lap("caption", tick)
    timing["total_ms"] = round((time.perf_counter() - started) * 1000, 1)

    candidates = candidate_list(objects, merged, boxes, skipped)
    return {
        "result_layout": RESULT_LAYOUT,
        "version": V4_VERSION,
        "scene": scene,
        **layout,
        "candidates": candidates,
        "caption": caption,
        "caption_check": report,
        "timing": timing,
        "gate": gate_details,
        "grounding": {"groups": groups, "calls": grounding_calls, "merged": merge_records},
        "usage": dict(log.counts),
        "detection_summary": {
            "detector_objects": len(source["objects"]),
            "qwen_objects": len(grounded),
            "selected": len(selected),
        },
    }


OUTPUT_KEYS = (
    "id",
    "class",
    "group",
    "label_vi",
    "bbox",
    "region",
    "region_vi",
    "area_ratio",
    "parent_id",
    "attributes_enabled",
    "status",
    "needs_review",
    "source",
    "attributes",
    "attributes_vi",
    "detector_class",
    "label",
    "score",
    "score_source",
    "class_p",
    "verification",
)


def split(objects):
    """{"objects", "text_regions", "traces"}: the scope's lists, keys in fixed order."""
    out = {"objects": [], "text_regions": [], "traces": []}
    for obj in objects:
        shown = {k: copy.deepcopy(obj[k]) for k in OUTPUT_KEYS if k in obj}
        out[SEPARATE_GROUPS.get(obj["group"], "objects")].append(shown)
    return out


def candidate_list(objects, merged, boxes, skipped):
    """Every box that is not a result: rejected, duplicate, or never checked."""
    seen = {o["id"] for o in objects}
    rows = []
    for obj in objects:
        if obj["status"] in ("rejected", "duplicate"):
            rows.append(
                {
                    "id": obj["id"],
                    "status": obj["status"],
                    "label": obj["label"],
                    "detector_class": obj.get("detector_class"),
                    "class": obj["class"],
                    "bbox": [round(v, 1) for v in boxes[obj["id"]]],
                    "source": obj["source"],
                    "score": obj.get("score"),
                    "reason": obj["verification"]["reason"],
                    "duplicate_of": obj.get("duplicate_of"),
                }
            )
    reasons = {row["id"]: row for row in skipped}
    for row in merged:
        if row["id"] in seen:
            continue
        rows.append(
            {
                "id": row["id"],
                "status": "not_checked",
                "label": row["label"],
                "detector_class": class_of(row["label"]),
                "bbox": [round(v, 1) for v in row["bbox_2d"]],
                "source": row.get("source", "detector"),
                "score": row.get("score"),
                "reason": reasons.get(row["id"], {}).get("reason", "outside_catalog"),
            }
        )
    return rows
