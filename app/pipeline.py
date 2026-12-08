"""Image to detection to region selection to captioning, one profile per run.

The staged profile (app/staged.py) verifies, describes and relates regions one at a
time and writes the caption last.
"""

import json
import time
import uuid
from pathlib import Path

from app import results
from app.caption import CaptionSettings, prepare_image
from app.checkpoint import QWEN_DIRECTORY
from app.detection import DetectionBackend, detect_image
from app.grounded_scene_images import decode, png_bytes
from app.profiles import DEFAULT_PROFILE, PROFILES, resolve
from app.qwen_backend import load_runtime
from app.selection import SELECTION_VERSION, evidence, merge_objects, select_regions
from app.storage import read, save
from app.vision_registry import DEFAULT_GROUNDING, GROUNDING_MODELS


def run_image(
    image_path,
    models_root,
    output,
    *,
    detection_path=None,
    detect_only=False,
    detector_factory=DetectionBackend,
    caption_loader=load_runtime,
    profile=DEFAULT_PROFILE,
    overrides=None,
    on_event=None,
):
    """One image through one profile (app/profiles.py); every step archived in `output`.

    on_event(stage, **details) reports progress: normalize, detect, select,
    load_caption, verify, describe, relate, write, check, and done (v3); normalize,
    load_caption, gate, detect, ground, select, check, caption, and done (v4).
    """
    config = profile if isinstance(profile, dict) else resolve(profile, overrides)

    def emit(stage, **details):
        if on_event:
            on_event(stage, **details)

    image_path, models_root, output = Path(image_path), Path(models_root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    run_id = output.name
    manifest = {
        "run_id": run_id,
        "status": "running",
        "original_image": "original" + image_path.suffix,
        "profile": config["name"],
    }
    save(output / "manifest.json", manifest)
    progress = {}
    try:
        emit("normalize")
        data = image_path.read_bytes()
        (output / manifest["original_image"]).write_bytes(data)
        url, metadata = prepare_image(data, CaptionSettings(_env_file=None))
        metadata["coordinate_frame"] = "exif_oriented_pixels"
        image = decode(url)
        # Same bytes as normalized_sha256; a second PNG encode of a 50 MP image takes seconds.
        (output / "normalized.png").write_bytes(png_bytes(url))
        if config["caption"]["visual"] == "v4" and not detect_only:
            result = run_v4(
                image,
                metadata,
                output,
                config,
                models_root,
                detection_path,
                detector_factory,
                caption_loader,
                progress,
                emit,
            )
            result.update(
                image=metadata,
                profile=config,
                archive={"run_id": run_id, "attempt_id": result.pop("attempt_id")},
                total_ms=(time.perf_counter() - started) * 1000,
            )
            response = {"status": "ok", "result": result}
            save(output / "caption" / result["archive"]["attempt_id"] / "response.json", response)
            save(output / "response.json", response)
            manifest.update(status="ok", operation="caption")
            save(output / "manifest.json", manifest)
            emit("done")
            return result
        emit("detect")
        if detection_path is None:
            detector = detector_factory(
                models_root, grounding=config["detection"].get("grounding", DEFAULT_GROUNDING)
            )
            try:
                detector.load()
                source = detect_image(image, metadata, detector, config["detection"], progress)
            finally:
                detector.close()
            new_forwards = source["detection_forwards"]
        else:
            source = load_detection(detection_path, metadata)
            new_forwards = 0
        evidence(source["objects"], image.width, image.height)
        save(output / "detection/response.json", {"status": "ok", "result": source})
        if detect_only:
            manifest.update(status="ok", operation="detect")
            save(output / "manifest.json", manifest)
            emit("done")
            return source
        visual = config["caption"]["visual"]
        if visual != "staged":
            raise ValueError(f"Unknown caption mode: {visual}")
        # Bound the region count before loading Qwen; skipped IDs stay in the result.
        emit("select", objects=len(source["objects"]))
        rules = config["selection"]
        selected, skipped = select_regions(
            source["objects"],
            limit=rules["max_regions"],
            iou_threshold=rules.get("dedup_iou", 0.6),
            image_size=image.size,
            min_side=rules.get("min_side", 0),
            min_area=rules.get("min_area", 0.0),
            rank_by_area=rules.get("rank_by_area", False),
            contain_threshold=rules.get("contain_threshold"),
            max_per_label=rules.get("max_per_label"),
            person_weight=rules.get("person_weight", 1.0),
            apparel_weight=rules.get("apparel_weight", 1.0),
            max_people=rules.get("max_people"),
        )
        rows = evidence(selected, image.width, image.height)
        emit("load_caption")
        backend = caption_loader(models_root / QWEN_DIRECTORY)
        attempt = output / "caption" / str(uuid.uuid4())
        attempt.mkdir(parents=True)
        save(
            attempt / "frozen-source.json",
            {
                "detection": source,
                "selection": SELECTION_VERSION,
                "skipped": skipped,
                "profile": config,
            },
        )
        from app import staged

        result = staged.run(backend, image, rows, attempt, config["caption"], emit)
        skipped += result.pop("skipped_regions", [])
        merged = merge_objects(source["objects"], result["objects"], skipped)
        result["objects"], result["candidates"], result["groups"] = results.split(merged)
        result.update(
            result_layout=results.RESULT_LAYOUT,
            region_selection={"version": SELECTION_VERSION, "skipped": skipped},
            image=metadata,
            caption_mode=visual,
            profile=config,
            detection_forwards=new_forwards,
            checkpoint=backend.manifest["checkpoint"],
            archive={"run_id": run_id, "attempt_id": attempt.name},
            total_ms=(time.perf_counter() - started) * 1000,
        )
        response = {"status": "ok", "result": result}
        save(attempt / "response.json", response)
        save(output / "response.json", response)
        manifest.update(status="ok", operation="caption")
        save(output / "manifest.json", manifest)
        emit("done")
        return result
    except BaseException as exc:
        error = {
            "status": "error",
            "error": getattr(exc, "code", type(exc).__name__),
            "message": str(exc),
            "details": getattr(exc, "details", {}),
        }
        if progress and progress.get("status") != "ok":
            save(output / "detection/response.json", {**error, "result": progress})
        save(output / "response.json", error)
        if "attempt" in locals():
            save(attempt / "response.json", error)
        manifest.update(status="error", error=error["error"])
        save(output / "manifest.json", manifest)
        raise


def load_detection(detection_path, metadata):
    body = read(detection_path)
    source = body["result"]
    if body.get("status") != "ok" or source.get("status") != "ok":
        raise ValueError("Incomplete archived detection")
    for key in ("sha256", "normalized_sha256", "width", "height"):
        if source["image"].get(key) != metadata[key]:
            raise ValueError("Archived detection does not match the input image")
    return source


def run_v4(
    image,
    metadata,
    output,
    config,
    models_root,
    detection_path,
    detector_factory,
    caption_loader,
    progress,
    emit,
):
    """v4 (app/v4.py): Qwen first, since the scene gate decides what detection asks."""
    from app import v4

    emit("load_caption")
    backend = caption_loader(models_root / QWEN_DIRECTORY)
    attempt = output / "caption" / str(uuid.uuid4())
    attempt.mkdir(parents=True)
    used = {}

    def detect(image_type):
        if detection_path is not None:
            source = load_detection(detection_path, metadata)
            used["forwards"] = 0
        else:
            detector = detector_factory(
                models_root, grounding=config["detection"].get("grounding", DEFAULT_GROUNDING)
            )
            try:
                detector.load()
                source = detect_image(
                    image, metadata, detector, config["detection"], progress, image_type
                )
            finally:
                detector.close()
            used["forwards"] = source["detection_forwards"]
        evidence(source["objects"], image.width, image.height)
        save(output / "detection/response.json", {"status": "ok", "result": source})
        save(attempt / "frozen-source.json", {"detection": source, "profile": config})
        return source

    result = v4.run(backend, image, detect, attempt, config, emit)
    result.update(
        caption_mode="v4",
        detection_forwards=used.get("forwards", 0),
        checkpoint=backend.manifest["checkpoint"],
        runtime={"dtype": backend.manifest.get("dtype")},
        attempt_id=attempt.name,
    )
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["caption", "detect"])
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--detection", type=Path, help="Reuse a detection/response.json for this image"
    )
    parser.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument(
        "--detector",
        choices=GROUNDING_MODELS,
        help="Grounding checkpoint for the text-prompted branch (default: the profile's)",
    )
    args = parser.parse_args()
    result = run_image(
        args.image,
        args.models_root,
        args.output / str(uuid.uuid4()),
        detection_path=args.detection,
        detect_only=args.operation == "detect",
        profile=args.profile,
        overrides={"detector": args.detector},
    )
    print(json.dumps(result, ensure_ascii=False))
