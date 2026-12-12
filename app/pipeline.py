"""Image to scene JSON and caption, one profile per run.

v4 (app/v4.py): the scene gate, detection, Qwen grounding, selection, one
constrained JSON per object, then the caption checked against the JSON. The
`detect` operation runs the detectors alone.
"""

import json
import time
import uuid
from pathlib import Path

from app.caption import CaptionSettings, prepare_image
from app.checkpoint import QWEN_DIRECTORY
from app.detection import DetectionBackend, detect_image
from app.grounded_scene_images import decode, png_bytes
from app.profiles import DEFAULT_PROFILE, PROFILES, resolve
from app.qwen_backend import load_runtime
from app.selection import evidence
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

    on_event(stage, **details) reports progress: normalize, load_caption, gate,
    detect, ground, select, verify, write, and done (detect only: normalize, detect,
    done).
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
        visual = config["caption"]["visual"]
        if visual != "v4":
            raise ValueError(f"Unknown caption mode: {visual}")
        if not detect_only:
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
        else:
            source = load_detection(detection_path, metadata)
        evidence(source["objects"], image.width, image.height)
        save(output / "detection/response.json", {"status": "ok", "result": source})
        manifest.update(status="ok", operation="detect")
        save(output / "manifest.json", manifest)
        emit("done")
        return source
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
    parser.add_argument(
        "--set",
        action="append",
        type=lambda text: tuple(text.split("=", 1)) if "=" in text else (text, ""),
        metavar="KEY=VALUE",
        help="a profile override (app/profiles.py OVERRIDES), e.g. trace_check=choice",
    )
    args = parser.parse_args()
    result = run_image(
        args.image,
        args.models_root,
        args.output / str(uuid.uuid4()),
        detection_path=args.detection,
        detect_only=args.operation == "detect",
        profile=args.profile,
        overrides={"detector": args.detector, **dict(args.set or [])},
    )
    print(json.dumps(result, ensure_ascii=False))
