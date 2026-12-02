"""Image to detection to bbox-selected embeddings to a single caption generation."""

import json
import time
import uuid
from pathlib import Path

from app.caption import CaptionSettings, prepare_image
from app.detection import DetectionBackend, detect_image
from app.grounded_prompt import evidence
from app.grounded_scene_images import decode, png_bytes
from app.region_token_backend import ensure_parity, load_runtime
from app.selection import SELECTION_VERSION, merge_objects, select_regions
from app.storage import read, save

DEFAULT_THRESHOLDS = {"threshold": 0.5, "text_threshold": 0.4, "owl_threshold": 0.4}


def run_image(
    image_path,
    models_root,
    output,
    *,
    detection_path=None,
    detect_only=False,
    recheck_parity=False,
    detector_factory=DetectionBackend,
    caption_loader=load_runtime,
):
    image_path, models_root, output = Path(image_path), Path(models_root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    run_id = output.name
    manifest = {
        "run_id": run_id,
        "status": "running",
        "original_image": "original" + image_path.suffix,
    }
    save(output / "manifest.json", manifest)
    progress = {}
    try:
        data = image_path.read_bytes()
        (output / manifest["original_image"]).write_bytes(data)
        url, metadata = prepare_image(data, CaptionSettings(_env_file=None))
        metadata["coordinate_frame"] = "exif_oriented_pixels"
        image = decode(url)
        # Same bytes as normalized_sha256; a second PNG encode of a 50 MP image takes seconds.
        (output / "normalized.png").write_bytes(png_bytes(url))
        if detection_path is None:
            detector = detector_factory(models_root)
            try:
                detector.load()
                source = detect_image(image, metadata, detector, DEFAULT_THRESHOLDS, progress)
            finally:
                detector.close()
            new_forwards = 12
        else:
            body = read(detection_path)
            source = body["result"]
            if body.get("status") != "ok" or source.get("status") != "ok":
                raise ValueError("Incomplete archived detection")
            for key in ("sha256", "normalized_sha256", "width", "height"):
                if source["image"].get(key) != metadata[key]:
                    raise ValueError("Archived detection does not match the input image")
            new_forwards = 0
        evidence(source["objects"], image.width, image.height)
        save(output / "detection/response.json", {"status": "ok", "result": source})
        if detect_only:
            manifest.update(status="ok", operation="detect")
            save(output / "manifest.json", manifest)
            return source
        if not source["objects"]:
            raise ValueError("No detector objects to caption")
        # Bound the region count before loading Qwen; skipped IDs stay in the result.
        selected, skipped = select_regions(source["objects"])
        rows = evidence(selected, image.width, image.height)
        backend = caption_loader(models_root / "Huihui-Qwen3.5-2B-abliterated")
        parity = ensure_parity(
            backend, image, output.parent / ".parity-cache", run_id, recheck=recheck_parity
        )
        save(output / "native-parity.json", parity)
        attempt = output / "caption" / str(uuid.uuid4())
        attempt.mkdir(parents=True)
        save(
            attempt / "frozen-source.json",
            {"detection": source, "selection": SELECTION_VERSION, "skipped": skipped},
        )
        result = backend.caption(image, rows, attempt)
        skipped += result.pop("skipped_regions", [])
        result["objects"] = merge_objects(source["objects"], result["objects"], skipped)
        result.update(
            region_selection={"version": SELECTION_VERSION, "skipped": skipped},
            image=metadata,
            caption_mode="region-tokens",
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
    parser.add_argument(
        "--recheck-parity",
        action="store_true",
        help="Run the native/precomputed parity audit even if this runtime passed it before",
    )
    args = parser.parse_args()
    result = run_image(
        args.image,
        args.models_root,
        args.output / str(uuid.uuid4()),
        detection_path=args.detection,
        detect_only=args.operation == "detect",
        recheck_parity=args.recheck_parity,
    )
    print(json.dumps(result, ensure_ascii=False))
