"""Run a caption system over an evaluation set, one JSON line per image, resumable.

Systems:
  baseline  Qwen captions the whole image directly; the reference the pipeline must beat.
  pipeline  the project's run_image: detectors, then the profile's staged Qwen calls.
  detector  run_image(detect_only=True): boxes only, for recall and threshold work.

Models load once per run through app.engine.Engine, so a run needs VRAM for DINO,
OWLv2 and Qwen together. pipeline and detector take a profile (app/profiles.py).
"""

import json
import time
import traceback
import uuid
from pathlib import Path

from app.results import all_objects
from app.storage import read, save

BASELINE_PROMPT = (
    "Viết caption tiếng Việt cho ảnh này: một đến ba câu nêu người, con vật, đồ vật chính "
    "và hoạt động đang diễn ra. Chỉ trả về caption."
)
SYSTEMS = ("baseline", "pipeline", "detector")


def done_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["image_id"])
    return ids


def append(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def final_answer(text):
    """Drop a reasoning block when thinking is on."""
    return text.rsplit("</think>", 1)[-1].strip()


class BaselineCaptioner:
    def __init__(self, backend, thinking=False):
        from scripts.probe_coordinates import QwenRunner

        self.runner = QwenRunner(backend, thinking)

    def __call__(self, image_path, run_dir):
        from PIL import Image, ImageOps

        from app.caption import to_8bit

        with Image.open(image_path) as source:
            image = to_8bit(ImageOps.exif_transpose(source)).convert("RGB")
        raw = self.runner.ask(image, BASELINE_PROMPT)
        (run_dir / "raw-output.txt").parent.mkdir(parents=True, exist_ok=True)
        (run_dir / "raw-output.txt").write_text(raw, encoding="utf-8")
        return {"caption": final_answer(raw)}


def boxes(objects, skipped_ids=()):
    return [
        {
            "id": o["id"],
            "label": o["label"],
            "bbox": o["bbox_2d"],
            "score": o.get("score"),
            "status": o.get("status"),
            "selected": o.get("status") != "not_captioned" and o["id"] not in skipped_ids,
        }
        for o in objects
    ]


class PipelineRunner:
    def __init__(
        self,
        models_root,
        detect_only=False,
        detector_factory=None,
        loader=None,
        profile=None,
        overrides=None,
    ):
        from app.engine import Engine

        self.engine = Engine(models_root, detector_factory, loader)
        from app.profiles import DEFAULT_PROFILE

        self.detect_only, self.overrides = detect_only, overrides
        self.profile = profile or DEFAULT_PROFILE

    def __call__(self, image_path, run_dir):
        result = self.engine.run(
            image_path,
            run_dir,
            profile=self.profile,
            overrides=self.overrides,
            detect_only=self.detect_only,
        )
        if self.detect_only:
            return {"detections": boxes(result["objects"])}
        return {"caption": result["caption"], "detections": boxes(all_objects(result))}

    def partial(self, run_dir):
        """Boxes from a failed run, when detection finished before the failure."""
        path = run_dir / "detection/response.json"
        if path.exists():
            body = read(path)
            if body.get("status") == "ok":
                return {"detections": boxes(body["result"]["objects"])}
        return {}

    def close(self):
        self.engine.close()


def run(system, dataset, output, limit=None, on_row=print):
    """Append one prediction per not-yet-done image to output/predictions.jsonl."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "predictions.jsonl"
    finished = done_ids(predictions)
    images = dataset["images"][:limit] if limit else dataset["images"]
    try:
        for image in images:
            if image["id"] in finished:
                continue
            run_dir = output / "runs" / image["id"] / str(uuid.uuid4())
            started = time.perf_counter()
            row = {"image_id": image["id"], "run": str(run_dir.relative_to(output))}
            try:
                row.update(status="ok", **system(image["path"], run_dir))
            except Exception as exc:  # one bad image must not stop the set
                row.update(
                    status="error",
                    error=getattr(exc, "code", None) or type(exc).__name__,
                    message=str(exc)[:500],
                )
                if hasattr(system, "partial"):
                    row.update(system.partial(run_dir))
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            row["latency_ms"] = (time.perf_counter() - started) * 1000
            append(predictions, row)
            on_row(row)
    finally:
        if hasattr(system, "close"):
            system.close()
    return predictions


def load_predictions(directory):
    path = Path(directory) / "predictions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_config(output, **config):
    path = Path(output) / "config.json"
    if path.exists() and read(path) != config:
        raise ValueError(f"{path} was made with other settings; use a new output directory")
    save(path, config)
