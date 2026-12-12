"""Experiment web UI for the caption pipeline: upload images, run profiles, inspect.

    .venv-region-tokens/bin/python -m app.web --models-root models --output outputs/web

Jobs run one at a time on one Engine (models stay loaded between jobs). Every job is
a normal run_image archive under --output, plus job.json, so history survives a
restart. The page polls /api/jobs/<id> while a job runs.

The GPU may be shared (evaluation runs, other users): after --idle-unload seconds
without a job the models are released, and an out-of-memory error releases them
too, so the next job starts from a clean GPU.
"""

import hashlib
import json
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated

from app.grounding_catalog import CATEGORY_COLORS, GROUP_LABELS
from app.profiles import DEFAULT_PROFILE, PROFILES, resolve
from app.results import all_objects
from app.schema import CLASS_GROUP, CLASS_VI, FIELD_VI, GROUP_VI, SCENE_FIELDS
from app.storage import read, save
from app.vision_registry import GROUNDING_MODELS, MODELS

STATIC = Path(__file__).parent / "static"
GROUP_TITLES = {g: v[:1].upper() + v[1:] for g, v in GROUP_VI.items()}
STAGES = [
    "queued",
    "normalize",
    "load_caption",
    "gate",
    "detect",
    "ground",
    "select",
    "verify",
    "write",
    "done",
]


def stages_of(profile):
    """The stages a profile's jobs go through, in order."""
    PROFILES[profile]  # unknown profile -> KeyError
    return list(STAGES)


IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
PREVIEW_WIDTHS = {"thumb": 360, "large": 1800}
FINISHED = ("ok", "error", "cancelled")


def out_of_memory(exc):
    text = f"{getattr(exc, 'code', '')} {type(exc).__name__} {exc}".lower()
    return "out of memory" in text or "out_of_memory" in text or "outofmemory" in text


def preview(source, target, width):
    """A JPEG of the upload in the result's frame (EXIF-oriented), at most `width`
    wide; written once next to the job."""
    from PIL import Image, ImageOps

    if not target.exists():
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.thumbnail((width, width * 4))
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target, "JPEG", quality=86)
    return target


class Jobs:
    def __init__(self, engine, root, idle_unload=0):
        self.engine, self.root, self.idle_unload = engine, Path(root), idle_unload
        self.root.mkdir(parents=True, exist_ok=True)
        self.items, self.queue, self.lock = {}, queue.Queue(), threading.Lock()
        for path in sorted(self.root.glob("*/job.json")):
            job = read(path)
            if job.get("status") in ("queued", "running"):
                job.update(status="error", error="interrupted", message="Server dừng giữa chừng")
            self.items[job["id"]] = job
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def submit(self, data, filename, profiles, overrides):
        digest = hashlib.sha256(data).hexdigest()
        suffix = Path(filename or "").suffix.lower() or ".png"
        upload = self.root / "uploads" / f"{digest}{suffix}"
        if not upload.exists():
            upload.parent.mkdir(parents=True, exist_ok=True)
            upload.write_bytes(data)
        batch, created = uuid.uuid4().hex[:8], []
        for name in profiles:
            resolve(name, overrides.get(name))  # reject bad overrides before queueing
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "batch": batch,
                "profile": name,
                "overrides": overrides.get(name) or {},
                "image": {"name": filename, "sha256": digest, "upload": str(upload)},
                "status": "queued",
                "stage": "queued",
                "events": [{"stage": "queued", "t": time.time()}],
                "created": time.time(),
            }
            with self.lock:
                self.items[job_id] = job
            self.persist(job)
            self.queue.put(job_id)
            created.append(job)
        return created

    def persist(self, job):
        save(self.root / job["id"] / "job.json", job)

    def event(self, job, stage, **details):
        with self.lock:
            job["stage"] = stage
            job["events"].append({"stage": stage, "t": time.time(), **details})

    def work(self):
        while True:
            try:
                job_id = self.queue.get(timeout=self.idle_unload or None)
            except queue.Empty:
                status = self.engine.status()
                if status["detectors_loaded"] or status["caption_loaded"]:
                    self.engine.release()
                continue
            job = self.items.get(job_id)
            if job is None or job["status"] != "queued":
                continue
            job.update(status="running", started=time.time())
            run_dir = self.root / job_id / "run"
            try:
                self.engine.run(
                    job["image"]["upload"],
                    run_dir,
                    profile=job["profile"],
                    overrides=job["overrides"],
                    on_event=lambda stage, job=job, **d: self.event(job, stage, **d),
                )
                job.update(status="ok")
            except Exception as exc:  # the job records it; the worker keeps serving
                job.update(
                    status="error",
                    error=getattr(exc, "code", None) or type(exc).__name__,
                    message=str(exc)[:600],
                )
                if out_of_memory(exc):
                    job["message"] = (
                        "GPU hết bộ nhớ (có tiến trình khác đang dùng GPU?). Model đã được "
                        "giải phóng; thử chạy lại khi GPU rảnh. " + job["message"]
                    )[:600]
                    self.engine.release()
            job["finished"] = time.time()
            self.persist(job)

    def cancel(self, job_id):
        job = self.items.get(job_id)
        if job is None or job["status"] != "queued":
            return False
        job.update(status="cancelled", finished=time.time())
        self.persist(job)
        return True

    def remove(self, job_id):
        """Delete a finished job and its archive (the upload stays: others may share it)."""
        job = self.items.get(job_id)
        if job is None or job["status"] not in FINISHED:
            return False
        with self.lock:
            self.items.pop(job_id, None)
        shutil.rmtree(self.root / job_id, ignore_errors=True)
        return True

    def detail(self, job_id):
        job = self.items.get(job_id)
        if job is None:
            return None
        body = {**job, "queue_position": self.position(job_id)}
        run_dir = self.root / job_id / "run"
        response = run_dir / "response.json"
        if response.exists() and job["status"] in ("ok", "error"):
            body["response"] = read(response)
        detection = run_dir / "detection/response.json"
        if detection.exists():
            result = read(detection).get("result", {})
            body["detection"] = {
                "objects": result.get("objects", []),
                "latency_ms": result.get("latency_ms"),
                "forwards": result.get("detection_forwards"),
                "grounding": result.get("grounding", "dino"),
                "image": result.get("image"),
            }
        return body

    def position(self, job_id):
        waiting = [j["id"] for j in self.ordered() if j["status"] == "queued"]
        waiting.reverse()
        return waiting.index(job_id) + 1 if job_id in waiting else 0

    def ordered(self):
        return sorted(self.items.values(), key=lambda j: j["created"], reverse=True)

    def summary(self, job):
        out = {
            k: job.get(k)
            for k in (
                "id",
                "batch",
                "profile",
                "status",
                "stage",
                "created",
                "started",
                "finished",
                "error",
                "image",
                "overrides",
            )
        }
        response = self.root / job["id"] / "run" / "response.json"
        if job["status"] == "ok" and response.exists():
            result = read(response).get("result", {})
            out["caption"] = result.get("caption")
            if result.get("result_layout") == "v4":
                kept = [o for k in ("objects", "text_regions", "traces") for o in result.get(k, [])]
                out["needs_review"] = sum(bool(o.get("needs_review")) for o in kept)
                out["needs_ocr"] = sum(bool(o.get("attributes", {}).get("needs_ocr")) for o in kept)
            statuses = {}
            for obj in all_objects(result):
                statuses[obj.get("status")] = statuses.get(obj.get("status"), 0) + 1
            out["statuses"] = statuses
            out["total_ms"] = result.get("total_ms")
            out["counts"] = {
                k: sum(o.get("status") == "confirmed" for o in result.get(k, []))
                for k in ("objects", "text_regions", "traces")
            }
            image = result.get("image") or {}
            out["size"] = [image.get("width"), image.get("height")]
        elif job["status"] == "error":
            out["message"] = job.get("message")
        return out


def create_app(engine, root, idle_unload=0):
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    from app.caption import CaptionSettings

    jobs = Jobs(engine, root, idle_unload)
    limits = CaptionSettings(_env_file=None)
    app = FastAPI(title="Caption lab", docs_url="/api/docs")
    app.state.jobs = jobs

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return {
            "default_profile": DEFAULT_PROFILE,
            "profiles": {
                name: {
                    "title": p["title"],
                    "thresholds": p["detection"]["thresholds"],
                    "max_regions": p["selection"]["max_regions"],
                    "visual": p["caption"]["visual"],
                    "seed": p["caption"].get("seed", 0),
                    "detector": p["detection"]["grounding"],
                }
                for name, p in PROFILES.items()
            },
            "groups": {
                g: {"title": GROUP_TITLES[g], "color": CATEGORY_COLORS[g], "labels": len(labels)}
                for g, labels in GROUP_LABELS.items()
            },
            "classes": {c: {"group": g, "title": CLASS_VI[c]} for c, g in CLASS_GROUP.items()},
            "fields": FIELD_VI,
            "scene_fields": list(SCENE_FIELDS),
            "detectors": {name: MODELS[name]["title"] for name in GROUNDING_MODELS},
            "stages": list(STAGES),
            "profile_stages": {name: stages_of(name) for name in PROFILES},
            "max_upload_bytes": limits.max_upload_bytes,
        }

    @app.get("/api/status")
    def status():
        device = None
        try:
            import torch

            if torch.cuda.is_available():
                device = torch.cuda.get_device_name()
        except ImportError:
            pass
        waiting = sum(j["status"] == "queued" for j in jobs.items.values())
        memory = None
        try:
            import torch

            if torch.cuda.is_initialized():  # never start a CUDA context just to ask
                free, total = torch.cuda.mem_get_info()
                memory = {"free_mb": free // 2**20, "total_mb": total // 2**20}
        except (ImportError, RuntimeError):
            pass
        return {
            **engine.status(),
            "queued": waiting,
            "device": device,
            "gpu_memory": memory,
            "idle_unload_s": jobs.idle_unload,
        }

    @app.post("/api/jobs")
    async def submit(
        image: Annotated[UploadFile, File()],
        profiles: Annotated[str, Form()] = DEFAULT_PROFILE,
        overrides: Annotated[str, Form()] = "{}",
    ):
        names = [p.strip() for p in profiles.split(",") if p.strip()]
        if not names or any(n not in PROFILES for n in names) or len(set(names)) != len(names):
            raise HTTPException(422, "profiles phải là danh sách profile hợp lệ, không lặp")
        if image.content_type not in IMAGE_TYPES:
            raise HTTPException(415, "Chỉ nhận JPEG, PNG hoặc WebP")
        data = await image.read(limits.max_upload_bytes + 1)
        if len(data) > limits.max_upload_bytes:
            raise HTTPException(413, "Ảnh vượt giới hạn dung lượng")
        try:
            parsed = json.loads(overrides)
            if not isinstance(parsed, dict):
                raise ValueError("overrides phải là object")
            created = jobs.submit(data, image.filename, names, parsed)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"jobs": [jobs.summary(j) for j in created]}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 60):
        return {"jobs": [jobs.summary(j) for j in jobs.ordered()[:limit]]}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        body = jobs.detail(job_id)
        if body is None:
            raise HTTPException(404, "Không có job này")
        return body

    @app.delete("/api/jobs/{job_id}")
    def cancel(job_id: str):
        """A queued job is cancelled; a finished one is deleted with its archive."""
        if job_id not in jobs.items:
            raise HTTPException(404, "Không có job này")
        if jobs.cancel(job_id):
            return {"cancelled": job_id}
        if jobs.remove(job_id):
            return {"deleted": job_id}
        raise HTTPException(409, "Job đang chạy, chưa xoá được")

    @app.get("/api/jobs/{job_id}/image")
    def image(job_id: str, size: str = "large"):
        job = jobs.items.get(job_id)
        if job is None or not Path(job["image"]["upload"]).is_file():
            raise HTTPException(404, "Không có ảnh nguồn")
        if size not in PREVIEW_WIDTHS:
            raise HTTPException(422, f"size phải là {' hoặc '.join(PREVIEW_WIDTHS)}")
        target = jobs.root / job_id / f"preview-{size}.jpg"
        try:
            path = preview(job["image"]["upload"], target, PREVIEW_WIDTHS[size])
        except OSError as exc:
            raise HTTPException(415, "Không đọc được ảnh") from exc
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/jobs/{job_id}/source")
    def source(job_id: str):
        job = jobs.items.get(job_id)
        if job is None or not Path(job["image"]["upload"]).is_file():
            raise HTTPException(404, "Không có ảnh nguồn")
        return FileResponse(job["image"]["upload"])

    @app.get("/api/jobs/{job_id}/file")
    def file(job_id: str, path: str):
        if job_id not in jobs.items:
            raise HTTPException(404, "Không có job này")
        base = (jobs.root / job_id / "run").resolve()
        target = (base / path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404, "Không có tệp này")
        return FileResponse(target)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    import argparse

    import uvicorn

    from app.engine import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("outputs/web"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument(
        "--idle-unload",
        type=float,
        default=600,
        help="release the models after this many idle seconds (0: keep them)",
    )
    args = parser.parse_args()
    app = create_app(Engine(args.models_root), args.output, args.idle_unload)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
