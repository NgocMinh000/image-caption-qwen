"""The web lab: previews, history deletion, freeing the GPU on errors and when idle."""

import io
import time

from fastapi.testclient import TestClient
from PIL import Image

from app.engine import Engine
from app.web import create_app
from tests.test_v4 import SceneDetector, street_backend
from tests.tests_support import wait


def png(size=(640, 400)):
    data = io.BytesIO()
    Image.new("RGB", size, "gray").save(data, "PNG")
    return data.getvalue()


def post(client, name="street.png", data=None):
    reply = client.post(
        "/api/jobs",
        files={"image": (name, data or png(), "image/png")},
        data={"profiles": "v4"},
    )
    assert reply.status_code == 200, reply.text
    return reply.json()["jobs"][0]["id"]


class Releasing(Engine):
    released = 0

    def release(self):
        type(self).released += 1
        super().release()


def lab(tmp_path, loader=None, idle_unload=0):
    Releasing.released = 0
    engine = Releasing(
        tmp_path / "models",
        detector_factory=SceneDetector,
        caption_loader=loader or (lambda path: street_backend()),
    )
    return TestClient(create_app(engine, tmp_path / "web", idle_unload)), engine


def test_previews_counts_and_deleting_a_job(tmp_path):
    client, _ = lab(tmp_path)
    job_id = post(client, data=png((2400, 1200)))
    assert wait(client, job_id)["status"] == "ok"
    summary = client.get("/api/jobs").json()["jobs"][0]
    assert summary["size"] == [2400, 1200]
    assert summary["counts"]["objects"] >= 1 and "text_regions" in summary["counts"]
    for size, width in (("thumb", 360), ("large", 1800)):
        reply = client.get(f"/api/jobs/{job_id}/image", params={"size": size})
        assert reply.status_code == 200 and reply.headers["content-type"] == "image/jpeg"
        assert Image.open(io.BytesIO(reply.content)).size == (width, width // 2)
    assert client.get(f"/api/jobs/{job_id}/image", params={"size": "huge"}).status_code == 422
    assert client.delete(f"/api/jobs/{job_id}").json() == {"deleted": job_id}
    assert not (tmp_path / "web" / job_id).exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert client.get("/api/jobs").json()["jobs"] == []
    assert client.delete(f"/api/jobs/{job_id}").status_code == 404


def test_an_out_of_memory_error_releases_the_models(tmp_path):
    def broken(path):
        raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")

    client, _ = lab(tmp_path, loader=broken)
    body = wait(client, post(client))
    assert body["status"] == "error" and body["message"].startswith("GPU hết bộ nhớ")
    assert Releasing.released == 1
    summary = client.get("/api/jobs").json()["jobs"][0]
    assert summary["message"].startswith("GPU hết bộ nhớ")


def test_idle_models_are_released(tmp_path):
    client, engine = lab(tmp_path, idle_unload=0.05)
    assert wait(client, post(client))["status"] == "ok"
    idle = {"detectors_loaded": False, "caption_loaded": False, "busy": False}
    for _ in range(100):
        if engine.status() == idle:
            break
        time.sleep(0.02)
    assert engine.status() == idle
    assert Releasing.released >= 1
    status = client.get("/api/status").json()
    assert status["idle_unload_s"] == 0.05


def test_the_page_is_served(tmp_path):
    client, _ = lab(tmp_path)
    page = client.get("/").text
    assert 'id="boxes"' in page and 'id="json"' in page and 'id="jobs"' in page
    assert client.get("/static/app.js").status_code == 200
