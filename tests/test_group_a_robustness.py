"""Crowded scenes, large photos and generation loops."""

import io
import uuid

import pytest
from PIL import Image

from app.caption import CaptionSettings, prepare_image
from app.profiles import PROFILES
from app.selection import merge_objects, select_regions
from app.storage import read
from tests.tests_support import person_backend


def obj(identifier, label, box, score):
    return {"id": identifier, "label": label, "bbox_2d": box, "score": score}


# --- region selection -------------------------------------------------------------


def test_selection_drops_same_label_overlaps_keeps_best_and_original_order():
    objects = [
        obj("a", "person", [0, 0, 10, 10], 0.6),
        obj("b", "person", [0, 0, 10, 11], 0.9),  # same person, higher score
        obj("c", "cell phone", [20, 20, 30, 30], 0.7),
        obj("d", "phone", [20, 20, 30, 30], 0.8),  # alias -> same concept
        obj("e", "bag", [0, 0, 10, 10], 0.5),  # different label, kept
    ]
    selected, skipped = select_regions(objects)
    assert [o["id"] for o in selected] == ["b", "d", "e"]
    assert {(s["id"], s["kept_id"]) for s in skipped} == {("a", "b"), ("c", "d")}


def test_selection_caps_at_31_by_score():
    objects = [obj(f"p{i:02d}", "person", [i * 20, 0, i * 20 + 10, 10], i / 100) for i in range(40)]
    selected, skipped = select_regions(objects)
    assert len(selected) == 31
    assert {o["id"] for o in selected} == {f"p{i:02d}" for i in range(9, 40)}
    assert all(s["reason"] == "region_limit" for s in skipped) and len(skipped) == 9
    merged = merge_objects(objects, [{"id": "p39", "status": "confirmed"}], skipped)
    assert len(merged) == 40
    assert merged[0]["status"] == "not_captioned"
    assert merged[0]["not_captioned"]["reason"] == "region_limit"


class CrowdDetector:
    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        on_forward("completed")
        if group != "person" or source != "dino":
            return {"boxes": [], "scores": [], "text_labels": []}
        boxes = [[i * 24, 0, i * 24 + 22, 100] for i in range(40)]
        return {
            "boxes": boxes,
            "scores": [0.5 + i / 100 for i in range(40)],
            "text_labels": ["person"] * 40,
        }


def test_crowded_scene_is_captioned_with_skipped_ids_recorded(tmp_path):
    path = tmp_path / "crowd.png"
    Image.new("RGB", (960, 200), "white").save(path)
    backend = person_backend()
    result = run_image_with(path, tmp_path, backend)
    cap = PROFILES["v3"]["selection"]["max_people"]
    assert len(result["objects"]) == cap
    statuses = [o["status"] for o in result["candidates"]]
    assert statuses == ["not_captioned"] * (40 - cap)
    assert all("category" not in o for o in result["candidates"])
    assert result["groups"]["person"] == [o["id"] for o in result["objects"]]
    reasons = {s["reason"] for s in result["region_selection"]["skipped"]}
    assert reasons == {"region_limit"}


def run_image_with(path, root, backend):
    from app.pipeline import run_image

    return run_image(
        path,
        root,
        root / str(uuid.uuid4()),
        detector_factory=CrowdDetector,
        caption_loader=lambda _: backend,
    )


# --- large photos -------------------------------------------------------------------


def test_default_limits_accept_48_megapixel_photo_headers():
    settings = CaptionSettings(_env_file=None)
    assert settings.max_source_pixels >= 8000 * 6000
    assert settings.max_upload_bytes >= 30 * 1024 * 1024
    buffer = io.BytesIO()
    Image.new("RGB", (30, 20), "white").save(buffer, "JPEG")
    assert prepare_image(buffer.getvalue(), settings)[1]["width"] == 30


# --- generation loops --------------------------------------------------------------


def test_a_looping_answer_stops_generation():
    torch = pytest.importorskip("torch")
    from app.qwen_backend import answer_limit, repeating_tail

    assert repeating_tail([5, 6, 7] * 40)
    assert not repeating_tail(list(range(200)))
    stop = answer_limit(1, 500, check_every=8)
    assert not stop(torch.tensor([[1] + list(range(10, 106))]), None)
    assert stop(torch.tensor([[1] + [7, 8, 6] * 32]), None) and stop.reason == "final_repetition"
    budget = answer_limit(1, 4)
    assert budget(torch.tensor([[1, 2, 3, 4, 5]]), None) and budget.reason == "final_budget"


def test_pipeline_archive_records_selection(tmp_path):
    path = tmp_path / "crowd.png"
    Image.new("RGB", (960, 200), "white").save(path)
    run_image_with(path, tmp_path, person_backend())
    (frozen,) = tmp_path.glob("*/caption/*/frozen-source.json")
    assert len(read(frozen)["skipped"]) == 40 - PROFILES["v3"]["selection"]["max_people"]


def test_sixteen_bit_grayscale_keeps_its_tones():
    np = pytest.importorskip("numpy")
    from app.grounded_scene_images import decode

    gradient = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (16, 1))
    buffer = io.BytesIO()
    Image.fromarray(gradient).save(buffer, "PNG")
    url, metadata = prepare_image(buffer.getvalue(), CaptionSettings(_env_file=None))
    row = np.asarray(decode(url))[0, :, 0]
    assert row[0] == 0 and row[-1] == 255
    assert len(set(row.tolist())) == 64  # PIL's plain convert() left only 0 and 255
    assert "16bit-scaled-to-8bit" in metadata["normalization"]
