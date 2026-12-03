"""Exercise the image entry point with model substitutes and real image geometry."""

import uuid

import pytest
from PIL import Image

from app.pipeline import run_image
from app.storage import read


class Detector:
    events = []
    fail = False
    empty = False

    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        self.events.append("load-detectors")

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        if self.fail:
            raise ValueError("detector failed")
        on_forward("completed")
        if group != "person" or self.empty:
            return {"boxes": [], "scores": [], "text_labels": []}
        return {"boxes": [[0, 0, 32, 32]], "scores": [0.9], "text_labels": ["person"]}

    def close(self):
        self.events.append("close-detectors")


class Caption:
    manifest = {"checkpoint": {"repo_id": "test-fixture"}}

    def verify_native_parity(self, image):
        Detector.events.append("parity")
        return {"fixture": True}

    def caption(self, image, rows, attempt):
        Detector.events.append("caption")
        return {
            "caption": "Người.",
            "relations": [],
            "objects": [
                {
                    "id": row["id"],
                    "name_vi": "Người",
                    "description_vi": "Người.",
                    "status": "confirmed",
                    "duplicate_of": None,
                }
                for row in rows
            ],
        }


@pytest.fixture
def image(tmp_path):
    Detector.events = []
    Detector.fail = Detector.empty = False
    path = tmp_path / "source.png"
    Image.new("RGB", (96, 64), "white").save(path)
    return path


def test_image_entry_point_unloads_before_caption_and_reuses_frozen_detection(image, tmp_path):
    first = tmp_path / str(uuid.uuid4())
    result = run_image(
        image,
        tmp_path,
        first,
        detector_factory=Detector,
        caption_loader=lambda path: Caption(),
        profile="v1",
    )
    assert Detector.events == ["load-detectors", "close-detectors", "parity", "caption"]
    assert result["detection_forwards"] == 12
    assert result["objects"][0]["bbox_2d"] == [0, 0, 32, 32]
    assert len(read(first / "detection/response.json")["result"]["forward_ledger"]) == 12
    Detector.events = []
    second = tmp_path / str(uuid.uuid4())
    reused = run_image(
        image,
        tmp_path,
        second,
        detection_path=first / "detection/response.json",
        caption_loader=lambda path: Caption(),
        profile="v1",
    )
    assert reused["detection_forwards"] == 0
    assert Detector.events == ["parity", "caption"]


@pytest.mark.parametrize("mode", ["failed", "empty"])
def test_detection_failure_and_empty_results_never_load_qwen(image, tmp_path, mode):
    Detector.fail, Detector.empty = mode == "failed", mode == "empty"
    output = tmp_path / str(uuid.uuid4())

    def forbidden(path):
        pytest.fail("Qwen should not load")

    with pytest.raises(ValueError):
        run_image(
            image,
            tmp_path,
            output,
            detector_factory=Detector,
            caption_loader=forbidden,
            profile="v1",
        )
    assert Detector.events == ["load-detectors", "close-detectors"]
    assert read(output / "manifest.json")["status"] == "error"
    assert read(output / "response.json")["status"] == "error"
    if mode == "failed":
        assert (
            read(output / "detection/response.json")["result"]["forward_ledger"][0]["status"]
            == "started"
        )


def test_output_cannot_be_overwritten_and_different_image_cannot_reuse_detection(image, tmp_path):
    first = tmp_path / str(uuid.uuid4())
    run_image(image, tmp_path, first, detector_factory=Detector, detect_only=True)
    with pytest.raises(FileExistsError):
        run_image(image, tmp_path, first, detector_factory=Detector)
    Image.new("RGB", (96, 64), "black").save(image)
    with pytest.raises(ValueError, match="does not match"):
        run_image(
            image,
            tmp_path,
            tmp_path / str(uuid.uuid4()),
            detection_path=first / "detection/response.json",
        )


def test_owl_adapter_uses_pinned_processor_api_and_original_image_coordinates(image, tmp_path):
    from types import SimpleNamespace

    import torch
    from transformers import BatchFeature, Owlv2ImageProcessor, Owlv2Processor

    from app.detection import DetectionBackend
    from app.pipeline import DEFAULT_THRESHOLDS

    class Processor:
        image_processor = Owlv2ImageProcessor()
        post_process_grounded_object_detection = (
            Owlv2Processor.post_process_grounded_object_detection
        )

        def __call__(self, **kwargs):
            assert kwargs["text"] == [["person"]]
            return BatchFeature({"pixel_values": torch.zeros((1, 3, 16, 16))})

    backend = DetectionBackend(tmp_path, device="cpu")
    backend.processor = Processor()
    backend.owl = lambda **kwargs: SimpleNamespace(
        logits=torch.tensor([[[5.0]]]),
        pred_boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
    )
    events = []
    result = backend.detect("owlv2", Image.open(image), "person", DEFAULT_THRESHOLDS, events.append)
    assert events == ["started", "completed"]
    assert result["text_labels"] == ["person"]
    assert result["boxes"][0] == pytest.approx([38.4, 38.4, 57.6, 57.6])
