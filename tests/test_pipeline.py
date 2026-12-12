"""Exercise the image entry point with model substitutes and real image geometry."""

import uuid

import pytest
from PIL import Image

from app.detection import plan_forwards
from app.pipeline import run_image
from app.profiles import PROFILES
from app.storage import read
from tests.tests_support import person_backend

FORWARDS = len(plan_forwards(PROFILES["v4"]["detection"]))


class Detector:
    events = []
    fail = False

    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        self.events.append("load-detectors")

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        if self.fail:
            raise ValueError("detector failed")
        on_forward("completed")
        if group != "person":
            return {"boxes": [], "scores": [], "text_labels": []}
        return {"boxes": [[0, 0, 32, 32]], "scores": [0.9], "text_labels": ["person"]}

    def close(self):
        self.events.append("close-detectors")


def caption_loader(path):
    Detector.events.append("load-caption")
    return person_backend()


@pytest.fixture
def image(tmp_path):
    Detector.events = []
    Detector.fail = False
    path = tmp_path / "source.png"
    Image.new("RGB", (96, 64), "white").save(path)
    return path


def test_qwen_loads_first_detectors_close_and_frozen_detection_is_reused(image, tmp_path):
    first = tmp_path / str(uuid.uuid4())
    result = run_image(
        image,
        tmp_path,
        first,
        detector_factory=Detector,
        caption_loader=caption_loader,
    )
    # v4: the scene gate decides what detection asks, so Qwen is loaded first.
    assert Detector.events == ["load-caption", "load-detectors", "close-detectors"]
    assert result["detection_forwards"] == FORWARDS
    assert result["objects"][0]["bbox"] == [0, 0, 32, 32]
    assert result["objects"][0]["status"] == "confirmed"
    assert result["caption"] == "Một người đứng."
    assert len(read(first / "detection/response.json")["result"]["forward_ledger"]) == FORWARDS
    Detector.events = []
    second = tmp_path / str(uuid.uuid4())
    reused = run_image(
        image,
        tmp_path,
        second,
        detection_path=first / "detection/response.json",
        caption_loader=caption_loader,
    )
    assert reused["detection_forwards"] == 0
    assert Detector.events == ["load-caption"]


def test_a_detection_failure_closes_the_detectors_and_is_archived(image, tmp_path):
    Detector.fail = True
    output = tmp_path / str(uuid.uuid4())
    with pytest.raises(ValueError):
        run_image(
            image,
            tmp_path,
            output,
            detector_factory=Detector,
            caption_loader=caption_loader,
        )
    assert Detector.events == ["load-caption", "load-detectors", "close-detectors"]
    assert read(output / "manifest.json")["status"] == "error"
    assert read(output / "response.json")["status"] == "error"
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
            caption_loader=caption_loader,
        )


def test_owl_adapter_uses_pinned_processor_api_and_original_image_coordinates(image, tmp_path):
    from types import SimpleNamespace

    import torch
    from transformers import BatchFeature, Owlv2ImageProcessor, Owlv2Processor

    from app.detection import DetectionBackend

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
    thresholds = PROFILES["v4"]["detection"]["thresholds"]
    result = backend.detect("owlv2", Image.open(image), "person", thresholds, events.append)
    assert events == ["started", "completed"]
    assert result["text_labels"] == ["person"]
    assert result["boxes"][0] == pytest.approx([38.4, 38.4, 57.6, 57.6])
