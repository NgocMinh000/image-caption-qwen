"""G3: the scene gate asks every scene field once and only applicable ones."""

from PIL import Image

from app import scene_gate
from tests.tests_support import EnumBackend


def picture():
    return Image.new("RGB", (64, 64))


def answering(values):
    return EnumBackend(lambda prompt, field, allowed: values.get(field))


def test_a_cctv_street_image_is_never_asked_about_disturbance():
    backend = answering(
        {"image_type": "cctv", "indoor_outdoor": "outdoor", "place": "street", "infrared": "no"}
    )
    scene, details = scene_gate.gate(backend, picture(), {})
    assert scene["image_type"] == "cctv" and scene["place_vi"] == "đường phố"
    assert scene["scene_disturbed"] is None
    assert "scene_disturbed" not in backend.calls[0][2]
    assert scene["lighting"] == "unknown"  # the script gave none
    assert details["confidence"]["image_type"] == 0.9
    assert len(backend.calls) == 1  # one call for the whole gate


def test_a_close_up_indoor_photo_is_asked_about_disturbance():
    backend = answering(
        {"image_type": "close_up", "indoor_outdoor": "indoor", "scene_disturbed": "yes"}
    )
    scene, _ = scene_gate.gate(backend, picture(), {})
    assert scene["scene_disturbed"] == "yes"
    assert list(backend.calls[0][2])[-1] == "scene_disturbed"


def test_the_question_lists_every_field_with_its_options():
    text = scene_gate.question()
    for field in ("image_type", "infrared", "scene_disturbed", "image_quality"):
        assert field in text
    assert "night_lit" in text and "unknown" in text
