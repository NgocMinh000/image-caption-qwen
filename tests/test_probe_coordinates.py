"""The coordinate probe identifies the scale a model uses, with a pixel-reading oracle."""

import json
import math
import re

import numpy as np
import pytest
from PIL import Image

from app.storage import read
from scripts.probe_coordinates import (
    COLORS,
    INPUT_FORMATS,
    box_text,
    iou,
    make_scene,
    parse_boxes,
    probe,
    to_pixels,
)


def resize_like_processor(size, max_pixels=602112, factor=32):
    width, height = size
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    return (
        max(factor, round(width * scale / factor) * factor),
        max(factor, round(height * scale / factor) * factor),
    )


class OracleModel:
    """Finds rectangles from pixels and writes boxes in `scale`; reads only JSON 0-1000."""

    def __init__(self, scale):
        self.scale = scale

    def resized(self, image):
        return resize_like_processor(image.size)

    def ask(self, image, prompt):
        if prompt.startswith("Locate"):
            return self.locate(image)
        match = re.search(r'\{"bbox_2d": \[([^\]]+)\]\}', prompt)
        if not match:
            return "I cannot tell."
        x1, y1, x2, y2 = (float(v) for v in match.group(1).split(","))
        cx = (x1 + x2) / 2 / 1000 * image.width  # always reads numbers as 0-1000
        cy = (y1 + y2) / 2 / 1000 * image.height
        if not (0 <= cx < image.width and 0 <= cy < image.height):
            return "none"
        pixel = image.getpixel((int(cx), int(cy)))
        named = [name for name, rgb in COLORS.items() if rgb == pixel]
        return f"<think>looking</think>{named[0]}" if named else "white"

    def locate(self, image):
        width, height = image.size
        resized = self.resized(image)
        items = []
        for name, rgb in COLORS.items():
            mask = (np.asarray(image) == rgb).all(axis=-1)
            box = Image.fromarray(mask.astype(np.uint8) * 255).getbbox()
            if not box:
                continue
            if self.scale == "relative_1000":
                values = [
                    box[0] / width * 1000,
                    box[1] / height * 1000,
                    box[2] / width * 1000,
                    box[3] / height * 1000,
                ]
            elif self.scale == "resized_pixels":
                values = [
                    box[0] * resized[0] / width,
                    box[1] * resized[1] / height,
                    box[2] * resized[0] / width,
                    box[3] * resized[1] / height,
                ]
            else:
                values = list(box)
            items.append({"bbox_2d": [round(v) for v in values], "label": f"{name} rectangle"})
        return "```json\n" + json.dumps(items) + "\n```"


def test_scene_rectangles_are_exact_and_separate():
    image, shapes = make_scene((800, 500), seed=3)
    assert len({s["color"] for s in shapes}) == len(shapes) == 4
    for shape in shapes:
        x1, y1, x2, y2 = shape["box"]
        assert image.getpixel((x1, y1)) == COLORS[shape["color"]]
        assert image.getpixel((x2 - 1, y2 - 1)) == COLORS[shape["color"]]
        assert image.getpixel((x2, y2)) != COLORS[shape["color"]]
    boxes = [s["box"] for s in shapes]
    assert all(iou(a, b) == 0 for i, a in enumerate(boxes) for b in boxes[i + 1 :])


def test_round_trip_between_notations():
    box, original, resized = [100, 50, 300, 250], (1000, 500), (640, 320)
    rel = json.loads(box_text(box, "json_relative_1000", original, resized))["bbox_2d"]
    assert rel == [100, 100, 300, 500]
    assert to_pixels(rel, "relative_1000", original, resized) == box
    px = json.loads(box_text(box, "json_resized_pixels", original, resized))["bbox_2d"]
    assert to_pixels(px, "resized_pixels", original, resized) == pytest.approx(box)
    assert box_text(box, "box_tokens_1000", original, resized) == (
        "<|box_start|>(100,100),(300,500)<|box_end|>"
    )
    assert "percent" in box_text(box, "percent", original, resized)


def test_parser_tolerates_fence_reasoning_and_truncation():
    text = (
        "<think>hmm {not json}</think>```json\n"
        '[{"bbox_2d": [1, 2, 3, 4], "label": "red rectangle"},\n'
        ' {"bbox_2d": [5, 6, 7, 8], "label": "blue'
    )
    assert parse_boxes(text) == [{"bbox_2d": [1.0, 2.0, 3.0, 4.0], "label": "red rectangle"}]


@pytest.mark.parametrize("scale", ["relative_1000", "resized_pixels", "original_pixels"])
def test_probe_identifies_the_scale_the_model_uses(tmp_path, scale):
    summary, _ = probe(OracleModel(scale), tmp_path / scale, scenes=6, seed=11)
    assert summary["output_verdict"] == scale
    assert summary["output_scale"][scale]["mean_iou"] > 0.95


def test_probe_measures_which_input_notation_is_understood(tmp_path):
    summary, _ = probe(OracleModel("relative_1000"), tmp_path / "run", scenes=3, seed=5)
    formats = summary["input_formats"]
    assert set(formats) == set(INPUT_FORMATS)
    assert formats["json_relative_1000"]["accuracy"] == 1.0
    assert formats["percent"]["accuracy"] == 0.0
    assert formats["box_tokens_1000"]["accuracy"] == 0.0  # oracle only reads JSON
    assert formats["json_original_pixels"]["accuracy"] < 1.0
    records = read(tmp_path / "run/records.json")
    assert len(records["synthetic"]["input"]) == 3 * 4 * len(INPUT_FORMATS)
    assert (tmp_path / "run/scene-0.png").is_file()


def test_real_images_get_range_checks_and_overlays(tmp_path):
    photo, _ = make_scene((1200, 900), seed=2)
    path = tmp_path / "photo.png"
    photo.save(path)
    _, real = probe(
        OracleModel("relative_1000"),
        tmp_path / "run",
        scenes=1,
        images=[path],
        categories=["red rectangle"],
    )
    checks = real[0]["checks"]
    assert checks["fits_0_1000"] is True
    for name in real[0]["overlays"].values():
        assert (tmp_path / "run" / name).is_file()
