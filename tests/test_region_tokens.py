import io
import math

import pytest
from PIL import Image

from app.caption import CaptionSettings, prepare_image
from app.grounded_scene_images import decode
from app.region_tokens import map_bbox_to_visual_grid


@pytest.mark.parametrize(
    "box,rect,indices",
    [
        ([0, 0, 960, 640], [0, 0, 6, 4], list(range(24))),
        ([160, 160, 480, 480], [1, 1, 3, 3], [7, 8, 13, 14]),
        ([959.8, 639.7, 960, 640], [5, 3, 6, 4], [23]),
        ([0, 0, 0.1, 0.1], [0, 0, 1, 1], [0]),
        ([159.9, 159.9, 160.1, 160.1], [0, 0, 2, 2], [0, 1, 6, 7]),
    ],
)
def test_bbox_grid(box, rect, indices):
    mapping = map_bbox_to_visual_grid(box, (960, 640), [1, 8, 12])
    assert mapping["merged_rect_xyxy"] == rect
    assert mapping["token_indices"] == indices
    assert mapping["token_count"] == len(indices)
    assert math.prod(mapping["region_grid_thw"]) // 4 == len(indices)


@pytest.mark.parametrize(
    "box",
    [
        [-1, 0, 4, 4],
        [0, 0, 961, 1],
        [0, 0, 0, 0],
        [4, 4, 1, 1],
        [True, 0, 1, 1],
        [0, 0, float("nan"), 1],
        [0, 0, float("inf"), 1],
    ],
)
def test_invalid_bbox_fails(box):
    with pytest.raises(ValueError):
        map_bbox_to_visual_grid(box, (960, 640), [1, 8, 12])


def test_exif_coordinates_are_normalized_before_mapping():
    image = Image.new("RGB", (96, 64), "white")
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    url, metadata = prepare_image(buffer.getvalue(), CaptionSettings(_env_file=None))
    normalized = decode(url)
    assert normalized.size == (64, 96)
    mapping = map_bbox_to_visual_grid([32, 48, 64, 96], normalized.size, [1, 12, 8])
    assert mapping["merged_rect_xyxy"] == [2, 3, 4, 6]
    assert metadata["width"] == 64 and metadata["height"] == 96


@pytest.mark.parametrize("grid", [[2, 8, 12], [1, 7, 12], [1, 8, 11], [1, 0, 2]])
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        map_bbox_to_visual_grid([0, 0, 1, 1], (960, 640), grid)
