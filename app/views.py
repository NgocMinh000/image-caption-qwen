"""The pictures every Qwen question shows: the overview with red boxes and a crop.

At the overview's token budget one visual token covers well over 100 px of a 12 MP
photo, so a small object gets its own crop at up to `crop_max_tokens` (app/crops.py).
"""

from PIL import Image, ImageDraw

from app import crops

RED, GREEN = (255, 32, 32), (0, 200, 83)


def sized(image, max_tokens, min_tokens=1):
    """`image` resized to a Qwen grid of at most `max_tokens` visual tokens."""
    size = crops.fit(*image.size, min_tokens * crops.FACTOR**2, max_tokens * crops.FACTOR**2)
    return image.resize(size, Image.BICUBIC)


def draw_boxes(image, boxes, scale=(1.0, 1.0), offset=(0, 0)):
    """A copy of `image` with each (box, colour) outlined; boxes in source pixels."""
    marked = image.copy()
    pen = ImageDraw.Draw(marked)
    width = max(2, round(min(marked.size) / 160))
    for box, colour in boxes:
        x1, y1, x2, y2 = (
            (box[0] - offset[0]) * scale[0],
            (box[1] - offset[1]) * scale[1],
            (box[2] - offset[0]) * scale[0],
            (box[3] - offset[1]) * scale[1],
        )
        pen.rectangle([x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)], outline=colour, width=width)
    return marked


class Views:
    """The pictures each question shows, built from one source image."""

    def __init__(self, image, config):
        self.image, self.config = image, config
        self.context = sized(image, config["context_tokens"])
        self.scene = sized(image, config["caption_tokens"])

    def overview(self, boxes, picture=None):
        picture = self.context if picture is None else picture
        scale = (picture.width / self.image.width, picture.height / self.image.height)
        return draw_boxes(picture, boxes, scale)

    def crop(self, boxes, padding=None):
        """The area around every box, enlarged to its own grid, boxes outlined."""
        config = self.config
        union = [
            min(b[0] for b, _ in boxes),
            min(b[1] for b, _ in boxes),
            max(b[2] for b, _ in boxes),
            max(b[3] for b, _ in boxes),
        ]
        area = crops.expand(
            union, self.image.size, config["crop_padding"] if padding is None else padding
        )
        piece = self.image.crop(area)
        size = crops.fit(
            *piece.size,
            config["crop_min_tokens"] * crops.FACTOR**2,
            config["crop_max_tokens"] * crops.FACTOR**2,
        )
        piece = piece.resize(size, Image.BICUBIC)
        scale = (size[0] / max(1, area[2] - area[0]), size[1] / max(1, area[3] - area[1]))
        return draw_boxes(piece, boxes, scale, offset=area[:2]), area
