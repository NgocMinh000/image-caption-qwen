"""Image sizes on Qwen's grid, and crop boxes with context.

At the overview's token budget one visual token covers well over 100 px of a 12 MP
photo, so a small object has almost no tokens of its own. A crop taken from the source
image and encoded at its own resolution gives it up to `crop_max_tokens` (MLLMs
locate small subjects but fail to perceive them; cropping fixes the perception, Zhang
et al., ICLR 2025).
"""

import math

FACTOR = 32  # Qwen3.5: 16 px patches merged 2x2 -> one token per 32x32 px


def fit(width, height, min_pixels, max_pixels, factor=FACTOR):
    """Qwen's smart_resize: multiples of `factor`, pixel count within the bounds."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar


def expand(box, size, padding, minimum=24):
    """Integer crop box with `padding` of the box size as context on every side."""
    width, height = size
    x1, y1, x2, y2 = box
    pad_x = max((x2 - x1) * padding, (minimum - (x2 - x1)) / 2, 0)
    pad_y = max((y2 - y1) * padding, (minimum - (y2 - y1)) / 2, 0)
    return [
        max(0, math.floor(x1 - pad_x)),
        max(0, math.floor(y1 - pad_y)),
        min(width, math.ceil(x2 + pad_x)),
        min(height, math.ceil(y2 + pad_y)),
    ]
