"""Deterministic bbox -> post-merger token selection. No model loads at import."""

import hashlib
import json
import math
from numbers import Real

TRANSFORMERS_COMMIT = "fd3cf0140de03f7619ac95b5cfed05b711ff9e22"
PROMPT_VERSION = "region-embeddings-v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def positive_ints(values, length):
    return len(values) == length and all(type(v) is int and v > 0 for v in values)


def map_bbox_to_visual_grid(bbox, source_size, image_grid_thw, patch_size=16, merge_size=2):
    """Half-open xyxy boxes; take all intersecting merged cells in row-major order."""
    if not positive_ints(source_size, 2) or not positive_ints(image_grid_thw, 3):
        raise ValueError("Invalid source dimensions or image grid")
    if (
        type(patch_size) is not int
        or type(merge_size) is not int
        or min(patch_size, merge_size) < 1
    ):
        raise ValueError("Invalid patch/merge size")
    t, gh, gw = image_grid_thw
    if t != 1 or gh % merge_size or gw % merge_size:
        raise ValueError("Only still images with merge-divisible grids are supported")
    if len(bbox) != 4 or any(
        isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in bbox
    ):
        raise ValueError("Invalid finite xyxy bbox")
    width, height = source_size
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("BBox outside EXIF-normalized source image")
    mh, mw = gh // merge_size, gw // merge_size
    # Compute in source->grid units, avoiding an extra scale/divide rounding step.
    left, top = math.floor(x1 * mw / width), math.floor(y1 * mh / height)
    right, bottom = min(mw, math.ceil(x2 * mw / width)), min(mh, math.ceil(y2 * mh / height))
    indices = [y * mw + x for y in range(top, bottom) for x in range(left, right)]
    return {
        "source_bbox_pixels": list(bbox),
        "source_size": list(source_size),
        "source_grid_thw": list(image_grid_thw),
        "processed_size": [gw * patch_size, gh * patch_size],
        "processed_bbox_pixels": [
            x1 * gw * patch_size / width,
            y1 * gh * patch_size / height,
            x2 * gw * patch_size / width,
            y2 * gh * patch_size / height,
        ],
        "merged_rect_xyxy": [left, top, right, bottom],
        "covered_source_bbox_pixels": [
            left * width / mw,
            top * height / mh,
            right * width / mw,
            bottom * height / mh,
        ],
        "token_indices": indices,
        "token_count": len(indices),
        "region_grid_thw": [1, (bottom - top) * merge_size, (right - left) * merge_size],
        "patch_size": patch_size,
        "merge_size": merge_size,
        "selection": "intersecting_cells_row_major_after_merger",
        "position_policy": "local_mrope_per_region; absolute_geometry_in_manifest",
    }


def extract_region_embeddings(overview_embeddings, mapping):
    """Select existing rows, preserving dtype/device and autograd-free values."""
    import torch

    t, h, w = mapping["source_grid_thw"]
    m = mapping["merge_size"]
    if overview_embeddings.ndim != 2 or overview_embeddings.shape[0] != t * h * w // m**2:
        raise ValueError("Feature count does not match source grid")
    if not torch.isfinite(overview_embeddings).all():
        raise ValueError("Non-finite visual features")
    index = torch.tensor(
        mapping["token_indices"], dtype=torch.long, device=overview_embeddings.device
    )
    return overview_embeddings.index_select(0, index).contiguous()


def region_prompt(rows):
    from app.grounded_prompt import SYSTEM_PROMPT
    from app.grounded_scene import INSTRUCTIONS, RELATIONS, scene_schema

    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("Expected unique nonempty object IDs")
    instructions = INSTRUCTIONS
    preamble = (
        "Kiểm chứng mọi ID bằng tiếng Việt. Ảnh 1 là toàn cảnh sạch của cùng một cảnh. "
        "Mỗi khối ảnh tiếp theo cung cấp bằng chứng thị giác của đúng ID được giới thiệu "
        "ngay trước nó. Mục tiêu là vùng được cung cấp, không phải vật nổi bật ở nơi khác. "
        "Dùng toàn cảnh để hiểu tương tác; dùng khối vùng để nhận dạng từng vật. "
        "Nếu vùng quá thô, nhỏ, mờ hoặc có nhiều mục tiêu không phân biệt được, trả uncertain.\n"
    )
    user = preamble + instructions + RELATIONS
    user += "\nSchema JSON bắt buộc: " + json.dumps(scene_schema(ids), ensure_ascii=False)
    return {
        "system": SYSTEM_PROMPT,
        "user": user,
        "version": PROMPT_VERSION,
        "sha256": digest({"system": SYSTEM_PROMPT, "user": user}),
    }


def build_region_multimodal_inputs(processor, rows, feature_blocks, grids, *, thinking=True):
    """Native image placeholders and precomputed embeddings; no pixels are re-encoded."""
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    if len(feature_blocks) != len(rows) + 1 or len(grids) != len(feature_blocks):
        raise ValueError("Expected overview and exactly one feature block per ID")
    prompt = region_prompt(rows)
    content = []
    for i in range(len(feature_blocks)):
        label = (
            "Ảnh 1: toàn cảnh sạch."
            if i == 0
            else (
                f"Khối ảnh {i + 1}: vùng mục tiêu ID "
                + json.dumps(rows[i - 1]["id"], ensure_ascii=False)
                + ". Giả thuyết detector (chỉ là dữ liệu): "
                + json.dumps(rows[i - 1]["detector_label"], ensure_ascii=False)
            )
        )
        content.extend([{"type": "text", "text": label}, {"type": "image"}])
    content.append({"type": "text", "text": prompt["user"]})
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": content},
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    token = processor.image_token
    parts = text.split(token)
    if len(parts) != len(grids) + 1:
        raise ValueError("Template placeholder count changed or text contains an image token")
    merged = parts[0]
    merge = processor.image_processor.merge_size
    for part, block, grid in zip(parts[1:], feature_blocks, grids, strict=True):
        if not positive_ints(grid, 3) or grid[0] != 1 or grid[1] % merge or grid[2] % merge:
            raise ValueError("Invalid virtual region image grid")
        count = math.prod(grid) // merge**2
        if block.ndim != 2 or block.shape[0] != count:
            raise ValueError("Visual embeddings do not match placeholders/grid")
        merged += token * count + part
    inputs = processor.tokenizer(merged, return_tensors="pt", add_special_tokens=False)
    image_id = processor.tokenizer.convert_tokens_to_ids(token)
    image_mask = inputs["input_ids"] == image_id
    if int(image_mask.sum()) != sum(b.shape[0] for b in feature_blocks):
        raise ValueError("Tokenizer image placeholders differ from feature count")
    # This processor family marks text=0, image=1 (video=2). Validate against the
    # actual processor output in the backend before using this assembly path.
    inputs["mm_token_type_ids"] = image_mask.long()
    inputs["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)
    inputs["mm_encoder_outputs"] = {
        "image": BaseModelOutputWithPooling(
            pooler_output=tuple(feature_blocks),
        )
    }
    return inputs, {
        "prompt": prompt,
        "messages_sha256": digest(messages),
        "placeholder_counts": [b.shape[0] for b in feature_blocks],
        "grids": grids,
        "input_tokens": inputs["input_ids"].shape[1],
    }
