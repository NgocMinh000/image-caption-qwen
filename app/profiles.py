"""Named pipeline configurations, so experiments compare whole setups, not loose flags.

Both profiles detect and report objects in the same six groups of
app/grounding_catalog.py; they differ in how they find and verify them.

v2 (default)
  Detection: Grounding DINO gets short prompts (at most `dino_chunk` labels each, the
  form its authors recommend) instead of one sentence of 30-80 labels; OWLv2 scores
  every label of the six groups in one forward, since it rates each label on its own.
  Thresholds 0.30 / 0.25 / 0.16 come from the earlier vision-lab sweeps (0.5 / 0.4 /
  0.4 cut recall). Each detector's own duplicates are removed (NMS within a concept
  family) before the two are fused, and fused boxes average their coordinates.
  Selection: at most 12 regions, at most 3 per label family; boxes under 20 px or
  0.05% of the image are left out (`too_small`); ranking weighs score by sqrt(relative
  area), people x2 and worn clothing x0.5; a box with IoU >= 0.5, or 80% inside
  another box of its family, is a duplicate.
  Caption: every region is cropped from the source image with context and encoded
  again at its own resolution (up to `crop_max_tokens`), so small objects get real
  detail; each region's position goes into the prompt. Regions are named R1..Rn in
  image order and mapped back to archive IDs; Chinese/Japanese/Korean tokens are
  blocked during generation. Detector hints are given in Vietnamese; the model picks
  each region's group, and objects outside the six groups are rejected while a
  different group moves the object and marks it corrected. Qwen3.5-2B runs non-thinking
  with the sampling its model card recommends, seeded. The caption may describe the
  whole scene; an image without detections still gets a caption.

v1
  The original region-token method: long group prompts, thresholds 0.5 / 0.4 / 0.4,
  region blocks selected from the overview's own visual tokens, thinking, greedy.
  Kept as the comparison point.
"""

import copy

PROFILES = {
    "v2": {
        "title": "v2 · crop vùng",
        "detection": {
            "dino_chunk": 12,
            "owl_single_forward": True,
            "nms_iou": 0.5,
            "fusion": "weighted",
            "fusion_iou": 0.55,
            "thresholds": {"threshold": 0.30, "text_threshold": 0.25, "owl_threshold": 0.16},
        },
        "selection": {
            "max_regions": 12,
            "min_side": 20,
            "min_area": 0.0005,
            "rank_by_area": True,
            "contain_threshold": 0.8,
            "dedup_iou": 0.5,
            "max_per_label": 3,
            "person_weight": 2.0,
            "apparel_weight": 0.5,
        },
        "caption": {
            "visual": "crops",
            "thinking": False,
            "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            "seed": 0,
            "max_new_tokens": 3072,
            "crop_padding": 0.15,
            "crop_min_tokens": 64,
            "crop_max_tokens": 256,
            "scope": "scene",
            "block_cjk": True,
        },
    },
    "v1": {
        "title": "v1 · region token",
        "detection": {
            "dino_chunk": None,
            "owl_single_forward": False,
            "nms_iou": None,
            "fusion": "first",
            "fusion_iou": 0.6,
            "thresholds": {"threshold": 0.5, "text_threshold": 0.4, "owl_threshold": 0.4},
        },
        "selection": {"max_regions": 31},
        "caption": {"visual": "region_tokens", "thinking": True, "sampling": None, "seed": 0},
    },
}
DEFAULT_PROFILE = "v2"

# What an experimenter may change per run, with bounds.
OVERRIDES = {
    "threshold": ("detection", "thresholds", 0.05, 0.95),
    "text_threshold": ("detection", "thresholds", 0.05, 0.95),
    "owl_threshold": ("detection", "thresholds", 0.01, 0.95),
    "max_regions": ("selection", None, 1, 31),
    "seed": ("caption", None, 0, 2**31 - 1),
}


def resolve(name=DEFAULT_PROFILE, overrides=None):
    """A deep copy of a profile with validated overrides applied."""
    if name not in PROFILES:
        raise ValueError(f"Unknown profile: {name}")
    profile = copy.deepcopy(PROFILES[name])
    profile["name"] = name
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if key == "thinking":
            if name == "v1":
                raise ValueError("v1 always thinks; thinking is a v2 option")
            profile["caption"]["thinking"] = bool(value)
            continue
        if key not in OVERRIDES:
            raise ValueError(f"Unknown override: {key}")
        section, sub, low, high = OVERRIDES[key]
        number = float(value) if section == "detection" else int(value)
        if not low <= number <= high:
            raise ValueError(f"{key} must be within [{low}, {high}]")
        target = profile[section][sub] if sub else profile[section]
        target[key] = number
    return profile
