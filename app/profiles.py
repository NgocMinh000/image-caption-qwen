"""Named pipeline configurations, so experiments compare whole setups, not loose flags.

Both profiles detect and report objects in the same six groups of
app/grounding_catalog.py; they differ in how they find and verify them.

v2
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

v3 (default)
  Detection and selection as v2, plus OWLv2's top-5 labels for every box; people do
  not count toward the 16-region limit (their own cap is 20). Captioning is staged
  (app/staged.py): each region is first named freely by the model, then verified on
  its own by scoring answer letters over a shuffled list of labels (detector, the
  open name's catalog label or the model's own words, alternatives, near-synonyms,
  background, something else), over 4 orders (two rotations and their reverses);
  the family probability decides confirmed / corrected / uncertain / rejected, but a
  winner fewer than `agree` of the orders pick, or one the open name contradicts, is
  uncertain. "Not a real person" rejects a person only at `depiction_reject`.
  Overlapping boxes of one verified family become duplicates by geometry. Accepted
  regions are described one at a time (the name forced only when the verdict is
  sure; people through a forced template), person-object pairs that touch are
  scored against verbs that fit the object, and the caption is written last from
  those facts, then checked: catalog things it names without evidence are asked
  about and rewritten out. No JSON is generated; decoding is greedy. Detection
  merges boxes of one object that got labels of different families
  (`object_merge_iou`); the losing labels become alternatives.

Detector choice (all profiles)
  `detection.grounding` names the checkpoint behind the text-prompted branch
  (app/vision_registry.py): "dino" (Grounding DINO base, the default every result so
  far was measured with), "llmdet_tiny" or "llmdet_base". Override `detector`. The
  thresholds were tuned on Grounding DINO; LLMDet's scores may sit elsewhere, so
  compare with scripts/evaluate.py --system detector before trusting a profile's
  thresholds on it.

v1
  The original region-token method: long group prompts, thresholds 0.5 / 0.4 / 0.4,
  region blocks selected from the overview's own visual tokens, thinking, greedy.
  Kept as the comparison point.
"""

import copy

from app.vision_registry import DEFAULT_GROUNDING, GROUNDING_MODELS, MODELS

PROFILES = {
    "v3": {
        "title": "v3 · kiểm chứng từng vùng",
        "detection": {
            "dino_chunk": 12,
            "owl_single_forward": True,
            "nms_iou": 0.5,
            "fusion": "weighted",
            "fusion_iou": 0.55,
            "grounding": DEFAULT_GROUNDING,
            "thresholds": {"threshold": 0.30, "text_threshold": 0.25, "owl_threshold": 0.16},
            "alternatives": 5,
            "object_merge_iou": 0.8,  # one box per object across label families
        },
        "selection": {
            "max_regions": 16,
            "max_people": 20,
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
            "visual": "staged",
            "thinking": False,
            "seed": 0,
            "block_cjk": True,
            # pictures
            "context_tokens": 256,  # overview with the red box, in every question
            "caption_tokens": 576,  # overview for writing the caption
            "crop_padding": 0.15,
            "crop_min_tokens": 64,
            "crop_max_tokens": 256,
            # B1-B2 verification
            "open_naming": True,  # name the region freely before the options
            "name_tokens": 16,
            "max_options": 8,
            "alternatives_min_score": 0.05,
            "permutations": 4,
            "accept": 0.5,
            "agree": 0.75,  # share of option orders that must pick the winning family
            "depiction_reject": 0.8,  # "not a real person" rejects only this sure
            "strong_accept": 0.8,  # overrides an open name of another family
            "duplicate_iou": 0.5,
            "duplicate_contain": 0.8,
            # B3 descriptions
            "describe_min_side": 40,
            "describe_tokens": 48,
            "describe_prefix_min": 0.7,  # below it (or orders split) the name is a hint
            "person_value_tokens": 12,
            # B4 interactions
            "relation_max_pairs": 24,
            "relation_min": 0.35,
            "relation_accept": 0.6,
            # B5-B6 caption
            "caption_max_tokens": 160,
            "caption_keep": 0.5,
            "caption_max_checks": 6,
        },
    },
    "v2": {
        "title": "v2 · crop vùng",
        "detection": {
            "dino_chunk": 12,
            "owl_single_forward": True,
            "nms_iou": 0.5,
            "fusion": "weighted",
            "fusion_iou": 0.55,
            "grounding": DEFAULT_GROUNDING,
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
            "grounding": DEFAULT_GROUNDING,
            "thresholds": {"threshold": 0.5, "text_threshold": 0.4, "owl_threshold": 0.4},
        },
        "selection": {"max_regions": 31},
        "caption": {"visual": "region_tokens", "thinking": True, "sampling": None, "seed": 0},
    },
}
DEFAULT_PROFILE = "v3"

# What an experimenter may change per run, with bounds.
OVERRIDES = {
    "threshold": ("detection", "thresholds", 0.05, 0.95),
    "text_threshold": ("detection", "thresholds", 0.05, 0.95),
    "owl_threshold": ("detection", "thresholds", 0.01, 0.95),
    "max_regions": ("selection", None, 1, 31),
    "seed": ("caption", None, 0, 2**31 - 1),
    "max_people": ("selection", None, 1, 64),
    "accept": ("caption", None, 0.05, 0.95),
    "relation_accept": ("caption", None, 0.05, 0.95),
    "permutations": ("caption", None, 1, 8),
    "agree": ("caption", None, 0.0, 1.0),
    "open_naming": ("caption", None, 0, 1),
}
FLOAT_OVERRIDES = {"accept", "relation_accept", "agree"}


def resolve(name=DEFAULT_PROFILE, overrides=None):
    """A deep copy of a profile with validated overrides applied."""
    if name not in PROFILES:
        raise ValueError(f"Unknown profile: {name}")
    profile = copy.deepcopy(PROFILES[name])
    profile["name"] = name
    # The detector first: its preset (app/vision_registry.py) may set thresholds that
    # an explicit threshold override then replaces.
    items = sorted((overrides or {}).items(), key=lambda item: item[0] != "detector")
    for key, value in items:
        if value is None:
            continue
        if key == "thinking":
            if name != "v2":
                raise ValueError("thinking is a v2 option")
            profile["caption"]["thinking"] = bool(value)
            continue
        if key == "detector":
            if value not in GROUNDING_MODELS:
                raise ValueError(f"detector must be one of {', '.join(GROUNDING_MODELS)}")
            profile["detection"]["grounding"] = value
            preset = copy.deepcopy(MODELS[value].get("detection", {}))
            profile["detection"]["thresholds"].update(preset.pop("thresholds", {}))
            profile["detection"].update(preset)
            continue
        if key not in OVERRIDES:
            raise ValueError(f"Unknown override: {key}")
        section, sub, low, high = OVERRIDES[key]
        target = profile[section][sub] if sub else profile[section]
        if sub is None and key not in target and key not in ("max_regions", "seed"):
            raise ValueError(f"{key} does not apply to profile {name}")
        number = float(value) if section == "detection" or key in FLOAT_OVERRIDES else int(value)
        if not low <= number <= high:
            raise ValueError(f"{key} must be within [{low}, {high}]")
        target[key] = number
    return profile
