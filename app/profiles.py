"""Named pipeline configurations, so experiments compare whole setups, not loose flags.

v3 is the only profile until v4 (docs/plans/v4-plan.md) replaces it.

v3 (default)
  Detection: Grounding DINO (or LLMDet) gets short prompts (at most `dino_chunk`
  labels each); OWLv2 scores every label of the six groups in one forward and gives
  its top-5 labels for every box. Thresholds 0.30 / 0.25 / 0.16. Each detector's own
  duplicates are removed (NMS within a concept family) before the two are fused, and
  fused boxes average their coordinates; boxes of one object that got labels of
  different families are merged (`object_merge_iou`), the losing labels becoming
  alternatives.
  Selection: at most 16 regions plus people (their own cap is 20), at most 3 per
  label family; boxes under 20 px or 0.05% of the image are left out (`too_small`);
  ranking weighs score by sqrt(relative area), people x2 and worn clothing x0.5; a box
  with IoU >= 0.5, or 80% inside another box of its family, is a duplicate.
  Captioning is staged (app/staged.py): each region is first named freely by the
  model, then verified on its own by scoring answer letters over a shuffled list of
  labels (detector, the open name's catalog label or the model's own words,
  alternatives, near-synonyms, background, something else), over 4 orders (two
  rotations and their reverses); the family probability decides confirmed /
  corrected / uncertain / rejected, but a winner fewer than `agree` of the orders
  pick, or one the open name contradicts, is uncertain. "Not a real person" rejects a
  person only at `depiction_reject`. Overlapping boxes of one verified family become
  duplicates by geometry. Accepted regions are described one at a time (the name
  forced only when the verdict is sure; people through a forced template),
  person-object pairs that touch are scored against verbs that fit the object, and
  the caption is written last from those facts, then checked: catalog things it
  names without evidence are asked about and rewritten out. No JSON is generated;
  decoding is greedy and non-thinking, with Chinese/Japanese/Korean tokens blocked.

Detector choice
  `detection.grounding` names the checkpoint behind the text-prompted branch
  (app/vision_registry.py): "dino" (Grounding DINO base, the default every result so
  far was measured with), "llmdet_tiny" or "llmdet_base". Override `detector`. The
  thresholds were tuned on Grounding DINO; LLMDet's scores may sit elsewhere, so
  compare with scripts/evaluate.py --system detector before trusting a profile's
  thresholds on it.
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
}
PROFILES["v4"] = {
    "title": "v4 · JSON hiện trường + caption",
    "detection": copy.deepcopy(PROFILES["v3"]["detection"]),
    "selection": {
        "max_regions": 16,
        "max_people": 20,
        "max_text_regions": 8,
        "max_traces": 6,
        "min_side": 20,
        "text_min_side": 6,
        "min_area": 0.0005,
        "rank_by_area": True,
        "contain_threshold": 0.8,
        "dedup_iou": 0.5,
        "max_per_label": 3,
        "person_weight": 2.0,
    },
    "caption": {
        "visual": "v4",
        "thinking": False,
        "seed": 0,
        "block_cjk": True,
        # pictures
        "context_tokens": 256,  # overview with the red box, in every object question
        "caption_tokens": 576,  # overview for the gate and the caption
        "crop_padding": 0.15,
        "crop_min_tokens": 64,
        "crop_max_tokens": 256,
        # G3 gate
        "gate_tokens": 160,
        # G2 Qwen grounding: the groups detectors find poorly (v4-plan.md)
        "qwen_grounding": ["text_region", "trace"],
        "grounding_picture_tokens": 1024,
        "grounding_tokens": 512,
        "grounding_merge_iou": 0.5,
        "qwen_score": 0.35,
        # G2 geometry
        "attribute_min_side": {"person": 40, "text_region": 0, "default": 24},
        "text_min_height": 12,
        "parent_min_share": 0.5,
        # G4 per-object JSON
        "max_classes": 5,
        "alternatives_min_score": 0.05,
        "class_min_p": 0.5,
        "object_tokens": 160,
        "duplicate_iou": 0.5,
        "duplicate_contain": 0.8,
        # G5 caption
        "caption_max_tokens": 200,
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
    "class_min_p": ("caption", None, 0.05, 0.95),
}
FLOAT_OVERRIDES = {"accept", "relation_accept", "agree", "class_min_p"}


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
