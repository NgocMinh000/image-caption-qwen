"""Named pipeline configurations, so experiments compare whole setups, not loose flags.

v4 (default; docs/plans/v4-plan.md, docs/plans/scope-v4.md)
  Detection: Grounding DINO (or LLMDet) gets short prompts (at most `dino_chunk`
  labels each); OWLv2 scores every catalog label in one forward and gives its top-5
  labels for every box. Thresholds 0.30 / 0.25 / 0.16. Each detector's own
  duplicates are removed (NMS within a concept family) before the two are fused, and
  fused boxes average their coordinates; boxes of one object that got labels of
  different families are merged (`object_merge_iou`), the losing labels becoming
  alternatives. Close-up-only traces are not asked on CCTV images.
  Qwen first answers the scene gate (one constrained JSON), then grounds the groups
  in `qwen_grounding` (text regions: the detectors find them poorly); its boxes
  join detector boxes of their class or stand alone.
  Selection: at most 16 things plus people (their own cap is 20), 8 text regions and
  6 traces, at most 3 per label family; boxes under 20 px (text: 6 px) or 0.05% of
  the image are left out, and so are stains, burn marks and broken glass over 10%
  of it; ranking weighs score by sqrt(relative area), people x2.
  Geometry (app/geometry.py) gives region, area_ratio, parent_id, rider counts and
  whether a box is big enough for attributes. Each object then gets one
  constrained JSON (app/object_check.py): its class among the candidates, the
  things boxes of its group are mistaken for (a part of a person, a stall, a car
  door, a fence: `object_check`), background and other, then the class's
  attributes; the class probability decides confirmed / uncertain / rejected, and
  a box only OWLv2 found at a low score needs p 0.95 (`weak_source`). A
  weapon-like class is offered only to a box the detector named as one, and must
  then pass one choice at `weapon_min_p` among itself and the tools, rails and
  pipes it is mistaken for (`weapon_check`); every trace passes one choice at
  `trace_min_p` among itself, a plain surface, an ordinary object, a person or
  vehicle and "unclear"
  (`trace_check`), and an object on the road is not offered on an indoor photo.
  A text region is first asked whether it holds any text at all (`text_check`).
  app/schema.py validates every object. The caption is written from grouped facts
  (each person with their own things, the rest counted: `caption_style`) and
  checked against the JSON by code (app/caption_v4.py). Decoding is greedy and
  non-thinking, with Chinese/Japanese/Korean tokens blocked.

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

DETECTION = {
    "dino_chunk": 12,
    "owl_single_forward": True,
    "nms_iou": 0.5,
    "fusion": "weighted",
    "fusion_iou": 0.55,
    "grounding": DEFAULT_GROUNDING,
    "thresholds": {"threshold": 0.30, "text_threshold": 0.25, "owl_threshold": 0.16},
    "alternatives": 5,
    "object_merge_iou": 0.8,  # one box per object across label families
}
PROFILES = {
    "v4": {
        "title": "v4 · JSON hiện trường + caption",
        "detection": copy.deepcopy(DETECTION),
        "selection": {
            "max_regions": 16,
            "max_people": 20,
            "max_text_regions": 12,
            "max_traces": 6,
            "min_side": 20,
            "text_min_side": 6,
            "mark_max_area": 0.1,  # stains, burn marks, broken glass: larger is no mark
            "min_area": 0.0005,
            "rank_by_area": True,
            "contain_threshold": 0.8,
            "dedup_iou": 0.5,
            "max_per_label": 3,
            # the cap keeps parked cars from taking every slot; on bags, papers and
            # signs it dropped 6 objects and 6 signs of field-20 (v4g). Uncapped,
            # entrances and weapon-like boxes added only false ones (v4i: 3 doors and
            # gates, 3 metal pipes), so they keep it.
            "label_limit_groups": ("vehicle", "entrance", "weapon_like"),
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
            # G2 Qwen grounding: text regions only. Asked for traces, Qwen drew fire,
            # smoke and burn marks on ordinary photos (field-20, v4-plan.md).
            "qwen_grounding": ["text_region"],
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
            "weapon_min_p": 0.8,  # the yes/no check every weapon-like object must pass
            "trace_min_p": 0.8,  # and every trace
            # How a trace is checked: "choice" among the trace and the ordinary
            # things it is mistaken for, or "yes_no" (field-20 comparison, v4-plan.md).
            "trace_check": "choice",
            "traces_off": [],  # trace classes not reported at all
            # A text region first passes "is there text?" ("choice"), or not ("off").
            "text_check": "choice",
            "text_min_p": 0.5,
            # The class question: "legacy" (candidate classes first, then background and
            # other) or "choice" (each group's lookalikes as options that reject the
            # box, the detector's class never first); field-v4j comparison in
            # docs/plans/v4-improve-plan.md.
            "object_check": "choice",
            # How a weapon-like verdict is checked: "yes_no" or "choice" among the
            # weapon and the tools, rails and pipes it is mistaken for.
            "weapon_check": "choice",
            # A box only `source` found below `max_score`, confirmed below `min_p`,
            # stays uncertain; None turns the rule off.
            "weak_source": {"source": "owlv2", "max_score": 0.22, "min_p": 0.95},
            "object_tokens": 160,
            "duplicate_iou": 0.5,
            "duplicate_contain": 0.8,
            # G5 caption: "legacy" facts (one line per thing) or "grouped" (a person's
            # things on the person's line, the rest counted by name and colour, 2-3
            # sentences, a budget-cut caption ends at its last full sentence).
            "caption_style": "grouped",
            "caption_max_tokens": 320,
        },
    },
}
DEFAULT_PROFILE = "v4"

# What an experimenter may change per run, with bounds.
OVERRIDES = {
    "threshold": ("detection", "thresholds", 0.05, 0.95),
    "text_threshold": ("detection", "thresholds", 0.05, 0.95),
    "owl_threshold": ("detection", "thresholds", 0.01, 0.95),
    "max_regions": ("selection", None, 1, 31),
    "seed": ("caption", None, 0, 2**31 - 1),
    "max_people": ("selection", None, 1, 64),
    "class_min_p": ("caption", None, 0.05, 0.95),
    "weapon_min_p": ("caption", None, 0.05, 0.99),
    "trace_min_p": ("caption", None, 0.05, 0.99),
    "text_min_p": ("caption", None, 0.05, 0.99),
    "caption_max_tokens": ("caption", None, 64, 1024),
}
FLOAT_OVERRIDES = {"class_min_p", "weapon_min_p", "trace_min_p", "text_min_p"}
# Overrides that are not numbers: key -> (section, check(value) -> value).
TRACE_CHECKS = ("yes_no", "choice")
OBJECT_CHECKS = ("legacy", "choice")
CAPTION_STYLES = ("legacy", "grouped")


def _one_of(key, allowed):
    def check(value):
        if value not in allowed:
            raise ValueError(f"{key} must be one of {', '.join(allowed)}")
        return value

    return check


def _weak_source(value):
    """ "off" or "source:max_score:min_p", e.g. "owlv2:0.22:0.95"."""
    if value in ("off", "", None):
        return None
    source, max_score, min_p = value.split(":")
    return {"source": source, "max_score": float(max_score), "min_p": float(min_p)}


TEXT_CHECKS = ("choice", "off")


def _text_check(value):
    if value not in TEXT_CHECKS:
        raise ValueError(f"text_check must be one of {', '.join(TEXT_CHECKS)}")
    return value


def _trace_check(value):
    if value not in TRACE_CHECKS:
        raise ValueError(f"trace_check must be one of {', '.join(TRACE_CHECKS)}")
    return value


def _traces_off(value):
    from app.schema import GROUP_CLASSES

    names = [v.strip() for v in value.split(",")] if isinstance(value, str) else list(value)
    names = [n for n in names if n]
    wrong = [n for n in names if n not in GROUP_CLASSES["trace"]]
    if wrong:
        raise ValueError(f"traces_off: not trace classes: {', '.join(wrong)}")
    return names


TEXT_OVERRIDES = {
    "trace_check": ("caption", _trace_check),
    "traces_off": ("caption", _traces_off),
    "text_check": ("caption", _text_check),
    "object_check": ("caption", _one_of("object_check", OBJECT_CHECKS)),
    "weapon_check": ("caption", _one_of("weapon_check", TRACE_CHECKS)),
    "weak_source": ("caption", _weak_source),
    "caption_style": ("caption", _one_of("caption_style", CAPTION_STYLES)),
}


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
        if key in TEXT_OVERRIDES:
            section, check = TEXT_OVERRIDES[key]
            profile[section][key] = check(value)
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
