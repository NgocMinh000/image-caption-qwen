"""Final result layout: accepted objects apart from unchecked detections.

Until P0 every detector box sat in one `objects` list, each with a `category`, so a
reader counting objects per group also counted the 69% of boxes the caption model
never looked at (a "chisel" and a "bow" in a classroom). Now:

  objects     regions the caption model kept: confirmed and corrected
              (accepted: true) plus uncertain (accepted: false, needs review)
  candidates  everything else, with the detector's group as detector_category and
              no category: rejected, duplicate, not_captioned
  groups      the six groups, each listing the IDs of accepted objects only
"""

import copy

from app.grounding_catalog import GROUP_LABELS
from app.vision_results import canonical, catalog_label

GROUPS = tuple(GROUP_LABELS)
ACCEPTED = ("confirmed", "corrected")
KEPT = (*ACCEPTED, "uncertain")
RESULT_LAYOUT = "objects-candidates-groups-v1"


def clean_label(label):
    """Catalog label for a merged Grounding DINO phrase ("bicycle bicycle" -> "bicycle")."""
    name = canonical(label)
    return catalog_label(name)


def split(merged):
    """(objects, candidates, groups) from the merged per-detection list.

    `merged` is app.selection.merge_objects output: every detector object once, with
    the caption model's fields or status "not_captioned".
    """
    objects, candidates = [], []
    groups = {group: [] for group in GROUPS}
    for item in merged:
        obj = copy.deepcopy(item)
        status = obj.get("status")
        label = clean_label(obj["label"])
        if label != obj["label"]:
            obj["detector_phrase"] = obj["label"]
            obj["label"] = label
        if status in KEPT:
            obj["accepted"] = status in ACCEPTED
            objects.append(obj)
            if obj["accepted"] and obj.get("category") in groups:
                groups[obj["category"]].append(obj["id"])
        else:
            obj["detector_category"] = obj.pop("category", None)
            candidates.append(obj)
    return objects, candidates, groups


def all_objects(result):
    """Every detection of a result (objects, then candidates), for tools that score all
    boxes; candidates get their detector group back as `category`.

    A v4 result (result_layout "v4") lists text regions and traces apart and gives
    each box as `bbox`, its group as `group`; they come back as bbox_2d and category.
    """
    if result.get("result_layout") == "v4":
        from app.schema import CLASS_GROUP

        kept = [
            {**o, "category": o["group"], "bbox_2d": o["bbox"]}
            for key in ("objects", "text_regions", "traces")
            for o in result.get(key, [])
        ]
        return kept + [
            {
                **o,
                "category": CLASS_GROUP.get(o.get("class") or o.get("detector_class")),
                "bbox_2d": o["bbox"],
            }
            for o in result.get("candidates", [])
        ]
    return list(result.get("objects", [])) + [
        {**o, "category": o.get("detector_category")} for o in result.get("candidates", [])
    ]
