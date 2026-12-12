"""Reading a result's boxes back as one list, for tools that score every box.

A v4 result (app/v4.py, result_layout "v4") keeps objects, text regions and traces
in their own lists and every other box under `candidates`. Archived v3 results
(objects plus candidates with a `detector_category`) are still read, so the v3
baseline can be scored against the same detection metrics.
"""

from app.schema import CLASS_GROUP


def all_objects(result):
    """Every detection of a result (kept boxes, then candidates), with its group as
    `category` and its box as `bbox_2d`."""
    if result.get("result_layout") == "v4":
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
