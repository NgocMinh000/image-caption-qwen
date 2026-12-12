"""Every box of a result as one list, for the detection metrics."""

from app.results import all_objects


def test_v4_results_list_kept_boxes_then_candidates_with_their_group():
    result = {
        "result_layout": "v4",
        "objects": [{"id": "a", "class": "person", "group": "person", "bbox": [0, 0, 1, 1]}],
        "text_regions": [
            {"id": "t", "class": "license_plate", "group": "text_region", "bbox": [0, 0, 2, 1]}
        ],
        "traces": [],
        "candidates": [
            {
                "id": "b",
                "status": "not_checked",
                "detector_class": "blade_like",
                "bbox": [1, 1, 2, 2],
            }
        ],
    }
    every = all_objects(result)
    assert [(o["id"], o["category"], o["bbox_2d"]) for o in every] == [
        ("a", "person", [0, 0, 1, 1]),
        ("t", "text_region", [0, 0, 2, 1]),
        ("b", "weapon_like", [1, 1, 2, 2]),
    ]


def test_archived_v3_results_get_their_detector_group_back():
    every = all_objects(
        {
            "objects": [{"id": "a", "category": "person"}],
            "candidates": [{"id": "b", "detector_category": "weapon_like"}],
        }
    )
    assert [(o["id"], o["category"]) for o in every] == [("a", "person"), ("b", "weapon_like")]
