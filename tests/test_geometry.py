"""G2: Qwen grounding parse, merging boxes across sources, geometry and selection."""

import pytest

from app import geometry, qwen_grounding
from app.detection import plan_forwards
from app.profiles import PROFILES

SIZE = (2000, 1000)


# --- grounding answers --------------------------------------------------------------
def test_a_fenced_array_converts_from_the_0_1000_scale_to_source_pixels():
    text = (
        "```json\n"
        '[{"bbox_2d": [100, 200, 300, 600], "label": "license plate"},\n'
        ' {"bbox_2d": [500, 500, 900, 990], "label": "sign"}]\n```'
    )
    boxes, info = qwen_grounding.parse(text, SIZE, ["license plate", "sign"])
    assert boxes == [
        {"bbox_2d": [200.0, 200.0, 600.0, 600.0], "label": "license plate"},
        {"bbox_2d": [1000.0, 500.0, 1800.0, 990.0], "label": "sign"},
    ]
    assert info == {"items": 2, "kept": 2, "dropped": {"broken": 0, "label": 0, "box": 0}}


def test_a_truncated_answer_keeps_its_complete_items():
    text = (
        '[{"bbox_2d": [0, 0, 100, 100], "label": "fire"}, '
        "{'bbox_2d': [200, 200, 400, 400], 'label': 'smoke'}, "
        '{"bbox_2d": [500, 5'
    )
    boxes, info = qwen_grounding.parse(text, (1000, 1000), ["fire", "smoke"])
    assert [b["label"] for b in boxes] == ["fire", "smoke"]
    assert info["kept"] == 2


def test_labels_are_matched_loosely_and_unknown_ones_dropped():
    text = (
        '[{"bbox_2d": [0, 0, 100, 100], "label": "Rolling_Shutter"},'
        ' {"bbox_2d": [0, 0, 100, 100], "label": "the open doors"},'
        ' {"bbox_2d": [0, 0, 100, 100], "label": "tree"},'
        ' {"bbox_2d": [0, 0, 1, 1], "label": "door"},'
        ' {"bbox_2d": "none", "label": "gate"}]'
    )
    labels = ["door", "gate", "rolling shutter"]
    boxes, info = qwen_grounding.parse(text, (1000, 1000), labels)
    assert [b["label"] for b in boxes] == ["rolling shutter", "door"]
    assert info["dropped"] == {"broken": 0, "label": 1, "box": 2}


def test_reversed_and_out_of_range_coordinates_are_ordered_and_clipped():
    text = '[{"bbox_2d": [900, 800, 100, 1200], "label": "gate"}]'
    boxes, _ = qwen_grounding.parse(text, (1000, 500), ["gate"])
    assert boxes[0]["bbox_2d"] == [100.0, 400.0, 900.0, 500.0]


def test_an_empty_answer_gives_no_boxes():
    assert qwen_grounding.parse("[]", SIZE, ["fire"])[0] == []
    assert qwen_grounding.parse("Không có.", SIZE, ["fire"])[0] == []


def test_cctv_images_are_not_asked_about_close_up_traces():
    cctv = qwen_grounding.prompt_labels("trace", "cctv")
    assert "fire" in cctv and "stain" not in cctv and "broken glass" not in cctv
    assert "stain" in qwen_grounding.prompt_labels("trace", "close_up")
    assert '"license plate"' in qwen_grounding.prompt(["license plate"])


class Scripted:
    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def write(self, content, system, max_new_tokens, **kwargs):
        self.prompts.append(content[-1])
        return {"text": self.answers.pop(0), "tokens": 9, "stop": "end_of_turn"}


def test_ground_asks_once_per_group_and_returns_detector_like_objects():
    from PIL import Image

    backend = Scripted(['[{"bbox_2d": [0, 0, 500, 500], "label": "license plate"}]', "[]"])
    logged = []
    objects, calls = qwen_grounding.ground(
        backend,
        Image.new("RGB", (64, 32)),
        SIZE,
        ["text_region", "entrance"],
        "cctv",
        {},
        logged.append,
    )
    assert len(backend.prompts) == 2 and len(logged) == 2
    assert objects == [
        {
            "label": "license plate",
            "category": "text_region",
            "bbox_2d": [0.0, 0.0, 1000.0, 500.0],
            "score": None,
            "score_source": "qwen_grounding",
            "source": "qwen_grounding",
            "grounding_group": "text_region",
        }
    ]
    assert [c["kept"] for c in calls] == [1, 0] and "text" not in calls[0]


# --- merging sources ----------------------------------------------------------------
def detector_box(identifier, label, box, score=0.6):
    return {"id": identifier, "label": label, "bbox_2d": box, "score": score}


def test_a_qwen_box_on_a_detector_box_of_its_family_joins_it():
    detected = [detector_box("obj-0001", "machete", [0, 0, 100, 100])]
    grounded = [
        {"label": "knife", "bbox_2d": [5, 5, 100, 105]},  # same class blade_like
        {"label": "gun", "bbox_2d": [0, 0, 100, 100]},  # same box, another class
        {"label": "fire", "bbox_2d": [500, 500, 600, 600]},
    ]
    objects, records = geometry.merge_sources(detected, grounded, 0.5, qwen_score=0.3)
    assert objects[0]["source"] == "both" and objects[0]["bbox_2d"] == [0, 0, 100, 100]
    assert objects[0]["qwen_boxes"] == [[5, 5, 100, 105]]
    assert [o["id"] for o in objects] == ["obj-0001", "obj-q0002", "obj-q0003"]
    assert objects[1]["score"] == 0.3 and objects[1]["source"] == "qwen_grounding"
    assert records[0]["into"] == "obj-0001" and records[1]["into"] is None
    assert detected[0].get("source") is None  # input untouched


# --- geometry -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("box", "cell"),
    [
        ([0, 0, 10, 10], "top_left"),
        ([900, 400, 1100, 600], "middle_center"),
        ([1900, 900, 2000, 1000], "bottom_right"),
        ([0, 0, 2000, 1000], "middle_center"),
    ],
)
def test_region_is_the_3x3_cell_of_the_centre(box, cell):
    assert geometry.region(box, SIZE) == cell
    assert cell in geometry.REGION_VI


def test_area_ratio_and_size_thresholds():
    assert geometry.area_ratio([0, 0, 200, 100], SIZE) == 0.01
    thresholds = {"person": 48, "default": 24}
    assert geometry.attributes_enabled([0, 0, 47, 200], "person", thresholds) is False
    assert geometry.attributes_enabled([0, 0, 30, 30], "vehicle", thresholds) is True
    assert geometry.too_small_text([0, 0, 100, 11], 12) is True


def v4(identifier, cls, group):
    return {"id": identifier, "class": cls, "group": group}


def test_parents_riders_placement_and_rider_count():
    objects = [
        v4("bike", "motorbike", "vehicle"),
        v4("rider", "person", "person"),
        v4("passenger", "person", "person"),
        v4("walker", "person", "person"),
        v4("phone", "phone", "device"),
        v4("bag", "backpack", "personal_item"),
        v4("plate", "license_plate", "text_region"),
        v4("box", "carton_box", "personal_item"),
    ]
    boxes = {
        "bike": [100, 300, 300, 500],
        "rider": [140, 150, 240, 450],
        "passenger": [180, 160, 290, 460],
        "walker": [600, 100, 700, 500],
        "phone": [150, 250, 170, 280],  # in the rider's hand, over the bike
        "bag": [190, 180, 260, 300],  # on the passenger's back
        "plate": [180, 470, 220, 490],  # on the bike
        "box": [1000, 400, 1100, 500],  # on the ground
    }
    config = {
        "attribute_min_side": {"person": 48, "default": 16},
        "text_min_height": 24,
        "parent_min_share": 0.5,
    }
    geometry.annotate(objects, boxes, SIZE, config)
    by = {o["id"]: o for o in objects}
    assert by["rider"]["parent_id"] == "bike" and by["passenger"]["parent_id"] == "bike"
    assert by["walker"]["parent_id"] is None
    assert by["phone"]["parent_id"] == "rider"  # smaller parent wins the tie
    assert by["phone"]["placement_hint"] == "in_hand"
    assert by["bag"]["parent_id"] == "passenger" and by["bag"]["placement_hint"] == "worn"
    assert by["plate"]["parent_id"] == "bike" and "placement_hint" not in by["plate"]
    assert by["plate"]["too_small"] is True and by["plate"]["attributes_enabled"] is False
    assert by["box"]["parent_id"] is None and "placement_hint" not in by["box"]
    assert by["bike"]["rider_count"] == 2
    assert by["bike"]["region"] == "middle_left" and by["bike"]["area_ratio"] == 0.02


def test_a_bag_on_a_vehicle_is_on_vehicle():
    objects = [v4("car", "car", "vehicle"), v4("sack", "sack", "personal_item")]
    boxes = {"car": [0, 0, 400, 200], "sack": [100, 20, 160, 80]}
    config = {"attribute_min_side": {"default": 0}, "text_min_height": 0}
    geometry.annotate(objects, boxes, SIZE, config)
    assert objects[1]["placement_hint"] == "on_vehicle" and "rider_count" not in objects[0]


def test_class_of_reads_merged_detector_phrases():
    assert geometry.class_of("pistol") == "gun_like"
    assert geometry.class_of("bicycle bicycle") == "bicycle"
    assert geometry.group_of("license plate") == "text_region"
    assert geometry.class_of("lamp post") is None


# --- selection ----------------------------------------------------------------------
def test_text_regions_and_traces_have_their_own_caps():
    objects = [detector_box(f"p{i}", "person", [i * 100, 0, i * 100 + 60, 200]) for i in range(3)]
    objects += [
        detector_box(f"t{i}", "license plate", [i * 100, 300, i * 100 + 40, 310]) for i in range(4)
    ]
    objects += [detector_box("f", "fire", [0, 500, 300, 900])]
    rules = {
        "max_regions": 1,
        "max_people": 2,
        "max_text_regions": 3,
        "max_traces": 1,
        "min_side": 20,
        "text_min_side": 6,
        "dedup_iou": 0.5,
        "rank_by_area": True,
    }
    kept, skipped = geometry.select(objects, rules, SIZE)
    ids = [o["id"] for o in kept]
    assert sum(i.startswith("p") for i in ids) == 2  # people cap
    assert sum(i.startswith("t") for i in ids) == 3  # 10 px plates kept, own cap
    assert "f" in ids
    assert {s["reason"] for s in skipped} == {"region_limit"}


# --- detector plan ------------------------------------------------------------------
def test_cctv_detector_plan_leaves_out_close_up_traces():
    config = PROFILES["v4"]["detection"]
    everything = {x for f in plan_forwards(config) for x in f["labels"]}
    cctv = {x for f in plan_forwards(config, "cctv") for x in f["labels"]}
    assert everything - cctv == {
        "burn mark",
        "scorch mark",
        "broken glass",
        "shattered glass",
        "broken door",
        "stain",
        "puddle",
    }


# --- runtime ------------------------------------------------------------------------
def test_dtype_follows_the_hardware_unless_set():
    from app.qwen_backend import runtime_dtype

    assert runtime_dtype((7, 0), "") == "float16"  # V100
    assert runtime_dtype((8, 6), "") == "bfloat16"
    assert runtime_dtype((8, 6), "float16") == "float16"
    with pytest.raises(ValueError):
        runtime_dtype((8, 0), "float32")


def test_large_surface_marks_are_skipped_but_fire_is_not():
    objects = [
        {"id": "s", "label": "stain", "bbox_2d": [0, 0, 500, 500], "score": 0.9},
        {"id": "f", "label": "fire", "bbox_2d": [0, 0, 500, 500], "score": 0.9},
        {"id": "m", "label": "stain", "bbox_2d": [600, 600, 700, 700], "score": 0.9},
    ]
    kept, skipped = geometry.select(objects, PROFILES["v4"]["selection"], (1000, 1000))
    assert [o["id"] for o in kept] == ["f", "m"]
    assert skipped == [{"id": "s", "reason": "too_large"}]
