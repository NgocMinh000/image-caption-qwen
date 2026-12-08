"""G1: the v4 schema (app/schema.py) and the catalog that maps detector labels to it."""

import pytest

from app import schema
from app.grounding_catalog import (
    CATALOG,
    CONCEPT_FAMILIES,
    GROUP_LABELS,
    LABEL_CLASS,
    LABEL_GROUP,
    LABEL_VI,
    labels_for,
)
from app.vision_results import concept


# --- enums --------------------------------------------------------------------------
def test_every_enum_value_has_a_vietnamese_name():
    values = {v for values in schema.SCENE_FIELDS.values() for v in values}
    for fields in schema.GROUP_FIELDS.values():
        values |= {v for allowed in fields.values() for v in allowed}
    values |= {schema.UNKNOWN, *schema.LEGIBILITY_CODE}
    values |= {schema.type_value(c) for c in schema.CLASSES}
    assert not [v for v in values if v not in schema.VALUE_VI]
    assert set(schema.CLASS_VI) == set(schema.CLASSES)
    assert set(schema.GROUP_VI) == set(schema.GROUPS) == set(schema.GROUP_COLORS)


def test_fields_have_vietnamese_names():
    fields = set(schema.SCENE_FIELDS)
    for group in schema.GROUP_FIELDS.values():
        fields |= set(group)
    assert not [f for f in fields if f not in schema.FIELD_VI]


def test_enums_never_list_unknown_themselves():
    every = [*schema.SCENE_FIELDS.values()]
    every += [v for fields in schema.GROUP_FIELDS.values() for v in fields.values()]
    assert all(schema.UNKNOWN not in values for values in every)
    assert schema.options(("a", "b")) == ("a", "b", "unknown")


def test_classes_belong_to_one_group_each():
    seen = [c for classes in schema.GROUP_CLASSES.values() for c in classes]
    assert len(seen) == len(set(seen)) == len(schema.CLASSES)
    assert schema.CLASS_GROUP["gun_like"] == "weapon_like"
    assert schema.CLOSE_UP_ONLY <= set(schema.GROUP_CLASSES["trace"])
    assert schema.COLORED_TRACES <= set(schema.GROUP_CLASSES["trace"])


def test_fields_for_a_trace_ask_colour_only_for_smoke_and_stain():
    assert "color" in schema.fields_for("smoke") and "color" in schema.fields_for("stain")
    assert schema.fields_for("fire") == {}
    assert set(schema.fields_for("person")) == set(schema.PERSON_FIELDS)
    assert set(schema.fields_for("license_plate")) == {"legibility"}


# --- catalog ------------------------------------------------------------------------
def test_every_detector_label_maps_to_a_class_of_its_group():
    for group, labels in CATALOG.items():
        for label, cls in labels.items():
            assert schema.CLASS_GROUP[cls] == group, label
    assert set(LABEL_CLASS) == set(LABEL_VI) == set(LABEL_GROUP)
    assert tuple(GROUP_LABELS) == schema.GROUPS


def test_every_class_has_a_detector_label():
    assert set(LABEL_CLASS.values()) == set(schema.CLASSES)


def test_fine_detector_labels_fall_into_the_three_weapon_shapes():
    assert {LABEL_CLASS[x] for x in ("machete", "kitchen knife", "axe")} == {"blade_like"}
    assert {LABEL_CLASS[x] for x in ("baseball bat", "baton", "hoe")} == {"stick_like"}
    assert {LABEL_CLASS[x] for x in ("pistol", "rifle", "air gun")} == {"gun_like"}


def test_families_are_the_v4_classes():
    assert concept("machete") == concept("sword") == "blade_like"
    assert concept("scooter") == "motorbike"
    assert concept("person") == "person"
    assert all(len(labels) > 1 for labels in CONCEPT_FAMILIES.values())


def test_cctv_images_do_not_query_close_up_traces():
    cctv = labels_for("trace", "cctv")
    assert "fire" in cctv and "smoke" in cctv and "overturned car" in cctv
    assert not {"broken glass", "stain", "burn mark", "broken door"} & set(cctv)
    assert labels_for("trace", "close_up") == GROUP_LABELS["trace"]
    assert labels_for("vehicle", "cctv") == GROUP_LABELS["vehicle"]


# --- validate -----------------------------------------------------------------------
CLEAR_DAY = {"image_type": "cctv", "infrared": "no"}
NIGHT_IR = {"image_type": "cctv", "infrared": "yes"}


def test_values_outside_the_enum_become_unknown():
    obj = schema.validate(
        {
            "class": "backpack",
            "attributes": {"color": "teal", "placement": "WORN"},
        },
        CLEAR_DAY,
    )
    assert obj["attributes"]["color"] == "unknown"
    assert obj["attributes"]["placement"] == "worn"  # case is forgiven
    assert obj["attributes"]["asset_type"] == "backpack"
    assert obj["group"] == "personal_item" and obj["label_vi"] == "ba lô"
    assert obj["attributes_vi"]["placement"] == "đeo trên người"


def test_missing_attributes_are_unknown_and_disabled_ones_stay_out():
    asked = schema.validate({"class": "car", "attributes": {}}, CLEAR_DAY)
    assert asked["attributes"] == {
        "color": "unknown",
        "has_rider": "unknown",
        "vehicle_type": "car",
    }
    far = schema.validate({"class": "car", "attributes_enabled": False}, CLEAR_DAY)
    assert far["attributes"] == {"vehicle_type": "car"}


def test_other_vehicle_is_vehicle_type_other():
    obj = schema.validate({"class": "other_vehicle"}, CLEAR_DAY)
    assert obj["attributes"]["vehicle_type"] == "other"


def test_infrared_nulls_every_colour_including_nested_clothes():
    person = schema.validate(
        {
            "class": "person",
            "attributes": {
                "apparent_gender": "male",
                "upper_type": "jacket",
                "upper_color": "red",
                "lower_color": "blue",
                "headwear": "helmet",
                "headwear_color": "white",
            },
        },
        NIGHT_IR,
    )
    attributes = person["attributes"]
    assert attributes["upper"] == {"type": "jacket", "color": None}
    assert attributes["lower"] == {"type": "unknown", "color": None}
    assert attributes["headwear_color"] is None and attributes["headwear"] == "helmet"
    assert "upper_type" not in attributes
    assert person["attributes_vi"]["upper"] == "áo khoác"


def test_clothes_nest_with_colour_by_day():
    person = schema.validate(
        {"class": "person", "attributes": {"upper_type": "uniform", "upper_color": "blue"}},
        CLEAR_DAY,
    )
    assert person["attributes"]["upper"] == {"type": "uniform", "color": "blue"}
    assert person["attributes_vi"]["upper"] == "đồng phục, xanh dương"


def test_weapon_like_objects_always_need_review():
    obj = schema.validate({"class": "gun_like", "needs_review": False}, CLEAR_DAY)
    assert obj["needs_review"] is True and obj["attributes"]["shape_group"] == "gun_like"
    assert schema.validate({"class": "phone"}, CLEAR_DAY)["needs_review"] is False


def test_text_regions_keep_code_made_legibility():
    small = schema.validate(
        {
            "class": "license_plate",
            "attributes_enabled": False,
            "attributes": {"legibility": "too_small", "needs_ocr": False},
        },
        CLEAR_DAY,
    )
    assert small["attributes"]["legibility"] == "too_small"
    assert small["attributes"]["needs_ocr"] is False
    assert small["attributes"]["region_type"] == "license_plate"
    model_said = schema.validate(
        {"class": "sign", "attributes": {"legibility": "readable"}}, CLEAR_DAY
    )
    assert model_said["attributes"]["legibility"] == "unknown"


def test_unknown_classes_are_refused():
    with pytest.raises(ValueError):
        schema.validate({"class": "spaceship"}, CLEAR_DAY)


def test_validate_does_not_touch_its_input():
    raw = {"class": "person", "attributes": {"upper_type": "jacket"}}
    schema.validate(raw, NIGHT_IR)
    assert raw == {"class": "person", "attributes": {"upper_type": "jacket"}}


def test_scene_fields_are_cleaned_and_scene_disturbed_is_conditional():
    scene = schema.validate_scene(
        {
            "image_type": "close_up",
            "indoor_outdoor": "indoor",
            "place": "home_room",
            "lighting": "sunset",
            "scene_disturbed": "yes",
        }
    )
    assert scene["lighting"] == "unknown" and scene["scene_disturbed"] == "yes"
    assert scene["place_vi"] == "phòng trong nhà" and scene["weather"] == "unknown"
    outdoor = schema.validate_scene(
        {"image_type": "close_up", "indoor_outdoor": "outdoor", "scene_disturbed": "yes"}
    )
    assert outdoor["scene_disturbed"] is None and outdoor["scene_disturbed_vi"] is None
