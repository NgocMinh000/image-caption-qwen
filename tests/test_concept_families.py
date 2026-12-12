"""Near-synonym families used to drop duplicate boxes before captioning."""

from collections import Counter

import pytest

from app.grounding_catalog import CONCEPT_FAMILIES, GROUP_LABELS
from app.selection import select_regions
from app.vision_results import canonical, concept


def test_every_family_label_is_a_catalog_label_and_appears_once():
    catalog = {canonical(label) for labels in GROUP_LABELS.values() for label in labels}
    members = [label for labels in CONCEPT_FAMILIES.values() for label in labels]
    assert set(members) <= catalog
    assert not [label for label, n in Counter(members).items() if n > 1]
    assert all(len(labels) > 1 for labels in CONCEPT_FAMILIES.values())


@pytest.mark.parametrize(
    "a,b",
    [
        ("knife", "kitchen knife"),
        ("car", "Taxi"),
        ("truck", "fire truck"),
        ("paper", "sheet of paper"),
        ("motorcycle", "scooter"),
        ("pistol", "rifle"),  # one v4 class: gun_like
        ("phone", "cell phone"),  # alias still applies
    ],
)
def test_near_synonyms_share_a_concept(a, b):
    assert concept(a) == concept(b)


@pytest.mark.parametrize(
    "a,b",
    [("door", "window"), ("person", "backpack"), ("knife", "baton"), ("car", "pickup truck")],
)
def test_distinct_objects_stay_distinct(a, b):
    assert concept(a) != concept(b)


def box(identifier, label, bbox, score):
    return {"id": identifier, "label": label, "bbox_2d": bbox, "score": score}


def test_overlapping_near_synonyms_are_merged_but_separate_objects_are_not():
    objects = [
        box("dino-knife", "knife", [10, 10, 50, 30], 0.55),
        box("owl-kitchen-knife", "kitchen knife", [11, 10, 50, 31], 0.7),
        box("other-knife", "dagger", [200, 200, 240, 220], 0.6),  # far away
        box("bag", "handbag", [60, 60, 80, 90], 0.5),
        box("purse-on-bag", "purse", [60, 61, 80, 90], 0.45),
        box("backpack", "backpack", [60, 60, 80, 90], 0.9),  # another class
    ]
    selected, skipped = select_regions(objects)
    assert [o["id"] for o in selected] == ["owl-kitchen-knife", "other-knife", "bag", "backpack"]
    assert {(s["id"], s["kept_id"], s["concept"]) for s in skipped} == {
        ("dino-knife", "owl-kitchen-knife", "blade_like"),
        ("purse-on-bag", "bag", "handbag"),
    }
    assert skipped[0]["label"] and skipped[0]["kept_label"]
