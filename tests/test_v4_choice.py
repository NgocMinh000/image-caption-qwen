"""object_check "choice", weapon choice, weak_source and caption_style "grouped"."""

from app import caption_v4, object_check
from app.profiles import resolve


def test_class_options_put_a_lookalike_first():
    legacy = object_check.class_options(["backpack", "handbag"])
    assert legacy == ("backpack", "handbag", "background", "other")
    choice = object_check.class_options(["backpack", "handbag"], "choice")
    assert choice == (
        "part_of_person",
        "backpack",
        "handbag",
        "background",
        "other",
    )
    assert object_check.class_options(["person"], "choice")[:2] == ("not_real_person", "person")


def test_a_lookalike_rejects_the_box():
    assert object_check.decide("vehicle_door", 0.99, ["door"], 0.5) == (
        "rejected",
        "lookalike_vehicle_door",
    )


def test_weapon_choice_options():
    options = object_check.trace_options("stick_like")
    assert "stick_like" in options and "fixed_part" in options
    assert options[0] != "stick_like"


def test_weak_source_rule():
    rule = {"source": "owlv2", "max_score": 0.22, "min_p": 0.95}
    weak = {"score_source": "owlv2", "score": 0.18}
    assert object_check.weak_source(weak, "backpack", 0.9, rule)
    assert not object_check.weak_source(weak, "backpack", 0.99, rule)
    assert not object_check.weak_source({**weak, "score_source": "fused"}, "backpack", 0.9, rule)
    assert not object_check.weak_source(weak, "sign", 0.9, rule)
    assert not object_check.weak_source(weak, "backpack", 0.9, None)


def test_text_regions_keep_the_legacy_question():
    classes = ["screen_text", "tablet"]
    assert object_check.class_options(classes, "choice") == object_check.class_options(classes)
    with_text = ["tablet", "screen_text"]
    assert object_check.class_options(with_text, "choice") == object_check.class_options(with_text)
    assert object_check.question(classes, {}, False, style="choice") == object_check.question(
        classes, {}, False
    )


def obj(id_, cls, group, area, **extra):
    attributes = extra.pop("attributes", {})
    return {
        "id": id_,
        "class": cls,
        "group": group,
        "status": "confirmed",
        "area_ratio": area,
        "attributes_enabled": True,
        "attributes": attributes,
        **extra,
    }


def test_grouped_facts_attach_and_count():
    scene = {"place": "yard_gate", "weather": "none_visible", "indoor_outdoor": "outdoor"}
    objects = [
        obj("p1", "person", "person", 0.2, attributes={"pose": "standing"}),
        obj("b1", "backpack", "personal_item", 0.02, parent_id="p1",
            attributes={"color": "black", "placement": "worn"}),
        obj("t1", "plastic_bag", "personal_item", 0.01, attributes={"color": "white"}),
        obj("t2", "plastic_bag", "personal_item", 0.01, attributes={"color": "white"}),
    ]  # fmt: skip
    lines, counts = caption_v4.grouped_facts(scene, objects, [], [])
    text = "\n".join(lines)
    assert "cổng" not in lines[0] and "sân" in lines[0] and "không thấy" not in lines[0]
    assert "cầm hoặc đeo ba lô đen" in text
    assert "2 túi ni lông trắng" in text
    assert counts["classes"]["plastic_bag"] == 2


def test_checker_allows_words_of_the_facts():
    context = {"classes": {"plastic_bag": 1}, "people": 0, "colors": {}, "infrared": False}
    caption = "Một túi ni lông nằm trước cửa hàng."
    assert ("unsupported", "cửa") in caption_v4.problems_in(caption, context)
    context["allowed"] = "- túi ni lông trắng."
    assert caption_v4.problems_in(caption, context) == []


def test_budget_cut_caption_ends_at_a_sentence():
    assert caption_v4.last_sentence_end("Một người đứng. Người thứ hai cầm") == "Một người đứng."


def test_profile_flags():
    config = resolve(
        "v4",
        {
            "object_check": "choice",
            "weapon_check": "choice",
            "weak_source": "owlv2:0.22:0.95",
            "caption_style": "grouped",
            "caption_max_tokens": "320",
        },
    )["caption"]
    assert config["weak_source"] == {"source": "owlv2", "max_score": 0.22, "min_p": 0.95}
    assert config["caption_max_tokens"] == 320
    defaults = resolve("v4")["caption"]
    assert (defaults["object_check"], defaults["caption_style"]) == ("choice", "grouped")
    legacy = resolve("v4", {"object_check": "legacy", "weak_source": "off"})["caption"]
    assert (legacy["object_check"], legacy["weak_source"]) == ("legacy", None)
