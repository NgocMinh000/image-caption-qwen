"""The fixes from the field-image analysis: open naming before the options, agreement
over option orders, soft names in descriptions, worn-item verbs, fact lines that keep
details with their object, and one detection per object across label families."""

import copy

from PIL import Image

from app import staged
from app.detection import merge_same_object
from app.profiles import PROFILES
from tests.tests_support import StagedBackend

CONFIG = PROFILES["v3"]["caption"]


def region(identifier, label, box, alternatives=()):
    return {
        "id": identifier,
        "detector_label": label,
        "bbox_pixels": [float(v) for v in box],
        "score": 0.5,
        "alternatives": [{"label": a, "score": s} for a, s in alternatives],
    }


def run_verify(tmp_path, backend, rows):
    ask = staged.Asker(backend, tmp_path, CONFIG)
    views = staged.Views(Image.new("RGB", (400, 300), "white"), CONFIG)
    return staged.verify(ask, views, rows, CONFIG, tmp_path), backend


def test_the_model_names_the_region_before_it_sees_any_option(tmp_path):
    backend = StagedBackend(prefer=["máy hàn"], texts={"Trả lời bằng tên vật": "Đây là máy hàn."})
    (welder,), backend = run_verify(
        tmp_path, backend, [region("w", "fan", [50, 50, 250, 250], [("speaker", 0.2)])]
    )
    assert backend.calls[0][0] == "write" and staged.NAME_QUESTION in backend.calls[0][1]
    assert "máy hàn" in backend.calls[1][1]  # the open name is one of the options
    assert (welder["status"], welder["verified_label"]) == ("corrected", "welding machine")
    assert welder["verification"]["open_name"] == {
        "text": "máy hàn",
        "kind": "label",
        "value": "welding machine",
    }
    assert welder["verification"]["agreement"] == 1.0
    assert len(welder["verification"]["per_order_top"]) == CONFIG["permutations"]


def test_a_name_outside_the_catalog_is_offered_in_the_models_words(tmp_path):
    backend = StagedBackend(
        prefer=["cái dây đeo tai"], texts={"Trả lời bằng tên vật": "Cái dây đeo tai"}
    )
    (loop,), _ = run_verify(tmp_path, backend, [region("m", "earring", [50, 50, 250, 250])])
    assert loop["status"] == "uncertain" and loop["verified_label"] is None
    assert loop["verification"]["reason"] == "unlisted"
    assert "cái dây đeo tai" in loop["description_vi"]


def test_an_open_name_the_catalog_cannot_place_holds_back_a_weak_winner():
    hoe = {"text": "đùi cày", "kind": None, "value": None}
    keys = ["baseball bat", "baton", "hoe", staged.BACKGROUND, staged.NAMED]
    # The LLMDet farmer's hoe: baton 0.58 over every order, the model said "đùi cày".
    weak = staged.decide(
        keys, [0.1, 0.48, 0.2, 0.02, 0.2], "baseball bat", 0.5, named=hoe, strong=0.8
    )
    assert weak["status"] == "uncertain" and weak["reason"] == "named"
    # A clear winner still stands: "bàt bao" was a plastic bag at 0.98.
    bag = {"text": "bàt bao", "kind": None, "value": None}
    clear = staged.decide(
        ["plastic bag", staged.BACKGROUND, staged.NAMED],
        [0.95, 0.02, 0.03],
        "plastic bag",
        0.5,
        named=bag,
        strong=0.8,
    )
    assert clear["status"] == "confirmed"


def test_fixed_appliances_get_no_verbs():
    for label in ("electric lamp", "refrigerator", "air conditioner", "security camera"):
        assert staged.predicates(label) == []
    assert staged.predicates("laptop") == ["dùng", "cầm"]


def test_the_caption_prompt_lists_no_example_places(tmp_path):
    backend = StagedBackend(texts={"Viết 1 đến 3 câu": "Một người đứng."})
    ask = staged.Asker(backend, tmp_path, CONFIG)
    views = staged.Views(Image.new("RGB", (64, 48)), CONFIG)
    person = {
        "id": "p",
        "status": "confirmed",
        "verified_label": "person",
        "description_vi": "Người đàn ông.",
    }
    staged.write_caption(ask, views, [person], [], {"p": [0, 0, 30, 40]}, CONFIG)
    prompt = backend.calls[-1][1]
    assert "lớp học" not in prompt and "không nêu những gì không có" in prompt


def test_open_naming_can_be_switched_off(tmp_path):
    config = {**CONFIG, "open_naming": 0}
    backend = StagedBackend(prefer=["quạt điện"])
    ask = staged.Asker(backend, tmp_path, config)
    views = staged.Views(Image.new("RGB", (400, 300)), config)
    (fan,) = staged.verify(ask, views, [region("f", "fan", [50, 50, 250, 250])], config, tmp_path)
    assert fan["status"] == "confirmed" and fan["verification"]["open_name"] is None
    assert all(kind == "choose" for kind, _ in backend.calls)


def accepted(identifier, label, p, agreement):
    return {
        "id": identifier,
        "status": "corrected",
        "verified_label": label,
        "name_vi": staged.option_text(label),
        "category": "tool_or_weapon_like",
        "verification": {"p": p, "agreement": agreement},
    }


def test_an_unsure_name_is_only_a_hint_and_a_contradicting_description_demotes(tmp_path):
    backend = StagedBackend(
        texts={
            "có thể là rìu": "Cái cuốc có lưỡi sắt.",
            "Vật trong khung đỏ là búa": " có cán gỗ.",
            "có thể là xẻng": "Cây xẻng cán dài.",
        }
    )
    ask = staged.Asker(backend, tmp_path, CONFIG)
    views = staged.Views(Image.new("RGB", (400, 300)), CONFIG)
    rows = [
        region("axe", "axe", [10, 10, 110, 110]),
        region("ham", "hammer", [150, 10, 250, 110]),
        region("sho", "shovel", [10, 150, 110, 250]),
    ]
    objects = [
        accepted("axe", "axe", 0.55, 0.75),  # unsure: no forced prefix
        accepted("ham", "hammer", 0.9, 1.0),  # sure: the name starts the description
        accepted("sho", "shovel", 0.6, 1.0),
    ]
    staged.describe(ask, views, objects, rows, CONFIG)
    axe, hammer, shovel = objects
    assert axe["status"] == "uncertain" and axe["verified_label"] is None
    assert "category" not in axe and "cuốc" in axe["description_vi"]
    assert axe["verification"]["reason"] == "described"
    assert hammer["description_vi"] == "Búa có cán gỗ."
    assert shovel["status"] == "corrected" and shovel["description_vi"] == "Cây xẻng cán dài."
    prompts = [prompt for kind, prompt in backend.calls if kind == "write"]
    assert "có thể là rìu" in prompts[0] and "Vật trong khung đỏ là búa" in prompts[1]


class Wavering(StagedBackend):
    """Prefers one text in even calls and another in odd ones."""

    def __init__(self, even, odd):
        super().__init__()
        self.turn, self.even, self.odd = 0, even, odd

    def letter_probabilities(self, content, letters, system):
        self.prefer = [self.even if self.turn % 2 == 0 else self.odd]
        self.turn += 1
        return super().letter_probabilities(content, letters, system)


def test_a_relation_needs_the_orders_to_agree(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["relation_accept"] = 0.3  # so only the agreement rule can hold it back
    backend = Wavering("cầm cái cuốc", "không tương tác với cái cuốc này")
    ask = staged.Asker(backend, tmp_path, config)
    views = staged.Views(Image.new("RGB", (400, 300)), config)
    objects = [
        {"id": "p", "status": "confirmed", "verified_label": "person", "name_vi": "người"},
        {"id": "h", "status": "corrected", "verified_label": "hoe", "name_vi": "cái cuốc"},
    ]
    boxes = {"p": [0, 0, 100, 300], "h": [40, 100, 90, 250]}
    relations, checked = staged.relate(ask, views, objects, boxes, config)
    assert checked[0]["agreement"] == 0.5
    assert [r["status"] for r in relations] in ([], ["uncertain"])


def test_fact_lines_name_their_object():
    objects = [
        {
            "id": "s",
            "status": "confirmed",
            "verified_label": "scarf",
            "description_vi": "Màu đỏ, buộc quanh eo.",
        },
        {
            "id": "h",
            "status": "corrected",
            "verified_label": "hoe",
            "description_vi": "Cái cuốc có lưỡi sắt.",
        },
    ]
    boxes = {"s": [0, 0, 50, 50], "h": [100, 0, 200, 100]}
    lines, _ = staged.scene_facts(objects, [], boxes)
    assert lines == ["- Cái cuốc có lưỡi sắt.", "- Khăn quàng: Màu đỏ, buộc quanh eo."]


def detected(identifier, label, box, score, alternatives=()):
    return {
        "id": identifier,
        "label": label,
        "bbox_2d": box,
        "score": score,
        "alternatives": [{"label": a, "score": s} for a, s in alternatives],
    }


def test_one_object_with_labels_of_two_families_becomes_one_detection():
    objects = [
        detected("o1", "person", [0, 0, 100, 300], 0.9),
        detected("o2", "stun gun", [80, 100, 300, 140], 0.45, [("hoe", 0.3)]),
        detected("o3", "baseball bat", [82, 102, 298, 142], 0.35),
        detected("o4", "person", [2, 2, 100, 300], 0.5),  # people are never merged
        detected("o5", "stun gun", [84, 101, 300, 141], 0.2),  # same family: NMS's job
        detected("o6", "cup", [400, 0, 420, 20], 0.6),
        detected("o7", "hoe", [85, 101, 300, 141], 0.25),
    ]
    kept, records = merge_same_object(objects, 0.8, 5)
    assert [o["id"] for o in kept] == ["o1", "o2", "o4", "o5", "o6"]
    assert [(r["id"], r["into"]) for r in records] == [("o3", "o2"), ("o7", "o2")]
    hoe = kept[1]
    assert [a["label"] for a in hoe["alternatives"]] == ["hoe", "baseball bat"]
    # The higher of the merged box's score and the label's listed one.
    assert hoe["alternatives"][0] == {"label": "hoe", "score": 0.3, "source": "merged"}


def test_actions_are_a_handling_verb_and_the_thing_after_it():
    assert staged.actions("tay cầm cưa tay màu bạc") == [("cầm cưa tay", "handsaw")]
    assert staged.actions("tập trung vào công việc với bộ phận lưỡi cưa và tay cầm rõ nét") == [
        ("công việc với bộ phận lưỡi cưa", "handsaw")
    ]
    assert staged.actions("tay cầm cưa và dùng búa") == [("dùng búa", "hammer")]
    assert staged.actions("mặc áo đỏ, đeo ba lô, cầm người") == []  # wearing is not handling


def test_the_caption_check_removes_actions_no_relation_confirmed(tmp_path):
    # mechanic-1: the saw hung on the wall; the caption put it in both men's hands.
    draft = (
        "Người đàn ông áo nâu tay cầm cưa tay màu bạc. "
        "Người kia tập trung vào công việc với bộ phận lưỡi cưa. "
        "Một người cầm hai túi trái cây."
    )
    backend = StagedBackend(prefer=["có"], texts={"Bản nháp": draft})  # the rewrite ignores it
    objects = [
        {"id": "p", "status": "confirmed", "verified_label": "person"},
        {"id": "s", "status": "confirmed", "verified_label": "handsaw"},
        {"id": "b", "status": "confirmed", "verified_label": "plastic bag"},
    ]
    relations = [{"subject_id": "p", "object_id": "b", "status": "confirmed"}]
    caption, report = staged.check_caption(
        staged.Asker(backend, tmp_path, CONFIG),
        staged.Views(Image.new("RGB", (64, 48)), CONFIG),
        draft,
        [],
        objects,
        "- Người đàn ông.\n- Cưa tay màu bạc.",
        {"people": 1, "things": ["cưa tay"]},
        CONFIG,
        relations,
    )
    # Only the clauses with the saw go; holding the bag is confirmed (one family with
    # the handbag "túi" names).
    assert caption == "Một người cầm hai túi trái cây."  # no clause without the saw remained
    assert [a["phrase"] for a in report["actions"]] == [
        "cầm cưa tay",
        "công việc với bộ phận lưỡi cưa",
    ]
    assert report["rewritten"] and len(report["dropped"]) == 2
    rewrite = [prompt for kind, prompt in backend.calls if kind == "write"][-1]
    assert "Không ai đang: cầm cưa tay, công việc với bộ phận lưỡi cưa" in rewrite


def test_only_the_clause_with_the_action_is_cut():
    draft = (
        "Người đàn ông mặc áo sơ mi nâu cúi đầu chăm chú vào máy móc, tay cầm cưa tay màu "
        "bạc đang thao tác kỹ lưỡng. Người kia mặc áo thun tím cũng cúi thấp người, tập "
        "trung vào công việc với bộ phận lưỡi cưa và tay cầm rõ nét. Cả hai cùng làm việc "
        "với máy móc trong không gian tối."
    )
    caption, cut = staged.drop_clauses(draft, lambda x: staged.unsupported_actions(x, set()))
    assert caption == (
        "Người đàn ông mặc áo sơ mi nâu cúi đầu chăm chú vào máy móc. Người kia mặc áo thun "
        "tím cũng cúi thấp người. Cả hai cùng làm việc với máy móc trong không gian tối."
    )
    assert len(cut) == 2
