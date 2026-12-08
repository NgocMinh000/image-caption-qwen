"""v3 staged captioning (P1-P5): verify, dedup, describe, relate, write, check."""

import json
import uuid

import pytest
from PIL import Image

from app import staged
from app.constrained import parse_slots
from app.detection import label_alternatives
from app.grounding_catalog import LABEL_VI
from app.profiles import PROFILES, resolve
from app.selection import select_regions
from tests.tests_support import EchoDetector, StagedBackend

CONFIG = PROFILES["v3"]["caption"]
PERSON_TEXT = staged.option_text("person")
BACKGROUND_TEXT = staged.SPECIAL_TEXT[staged.BACKGROUND]


def row(identifier, label, box, alternatives=(), score=0.5):
    return {
        "id": identifier,
        "detector_label": label,
        "bbox_pixels": [float(v) for v in box],
        "score": score,
        "alternatives": [{"label": a, "score": s} for a, s in alternatives],
    }


# --- B1: options and decisions ---------------------------------------------------
def test_options_mix_detector_owl_alternatives_synonyms_and_special_answers():
    hoe = staged.candidates(row("h", "stun gun", [0, 0, 1, 1], [("hoe", 0.4), ("person", 0.6)]))
    assert hoe == ["stun gun", "hoe", staged.BACKGROUND, staged.OTHER]  # no "person" for a thing
    bag = staged.candidates(row("b", "backpack", [0, 0, 1, 1], [("suitcase", 0.2), ("cup", 0.01)]))
    assert bag[:2] == ["backpack", "suitcase"] and "cup" not in bag  # below min score
    assert sum(label in ("handbag", "shoulder bag", "briefcase", "wallet") for label in bag) == 2
    person = staged.candidates(row("p", "person", [0, 0, 1, 1], [("person", 0.9), ("coat", 0.3)]))
    assert person == ["person", "coat", staged.DEPICTION, staged.BACKGROUND, staged.OTHER]
    many = [(label, 0.5) for label in ("cup", "mug", "bowl", "plate", "jar", "box", "basket")]
    assert len(staged.candidates(row("x", "bottle", [0, 0, 1, 1], many))) == CONFIG["max_options"]


def test_option_orders_are_seeded_and_the_second_is_the_reverse():
    keys = ["a", "b", "c", "d"]
    first, second = staged.permutations(keys, 2, 0, "obj-1")
    assert second == first[::-1] and sorted(first) == keys
    assert staged.permutations(keys, 2, 0, "obj-1") == [first, second]
    assert len(staged.permutations(keys, 3, 0, "obj-1")) == 3
    four = staged.permutations(keys, 4, 0, "obj-1")
    assert four[2] == first[2:] + first[:2] and four[3] == four[2][::-1]
    # Over the four orders every option sits in every position once.
    for key in keys:
        assert sorted(order.index(key) for order in four) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("keys", "probs", "detector", "expected"),
    [
        (
            ["hoe", "stun gun", "@background", "@other"],
            [0.8, 0.1, 0.05, 0.05],
            "stun gun",
            ("corrected", "hoe"),
        ),
        (
            ["car", "taxi", "@background", "@other"],
            [0.3, 0.3, 0.2, 0.2],
            "car",
            ("confirmed", "car"),
        ),  # synonyms add up: 0.6 for the car family
        (["backpack", "@background", "@other"], [0.2, 0.7, 0.1], "backpack", ("rejected", None)),
        (
            ["person", "@depiction", "@background", "@other"],
            [0.2, 0.7, 0.05, 0.05],
            "person",
            ("rejected", None),
        ),
        (["chisel", "@background", "@other"], [0.4, 0.3, 0.3], "chisel", ("uncertain", None)),
        (["chisel", "@background", "@other"], [0.2, 0.1, 0.7], "chisel", ("uncertain", None)),
    ],
)
def test_status_comes_from_the_family_probability(keys, probs, detector, expected):
    verdict = staged.decide(keys, probs, detector, 0.5)
    assert (verdict["status"], verdict["label"]) == expected


def orders_of(*rows):
    return [dict(row) for row in rows]


def test_depiction_rejects_a_person_only_when_sure():
    keys = ["person", staged.DEPICTION, staged.BACKGROUND, staged.OTHER]
    # p(depiction) 0.59 on a real farmer: decided again without it, the person stays.
    unsure = staged.decide(keys, [0.35, 0.59, 0.03, 0.03], "person", 0.5, depiction_reject=0.8)
    assert unsure["status"] == "confirmed" and unsure["p"] == pytest.approx(0.35 / 0.41)
    sure = staged.decide(keys, [0.1, 0.86, 0.02, 0.02], "person", 0.5, depiction_reject=0.8)
    assert sure["status"] == "rejected"


def test_a_winner_that_flips_with_the_option_order_is_uncertain():
    keys = ["hoe", "axe", staged.BACKGROUND, staged.OTHER]
    # The LLMDet farmer's hoe: one order says hoe 0.53, the other axe 0.97.
    flips = orders_of(
        {"hoe": 0.9, "axe": 0.05, "@background": 0.03, "@other": 0.02},
        {"hoe": 0.9, "axe": 0.05, "@background": 0.03, "@other": 0.02},
        {"hoe": 0.01, "axe": 0.97, "@background": 0.01, "@other": 0.01},
        {"hoe": 0.05, "axe": 0.9, "@background": 0.03, "@other": 0.02},
    )
    probs = [sum(o[k] for o in flips) / 4 for k in keys]
    verdict = staged.decide(keys, probs, "axe", 0.4, per_order=flips, agree=0.75)
    assert verdict["status"] == "uncertain" and verdict["reason"] == "order"
    assert verdict["agreement"] == 0.5
    # Synonyms count as one answer per order: hoe in one order, rake in the next.
    rake = orders_of(
        {"hoe": 0.8, "rake": 0.1, "@background": 0.1},
        {"hoe": 0.1, "rake": 0.8, "@background": 0.1},
    )
    steady = staged.decide(
        ["hoe", "rake", "@background"], [0.45, 0.45, 0.1], "hoe", 0.5, per_order=rake, agree=1.0
    )
    assert steady["status"] == "confirmed" and steady["agreement"] == 1.0
    # Background that does not hold over the orders does not reject the box.
    split = orders_of({"cup": 0.3, "@background": 0.7}, {"cup": 0.6, "@background": 0.4})
    loose = staged.decide(
        ["cup", "@background"], [0.45, 0.55], "cup", 0.5, per_order=split, agree=0.75
    )
    assert loose["status"] == "uncertain"


def test_the_open_name_joins_the_options_and_can_overrule_them():
    welder = row("w", "fan", [0, 0, 1, 1], [("air conditioner", 0.2)])
    named = {"text": "máy hàn", "kind": "label", "value": "welding machine"}
    keys = staged.candidates(welder, named=named)
    assert keys[:3] == ["fan", "welding machine", "air conditioner"] and staged.OTHER in keys
    # A name the catalog cannot place is offered in the model's own words.
    loop = {"text": "cái dây đeo tai", "kind": None, "value": None}
    keys = staged.candidates(row("m", "earring", [0, 0, 1, 1]), named=loop)
    assert staged.NAMED in keys and staged.OTHER not in keys
    verdict = staged.decide(
        ["earring", staged.BACKGROUND, staged.NAMED], [0.2, 0.1, 0.7], "earring", 0.5, named=loop
    )
    assert verdict["status"] == "uncertain" and verdict["reason"] == "unlisted"
    sign = {"text": "biển quảng cáo", "kind": "outside", "value": "biển quảng cáo"}
    out = staged.decide(
        ["person", staged.BACKGROUND, staged.NAMED], [0.1, 0.1, 0.8], "person", 0.5, named=sign
    )
    assert out["status"] == "rejected"
    # Options say fan (0.75) but the model called it a welding machine: not sure.
    keys = ["fan", "welding machine", staged.BACKGROUND, staged.OTHER]
    said = staged.decide(keys, [0.75, 0.15, 0.05, 0.05], "fan", 0.5, named=named, strong=0.8)
    assert said["status"] == "uncertain" and said["reason"] == "named"
    assert (
        staged.decide(keys, [0.85, 0.05, 0.05, 0.05], "fan", 0.5, named=named, strong=0.8)["status"]
        == "confirmed"
    )
    # "person" stays off a thing's options even when the open answer names a person.
    bag = staged.candidates(
        row("b", "handbag", [0, 0, 1, 1]),
        named={"text": "người phụ nữ", "kind": "label", "value": "person"},
    )
    assert "person" not in bag and staged.OTHER in bag


def test_open_names_are_cleaned_to_a_few_words():
    assert staged.clean_name("Đây là máy hàn điện.") == "máy hàn điện"
    assert staged.clean_name('"Cái cuốc" (dụng cụ làm vườn)\nThêm') == "cái cuốc"
    assert staged.clean_name("một hai ba bốn năm sáu bảy tám") == "một hai ba bốn năm sáu"
    assert staged.clean_name("") == ""


def test_position_bias_is_averaged_out_over_an_order_and_its_reverse(tmp_path):
    biased = StagedBackend(first_letter_bias=40.0)  # always says "A"
    ask = staged.Asker(biased, tmp_path, CONFIG)
    keys = ["hoe", "stun gun", staged.BACKGROUND, staged.OTHER]
    probs, _ = ask.choose([], "?", keys, {k: staged.option_text(k) for k in keys}, "r", "t")
    assert max(probs) < 0.5  # the bias split between two options, no status from it
    assert len(biased.calls) == CONFIG["permutations"] and abs(sum(probs) - 1) < 1e-9
    logged = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [e["order"] for e in logged][0] == [e["order"] for e in logged][1][::-1]


# --- B2: duplicates --------------------------------------------------------------
def test_relabelled_overlaps_become_duplicates_but_people_inside_people_do_not():
    def verified(identifier, label, p):
        return {
            "id": identifier,
            "status": "confirmed",
            "verified_label": label,
            "duplicate_of": None,
            "verification": {"p": p},
        }

    objects = [
        verified("hoe", "hoe", 0.9),
        verified("pick", "hoe", 0.6),  # the pickaxe box, verified as the same hoe
        verified("adult", "person", 0.9),
        verified("child", "person", 0.8),
    ]
    boxes = {
        "hoe": [100, 50, 140, 190],
        "pick": [102, 52, 139, 150],
        "adult": [0, 0, 100, 300],
        "child": [10, 150, 60, 290],  # inside the adult's box
    }
    staged.mark_duplicates(objects, boxes)
    assert [(o["id"], o["status"], o["duplicate_of"]) for o in objects] == [
        ("hoe", "confirmed", None),
        ("pick", "duplicate", "hoe"),
        ("adult", "confirmed", None),
        ("child", "confirmed", None),
    ]


# --- B3: descriptions ------------------------------------------------------------
def test_person_template_values_make_one_sentence():
    values = parse_slots(
        "Người: phụ nữ\nTóc: đen dài\nÁo: khoác xanh\nQuần hoặc váy: jean\nMũ: không thấy\n"
        "Phụ kiện: ba lô\nTư thế: đứng\nThừa: x",
        staged.PERSON_SLOTS,
    )
    assert values["Mũ"] is None and "Thừa" not in values
    assert staged.person_sentence(values) == (
        "Người phụ nữ, đứng; tóc đen dài; mặc áo khoác xanh, quần jean; mang ba lô."
    )
    assert staged.person_sentence(dict.fromkeys(staged.PERSON_SLOTS)) == "Người."


def test_read_text_is_removed_from_descriptions():
    from app.naming import strip_read_text

    text, removed = strip_read_text("Ba lô đen có logo 'VANS' và chữ TAYLORS.")
    assert removed == ["VANS", "TAYLORS"] and "VANS" not in text and "TAYLORS" not in text


# --- B4: interactions ------------------------------------------------------------
def test_pairs_need_touching_boxes_and_verbs_fit_the_object():
    people = [{"id": "p", "verified_label": "person"}]
    things = [
        {"id": "bag", "verified_label": "backpack"},
        {"id": "far", "verified_label": "phone"},
        {"id": "shirt", "verified_label": "shirt"},
    ]
    boxes = {
        "p": [0, 0, 100, 300],
        "bag": [20, 40, 80, 120],
        "far": [400, 0, 420, 20],
        "shirt": [10, 50, 90, 150],
    }
    pairs = staged.propose_pairs(people, things, boxes)
    assert [(s, o) for _, s, o in pairs] == [("p", "bag")]  # far away; clothes not asked
    assert staged.predicates("backpack") == ["đeo", "cầm"]
    assert staged.predicates("bicycle")[0] == "đi"
    assert staged.predicates("shirt") == []
    # Worn things: only the wearing verb against "no interaction".
    assert staged.predicates("watch") == ["đeo"] and staged.predicates("hat") == ["đội"]
    assert staged.predicates("face mask") == ["đeo"]


# --- B5-B6: caption check --------------------------------------------------------
def test_caption_check_asks_rewrites_and_drops_unverified_things(tmp_path):
    backend = StagedBackend(
        prefer=["không"],  # every yes/no question: no
        texts={"Bản nháp": "Một người đeo ba lô. Bên cạnh có vali."},
    )
    ask = staged.Asker(backend, tmp_path, CONFIG)
    views = staged.Views(Image.new("RGB", (64, 48)), CONFIG)
    objects = [
        {"id": "p", "status": "confirmed", "verified_label": "person"},
        {"id": "b", "status": "confirmed", "verified_label": "backpack"},
    ]
    caption, report = staged.check_caption(
        ask,
        views,
        "Một người đeo ba lô, kéo vali.",
        ["BAKERY"],
        objects,
        "- Người phụ nữ; mặc áo khoác xanh.",
        {"people": 1, "things": ["ba lô"]},
        CONFIG,
    )
    assert caption == "Một người đeo ba lô."
    assert report["rewritten"] and report["dropped"] == ["Bên cạnh có vali."]
    assert [c["label"] for c in report["checks"]] == ["suitcase"]  # "kéo" is a verb here
    assert report["read_text_removed"] == ["BAKERY"]
    # Clothes the facts name need no question.
    assert staged.unsupported_terms("Người mặc áo khoác xanh.", {"person", "jacket"}) == []


def test_caption_falls_back_to_counts_when_nothing_holds(tmp_path):
    backend = StagedBackend(prefer=["không"], texts={"Bản nháp": "Có vali."})
    caption, report = staged.check_caption(
        staged.Asker(backend, tmp_path, CONFIG),
        staged.Views(Image.new("RGB", (64, 48)), CONFIG),
        "Có vali.",
        [],
        [],
        "",
        {"people": 2, "things": ["xe đạp"]},
        CONFIG,
    )
    assert caption == "Trong cảnh có 2 người và một xe đạp." and report["fallback"]


# --- the whole staged run ----------------------------------------------------------
def farm_rows():
    return [
        row("p1", "person", [10, 10, 110, 310], [("person", 0.9)]),
        row("h1", "stun gun", [90, 60, 140, 300], [("hoe", 0.4)]),
        row("h2", "pickaxe", [92, 62, 139, 250], [("hoe", 0.3)]),
        row("b1", "backpack", [30, 50, 90, 130]),
        row("s1", "chisel", [300, 200, 330, 240]),
        row("p2", "person", [400, 10, 412, 34]),  # far away
    ]


def farm_backend():
    return StagedBackend(
        prefer=[
            PERSON_TEXT,
            "cái cuốc",
            "ba lô",
            BACKGROUND_TEXT,
            "đeo ba lô",
            "cầm cái cuốc",
            "có",
        ],
        texts={
            "person": "Người: phụ nữ\nTóc: đen\nÁo: sơ mi trắng\nQuần hoặc váy: không thấy\n"
            "Mũ: nón lá\nPhụ kiện: (túi, ba lô, kính, khẩu trang, đồng hồ)\nTư thế: đứng",
            "Vật trong khung đỏ là cái cuốc": " có lưỡi sắt, cán gỗ dài. Thêm câu.",
            "Vật trong khung đỏ là ba lô": " màu đen có chữ 'VANS'",
            "Viết 1 đến 3 câu": "Ảnh 1: Một người phụ nữ cầm cái cuốc trên ruộng.",
        },
    )


def test_staged_run_verifies_describes_relates_and_writes(tmp_path):
    backend = farm_backend()
    image = Image.new("RGB", (480, 320), "white")
    result = staged.run(backend, image, farm_rows(), tmp_path, CONFIG)
    objects = {o["id"]: o for o in result["objects"]}
    assert {k: (o["status"], o["verified_label"]) for k, o in objects.items()} == {
        "p1": ("confirmed", "person"),
        "h1": ("corrected", "hoe"),
        "h2": ("duplicate", "hoe"),
        "b1": ("confirmed", "backpack"),
        "s1": ("rejected", None),  # the background answer won
        "p2": ("confirmed", "person"),
    }
    assert objects["h1"]["category"] == "tool_or_weapon_like"
    assert objects["h2"]["duplicate_of"] == "h1" and "category" not in objects["h2"]
    assert objects["h1"]["description_vi"] == "Cái cuốc có lưỡi sắt, cán gỗ dài."
    assert objects["b1"]["description_vi"] == "Ba lô màu đen có chữ."
    assert objects["b1"]["read_text_removed"] == ["VANS"]
    assert (
        objects["p1"]["description_vi"]
        == "Người phụ nữ, đứng; tóc đen; mặc áo sơ mi trắng; đội nón lá."
    )
    assert objects["p1"]["attributes_vi"]["Mũ"] == "nón lá"
    assert objects["p1"]["attributes_vi"]["Phụ kiện"] is None  # the copied hint
    assert objects["p2"]["too_small"] and "quá nhỏ" in objects["p2"]["description_vi"]
    relations = {(r["subject_id"], r["predicate_vi"], r["object_id"]) for r in result["relations"]}
    assert relations == {("p1", "đeo", "b1"), ("p1", "cầm", "h1")}
    assert all(r["status"] == "confirmed" for r in result["relations"])
    assert result["caption"] == "Một người phụ nữ cầm cái cuốc trên ruộng."  # prefix gone
    # 6 open names + 1 person + 2 things + caption
    assert result["usage"]["generations"] == 10
    assert (tmp_path / "crops" / "h1.jpg").is_file()
    writes = [prompt for kind, prompt in backend.calls if kind == "write"]
    facts = writes[-1]
    assert "đang đeo ba lô, cầm cái cuốc" in facts and "người khác ở xa" in facts
    assert "R1" not in json.dumps(backend.calls, ensure_ascii=False)


def test_v3_pipeline_splits_verified_objects_from_candidates(tmp_path):
    from app.pipeline import run_image

    class FarmDetector(EchoDetector):
        def detect(self, source, image, group, thresholds, on_forward, labels=None):
            on_forward("started")
            on_forward("completed")
            if source != "owlv2":
                return {"boxes": [], "scores": [], "text_labels": []}
            boxes = [[10, 10, 110, 310], [90, 60, 140, 300], [30, 50, 90, 130]]
            labels_out = ["person", "stun gun", "backpack"]
            import numpy

            catalog = list(labels)
            probs = numpy.full((3, len(catalog)), 0.01)
            probs[1, catalog.index("hoe")] = 0.4
            return {
                "boxes": boxes,
                "scores": [0.9, 0.5, 0.6],
                "text_labels": labels_out,
                "patches": {"boxes": numpy.array(boxes, float), "probs": probs, "labels": catalog},
            }

    source = tmp_path / "farm.png"
    Image.new("RGB", (480, 320), "white").save(source)
    stages = []
    result = run_image(
        source,
        tmp_path,
        tmp_path / str(uuid.uuid4()),
        detector_factory=FarmDetector,
        caption_loader=lambda _: farm_backend(),
        on_event=lambda stage, **_: stages.append(stage),
    )
    assert result["profile"]["name"] == "v3" and result["caption_mode"] == "staged"
    assert stages[3:] == ["load_caption", "verify", "describe", "relate", "write", "check", "done"]
    hoe = next(o for o in result["objects"] if o["label"] == "stun gun")
    assert hoe["status"] == "corrected" and hoe["verified_label"] == "hoe"
    assert {"label": "hoe", "score": 0.4} in hoe["alternatives"]
    assert result["groups"]["tool_or_weapon_like"] == [hoe["id"]]
    assert result["relations"] and result["result_layout"] == "objects-candidates-groups-v1"


# --- selection, detection, profiles --------------------------------------------------
def test_people_have_their_own_cap_beside_the_region_limit():
    people = [
        {"id": f"p{i}", "label": "person", "bbox_2d": [i * 30, 0, i * 30 + 20, 50], "score": 0.9}
        for i in range(5)
    ]
    things = [
        {"id": f"c{i}", "label": "cup", "bbox_2d": [i * 30, 100, i * 30 + 20, 150], "score": 0.9}
        for i in range(3)
    ]
    kept, skipped = select_regions(people + things, limit=2, max_people=4)
    ids = [o["id"] for o in kept]
    assert sum(i.startswith("p") for i in ids) == 4 and sum(i.startswith("c") for i in ids) == 2
    assert {s["reason"] for s in skipped} == {"region_limit"}
    kept, _ = select_regions(people + things, limit=2)  # without the cap: 2 in all
    assert len(kept) == 2


def test_label_alternatives_rank_owl_scores_of_overlapping_patches():
    import numpy

    patches = {
        "boxes": numpy.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float),
        "probs": numpy.array([[0.1, 0.5, 0.0], [0.3, 0.2, 0.0], [0.9, 0.9, 0.9]]),
        "labels": ["hoe", "stun gun", "Cell Phone"],
    }
    assert label_alternatives([0, 0, 10, 10], [patches], k=2) == [
        {"label": "stun gun", "score": 0.5},
        {"label": "hoe", "score": 0.3},
    ]
    assert label_alternatives([200, 200, 210, 210], [patches]) == []


def test_owl_forward_keeps_its_detections_and_adds_every_patch_score():
    import torch

    from app.detection import DetectionBackend

    class Processor:
        def __call__(self, **kwargs):
            class Inputs(dict):
                def to(self, device):
                    return self

            return Inputs()

        def post_process_grounded_object_detection(
            self, output, threshold, target_sizes, text_labels
        ):
            assert threshold < 0  # every patch
            return [
                {
                    "boxes": torch.tensor([[0.0, 0, 5, 5], [1, 1, 9, 9], [2, 2, 4, 4]]),
                    "scores": torch.tensor([0.1, 0.5, 0.3]),
                    "text_labels": ["hoe", "rake", "hoe"],
                }
            ]

    class Owl:
        def __call__(self, **kwargs):
            class Output:
                logits = torch.zeros(1, 3, 2)

            return Output()

    backend = DetectionBackend("models", device="cpu")
    backend.processor, backend.owl = Processor(), Owl()
    raw = backend.detect(
        "owlv2",
        Image.new("RGB", (10, 10)),
        "all",
        {"owl_threshold": 0.16},
        lambda e: None,
        labels=("hoe", "rake"),
    )
    assert raw["text_labels"] == ["rake", "hoe"] and raw["scores"] == pytest.approx([0.5, 0.3])
    assert raw["patches"]["probs"].shape == (3, 2) and raw["patches"]["boxes"].shape == (3, 4)


def test_v3_overrides_are_checked_and_typed():
    profile = resolve("v3", {"accept": 0.6, "max_people": 8, "permutations": 1})
    assert profile["caption"]["accept"] == 0.6 and profile["selection"]["max_people"] == 8
    with pytest.raises(ValueError, match="within"):
        resolve("v3", {"accept": 2})
    with pytest.raises(ValueError, match="Unknown override"):
        resolve("v3", {"thinking": True})


def test_web_lists_the_stages_of_each_profile():
    from app.web import stages_of

    assert stages_of("v3")[-6:] == ["verify", "describe", "relate", "write", "check", "done"]


def test_every_option_and_verb_has_vietnamese_text():
    for label in LABEL_VI:
        assert staged.option_text(label)
        for verb in staged.predicates(label):
            assert verb and verb == verb.strip()


def test_run_field_runs_each_image_once_and_resumes(tmp_path, monkeypatch, capsys):
    import subprocess

    from scripts import run_field

    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.png", "notes.txt"):
        (images / name).write_bytes(b"x")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        image = command[command.index("--image") + 1]
        if image.endswith("b.png"):
            return subprocess.CompletedProcess(command, 1, "", "Traceback\nValueError: boom")
        return subprocess.CompletedProcess(command, 0, 'log\n{"caption": "Người."}\n', "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = tmp_path / "out"
    argv = ["run_field.py", "--images", str(images), "--output", str(out), "--profile", "v3"]
    monkeypatch.setattr("sys.argv", argv)
    run_field.main()
    assert json.loads((out / "a.json").read_text())["caption"] == "Người."
    assert not (out / "b.json").exists()
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert [(r["image"], r["exit"], r["error"]) for r in rows] == [
        ("a.jpg", 0, None),
        ("b.png", 1, "ValueError: boom"),
    ]
    assert calls[0][calls[0].index("--profile") + 1] == "v3"
    run_field.main()  # a.json exists: only b runs again
    assert len(calls) == 3 and "a.jpg" not in calls[-1][calls[-1].index("--image") + 1]


# --- the real backend primitives on a tiny random Qwen3.5 -------------------------
def tiny_backend():
    from pathlib import Path

    pytest.importorskip("transformers")
    from transformers import AutoProcessor

    from app.qwen_backend import QwenBackend, configure_stop_tokens
    from tests.tests_support import tiny_model

    processor = AutoProcessor.from_pretrained(
        Path(__file__).parents[1] / "assets/region-token-processor",
        local_files_only=True,
        min_pixels=200704,
        max_pixels=602112,
    )
    model = tiny_model(real_tokens=True)
    configure_stop_tokens(model, processor.tokenizer)
    return QwenBackend(model, processor, {})


def test_letter_probabilities_score_one_forward_over_the_letters():
    backend = tiny_backend()
    picture = staged.sized(Image.new("RGB", (96, 64), "white"), 16)
    answer = backend.letter_probabilities(
        ["Ảnh:", picture, "A. ba lô\nB. vali\nC. nền"], "ABC", "s"
    )
    assert len(answer["probs"]) == 3 and abs(sum(answer["probs"]) - 1) < 1e-5
    assert 0 < answer["mass"] <= 1
    with pytest.raises(ValueError, match="single tokens"):
        backend.letter_probabilities([picture, "?"], ["A", "Tóc:"], "s")


def test_person_template_is_forced_during_real_generation():
    backend = tiny_backend()
    picture = staged.sized(Image.new("RGB", (96, 64), "white"), 16)
    answer = backend.write(
        [picture, "Tả người."],
        "s",
        len(staged.PERSON_SLOTS) * 8,
        template={"slots": staged.PERSON_SLOTS, "max_value_tokens": 4},
    )
    lines = answer["text"].split("\n")
    # Random weights write nonsense values, but every slot is there, in order, once.
    assert [line.split(":")[0] for line in lines] == list(staged.PERSON_SLOTS)
    assert answer["stop"] == "end_of_turn"


def test_answer_prefix_starts_the_generated_description():
    backend = tiny_backend()
    picture = staged.sized(Image.new("RGB", (96, 64), "white"), 16)
    answer = backend.write([picture, "Tả."], "s", 3, answer_prefix="Ba lô")
    assert answer["text"].startswith("Ba lô") and answer["tokens"] <= 3


def test_stop_tokens_end_the_assistant_turn():
    """A config-derived EOS can be <|endoftext|> only, which the chat template never
    emits at the end of a turn; generation must also stop at <|im_end|>."""
    backend = tiny_backend()
    tokenizer = backend.processor.tokenizer
    stops = backend.model.generation_config.eos_token_id
    assert stops[0] == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert backend.model.generation_config.pad_token_id == stops[1]
