"""G4-G5: per-object JSON verdicts, the caption check, and the whole v4 run."""

import json

import pytest
from PIL import Image

from app import caption_v4, object_check
from app.profiles import resolve
from app.schema import CLASS_GROUP
from tests.tests_support import EnumBackend


# --- G4: candidates, prompt, template ------------------------------------------------
def test_candidates_are_the_own_class_then_alternative_classes():
    obj = {
        "label": "machete",
        "alternatives": [
            {"label": "sword", "score": 0.4},  # same class
            {"label": "baseball bat", "score": 0.3},  # weapon-like: own class and sibling
            {"label": "backpack", "score": 0.3},
            {"label": "person", "score": 0.9},  # never offered to a thing
            {"label": "lamp", "score": 0.5},  # outside the catalog
            {"label": "pistol", "score": 0.01},  # too weak
        ],
    }
    assert object_check.candidate_classes(obj) == ["blade_like", "stick_like", "backpack"]
    phone = {"label": "phone", "alternatives": [{"label": "knife", "score": 0.6}]}
    assert object_check.candidate_classes(phone) == ["phone"]
    assert object_check.specials(["person"]) == ["not_real_person", "background", "other"]


def test_the_template_asks_the_chosen_class_attributes_and_skips_colour_in_infrared():
    day = object_check.make_next_field(["car", "truck"], {"infrared": "no"}, True)
    assert day({})[0] == "class" and "background" in day({})[1]
    assert day({"class": "car"}) == ("color", (*__import__("app.schema").schema.COLORS, "unknown"))
    assert day({"class": "car", "color": "red"})[0] == "has_rider"
    assert day({"class": "background"}) is None
    night = object_check.make_next_field(["car"], {"infrared": "yes"}, True)
    assert night({"class": "car"})[0] == "has_rider"
    small = object_check.make_next_field(["car"], {"infrared": "no"}, False)
    assert small({"class": "car"}) is None


def test_the_question_lists_classes_fields_and_the_placement_hint():
    text = object_check.question(["phone"], {"infrared": "no"}, True, hint="in_hand")
    assert "- phone: điện thoại" in text and "- background:" in text
    assert "color" in text and "screen" not in text  # a device: its type and colour only
    text = object_check.question(["handbag"], {"infrared": "no"}, True, hint="in_hand")
    assert "placement" in text and "in_hand (cầm trên tay)" in text
    assert "color" in text
    assert "color" not in object_check.question(["phone"], {"infrared": "yes"}, True)
    assert "color" not in object_check.question(["phone"], {"infrared": "no"}, False)


@pytest.mark.parametrize(
    ("cls", "p", "status", "reason"),
    [
        ("car", 0.9, "confirmed", ""),
        ("truck", 0.9, "confirmed", ""),  # an alternative class: confirmed as truck
        ("car", 0.3, "uncertain", "low"),
        ("other", 0.9, "uncertain", "other"),
        ("background", 0.9, "rejected", "background"),
        ("not_real_person", 0.9, "rejected", "not_real"),
    ],
)
def test_decide(cls, p, status, reason):
    assert object_check.decide(cls, p, ["car", "truck"], 0.5) == (status, reason)


# --- G5: the caption check -------------------------------------------------------------
def person(identifier, upper=None, lower=None, area=0.1):
    attributes = {
        "upper": {"type": "jacket", "color": upper or "unknown"},
        "lower": {"type": "long_pants", "color": lower or "unknown"},
        "headwear": "helmet",
        "headwear_color": "white",
        "pose": "on_vehicle",
    }
    return {
        "id": identifier,
        "class": "person",
        "group": "person",
        "status": "confirmed",
        "area_ratio": area,
        "attributes_enabled": True,
        "parent_id": "bike",
        "attributes": attributes,
    }


def thing(identifier, cls, group, color=None, **extra):
    return {
        "id": identifier,
        "class": cls,
        "group": group,
        "status": "confirmed",
        "area_ratio": 0.05,
        "attributes_enabled": True,
        "attributes": {"color": color} if color else {},
        **extra,
    }


SCENE = {"image_type": "cctv", "indoor_outdoor": "outdoor", "place": "street", "infrared": "no"}
OBJECTS = [
    person("p1", upper="black", lower="blue"),
    thing("bike", "motorbike", "vehicle", "red", rider_count=1),
    thing("w", "stick_like", "weapon_like", "brown"),
]
TEXTS = [thing("plate", "license_plate", "text_region")]
TRACES = [thing("s", "smoke", "trace", "gray")]


def context(scene=SCENE):
    lines, counts = caption_v4.facts(scene, OBJECTS, TEXTS, TRACES)
    return caption_v4.context_of(scene, OBJECTS, TEXTS, TRACES, counts), lines


def kinds(text, scene=SCENE):
    return [k for k, _ in caption_v4.problems_in(text, context(scene)[0])]


def test_facts_come_from_the_json_without_reading_text():
    _, lines = context()
    text = "\n".join(lines)
    assert "Bối cảnh: camera giám sát, ngoài trời, đường phố." in text
    assert "áo khoác đen, quần dài xanh dương" in text
    assert "đội mũ bảo hiểm trắng" in text and "ngồi trên xe máy" in text
    assert "xe máy đỏ (một người trên xe)" in text
    assert "vật dạng gậy nâu" in text and "Dấu vết: khói xám" in text
    assert "một biển số xe (không đọc nội dung)" in text


def test_a_true_caption_has_no_problems():
    assert (
        kinds(
            "Một người mặc áo khoác đen, quần xanh dương ngồi trên xe máy đỏ, cầm vật dạng gậy "
            "nâu trên đường phố có khói xám."
        )
        == []
    )


@pytest.mark.parametrize(
    ("caption", "kind"),
    [
        ("Một người đứng cạnh chiếc ô tô.", "unsupported"),
        ("Người mặc áo khoác trắng đi xe máy.", "colour"),
        ("Người đi xe máy xanh.", "colour"),
        ("Hai người đi trên xe máy.", "count"),
        ("Ba xe máy đỗ bên đường.", "count"),
        ("Người cầm dao trên xe máy.", "weapon_name"),
        ("Người cầm dùi cui.", "weapon_name"),
    ],
)
def test_each_kind_of_problem_is_found(caption, kind):
    assert kind in kinds(caption)


def test_shape_names_are_not_weapon_names():
    assert kinds("Người cầm vật có hình dạng giống súng.") == ["unsupported"]  # no gun_like
    assert "weapon_name" not in kinds("Người cầm vật dạng gậy.")


def test_any_colour_is_wrong_on_an_infrared_image():
    night = {**SCENE, "infrared": "yes"}
    assert "infrared_colour" in kinds("Người mặc áo đen đi xe máy.", night)


def test_a_caption_still_wrong_after_the_rewrite_loses_the_wrong_clause():
    backend = EnumBackend(
        texts={
            "Bản nháp": "Một người đi xe máy đỏ trên đường, tay cầm dao.",
            "Viết 1 đến 3 câu": "Một người đi xe máy đỏ trên đường, tay cầm dao.",
        }
    )
    caption, report = caption_v4.write_and_check(
        backend, Image.new("RGB", (32, 32)), SCENE, OBJECTS, TEXTS, TRACES, {}
    )
    assert caption == "Một người đi xe máy đỏ trên đường."
    assert report["rewritten"] and report["dropped"] == ["tay cầm dao"]
    assert report["problems"] == [["weapon_name", "dao"]]


def test_an_empty_caption_falls_back_to_counts():
    backend = EnumBackend(texts={"Viết 1 đến 3 câu": "Cầm súng.", "Bản nháp": "Cầm súng."})
    caption, report = caption_v4.write_and_check(
        backend, Image.new("RGB", (32, 32)), SCENE, OBJECTS, TEXTS, TRACES, {}
    )
    assert report["fallback"] and caption.startswith("Trong cảnh có một người")


# --- the whole run -----------------------------------------------------------------
class SceneDetector:
    """Grounding DINO boxes for a street scene: a rider, a motorbike, a knife, a plate,
    a faraway person and a box the model will call background."""

    BOXES = {
        "person": [([100, 50, 220, 330], 0.9, "person"), ([600, 40, 612, 70], 0.5, "person")],
        "vehicle": [([80, 200, 260, 380], 0.8, "motorcycle")],
        "weapon_like": [([150, 150, 210, 200], 0.4, "machete")],
        "text_region": [([150, 350, 190, 364], 0.5, "license plate")],
        "personal_item": [([400, 300, 460, 360], 0.6, "cardboard box")],
    }

    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        on_forward("completed")
        empty = {"boxes": [], "scores": [], "text_labels": []}
        if source != "dino":
            return empty
        rows = [r for r in self.BOXES.get(group, []) if labels is None or r[2] in labels]
        return {
            "boxes": [r[0] for r in rows],
            "scores": [r[1] for r in rows],
            "text_labels": [r[2] for r in rows],
        }


def street_backend():
    def answer(prompt, field, values):
        if field == "image_type":
            return "cctv"
        scripted = {
            "indoor_outdoor": "outdoor",
            "place": "street",
            "lighting": "day",
            "infrared": "no",
            "color": "red",
            "upper_type": "jacket",
            "upper_color": "black",
            "pose": "on_vehicle",
            "legibility": "clear",
            "placement": "in_hand",
        }
        if field == "answer" and "text" in values:
            return "text"
        if field == "class":
            if "thùng các tông" in prompt:
                return "background"
            return next(v for v in values if v in CLASS_GROUP)
        return scripted.get(field)

    return EnumBackend(
        answer,
        texts={"mô tả toàn cảnh": "Một người áo khoác đen đi xe máy đỏ trên đường phố, cầm dao."},
    )


def test_v4_run_writes_the_scene_json_and_a_checked_caption(tmp_path):
    from app.pipeline import run_image

    image = tmp_path / "street.png"
    Image.new("RGB", (640, 400), "gray").save(image)
    backend = street_backend()
    result = run_image(
        image,
        tmp_path / "models",
        tmp_path / "run",
        detector_factory=SceneDetector,
        caption_loader=lambda path: backend,
        profile=resolve("v4", {"detector": "dino"}),
    )
    assert result["result_layout"] == "v4"
    assert result["scene"]["image_type"] == "cctv" and result["scene"]["scene_disturbed"] is None
    by_class = {o["class"]: o for o in result["objects"]}
    assert set(by_class) == {"person", "motorbike", "blade_like"}
    rider, bike, blade = by_class["person"], by_class["motorbike"], by_class["blade_like"]
    assert rider["attributes"]["upper"] == {"type": "jacket", "color": "black"}
    assert rider["parent_id"] == bike["id"] and bike["attributes"]["rider_count"] == 1
    assert blade["needs_review"] is True and blade["attributes"]["shape_group"] == "blade_like"
    assert blade["attributes"]["placement"] == "in_hand" and blade["parent_id"] == rider["id"]
    assert rider["region"] in ("top_left", "middle_left") and rider["source"] == "detector"
    plate = result["text_regions"][0]
    assert plate["attributes"]["legibility"] == "clear" and plate["attributes"]["needs_ocr"]
    assert plate["parent_id"] == bike["id"]
    crop = (
        tmp_path / "run" / "caption" / result["archive"]["attempt_id"] / plate["attributes"]["crop"]
    )
    assert crop.exists()
    statuses = {c["label"]: c["status"] for c in result["candidates"]}
    assert statuses["cardboard box"] == "rejected"
    assert statuses["person"] == "not_checked"  # the 12x30 px person is under min_side
    assert "dao" not in result["caption"] and result["caption_check"]["rewritten"]
    assert result["caption"] == "Một người áo khoác đen đi xe máy đỏ trên đường phố."
    # the gate, Qwen grounding for text regions, 5 objects, the blade's yes/no, the
    # plate's text check, caption, rewrite
    assert result["usage"] == {
        "gate": 1,
        "ground": 1,
        "object": 5,
        "weapon_check": 1,
        "text_check": 1,
        "caption": 1,
        "rewrite": 1,
    }
    archived = json.loads((tmp_path / "run" / "response.json").read_text(encoding="utf-8"))
    assert archived["status"] == "ok" and archived["result"]["profile"]["name"] == "v4"
    assert result["runtime"] == {"dtype": "float16"}


def test_v4_reuses_an_archived_detection(tmp_path):
    from app.pipeline import run_image

    image = tmp_path / "street.png"
    Image.new("RGB", (640, 400), "gray").save(image)
    first = run_image(
        image,
        tmp_path / "models",
        tmp_path / "a",
        detector_factory=SceneDetector,
        caption_loader=lambda path: street_backend(),
        profile="v4",
    )

    class Refuse(SceneDetector):
        def load(self):
            raise AssertionError("detector must not run")

    second = run_image(
        image,
        tmp_path / "models",
        tmp_path / "b",
        detection_path=tmp_path / "a" / "detection" / "response.json",
        detector_factory=Refuse,
        caption_loader=lambda path: street_backend(),
        profile="v4",
    )
    assert second["detection_forwards"] == 0
    assert [o["class"] for o in second["objects"]] == [o["class"] for o in first["objects"]]


def test_web_lab_runs_a_v4_job_and_summarises_its_flags(tmp_path):
    import io

    from fastapi.testclient import TestClient

    from app.engine import Engine
    from app.web import create_app
    from tests.tests_support import wait

    engine = Engine(
        tmp_path / "models",
        detector_factory=SceneDetector,
        caption_loader=lambda path: street_backend(),
    )
    client = TestClient(create_app(engine, tmp_path / "web"))
    config = client.get("/api/config").json()
    assert config["profile_stages"]["v4"][3:6] == ["gate", "detect", "ground"]
    assert config["classes"]["gun_like"]["group"] == "weapon_like"
    assert "image_type" in config["scene_fields"]
    data = io.BytesIO()
    Image.new("RGB", (640, 400), "gray").save(data, "PNG")
    job = client.post(
        "/api/jobs",
        files={"image": ("street.png", data.getvalue(), "image/png")},
        data={"profiles": "v4"},
    ).json()["jobs"][0]
    body = wait(client, job["id"])
    assert body["status"] == "ok", body.get("message")
    stages = [e["stage"] for e in body["events"]]
    assert stages[-6:] == ["detect", "ground", "select", "verify", "write", "done"]
    summary = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job["id"])
    assert summary["needs_review"] == 1 and summary["needs_ocr"] == 1
    assert summary["statuses"]["confirmed"] == 4 and summary["statuses"]["rejected"] == 1
    crop = body["response"]["result"]["text_regions"][0]["attributes"]["crop"]
    attempt = body["response"]["result"]["archive"]["attempt_id"]
    image = client.get(f"/api/jobs/{job['id']}/file", params={"path": f"caption/{attempt}/{crop}"})
    assert image.status_code == 200


@pytest.mark.parametrize(
    ("answer", "p", "status", "reason"),
    [
        ("yes", 0.9, "confirmed", ""),
        ("yes", 0.6, "uncertain", "weapon_low"),
        ("no", 0.9, "rejected", "weapon_not_confirmed"),
    ],
)
def test_a_weapon_verdict_must_pass_its_own_yes_no_question(answer, p, status, reason):
    from app.views import Views

    def answers(prompt, field, values):
        return {"class": "blade_like", "answer": answer}.get(field)

    backend = EnumBackend(answers)
    original = backend.write

    def write(content, *args, **kwargs):
        out = original(content, *args, **kwargs)
        if "answer" in (out.get("fields") or {}):
            out["fields"]["answer"]["p"] = p
        return out

    backend.write = write
    config = resolve("v4", {"weapon_check": "yes_no"})["caption"]
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    obj = {"id": "k", "label": "knife", "alternatives": [], "attributes_enabled": False}
    verdict = object_check.check_object(
        backend, views, obj, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert (verdict["class"], verdict["status"], verdict["reason"]) == (
        "blade_like",
        status,
        reason,
    )
    assert verdict["check_p"] == p
    assert "đúng là vật giống lưỡi sắc" in backend.calls[-1][1]


def test_traces_pass_a_yes_no_question_and_no_road_objects_indoors():
    from app.views import Views

    def answers(prompt, field, values):
        return {"class": "stain", "answer": "no"}.get(field)

    backend = EnumBackend(answers)
    config = resolve("v4", {"trace_check": "yes_no"})["caption"]
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    stain = {"id": "s", "label": "stain", "alternatives": [], "attributes_enabled": False}
    verdict = object_check.check_object(
        backend, views, stain, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert (verdict["status"], verdict["reason"]) == ("rejected", "trace_not_confirmed")
    assert "vũng nước mưa" in backend.calls[-1][1]

    road = {"id": "r", "label": "fallen object", "alternatives": [], "attributes_enabled": False}
    calls = len(backend.calls)
    indoor = {"infrared": "no", "indoor_outdoor": "indoor"}
    verdict = object_check.check_object(backend, views, road, [50, 20, 120, 60], indoor, config)
    assert (verdict["status"], verdict["reason"]) == ("rejected", "not_in_scene")
    assert len(backend.calls) == calls  # no question asked


def test_gender_and_age_words_are_problems():
    assert kinds("Một phụ nữ đi xe máy đỏ.") == ["gender_age"]
    assert kinds("Một người nam đứng cạnh xe máy đỏ.") == ["gender_age"]
    assert "gender_age" not in kinds("Một người đứng ở phía nam con phố.")
    lines, _ = caption_v4.facts(SCENE, OBJECTS, TEXTS, TRACES)
    assert not any("giới tính" in line or "tuổi" in line for line in lines)


@pytest.mark.parametrize(
    ("answer", "status", "reason"),
    [("stain", "confirmed", ""), ("plain_surface", "rejected", "trace_plain_surface")],
)
def test_the_choice_trace_check_lists_lookalikes_around_the_trace(answer, status, reason):
    from app.views import Views

    def answers(prompt, field, values):
        if field == "answer":
            assert values == (
                "shadow_or_dirt",
                "plain_surface",
                "stain",
                "ordinary_object",
                "person_or_vehicle",
                "unclear",
            )
        return {"class": "stain", "answer": answer}.get(field)

    backend = EnumBackend(answers)
    config = resolve("v4", {"trace_check": "choice"})["caption"]
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    stain = {"id": "s", "label": "stain", "alternatives": [], "attributes_enabled": False}
    verdict = object_check.check_object(
        backend, views, stain, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert (verdict["status"], verdict["reason"]) == (status, reason)
    assert "mặt đường, vỉa hè" in backend.calls[-1][1]


def test_traces_off_are_never_offered_and_are_validated():
    from app.views import Views

    config = resolve("v4", {"traces_off": "stain,object_on_road"})["caption"]
    assert config["traces_off"] == ["stain", "object_on_road"]
    with pytest.raises(ValueError, match="not trace classes"):
        resolve("v4", {"traces_off": "stain,car"})
    with pytest.raises(ValueError, match="trace_check"):
        resolve("v4", {"trace_check": "maybe"})
    backend = EnumBackend()
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    stain = {"id": "s", "label": "stain", "alternatives": [], "attributes_enabled": False}
    verdict = object_check.check_object(
        backend, views, stain, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert (verdict["status"], verdict["reason"]) == ("rejected", "not_in_scene")
    assert backend.calls == []


def test_steam_is_a_lookalike_of_smoke_only():
    assert "steam" in object_check.trace_options("smoke")
    assert "steam" not in object_check.trace_options("stain")
    question = object_check.choice_question("smoke", object_check.trace_options("smoke"))
    assert "hơi nước" in question and "mặt đường" in question


def test_an_entrance_class_comes_through_an_alternative_only_to_an_entrance_box():
    glass = {
        "label": "broken glass",
        "alternatives": [{"label": "door", "score": 0.4}, {"label": "phone", "score": 0.3}],
    }
    assert object_check.candidate_classes(glass) == ["broken_glass", "phone"]
    door = {"label": "door", "alternatives": [{"label": "gate", "score": 0.4}]}
    assert object_check.candidate_classes(door) == ["door", "gate"]


def test_a_text_class_comes_through_an_alternative_only_to_a_box_that_carries_text():
    pipe = {"label": "metal pipe", "alternatives": [{"label": "sign", "score": 0.4}]}
    assert object_check.candidate_classes(pipe) == ["stick_like", "blade_like"]
    stain = {"label": "stain", "alternatives": [{"label": "printed text", "score": 0.4}]}
    assert object_check.candidate_classes(stain) == ["stain"]
    tablet = {"label": "tablet", "alternatives": [{"label": "screen with text", "score": 0.4}]}
    assert object_check.candidate_classes(tablet) == ["tablet", "screen_text"]


def test_a_knife_called_stick_is_offered_the_blade_class():
    assert object_check.candidate_classes({"label": "stick"}) == ["stick_like", "blade_like"]


def test_window_is_out_of_scope_and_text_classes_are_merged():
    assert "window" not in CLASS_GROUP
    assert "place_info" not in CLASS_GROUP and "product_label" not in CLASS_GROUP
    assert object_check.class_of("house number") == "sign"
    assert object_check.class_of("product label") == "document_text"


@pytest.mark.parametrize(
    ("answer", "status", "reason", "questions"),
    [
        ("no_text", "rejected", "no_text", 1),
        ("unclear", "uncertain", "text_unclear", 1),
        ("text", "confirmed", "", 2),
    ],
)
def test_a_text_region_is_first_asked_whether_it_holds_text(answer, status, reason, questions):
    from app.views import Views

    def answers(prompt, field, values):
        return {"answer": answer, "legibility": "clear"}.get(field)

    backend = EnumBackend(answers)
    config = resolve("v4", {})["caption"]
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    sign = {"id": "t", "label": "sign", "alternatives": [], "attributes_enabled": True}
    verdict = object_check.check_object(
        backend, views, sign, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert (verdict["status"], verdict["reason"]) == (status, reason)
    assert len(backend.calls) == questions
    assert "chữ hoặc số" in backend.calls[0][1]
    off = EnumBackend(answers)
    config = resolve("v4", {"text_check": "off"})["caption"]
    object_check.check_object(off, views, sign, [50, 20, 120, 60], {"infrared": "no"}, config)
    assert len(off.calls) == 1 and "chữ hoặc số" not in off.calls[0][1]


def test_a_text_box_without_text_is_still_asked_about_its_other_classes():
    from app.views import Views

    def answers(prompt, field, values):
        return {"answer": "no_text", "class": "plastic_bag"}.get(field)

    backend = EnumBackend(answers)
    config = resolve("v4", {})["caption"]
    views = Views(Image.new("RGB", (200, 100), "gray"), config)
    bag = {
        "id": "t",
        "label": "text on clothing",
        "alternatives": [{"label": "plastic bag", "score": 0.3}],
        "attributes_enabled": False,
    }
    verdict = object_check.check_object(
        backend, views, bag, [50, 20, 120, 60], {"infrared": "no"}, config
    )
    assert verdict["candidates"] == ["plastic_bag"]
    assert (verdict["class"], verdict["status"]) == ("plastic_bag", "confirmed")
    assert "clothing_text" not in backend.calls[-1][1]


def test_window_stays_a_detector_label_whose_boxes_are_never_checked():
    from app.grounding_catalog import GROUP_LABELS, labels_for

    assert "window" in GROUP_LABELS["entrance"] and "window" in labels_for("entrance", "cctv")
    assert object_check.class_of("window") is None
