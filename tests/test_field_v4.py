"""G6: the v4 answer key, drafted from a run, checked, and used to score runs."""

import copy
import json

import pytest
from PIL import Image

from evaluation import field_v4
from tests.test_v4 import SceneDetector, street_backend


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from app.pipeline import run_image

    root = tmp_path_factory.mktemp("field")
    image = root / "street.png"
    Image.new("RGB", (640, 400), "gray").save(image)
    return run_image(
        image,
        root / "models",
        root / "run",
        detector_factory=SceneDetector,
        caption_loader=lambda path: street_backend(),
        profile="v4",
    )


def reviewed(entry):
    entry = copy.deepcopy(entry)
    entry["reviewed"] = True
    return entry


def test_a_draft_mirrors_the_run_and_is_a_valid_key(run):
    entry = field_v4.draft(run, "run.json", "street.png")
    assert entry["reviewed"] is False
    assert entry["scene"]["image_type"] == "cctv" and "lighting" in entry["scene"]
    assert "scene_disturbed" not in entry["scene"]  # null: not asked
    classes = [o["class"] for o in entry["objects"]]
    assert sorted(classes) == ["blade_like", "motorbike", "person"]
    person = next(o for o in entry["objects"] if o["class"] == "person")
    assert person["attributes"]["upper"] == {"type": "jacket", "color": "black"}
    assert "mask" not in person["attributes"]  # unknown left out
    assert entry["text_regions"][0] == {
        "id": "t1",
        "class": "license_plate",
        "bbox": entry["text_regions"][0]["bbox"],
        "from": entry["text_regions"][0]["from"],
        "legibility": "clear",
    }
    field_v4.check_key({"version": 2, "images": {"street": entry}})


def test_a_run_scores_perfectly_on_its_own_draft(run):
    entry = reviewed(field_v4.draft(run, "run.json", "street.png"))
    row = field_v4.score_image(run, entry)
    summary = field_v4.summarize([row])
    assert summary["lists"]["objects"]["precision"] == 1.0
    assert summary["lists"]["objects"]["recall"] == 1.0
    assert summary["lists"]["text_regions"]["recall"] == 1.0
    assert all(cell["accuracy"] == 1.0 for cell in summary["attributes"].values())
    assert summary["scene"]["image_type"] == {
        "n": 1,
        "answered": 1,
        "correct": 1,
        "coverage": 1.0,
        "accuracy": 1.0,
    }


def test_corrections_show_up_as_wrong_classes_attributes_and_misses(run):
    entry = reviewed(field_v4.draft(run, "run.json", "street.png"))
    blade = next(o for o in entry["objects"] if o["class"] == "blade_like")
    blade["class"] = "stick_like"  # the person says it was a stick
    person = next(o for o in entry["objects"] if o["class"] == "person")
    person["attributes"]["upper"]["color"] = "blue"
    person["attributes"]["mask"] = "yes"  # the model said unknown
    entry["objects"].append({"id": "g9", "class": "backpack", "bbox": [500, 100, 560, 180]})
    entry["scene"]["lighting"] = "dark"
    entry["caption_false_vi"] = ["xe máy"]
    summary = field_v4.summarize([field_v4.score_image(run, entry)])
    objects = summary["lists"]["objects"]
    assert objects["outcomes"] == {"correct": 2, "wrong_class": 1}
    assert objects["recall"] == 0.5 and objects["truths"] == 4
    assert objects["per_class"]["backpack"] == {
        "predicted": 0,
        "correct": 0,
        "truths": 1,
        "precision": None,
        "recall": 0.0,
    }
    attributes = summary["attributes"]
    assert attributes["upper_color"]["accuracy"] == 0.0
    assert attributes["mask"] == {
        "n": 1,
        "answered": 0,
        "correct": 0,
        "coverage": 0.0,
        "accuracy": None,
    }
    assert summary["scene"]["lighting"]["accuracy"] == 0.0
    assert summary["caption_false"] == 1
    assert objects["confusion"] == {"stick_like -> blade_like": 1}
    assert objects["wrong_by_label"] == {"blade_like <- machete": 1}
    assert objects["missed_why"] == {"backpack: not_detected": 1, "stick_like: not_detected": 1}
    assert objects["by_source"]["detector"]["predicted"] == 3


def test_a_miss_names_what_the_pipeline_did_with_the_box(run):
    entry = reviewed(field_v4.draft(run, "run.json", "street.png"))
    rejected = next(c for c in run["candidates"] if c["status"] == "rejected")
    entry["objects"].append({"id": "g9", "class": "carton_box", "bbox": rejected["bbox"]})
    row = field_v4.score_image(run, entry)
    missed = row["lists"]["objects"]["missed"]
    assert missed == [{"id": "g9", "class": "carton_box", "why": "rejected:background"}]


def test_a_keep_filter_drops_confirmed_predictions(run):
    entry = reviewed(field_v4.draft(run, "run.json", "street.png"))
    row = field_v4.score_image(run, entry, keep=lambda p: p["class"] != "person")
    objects = field_v4.summarize([row])["lists"]["objects"]
    assert objects["precision"] == 1.0 and objects["recall"] == 0.6667


def test_v3_results_score_on_detection_by_mapped_class():
    v3 = {
        "objects": [
            {
                "id": "a",
                "label": "person",
                "verified_label": "person",
                "status": "confirmed",
                "bbox_2d": [0, 0, 10, 20],
            },
            {
                "id": "b",
                "label": "pistol",
                "verified_label": "rifle",
                "status": "corrected",
                "bbox_2d": [50, 50, 60, 60],
            },
            {
                "id": "c",
                "label": "shirt",  # outside the v4 catalog: not scored
                "status": "confirmed",
                "bbox_2d": [0, 0, 10, 10],
            },
        ]
    }
    image = {
        "objects": [
            {"id": "g1", "class": "person", "bbox": [0, 0, 10, 20]},
            {"id": "g2", "class": "gun_like", "bbox": [50, 50, 60, 60]},
        ]
    }
    summary = field_v4.summarize([field_v4.score_image(v3, image)])
    assert summary["lists"]["objects"]["precision"] == 1.0
    assert summary["lists"]["objects"]["recall"] == 1.0
    assert summary["attributes"] == {}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"class": "spaceship"}, "not a v4 class"),
        ({"class": "license_plate"}, "belongs in text_regions"),
        ({"bbox": [10, 10, 5, 20]}, "empty bbox"),
        ({"attributes": {"color": "teal"}}, "attribute color"),
    ],
)
def test_the_key_refuses_bad_entries(change, message):
    entry = {"objects": [{"id": "g1", "class": "car", "bbox": [0, 0, 10, 10], **change}]}
    with pytest.raises(field_v4.AnswerKeyError, match=message):
        field_v4.check_key({"version": 2, "images": {"x": entry}})


def test_score_field_cli_drafts_a_v4_key_and_scores_it(run, tmp_path, monkeypatch, capsys):
    from scripts import score_field

    results = tmp_path / "runs"
    results.mkdir()
    (results / "street.json").write_text(json.dumps(run), encoding="utf-8")
    key = tmp_path / "key.json"

    def cli(*argv):
        monkeypatch.setattr("sys.argv", ["score_field.py", *argv])
        score_field.main()

    cli("draft", "--results", str(results), "--key", str(key), "--suffix", ".png")
    drafted = json.loads(key.read_text(encoding="utf-8"))
    assert drafted["version"] == 2 and drafted["images"]["street"]["file"] == "street.png"
    report = tmp_path / "score.json"
    cli("score", "--key", str(key), "--results", str(results), "--out", str(report))
    assert json.loads(report.read_text(encoding="utf-8"))["skipped"] == {"street": "not reviewed"}
    drafted["images"]["street"]["reviewed"] = True
    key.write_text(json.dumps(drafted), encoding="utf-8")
    cli("score", "--key", str(key), "--results", str(results), "--out", str(report))
    summary = json.loads(report.read_text(encoding="utf-8"))["summary"]
    assert summary["lists"]["objects"]["recall"] == 1.0
    assert "objects 3/3/3" in capsys.readouterr().out
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (640, 400), "gray").save(images / "street.png")
    cli("draw", "--key", str(key), "--images", str(images), "--out", str(tmp_path / "overlays"))
    assert (tmp_path / "overlays" / "street.jpg").exists()
