"""The evaluation set, its Vietnamese object matcher, metrics and resumable runner."""

import json

import pytest
from PIL import Image

from app.storage import read
from evaluation.dataset import coco_subset, load
from evaluation.lexicon import DETECTOR_LABELS, coco_categories, mentions
from evaluation.metrics import caption_objects, match, score_image, summarize
from evaluation.systems import PipelineRunner, load_predictions, run
from scripts.evaluate import score_run, table
from tests.tests_support import EchoDetector, person_backend


def categories(text):
    return [sorted(c) for _, c in mentions(text)]


def test_longest_phrase_wins_and_non_objects_are_ignored():
    text = "Người đàn ông giơ bàn tay chỉ con ngựa vằn cạnh chiếc ô tô."
    assert categories(text) == [["person"], ["zebra"], ["car"]]


def test_ambiguous_terms_name_every_candidate():
    assert categories("một ly nước") == [["cup", "wine glass"]]
    assert categories("Mặc dù trời mưa") == []
    assert categories("chiếc ô tô cạnh cái ô") == [["car"], ["umbrella"]]
    assert categories("chiếc ô tô màu đỏ") == [["car"]]
    assert categories("em bé bò ra bánh xe đạp") == [["person"], ["bicycle"]]
    assert categories("đầu máy bay và con bò") == [["airplane"], ["cow"]]


def test_mentions_match_whole_words_after_unicode_normalization():
    decomposed = "con chó"  # "chó" typed with a combining accent
    assert categories(decomposed) == [["dog"]]
    assert categories("chóng mặt") == []


def test_detector_labels_cover_catalog_labels_and_merged_phrases():
    from app.grounding_catalog import GROUP_LABELS

    catalog = {label for labels in GROUP_LABELS.values() for label in labels}
    assert {label for labels in DETECTOR_LABELS.values() for label in labels} <= catalog
    assert coco_categories("Cell Phone") == {"cell phone"}
    assert coco_categories("knife kitchen knife") == {"knife"}
    assert coco_categories("door") == set()


def image_row(objects, width=100, height=100):
    return {
        "id": "1",
        "width": width,
        "height": height,
        "objects": [
            {"category": c, "bbox": b, "area": (b[2] - b[0]) * (b[3] - b[1]), "iscrowd": crowd}
            for c, b, crowd in objects
        ],
    }


def test_caption_hallucination_and_coverage():
    image = image_row([("person", [0, 0, 50, 90], False), ("cup", [60, 60, 62, 62], False)])
    row = caption_objects("Một người phụ nữ cầm điện thoại và một con chó.", image)
    assert row["mentions"] == 3
    assert row["hallucinated"] == ["điện thoại", "chó"]
    assert row["named"] == ["person"]
    assert row["salient"] == ["person"]  # the 2x2 cup is below 1% of the image


def test_matching_outcomes():
    image = image_row(
        [
            ("person", [0, 0, 40, 80], False),
            ("person", [50, 0, 100, 100], True),
        ]
    )
    predictions = [
        {"label": "person", "bbox": [0, 0, 40, 80], "score": 0.9},
        {"label": "person", "bbox": [1, 1, 40, 80], "score": 0.8},
        {"label": "car", "bbox": [0, 0, 40, 80], "score": 0.7},
        {"label": "person", "bbox": [60, 10, 90, 90], "score": 0.6},
        {"label": "shirt", "bbox": [0, 0, 40, 40], "score": 0.5},
    ]
    outcomes, truths, taken = match(predictions, image)
    assert [o["outcome"] for o in outcomes] == ["tp", "duplicate", "fp", "crowd", "unscored"]
    assert len(truths) == 1 and taken == [True]


def test_summary_reports_recall_by_size_and_verification():
    image = image_row(
        [("person", [0, 0, 40, 80], False), ("dog", [50, 50, 60, 60], False)], 200, 200
    )
    prediction = {
        "status": "ok",
        "caption": "Một người.",
        "detections": [
            {"label": "person", "bbox": [0, 0, 40, 80], "score": 0.9, "status": "confirmed"},
            {"label": "car", "bbox": [100, 100, 150, 150], "score": 0.8, "status": "confirmed"},
            {"label": "backpack", "bbox": [150, 0, 160, 10], "score": 0.4, "status": "rejected"},
        ],
        "latency_ms": 10.0,
    }
    summary = summarize([score_image(image, prediction)], [prediction])
    detection = summary["detection"]
    assert detection["out_of_vocabulary_share"] == 0.5  # no detector label names a dog
    assert detection["in_vocabulary"]["recall"] == 1.0
    assert detection["by_size"]["medium"]["objects"] == 1  # 40x80 px
    assert detection["precision"] == pytest.approx(1 / 3)
    assert summary["verification"]["kept_true_boxes"] == 1.0
    assert summary["verification"]["dropped_wrong_boxes"] == 0.5
    assert summary["caption"]["chair_i"] == 0.0


def test_coco_subset_is_seeded_and_converts_boxes():
    instances = {
        "categories": [{"id": 1, "name": "person"}, {"id": 18, "name": "dog"}],
        "images": [
            {"id": n, "file_name": f"{n:012d}.jpg", "width": 64, "height": 48} for n in range(5)
        ],
        "annotations": [
            {
                "id": 7,
                "image_id": 2,
                "category_id": 18,
                "bbox": [1, 2, 10, 20],
                "area": 150,
                "iscrowd": 0,
            },
            {
                "id": 8,
                "image_id": 2,
                "category_id": 1,
                "bbox": [0, 0, 0, 5],
                "area": 0,
                "iscrowd": 0,
            },
        ],
    }
    captions = {"annotations": [{"image_id": 2, "caption": " A dog. "}]}
    first = coco_subset(instances, captions, 3, seed=1)
    assert first == coco_subset(instances, captions, 3, seed=1)
    assert len(first["images"]) == 3 and first["categories"] == ["person", "dog"]
    every = coco_subset(instances, captions, 9, seed=1)["images"]
    two = next(i for i in every if i["id"] == "2")
    assert two["objects"] == [
        {"category": "dog", "bbox": [1, 2, 11, 22], "area": 150, "iscrowd": False}
    ]
    assert two["captions_en"] == ["A dog."]


def write_dataset(tmp_path, count=2):
    rows = []
    for n in range(count):
        name = f"images/{n}.png"
        (tmp_path / "images").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), "white").save(tmp_path / name)
        rows.append(
            {
                "id": str(n),
                "file": name,
                "width": 64,
                "height": 48,
                "objects": [
                    {"category": "person", "bbox": [0, 0, 32, 32], "area": 1024, "iscrowd": False}
                ],
                "captions_en": [],
                "captions_vi": [],
            }
        )
    (tmp_path / "dataset.json").write_text(
        json.dumps({"name": "fixture", "source": "test", "categories": ["person"], "images": rows})
    )
    return load(tmp_path)


def test_runner_resumes_and_records_failures(tmp_path):
    data = write_dataset(tmp_path / "data", 3)
    calls = []

    def system(path, run_dir):
        calls.append(path.name)
        if path.name == "1.png":
            raise ValueError("boom")
        return {"caption": "Một người."}

    out = tmp_path / "run"
    run(system, data, out, limit=2, on_row=lambda row: None)
    run(system, data, out, on_row=lambda row: None)
    rows = load_predictions(out)
    assert calls == ["0.png", "1.png", "2.png"]
    assert [r["status"] for r in rows] == ["ok", "error", "ok"]
    assert rows[1]["error"] == "ValueError"
    assert (out / rows[1]["run"] / "traceback.txt").is_file()


def test_pipeline_system_end_to_end_with_substitute_models(tmp_path):
    data = write_dataset(tmp_path / "data")
    loads = []

    def loader(path):
        loads.append(path)
        return person_backend()

    system = PipelineRunner(tmp_path, detector_factory=EchoDetector, loader=loader)
    out = tmp_path / "pipeline"
    run(system, data, out, on_row=lambda row: None)
    assert len(loads) == 1  # Qwen loads once per evaluation run, not per image
    summary = score_run(data, out)
    assert summary["ok"] == 2
    assert summary["detection"]["in_vocabulary"]["recall"] == 1.0
    assert summary["verification"]["kept_true_boxes"] == 1.0
    assert summary["caption"]["coverage"] == 1.0
    assert read(out / "scores.json")["images"][0]["detections"][0]["outcome"] == "tp"
    rendered = table({"pipeline": summary})
    assert "| Caption: CHAIR_i ↓ | 0.0% |" in rendered


def test_detector_system_scores_boxes_without_captions(tmp_path):
    data = write_dataset(tmp_path / "data", 1)
    system = PipelineRunner(tmp_path, detect_only=True, detector_factory=EchoDetector)
    run(system, data, tmp_path / "det", on_row=lambda row: None)
    summary = score_run(data, tmp_path / "det")
    assert "caption" not in summary
    assert summary["detection"]["precision"] == 1.0
