"""Crowded scenes, context budget, lenient JSON, large photos and generation loops."""

import io
import json
import uuid

import pytest
from PIL import Image

from app.caption import CaptionError, CaptionSettings, prepare_image
from app.grounded_scene import validate_scene
from app.selection import merge_objects, select_regions
from app.storage import read


def obj(identifier, label, box, score):
    return {"id": identifier, "label": label, "bbox_2d": box, "score": score}


# --- region selection -------------------------------------------------------------


def test_selection_drops_same_label_overlaps_keeps_best_and_original_order():
    objects = [
        obj("a", "person", [0, 0, 10, 10], 0.6),
        obj("b", "person", [0, 0, 10, 11], 0.9),  # same person, higher score
        obj("c", "cell phone", [20, 20, 30, 30], 0.7),
        obj("d", "phone", [20, 20, 30, 30], 0.8),  # alias -> same concept
        obj("e", "bag", [0, 0, 10, 10], 0.5),  # different label, kept
    ]
    selected, skipped = select_regions(objects)
    assert [o["id"] for o in selected] == ["b", "d", "e"]
    assert {(s["id"], s["kept_id"]) for s in skipped} == {("a", "b"), ("c", "d")}


def test_selection_caps_at_31_by_score():
    objects = [obj(f"p{i:02d}", "person", [i * 20, 0, i * 20 + 10, 10], i / 100) for i in range(40)]
    selected, skipped = select_regions(objects)
    assert len(selected) == 31
    assert {o["id"] for o in selected} == {f"p{i:02d}" for i in range(9, 40)}
    assert all(s["reason"] == "region_limit" for s in skipped) and len(skipped) == 9
    merged = merge_objects(objects, [{"id": "p39", "status": "confirmed"}], skipped)
    assert len(merged) == 40
    assert merged[0]["status"] == "not_captioned"
    assert merged[0]["not_captioned"]["reason"] == "region_limit"


class CrowdDetector:
    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        on_forward("completed")
        if group != "person" or source != "dino":
            return {"boxes": [], "scores": [], "text_labels": []}
        boxes = [[i * 2, 0, i * 2 + 2, 10] for i in range(40)]
        return {
            "boxes": boxes,
            "scores": [0.5 + i / 100 for i in range(40)],
            "text_labels": ["person"] * 40,
        }


class EchoCaption:
    manifest = {"checkpoint": {"repo_id": "fixture"}}

    def __init__(self):
        self.rows = None

    def verify_native_parity(self, image):
        return {}

    def caption(self, image, rows, attempt):
        self.rows = rows
        return {
            "caption": "Đám đông.",
            "relations": [],
            "repairs": [],
            "skipped_regions": [{"id": rows[0]["id"], "reason": "context_budget"}],
            "objects": [
                {
                    "id": r["id"],
                    "name_vi": "Người",
                    "description_vi": "Người.",
                    "status": "confirmed",
                    "duplicate_of": None,
                }
                for r in rows[1:]
            ],
        }


def test_crowded_scene_is_captioned_with_skipped_ids_recorded(tmp_path):
    path = tmp_path / "crowd.png"
    Image.new("RGB", (96, 64), "white").save(path)
    backend = EchoCaption()
    result = run_image_with(path, tmp_path, backend)
    assert len(backend.rows) == 31
    assert len(result["objects"]) == 30
    statuses = [o["status"] for o in result["candidates"]]
    assert statuses == ["not_captioned"] * 10  # 9 over limit + 1 over budget
    assert all("category" not in o for o in result["candidates"])
    assert sum(len(ids) for ids in result["groups"].values()) == 30
    reasons = {s["reason"] for s in result["region_selection"]["skipped"]}
    assert reasons == {"region_limit", "context_budget"}


def run_image_with(path, root, backend):
    from app.pipeline import run_image

    return run_image(
        path,
        root,
        root / str(uuid.uuid4()),
        detector_factory=CrowdDetector,
        caption_loader=lambda _: backend,
        profile="v1",
    )


# --- lenient scene JSON -----------------------------------------------------------


def scene(**overrides):
    value = {
        "caption": "Người cầm túi.",
        "objects": [
            {
                "id": "a",
                "name_vi": "Người",
                "description_vi": "Áo đỏ.",
                "status": "confirmed",
                "duplicate_of": None,
            },
            {
                "id": "b",
                "name_vi": "Túi",
                "description_vi": "Túi đen.",
                "status": "uncertain",
                "duplicate_of": None,
            },
        ],
        "relations": [
            {
                "subject_id": "a",
                "predicate_vi": "cầm",
                "object_id": "b",
                "status": "confirmed",
                "evidence_vi": "Tay chạm quai túi.",
            }
        ],
    }
    value.update(overrides)
    return value


def test_fenced_json_with_text_is_parsed_and_repairs_recorded():
    raw = "Kết quả:\n```json\n" + json.dumps(scene(), ensure_ascii=False) + "\n```"
    result = validate_scene(raw.split("\n", 1)[1], ["a", "b"])
    assert result["caption"] == "Người cầm túi."
    assert result["relations"][0]["status"] == "uncertain"  # endpoint b is uncertain
    assert "removed_markdown_fence" in result["repairs"]
    assert "confirmed_to_uncertain:relation[0]" in result["repairs"]
    result = validate_scene(raw, ["a", "b"])
    assert "removed_leading_text" in result["repairs"]


def test_bad_rows_and_relations_are_repaired_not_fatal():
    value = scene()
    value["objects"][1].update(status="duplicate", duplicate_of="zzz")
    value["objects"].append(dict(value["objects"][0]))  # repeated ID
    value["relations"].append({"subject_id": "a", "predicate_vi": "đá", "object_id": "a"})
    result = validate_scene(json.dumps(value, ensure_ascii=False), ["a", "b", "c"])
    by_id = {o["id"]: o for o in result["objects"]}
    assert [o["id"] for o in result["objects"]] == ["a", "b", "c"]
    assert by_id["b"]["status"] == "uncertain" and by_id["c"]["status"] == "uncertain"
    assert len(result["relations"]) == 1
    assert {
        "dropped_repeated_object:a",
        "invalid_duplicate_to_uncertain:b",
        "missing_object_to_uncertain:c",
        "dropped_malformed:relation[1]",
    } <= set(result["repairs"])


def test_relation_to_rejected_object_is_dropped():
    value = scene()
    value["objects"][1]["status"] = "rejected"
    result = validate_scene(json.dumps(value, ensure_ascii=False), ["a", "b"])
    assert result["relations"] == []


@pytest.mark.parametrize(
    "raw",
    [
        "không có json",
        json.dumps(scene(objects=[])),
        json.dumps(scene(caption="  ")),
        '{"caption": "x", "caption": "y", "objects": []}',
    ],
)
def test_unusable_output_still_fails(raw):
    with pytest.raises(CaptionError) as error:
        validate_scene(raw, ["a", "b"])
    assert error.value.code == "invalid_scene_output"


# --- large photos -------------------------------------------------------------------


def test_default_limits_accept_48_megapixel_photo_headers():
    settings = CaptionSettings(_env_file=None)
    assert settings.max_source_pixels >= 8000 * 6000
    assert settings.max_upload_bytes >= 30 * 1024 * 1024
    buffer = io.BytesIO()
    Image.new("RGB", (30, 20), "white").save(buffer, "JPEG")
    assert prepare_image(buffer.getvalue(), settings)[1]["width"] == 30


# --- generation loops --------------------------------------------------------------


def test_repetition_closes_thinking_early_and_stops_looping_answer():
    torch = pytest.importorskip("torch")
    from app.region_token_backend import budget_controls, repeating_tail

    assert repeating_tail([5, 6, 7] * 40)
    assert not repeating_tail(list(range(200)))

    class Tokenizer:
        def encode(self, *args, **kwargs):
            return [9]

    control, stop = budget_controls(Tokenizer(), 1, check_every=8)
    looping = torch.tensor([[1] + [3, 4] * 48])  # 96 generated tokens, period 2
    scores = torch.zeros(1, 16)
    control(looping, scores)
    assert scores.argmax(-1).item() == 9 and control.reason == "repetition"
    healthy = torch.tensor([[1] + list(range(10, 106))])
    scores = torch.zeros(1, 200)
    control.reason = "natural"
    control(healthy, scores)
    assert control.reason == "natural" and not torch.isneginf(scores).any()
    answer = torch.tensor([[1, 2, 9] + [7, 8, 6] * 32])
    assert stop(answer, None) and stop.reason == "final_repetition"


def test_pipeline_archive_records_selection(tmp_path):
    path = tmp_path / "crowd.png"
    Image.new("RGB", (96, 64), "white").save(path)
    run_image_with(path, tmp_path, EchoCaption())
    (frozen,) = tmp_path.glob("*/caption/*/frozen-source.json")
    assert len(read(frozen)["skipped"]) == 9


@pytest.mark.parametrize("target", [["a"], {"id": "a"}, 3])
def test_non_string_duplicate_target_is_repaired_not_fatal(target):
    value = scene()
    value["objects"][1].update(status="duplicate", duplicate_of=target)
    result = validate_scene(json.dumps(value, ensure_ascii=False), ["a", "b"])
    assert result["objects"][1]["status"] == "uncertain"
    assert result["objects"][1]["duplicate_of"] is None
    assert "invalid_duplicate_of_type:b" in result["repairs"]


def test_sixteen_bit_grayscale_keeps_its_tones():
    np = pytest.importorskip("numpy")
    from app.grounded_scene_images import decode

    gradient = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (16, 1))
    buffer = io.BytesIO()
    Image.fromarray(gradient).save(buffer, "PNG")
    url, metadata = prepare_image(buffer.getvalue(), CaptionSettings(_env_file=None))
    row = np.asarray(decode(url))[0, :, 0]
    assert row[0] == 0 and row[-1] == 255
    assert len(set(row.tolist())) == 64  # PIL's plain convert() left only 0 and 255
    assert "16bit-scaled-to-8bit" in metadata["normalization"]
