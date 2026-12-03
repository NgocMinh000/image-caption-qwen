"""v2 profile: short detector prompts, NMS and fusion, re-encoded crops, the web lab."""

import io
import json
import time
import uuid

import pytest
from PIL import Image

from app.detection import plan_forwards, split_by_group
from app.grounding_catalog import GROUP_LABELS
from app.profiles import PROFILES, resolve
from app.vision_results import fuse, nms
from tests.tests_support import EchoDetector, ParityCaption


def test_profiles_validate_overrides():
    profile = resolve("v2", {"threshold": 0.4, "max_regions": 8, "thinking": True})
    assert profile["detection"]["thresholds"]["threshold"] == 0.4
    assert profile["selection"]["max_regions"] == 8
    assert profile["caption"]["thinking"] is True
    assert PROFILES["v2"]["detection"]["thresholds"]["threshold"] == 0.30  # not mutated
    for bad in ({"threshold": 2}, {"max_regions": 0}, {"colour": 1}):
        with pytest.raises(ValueError):
            resolve("v2", bad)
    with pytest.raises(ValueError):
        resolve("v1", {"thinking": False})


def test_forward_plans_keep_the_six_groups():
    v1 = plan_forwards(PROFILES["v1"]["detection"])
    assert len(v1) == 12 and {f["group"] for f in v1} == set(GROUP_LABELS)
    v2 = plan_forwards(PROFILES["v2"]["detection"])
    dino = [f for f in v2 if f["source"] == "dino"]
    assert all(len(f["labels"]) <= 12 for f in dino)
    assert sorted(label for f in dino for label in f["labels"]) == sorted(
        label for labels in GROUP_LABELS.values() for label in labels
    )
    assert [f["group"] for f in v2 if f["source"] == "owlv2"] == ["all"]


def test_single_owl_forward_splits_back_into_groups():
    raw = {
        "boxes": [[0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 3, 3]],
        "scores": [0.5, 0.4, 0.3],
        "text_labels": ["person", "knife", "not in catalog"],
    }
    parts = split_by_group(raw, "all")
    assert set(parts) == {"person", "tool_or_weapon_like"}
    assert parts["tool_or_weapon_like"]["text_labels"] == ["knife"]


def obj(label, box, score, source="dino"):
    return {
        "id": f"{source}-{label}-{score}",
        "label": label,
        "bbox_2d": box,
        "score": score,
        "category": "vehicle",
        "sources": [{"detector": source, "score": score}],
    }


def test_nms_removes_same_family_duplicates_only():
    kept = nms(
        [
            obj("car", [0, 0, 10, 10], 0.6),
            obj("taxi", [0, 0, 10, 11], 0.9),
            obj("bus", [0, 0, 10, 10], 0.5),
            obj("car", [50, 50, 60, 60], 0.4),
        ]
    )
    assert [o["label"] for o in kept] == ["taxi", "bus", "car"]


def test_weighted_fusion_averages_boxes_and_rewards_agreement():
    dino = [obj("taxi", [0, 0, 10, 10], 0.5)]
    owl = [obj("car", [2, 0, 12, 10], 0.5, "owlv2")]
    fused, matches = fuse(dino, owl, 0.55, weighted=True)
    assert len(fused) == 1 and len(matches) == 1
    assert fused[0]["bbox_2d"] == [1, 0, 11, 10]
    assert fused[0]["score"] == pytest.approx(0.75)
    unweighted, _ = fuse(dino, owl, 0.55)
    assert len(unweighted) == 2  # v1 needs the same canonical label


def test_v2_detection_runs_planned_forwards(tmp_path):
    from app.detection import detect_image

    calls = []

    class Recorder(EchoDetector):
        def detect(self, source, image, group, thresholds, on_forward, labels=None):
            calls.append((source, group, len(labels or GROUP_LABELS[group])))
            return super().detect(source, image, group, thresholds, on_forward, labels)

    image = Image.new("RGB", (64, 48))
    progress = {}
    result = detect_image(image, {}, Recorder(None), PROFILES["v2"]["detection"], progress)
    assert (
        result["detection_forwards"]
        == len(calls)
        == len(plan_forwards(PROFILES["v2"]["detection"]))
    )
    assert calls[-1][:2] == ("owlv2", "all")
    assert [o["label"] for o in result["objects"]] == ["person"]


# --- crops ----------------------------------------------------------------------


def test_crop_geometry():
    from app import crops

    assert crops.fit(10, 10, 64 * 1024, 256 * 1024) == (256, 256)  # small crops upscale
    w, h = crops.fit(4000, 1000, 64 * 1024, 256 * 1024)
    assert w % 32 == 0 and h % 32 == 0 and w * h <= 256 * 1024
    assert crops.expand([10, 10, 20, 20], (100, 100), 0.15) == [3, 3, 27, 27]  # 24 px minimum
    assert crops.expand([0, 0, 100, 50], (100, 50), 0.15) == [0, 0, 100, 50]
    assert crops.relative_1000([50, 25, 100, 50], (100, 50)) == [500, 500, 1000, 1000]


def rows_for(boxes):
    from app.grounded_prompt import evidence

    objects = [
        {"id": f"obj-{i}", "label": "bag", "bbox_2d": box, "score": 0.9 - i / 10}
        for i, box in enumerate(boxes)
    ]
    return evidence(objects, 96, 64)


def test_messages_carry_positions_and_one_image_per_region():
    from app import crops

    rows = rows_for([[0, 0, 32, 32], [40, 10, 90, 60]])
    images, layout = crops.prepare(Image.new("RGB", (96, 64)), rows, 0.15, 4, 16)
    chat = crops.messages(rows, layout["regions"], "system")
    parts = chat[1]["content"]
    assert sum(p["type"] == "image" for p in parts) == len(images) == 3
    assert parts[2]["text"].startswith("Vùng R1: bbox_2d [0, 0, 333, 500]")
    assert parts[2]["text"].endswith('detector gợi ý "bag" (bag).')  # not in the catalog
    assert "obj-" not in json.dumps(chat, ensure_ascii=False)  # archive IDs never shown
    assert "R1, R2" in parts[-1]["text"]
    tail = parts[-1]["text"]
    assert tail.index('"objects"') < tail.index('"relations"')  # relations last
    assert '"subject_id": "R1"' not in tail  # no concrete chain to copy
    empty = crops.messages([], [], "system")[1]["content"]
    assert sum(p["type"] == "image" for p in empty) == 1


def test_caption_crops_through_the_native_processor(tmp_path, monkeypatch):
    from pathlib import Path

    from transformers import AutoProcessor, LogitsProcessor, LogitsProcessorList

    from app.region_token_backend import RegionTokenBackend, configure_stop_tokens
    from tests.test_region_token_native import tiny_model

    processor = AutoProcessor.from_pretrained(
        Path(__file__).parents[1] / "assets/region-token-processor",
        local_files_only=True,
        min_pixels=200704,
        max_pixels=602112,
    )
    model = tiny_model(real_tokens=True)
    configure_stop_tokens(model, processor.tokenizer)
    backend = RegionTokenBackend(model, processor, {})
    fixture = {
        "caption": "Một chiếc túi.",
        "objects": [
            {
                "id": "R1",
                "name_vi": "Túi",
                "description_vi": "Trắng.",
                "status": "confirmed",
                "duplicate_of": None,
            },
            {
                "id": "R2",
                "name_vi": "Túi",
                "description_vi": "Trùng.",
                "status": "duplicate",
                "duplicate_of": "R1",
            },
        ],
        "relations": [],
    }
    ids = processor.tokenizer.encode(
        json.dumps(fixture, ensure_ascii=False), add_special_tokens=False
    )
    ids.append(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    original, calls = model.generate, []

    def generate(**kwargs):
        calls.append(kwargs)
        prefix = kwargs["input_ids"].shape[1]

        class Forced(LogitsProcessor):
            def __call__(self, seq, scores):
                scores.fill_(float("-inf"))
                scores[:, ids[seq.shape[1] - prefix]] = 0
                return scores

        kwargs["logits_processor"] = LogitsProcessorList([Forced()])
        return original(**kwargs)

    monkeypatch.setattr(model, "generate", generate)
    rows = rows_for([[0, 0, 12, 12], [40, 10, 90, 60]])
    config = {**PROFILES["v2"]["caption"], "crop_min_tokens": 4, "crop_max_tokens": 16}
    result = backend.caption_crops(Image.new("RGB", (96, 64), "white"), rows, tmp_path, config)
    assert result["caption"] == "Một chiếc túi."
    assert [(o["id"], o["status"], o["duplicate_of"]) for o in result["objects"]] == [
        ("obj-0", "confirmed", None),
        ("obj-1", "duplicate", "obj-0"),
    ]
    assert result["visual_blocks"]["local_ids"] == {"R1": "obj-0", "R2": "obj-1"}
    grids = calls[0]["image_grid_thw"].tolist()
    regions = result["visual_blocks"]["regions"]
    assert len(grids) == 3 and [g[2] * 16 for g in grids[1:]] == [
        r["input_size"][0] for r in regions
    ]
    assert calls[0]["do_sample"] is True and calls[0]["top_k"] == 20
    assert (tmp_path / "crops" / "obj-0.jpg").is_file()
    assert regions[0]["upscale"] > 1  # the 12 px box is enlarged, not left at 1 token


# --- pipeline and web --------------------------------------------------------------


def test_v2_pipeline_captions_images_without_detections(tmp_path):
    from app.pipeline import run_image

    class Empty(EchoDetector):
        def detect(self, *args, **kwargs):
            super().detect(*args, **kwargs)
            return {"boxes": [], "scores": [], "text_labels": []}

    source = tmp_path / "a.png"
    Image.new("RGB", (64, 48)).save(source)
    backend, stages = ParityCaption(), []
    result = run_image(
        source,
        tmp_path,
        tmp_path / str(uuid.uuid4()),
        detector_factory=Empty,
        caption_loader=lambda _: backend,
        on_event=lambda stage, **_: stages.append(stage),
        profile="v2",
    )
    assert result["objects"] == [] and backend.crop_calls == 1
    assert stages[:3] == ["normalize", "detect", "select"] and stages[-1] == "done"
    assert result["profile"]["name"] == "v2"


def wait(client, job_id):
    for _ in range(200):
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in ("ok", "error"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_web_lab_runs_and_compares_profiles(tmp_path):
    from fastapi.testclient import TestClient

    from app.engine import Engine
    from app.web import create_app

    loads = []

    def loader(path):
        loads.append(path)
        return ParityCaption()

    engine = Engine(tmp_path / "models", detector_factory=EchoDetector, caption_loader=loader)
    client = TestClient(create_app(engine, tmp_path / "web"))
    assert client.get("/").status_code == 200
    config = client.get("/api/config").json()
    assert set(config["groups"]) == set(GROUP_LABELS) and config["default_profile"] == "v3"

    data = io.BytesIO()
    Image.new("RGB", (96, 64), "white").save(data, "PNG")
    reply = client.post(
        "/api/jobs",
        files={"image": ("scene.png", data.getvalue(), "image/png")},
        data={"profiles": "v2,v1", "overrides": json.dumps({"v2": {"threshold": 0.4}})},
    )
    assert reply.status_code == 200
    jobs = reply.json()["jobs"]
    assert [j["profile"] for j in jobs] == ["v2", "v1"] and jobs[0]["batch"] == jobs[1]["batch"]
    done = [wait(client, j["id"]) for j in jobs]
    assert [d["status"] for d in done] == ["ok", "ok"]
    assert len(loads) == 1  # Qwen stays loaded between jobs
    v2 = done[0]
    assert v2["response"]["result"]["profile"]["detection"]["thresholds"]["threshold"] == 0.4
    assert [e["stage"] for e in v2["events"]][-1] == "done"
    assert (
        client.get(f"/api/jobs/{v2['id']}/file", params={"path": "normalized.png"}).status_code
        == 200
    )
    assert (
        client.get(f"/api/jobs/{v2['id']}/file", params={"path": "../job.json"}).status_code == 404
    )
    assert client.get(f"/api/jobs/{v2['id']}/source").status_code == 200
    listed = client.get("/api/jobs").json()["jobs"]
    assert {j["caption"] for j in listed} == {"Người."}

    bad = client.post(
        "/api/jobs",
        files={"image": ("x.png", data.getvalue(), "image/png")},
        data={"profiles": "v2", "overrides": json.dumps({"v2": {"threshold": 5}})},
    )
    assert bad.status_code == 422
    wrong_type = client.post("/api/jobs", files={"image": ("x.txt", b"hi", "text/plain")})
    assert wrong_type.status_code == 415

    # History survives a restart; an interrupted job is marked, not left running.
    restarted = TestClient(create_app(engine, tmp_path / "web"))
    assert len(restarted.get("/api/jobs").json()["jobs"]) == 2


def test_dino_empty_result_has_no_phantom_label():
    import torch

    from app.grounding_backend import GroundingBackend

    class Processor:
        tokenizer = staticmethod(lambda text, add_special_tokens: {"input_ids": [1, 2]})

        def __call__(self, **kwargs):
            class Inputs(dict):
                input_ids = torch.tensor([[1, 2]])

                def to(self, device):
                    return self

            return Inputs()

        def post_process_grounded_object_detection(self, *args, **kwargs):
            empty = torch.zeros((0, 4))
            return [{"boxes": empty, "scores": torch.zeros(0), "text_labels": [""]}]

    backend = GroundingBackend.__new__(GroundingBackend)
    backend.settings = type("S", (), {"device": "cpu"})()
    backend.torch, backend.processor, backend.token_limit = torch, Processor(), 256
    backend.model = lambda **kwargs: None
    raw = backend.detect(Image.new("RGB", (8, 8)), "car.", 0.3, 0.25)
    assert raw == {"boxes": [], "scores": [], "text_labels": []}


def test_selection_drops_specks_and_weighs_area():
    from app.selection import select_regions

    objects = [
        {"id": "speck", "label": "security camera", "bbox_2d": [0, 0, 9, 7], "score": 0.9},
        {"id": "small", "label": "cup", "bbox_2d": [0, 0, 30, 30], "score": 0.8},
        {"id": "large", "label": "person", "bbox_2d": [100, 100, 600, 900], "score": 0.5},
    ]
    kept, skipped = select_regions(
        objects,
        limit=1,
        image_size=(1000, 1000),
        min_side=20,
        min_area=0.0005,
        rank_by_area=True,
    )
    assert [o["id"] for o in kept] == ["large"]
    assert {s["id"]: s["reason"] for s in skipped} == {
        "speck": "too_small",
        "small": "region_limit",
    }


def test_caption_prefix_is_stripped_and_recorded():
    from app.grounded_scene import validate_scene

    raw = json.dumps({"caption": "Ảnh 1: một người đi xe đạp.", "objects": [], "relations": []})
    result = validate_scene(raw, [])
    assert result["caption"] == "Một người đi xe đạp."
    assert "stripped_caption_prefix" in result["repairs"]


def test_cjk_tokens_are_found_and_blocked(tmp_path, monkeypatch):
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    from app.region_token_backend import BlockTokens, cjk_token_ids

    assets = Path(__file__).parents[1] / "assets/region-token-processor"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    blocked = set(cjk_token_ids(tokenizer))
    han = tokenizer.encode("格子", add_special_tokens=False)
    viet = tokenizer.encode("áo sơ mi kẻ ô", add_special_tokens=False)
    assert set(han) <= blocked and not set(viet) & blocked
    assert cjk_token_ids(tokenizer) == sorted(blocked)  # second call reads the cache
    scores = torch.zeros(1, len(tokenizer))
    BlockTokens(han)(None, scores)
    assert torch.isneginf(scores[0, han]).all() and scores[0, viet[0]] == 0


def test_every_catalog_label_has_a_vietnamese_name():
    from app.grounding_catalog import LABEL_VI
    from app.naming import label_hint

    catalog = {label for labels in GROUP_LABELS.values() for label in labels}
    assert catalog == set(LABEL_VI)
    assert label_hint("Helmet") == "mũ bảo hiểm"
    assert label_hint("knife kitchen knife") == "dao bếp"  # merged DINO phrase
    assert label_hint("lamp post") == "lamp post"


def test_names_resolve_to_catalog_labels_or_outside():
    from app.naming import resolve

    assert resolve("Áo khoác màu xanh") == ("label", "jacket")
    assert resolve("cái cuốc") == ("label", "hoe")
    assert resolve("xe hơi") == ("label", "car")
    assert resolve("máy ảnh") == ("label", "camera")  # not the 'ảnh' outside term
    assert resolve("thùng rác xanh") == ("outside", "thùng rác")
    assert resolve("poster quảng cáo")[0] == "outside"
    assert resolve("vật lạ") == (None, None)


def test_decide_sets_status_from_the_models_own_name():
    from app.naming import decide

    rows = [
        {"id": "hoe", "detector_label": "stun gun"},
        {"id": "bike", "detector_label": "bicycle bicycle"},
        {"id": "poster", "detector_label": "contract"},
        {"id": "mirror-man", "detector_label": "person"},
        {"id": "blob", "detector_label": "handbag"},
        {"id": "far", "detector_label": "car"},
    ]

    def obj(identifier, name, description="y", status="confirmed"):
        return {
            "id": identifier,
            "name_vi": name,
            "description_vi": description,
            "status": status,
            "duplicate_of": None,
        }

    result = {
        "objects": [
            obj("hoe", "cái cuốc"),
            obj("bike", "xe đạp"),
            obj("poster", "tấm poster"),
            obj("mirror-man", "người", "Người phản chiếu trong gương."),
            obj("blob", "vật màu đen"),
            obj("far", "ô tô", status="uncertain"),
        ],
        "relations": [
            {
                "subject_id": "mirror-man",
                "object_id": "bike",
                "predicate_vi": "đứng cạnh",
                "status": "uncertain",
                "evidence_vi": "z",
            }
        ],
        "repairs": [],
    }
    decide(result, rows)
    by_id = {o["id"]: o for o in result["objects"]}
    hoe = by_id["hoe"]
    assert (hoe["status"], hoe["category"], hoe["verified_label"]) == (
        "corrected",
        "tool_or_weapon_like",
        "hoe",
    )
    assert by_id["bike"]["status"] == "confirmed"  # merged DINO phrase, same family
    assert by_id["poster"]["status"] == "rejected"
    assert by_id["mirror-man"]["status"] == "rejected"
    assert by_id["blob"]["status"] == "confirmed"  # unplaceable name keeps model status
    assert "unmapped_name:blob" in result["repairs"]
    assert by_id["far"]["status"] == "uncertain"  # the model's own doubt is kept
    assert result["relations"] == []
    assert "named_other_label:hoe:stun gun->hoe" in result["repairs"]


def test_merged_dino_phrases_join_their_family():
    from app.vision_results import concept

    assert concept("bicycle bicycle") == concept("bicycle")
    assert concept("knife kitchen knife") == concept("knife")
    assert concept("lamp post") == "lamp post"


def test_people_are_exempt_from_the_label_cap():
    from app.selection import select_regions

    people = [
        {"id": f"p{i}", "label": "person", "bbox_2d": [i * 100, 0, i * 100 + 80, 300], "score": 0.6}
        for i in range(6)
    ]
    kept, skipped = select_regions(people, limit=12, max_per_label=3, image_size=(1000, 1000))
    assert len(kept) == 6 and not skipped


def test_selection_favours_people_caps_labels_and_merges_nested_boxes():
    from app.selection import select_regions

    def box(identifier, label, bbox, score):
        return {"id": identifier, "label": label, "bbox_2d": bbox, "score": score}

    objects = [
        box("table", "table", [0, 0, 600, 300], 0.8),
        box("child", "person", [600, 0, 800, 300], 0.6),
        box("coat", "coat", [0, 300, 400, 700], 0.8),
        box("helmet-a", "helmet", [700, 700, 770, 740], 0.4),
        box("helmet-b", "helmet", [700, 700, 770, 775], 0.3),
        *[box(f"car-{i}", "car", [i * 100, 800, i * 100 + 90, 900], 0.7) for i in range(5)],
    ]
    kept, skipped = select_regions(
        objects,
        limit=8,
        iou_threshold=0.5,
        image_size=(1000, 1000),
        rank_by_area=True,
        contain_threshold=0.8,
        max_per_label=3,
        person_weight=2.0,
        apparel_weight=0.5,
    )
    reasons = {s["id"]: s["reason"] for s in skipped}
    kept_ids = {o["id"] for o in kept}
    assert {"table", "child", "coat"} <= kept_ids
    # Nested helmets (IoU only ~0.53): one is kept, the other is its duplicate.
    assert len(kept_ids & {"helmet-a", "helmet-b"}) == 1
    assert "duplicate_box" in (reasons.get("helmet-a"), reasons.get("helmet-b"))
    assert sorted(reasons.values()) == ["duplicate_box", "label_limit", "label_limit"]

    from app.selection import priority

    def rank(o):
        return priority(o, 0, (1000, 1000), 2.0, 0.5)

    child, coat = objects[1], objects[2]
    assert rank(child) < rank(coat)  # a person outranks a larger, more confident coat
    assert priority(coat, 0, (1000, 1000)) < priority(child, 0, (1000, 1000))
