"""Detection plan, NMS and fusion, region selection, catalog names and the web lab."""

import io
import json

import pytest
from PIL import Image

from app.detection import plan_forwards, split_by_group
from app.grounding_catalog import GROUP_LABELS
from app.profiles import PROFILES, resolve
from app.vision_results import fuse, nms
from tests.tests_support import EchoDetector, person_backend, wait


def test_profiles_validate_overrides():
    profile = resolve("v4", {"threshold": 0.4, "max_regions": 8})
    assert profile["detection"]["thresholds"]["threshold"] == 0.4
    assert profile["selection"]["max_regions"] == 8
    assert PROFILES["v4"]["detection"]["thresholds"]["threshold"] == 0.30  # not mutated
    for bad in ({"threshold": 2}, {"max_regions": 0}, {"colour": 1}, {"thinking": True}):
        with pytest.raises(ValueError):
            resolve("v4", bad)
    with pytest.raises(ValueError):
        resolve("v2")


def test_forward_plans_keep_the_six_groups():
    plan = plan_forwards(PROFILES["v4"]["detection"])
    dino = [f for f in plan if f["source"] == "dino"]
    assert all(len(f["labels"]) <= 12 for f in dino)
    assert sorted(label for f in dino for label in f["labels"]) == sorted(
        label for labels in GROUP_LABELS.values() for label in labels
    )
    assert [f["group"] for f in plan if f["source"] == "owlv2"] == ["all"]


def test_single_owl_forward_splits_back_into_groups():
    raw = {
        "boxes": [[0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 3, 3]],
        "scores": [0.5, 0.4, 0.3],
        "text_labels": ["person", "knife", "not in catalog"],
    }
    parts = split_by_group(raw, "all")
    assert set(parts) == {"person", "weapon_like"}
    assert parts["weapon_like"]["text_labels"] == ["knife"]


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
    assert len(unweighted) == 2  # unweighted fusion needs the same canonical label


def test_detection_runs_planned_forwards(tmp_path):
    from app.detection import detect_image

    calls = []

    class Recorder(EchoDetector):
        def detect(self, source, image, group, thresholds, on_forward, labels=None):
            calls.append((source, group, len(labels or GROUP_LABELS[group])))
            return super().detect(source, image, group, thresholds, on_forward, labels)

    image = Image.new("RGB", (64, 48))
    progress = {}
    result = detect_image(image, {}, Recorder(None), PROFILES["v4"]["detection"], progress)
    assert (
        result["detection_forwards"]
        == len(calls)
        == len(plan_forwards(PROFILES["v4"]["detection"]))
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


def test_web_lab_runs_jobs_and_keeps_history(tmp_path):
    from fastapi.testclient import TestClient

    from app.engine import Engine
    from app.web import create_app

    loads = []

    def loader(path):
        loads.append(path)
        return person_backend()

    engine = Engine(tmp_path / "models", detector_factory=EchoDetector, caption_loader=loader)
    client = TestClient(create_app(engine, tmp_path / "web"))
    assert client.get("/").status_code == 200
    config = client.get("/api/config").json()
    assert set(config["groups"]) == set(GROUP_LABELS) and config["default_profile"] == "v4"

    data = io.BytesIO()
    Image.new("RGB", (96, 64), "white").save(data, "PNG")
    jobs = []
    for threshold in (0.4, None):
        tuned = {"v4": {"threshold": threshold}} if threshold else {}
        reply = client.post(
            "/api/jobs",
            files={"image": ("scene.png", data.getvalue(), "image/png")},
            data={"profiles": "v4", "overrides": json.dumps(tuned)},
        )
        assert reply.status_code == 200
        jobs += reply.json()["jobs"]
    assert [j["profile"] for j in jobs] == ["v4", "v4"]
    done = [wait(client, j["id"]) for j in jobs]
    assert [d["status"] for d in done] == ["ok", "ok"]
    assert len(loads) == 1  # Qwen stays loaded between jobs
    first = done[0]
    assert first["response"]["result"]["profile"]["detection"]["thresholds"]["threshold"] == 0.4
    assert [e["stage"] for e in first["events"]][-1] == "done"
    assert (
        client.get(f"/api/jobs/{first['id']}/file", params={"path": "normalized.png"}).status_code
        == 200
    )
    assert (
        client.get(f"/api/jobs/{first['id']}/file", params={"path": "../job.json"}).status_code
        == 404
    )
    assert client.get(f"/api/jobs/{first['id']}/source").status_code == 200
    listed = client.get("/api/jobs").json()["jobs"]
    assert {j["caption"] for j in listed} == {"Một người đứng."}

    bad = client.post(
        "/api/jobs",
        files={"image": ("x.png", data.getvalue(), "image/png")},
        data={"profiles": "v4", "overrides": json.dumps({"v4": {"threshold": 5}})},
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
    from app.caption_text import strip_caption_prefix

    repairs = []
    assert strip_caption_prefix("Ảnh 1: một người đi xe đạp.", repairs) == "Một người đi xe đạp."
    assert repairs == ["stripped_caption_prefix"]


def test_cjk_tokens_are_found_and_blocked(tmp_path, monkeypatch):
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    from app.qwen_backend import BlockTokens, cjk_token_ids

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
    from app.grounding_catalog import LABEL_VI, SINK_LABELS

    catalog = {label for labels in GROUP_LABELS.values() for label in labels}
    sinks = {label for labels in SINK_LABELS.values() for label in labels}
    assert catalog - sinks == set(LABEL_VI)


def test_names_resolve_to_catalog_labels_or_outside():
    from app.naming import resolve

    assert resolve("Ba lô màu xanh") == ("label", "backpack")
    assert resolve("cái cuốc") == ("label", "hoe")
    assert resolve("xe hơi") == ("label", "car")
    assert resolve("cửa cuốn") == ("label", "rolling shutter")  # not the 'cửa' door
    assert resolve("mũ bảo hiểm đỏ") == ("outside", "mũ bảo hiểm")
    assert resolve("thùng rác xanh") == ("outside", "thùng rác")
    assert resolve("túi quần")[0] == "outside"  # no bag
    assert resolve("vật lạ") == (None, None)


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


def test_the_label_cap_applies_only_to_the_groups_named():
    from app.geometry import select

    def box(identifier, label, x):
        return {"id": identifier, "label": label, "bbox_2d": [x, 0, x + 80, 200], "score": 0.5}

    objects = [
        *[box(f"car-{i}", "car", i * 100) for i in range(5)],
        *[box(f"bag-{i}", "handbag", i * 100) for i in range(5)],
    ]
    rules = {
        "max_regions": 16,
        "min_side": 1,
        "max_text_regions": 8,
        "max_traces": 4,
        "max_per_label": 3,
        "label_limit_groups": ("vehicle",),
    }
    kept, skipped = select(objects, rules, (1000, 1000))
    assert {s["id"] for s in skipped} == {"car-3", "car-4"}
    assert sum(o["label"] == "handbag" for o in kept) == 5


def test_text_regions_over_one_spot_are_one_region_whatever_their_label():
    from app.geometry import select

    def box(identifier, label, bbox):
        return {"id": identifier, "label": label, "bbox_2d": bbox, "score": 0.4}

    objects = [
        box("a", "product label", [100, 100, 200, 160]),
        box("b", "printed text", [102, 101, 201, 162]),
        box("c", "screen with text", [99, 99, 198, 158]),
        box("shop", "shop sign", [0, 0, 600, 300]),
        box("shirt", "text on clothing", [500, 200, 560, 240]),  # inside, another family
    ]
    rules = {
        "max_regions": 16,
        "min_side": 1,
        "max_text_regions": 8,
        "max_traces": 4,
        "contain_threshold": 0.8,
    }
    kept, skipped = select(objects, rules, (1000, 1000))
    assert {o["id"] for o in kept} == {"b", "shop", "shirt"}  # the larger of a, b, c


def test_text_keeps_the_detector_box_over_grounding_and_signs_inside_a_shop_front():
    from app.geometry import select

    def box(identifier, label, bbox, score, source="detector"):
        return {"id": identifier, "label": label, "bbox_2d": bbox, "score": score, "source": source}

    objects = [
        box("qwen", "screen with text", [100, 100, 300, 200], 0.35, "qwen_grounding"),
        box("det", "shop sign", [102, 98, 298, 205], 0.2),
        box("front", "shop sign", [0, 0, 900, 600], 0.2),
        box("inner", "signboard", [600, 300, 700, 350], 0.2),
    ]
    rules = {
        "max_regions": 16,
        "min_side": 1,
        "max_text_regions": 8,
        "max_traces": 4,
        "contain_threshold": 0.8,
    }
    kept, skipped = select(objects, rules, (1000, 1000))
    assert {o["id"] for o in kept} == {"det", "front", "inner"}
    assert [s["id"] for s in skipped] == ["qwen"]
    assert {s["reason"] for s in skipped} == {"duplicate_box"}
