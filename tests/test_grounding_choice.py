"""Choosing the grounding checkpoint: Grounding DINO base (default) or LLMDet."""

import hashlib
import io
import json
import uuid

import pytest
from PIL import Image

from app.profiles import PROFILES, resolve
from app.vision_registry import (
    DEFAULT_GROUNDING,
    GROUNDING_MODELS,
    MODELS,
    receipt_id_key,
    receipt_name,
)
from tests.tests_support import EchoDetector


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_registry_pins_llmdet_next_to_dino():
    assert GROUNDING_MODELS == ("dino", "llmdet_tiny", "llmdet_base")
    assert DEFAULT_GROUNDING == "dino"
    for name in GROUNDING_MODELS:
        spec = MODELS[name]
        assert len(spec["revision"]) == 40 and "model.safetensors" in spec["files"]
        assert set(spec["weight_sha256"]) <= set(spec["files"])
        assert receipt_name(name) == "grounding_checkpoint.json"
        assert receipt_id_key(name) == "model_id"
    assert MODELS["llmdet_tiny"]["repo_id"] == "iSEE-Laboratory/llmdet_tiny"
    # MM-Grounding-DINO repos ship no tokenizer.json; asking for it would fail the download.
    assert "tokenizer.json" not in MODELS["llmdet_tiny"]["files"]
    assert len({MODELS[n]["directory"] for n in MODELS}) == len(MODELS)
    assert (
        receipt_name("owlv2") == "vision_checkpoint.json" and receipt_id_key("owlv2") == "repo_id"
    )


def test_profiles_default_to_dino_and_accept_a_detector_override():
    for name in PROFILES:
        assert resolve(name)["detection"]["grounding"] == "dino"
        assert resolve(name, {"detector": "llmdet_tiny"})["detection"]["grounding"] == "llmdet_tiny"
    assert resolve("v3", {"detector": None})["detection"]["grounding"] == "dino"
    with pytest.raises(ValueError, match="detector must be one of"):
        resolve("v3", {"detector": "yolo"})
    assert PROFILES["v3"]["detection"]["grounding"] == "dino"  # resolve copies


class Recording(EchoDetector):
    made = []

    def __init__(self, root, grounding="dino"):
        super().__init__(root, grounding)
        self.made.append(grounding)


def test_pipeline_hands_the_profile_detector_to_the_factory(tmp_path):
    from app.pipeline import run_image

    image = tmp_path / "scene.png"
    Image.new("RGB", (64, 48), "white").save(image)
    Recording.made = []
    result = run_image(
        image,
        tmp_path,
        tmp_path / "runs" / str(uuid.uuid4()),
        detect_only=True,
        detector_factory=Recording,
        profile="v3",
        overrides={"detector": "llmdet_tiny"},
    )
    assert Recording.made == ["llmdet_tiny"]
    assert result["grounding"] == "llmdet_tiny"
    assert result["detection_profile"]["grounding"] == "llmdet_tiny"
    run_image(
        image,
        tmp_path,
        tmp_path / "runs" / str(uuid.uuid4()),
        detect_only=True,
        detector_factory=Recording,
        profile="v3",
    )
    assert Recording.made == ["llmdet_tiny", "dino"]


def test_engine_reloads_detectors_only_when_the_checkpoint_changes(tmp_path):
    from app.engine import Persistent

    events = []

    class Tracked(EchoDetector):
        def __init__(self, root, grounding="dino"):
            self.grounding = grounding

        def load(self):
            events.append(("load", self.grounding))

        def close(self):
            events.append(("close", self.grounding))

    keep = Persistent(Tracked)
    keep(tmp_path)
    keep(tmp_path)
    keep(tmp_path, grounding="llmdet_tiny")
    keep(tmp_path, grounding="llmdet_tiny")
    assert events == [("load", "dino"), ("close", "dino"), ("load", "llmdet_tiny")]
    keep.shutdown()
    assert keep.inner is None and keep.key is None


def fake_checkpoint(root, name, monkeypatch):
    """Files on disk plus a receipt, with the registry's weight hash pointed at them."""
    spec = dict(MODELS[name])
    path = root / spec["directory"]
    path.mkdir(parents=True)
    for filename in spec["files"]:
        (path / filename).write_bytes(f"{name}/{filename}".encode())
    spec["weight_sha256"] = {"model.safetensors": sha(path / "model.safetensors")}
    monkeypatch.setitem(MODELS, name, spec)
    receipt = {
        receipt_id_key(name): spec["repo_id"],
        "revision": spec["revision"],
        "sha256": {f: sha(path / f) for f in spec["files"]},
    }
    (path / receipt_name(name)).write_text(json.dumps(receipt))
    return path


def test_verify_checkpoint_checks_llmdet_and_names_the_download(tmp_path, monkeypatch):
    from app import detection

    monkeypatch.setattr(detection, "STAMPS", tmp_path / "stamps.json")
    with pytest.raises(ValueError, match="download_models.py --only llmdet_tiny"):
        detection.verify_checkpoint(tmp_path, "llmdet_tiny")
    path = fake_checkpoint(tmp_path, "llmdet_tiny", monkeypatch)
    assert detection.verify_checkpoint(tmp_path, "llmdet_tiny") == path.resolve()
    (path / "vocab.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch: llmdet_tiny/vocab.txt"):
        detection.verify_checkpoint(tmp_path, "llmdet_tiny")


def test_detection_backend_rejects_an_unknown_detector(tmp_path):
    from app.detection import DetectionBackend

    assert DetectionBackend(tmp_path, device="cpu").grounding == "dino"
    with pytest.raises(ValueError, match="Unknown grounding detector"):
        DetectionBackend(tmp_path, device="cpu", grounding="owlv2")


def test_download_writes_a_grounding_receipt_for_llmdet(tmp_path, monkeypatch):
    import huggingface_hub

    from scripts import download_models

    spec = dict(MODELS["llmdet_tiny"])

    def snapshot_download(repo_id, revision, local_dir, allow_patterns):
        assert (repo_id, revision) == (spec["repo_id"], spec["revision"])
        assert sorted(allow_patterns) == sorted(spec["files"])
        for filename in allow_patterns:
            (local_dir / filename).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / filename).write_bytes(filename.encode())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    weights = hashlib.sha256(b"model.safetensors").hexdigest()
    monkeypatch.setitem(
        MODELS, "llmdet_tiny", {**spec, "weight_sha256": {"model.safetensors": weights}}
    )
    download_models.detector(tmp_path, "llmdet_tiny")
    receipt = json.loads((tmp_path / "llmdet-tiny" / "grounding_checkpoint.json").read_text())
    assert receipt["model_id"] == "iSEE-Laboratory/llmdet_tiny"
    assert receipt["revision"] == spec["revision"]
    assert set(receipt["sha256"]) == set(spec["files"])


def tiny_mm_grounding_dino(path):
    """A random MM-Grounding-DINO (LLMDet's architecture) saved like a Hub checkpoint."""
    import torch
    from transformers import (
        BertConfig,
        BertTokenizer,
        GroundingDinoImageProcessor,
        GroundingDinoProcessor,
        MMGroundingDinoConfig,
        MMGroundingDinoForObjectDetection,
        SwinConfig,
    )

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "person", "car", "hoe"]
    path.mkdir(parents=True)
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    processor = GroundingDinoProcessor(
        GroundingDinoImageProcessor(size={"shortest_edge": 64, "longest_edge": 96}),
        BertTokenizer(str(path / "vocab.txt")),
    )
    config = MMGroundingDinoConfig(
        backbone_config=SwinConfig(
            embed_dim=8,
            depths=[1, 1, 1, 1],
            num_heads=[1, 1, 1, 1],
            window_size=2,
            image_size=64,
            out_features=["stage2", "stage3", "stage4"],
            out_indices=[2, 3, 4],
        ),
        text_config=BertConfig(
            vocab_size=len(words),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            intermediate_size=16,
        ),
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_n_points=1,
        decoder_n_points=1,
        num_queries=10,
        max_text_len=256,
        decoder_bbox_embed_share=False,
        decoder_cls_embed_share=False,
    )
    torch.manual_seed(0)
    MMGroundingDinoForObjectDetection(config).eval().save_pretrained(path)
    processor.save_pretrained(path)
    files = tuple(sorted(p.name for p in path.iterdir()))
    receipt = {
        "model_id": "fixture/mm-grounding-dino",
        "revision": "0" * 40,
        "sha256": {f: sha(path / f) for f in files},
    }
    (path / "grounding_checkpoint.json").write_text(json.dumps(receipt))
    return files


def test_grounding_backend_runs_an_mm_grounding_dino_checkpoint(tmp_path):
    """LLMDet loads and post-processes through the same backend as Grounding DINO."""
    from types import SimpleNamespace

    from app.detection import DetectionBackend
    from app.grounding_backend import GroundingBackend
    from app.profiles import PROFILES

    thresholds = PROFILES["v3"]["detection"]["thresholds"]

    path = tmp_path / "mm"
    files = tiny_mm_grounding_dino(path)
    settings = SimpleNamespace(
        model_path=path,
        device="cpu",
        repo_id="fixture/mm-grounding-dino",
        revision="0" * 40,
        files=files,
    )
    grounding = GroundingBackend(settings)
    grounding.load()
    assert type(grounding.model).__name__ == "MMGroundingDinoForObjectDetection"
    image = Image.new("RGB", (80, 60), "white")
    events = []
    raw = grounding.detect(image, "person . car .", 0.0, 0.0, on_forward=events.append)
    assert events == ["started", "completed"]
    assert len(raw["boxes"]) == len(raw["scores"]) == len(raw["text_labels"]) == 10
    for box in raw["boxes"]:
        assert 0 <= box[0] <= box[2] <= 80 and 0 <= box[1] <= box[3] <= 60

    # A wrong identity is refused before any weight is read.
    with pytest.raises(ValueError, match="không khớp"):
        GroundingBackend(SimpleNamespace(**{**vars(settings), "repo_id": "other/repo"})).load()

    # DetectionBackend's "dino" branch answers through it with the profile thresholds.
    backend = DetectionBackend(tmp_path, device="cpu", grounding="llmdet_tiny")
    backend.dino = grounding
    out = backend.detect("dino", image, "person", thresholds, lambda event: None)
    assert set(out) == {"boxes", "scores", "text_labels"}
    assert all(s > thresholds["threshold"] for s in out["scores"])

    # Phrase decoding names every box with exactly one prompt label.
    grounding.settings.decode = "phrases"
    raw = grounding.detect(image, "person . car .", 0.0, 0.9, labels=["person", "car"])
    assert len(raw["boxes"]) == 10 and set(raw["text_labels"]) <= {"person", "car"}
    # Pixel corners, not clipped yet: vision_results.detections clips to the image.
    assert all(len(box) == 4 and box[0] < box[2] and box[1] < box[3] for box in raw["boxes"])
    assert grounding.detect(image, "person . car .", 1.0, 0.0, labels=["person", "car"]) == {
        "boxes": [],
        "scores": [],
        "text_labels": [],
    }


def test_phrase_decoding_scores_each_label_by_its_own_tokens():
    """[CLS] fork lift . car . [SEP]: a label's score is the mean over its tokens."""
    from types import SimpleNamespace

    import torch

    from app.grounding_backend import GroundingBackend

    ids = {"fork": 5, "lift": 6, "car": 7}

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ids[w] for w in text.split()]}

    backend = GroundingBackend(SimpleNamespace(decode="phrases"))
    backend.torch = torch
    backend.processor = SimpleNamespace(tokenizer=Tokenizer())
    labels = ["fork lift", "car"]
    assert backend.spans(labels) == [(1, 3), (4, 5)]
    probs = torch.full((3, 8), 0.01)
    probs[0, 1:3] = torch.tensor([0.9, 0.5])  # fork lift: mean 0.7
    probs[0, 4] = 0.6  # car 0.6: the box is a fork lift
    probs[1, 1] = 0.95  # "fork" alone: mean 0.48, under car's 0.8
    probs[1, 4] = 0.8
    probs[2, 4] = 0.2  # nothing passes 0.3
    outputs = SimpleNamespace(
        logits=torch.logit(probs)[None],
        pred_boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.4]] * 3]),
    )
    raw = backend.by_phrase(outputs, labels, 0.3, (100, 50))
    assert raw["text_labels"] == ["fork lift", "car"]
    assert raw["scores"] == pytest.approx([0.7, 0.8])
    assert raw["boxes"][0] == pytest.approx([40.0, 15.0, 60.0, 35.0])


def test_merge_grounding_keeps_one_box_per_object_and_its_other_labels():
    from app.detection import grounding_alternatives, merge_grounding

    hoe = [100, 100, 300, 160]
    raw_by_group = {
        "tool_or_weapon_like": {
            "dino": [
                {"boxes": [hoe], "scores": [0.49], "text_labels": ["stun gun"]},
                {"boxes": [[101, 99, 300, 161]], "scores": [0.48], "text_labels": ["hoe"]},
            ],
            "owlv2": [],
        },
        "document": {
            "dino": [
                {
                    "boxes": [hoe, [0, 0, 20, 20]],
                    "scores": [0.39, 0.5],
                    "text_labels": ["ticket", "check"],
                }
            ],
            "owlv2": [],
        },
        "person": {"dino": [], "owlv2": []},
    }
    merged = merge_grounding(raw_by_group, 0.8)
    assert sorted(label for _, label, _ in merged) == ["hoe", "ticket"]
    assert raw_by_group["tool_or_weapon_like"]["dino"] == [
        {"boxes": [hoe], "scores": [0.49], "text_labels": ["stun gun"]}
    ]
    assert raw_by_group["document"]["dino"][0]["text_labels"] == ["check"]
    assert raw_by_group["person"]["dino"] == [{"boxes": [], "scores": [], "text_labels": []}]
    alternatives = grounding_alternatives(hoe, merged, 0.8, 3)
    assert [a["label"] for a in alternatives] == ["hoe", "ticket"]
    assert grounding_alternatives([0, 0, 20, 20], merged, 0.8, 3) == []


def test_llmdet_preset_merges_boxes_and_explicit_thresholds_win():
    llmdet = resolve("v3", {"detector": "llmdet_tiny"})["detection"]
    assert llmdet["grounding_merge_iou"] == 0.8
    assert "grounding_merge_iou" not in resolve("v3")["detection"]
    assert "grounding_merge_iou" not in resolve("v3", {"detector": "dino"})["detection"]
    # Overrides apply after the preset, in whatever order they were given.
    chosen = resolve("v3", {"threshold": 0.42, "detector": "llmdet_base"})["detection"]
    assert chosen["thresholds"]["threshold"] == 0.42 and chosen["grounding"] == "llmdet_base"


def test_detect_image_lists_merged_labels_as_alternatives():
    from app.detection import detect_image

    hoe = [100, 100, 300, 160]

    class Chunked:
        """Names the hoe with the first label of every prompt, as LLMDet does."""

        def detect(self, source, image, group, thresholds, on_forward, labels=None):
            on_forward("started")
            on_forward("completed")
            if source != "dino":
                return {"boxes": [], "scores": [], "text_labels": []}
            labels = labels or GROUP_LABELS[group]
            score = 0.6 if "hoe" in labels else 0.4
            return {
                "boxes": [hoe],
                "scores": [score],
                "text_labels": ["hoe" if score > 0.5 else labels[0]],
            }

    from app.grounding_catalog import GROUP_LABELS

    config = resolve("v3", {"detector": "llmdet_tiny"})["detection"]
    progress = {}
    image = Image.new("RGB", (400, 300))
    result = detect_image(image, {"width": 400, "height": 300}, Chunked(), config, progress)
    assert [o["label"] for o in result["objects"]] == ["hoe"]
    alternatives = result["objects"][0]["alternatives"]
    assert len(alternatives) == 3 and all(a["source"] == "dino" for a in alternatives)
    assert result["grounding_merged"] == result["detection_forwards"] - 2  # all but hoe's and OWL's


def test_web_lists_detectors_and_runs_one(tmp_path):
    from fastapi.testclient import TestClient

    from app.engine import Engine
    from app.web import create_app
    from tests.tests_support import wait

    def no_qwen(path):
        raise RuntimeError("caption model not needed here")

    Recording.made = []
    engine = Engine(tmp_path / "models", detector_factory=Recording, caption_loader=no_qwen)
    client = TestClient(create_app(engine, tmp_path / "web"))
    config = client.get("/api/config").json()
    assert list(config["detectors"]) == list(GROUNDING_MODELS)
    assert config["detectors"]["llmdet_tiny"].startswith("LLMDet")
    assert {p["detector"] for p in config["profiles"].values()} == {"dino"}

    data = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(data, "PNG")
    reply = client.post(
        "/api/jobs",
        files={"image": ("scene.png", data.getvalue(), "image/png")},
        data={"profiles": "v3", "overrides": json.dumps({"v3": {"detector": "nope"}})},
    )
    assert reply.status_code == 422
    # The job stops at the caption step; detection, and the checkpoint behind it, is done.
    reply = client.post(
        "/api/jobs",
        files={"image": ("scene.png", data.getvalue(), "image/png")},
        data={"profiles": "v3", "overrides": json.dumps({"v3": {"detector": "llmdet_base"}})},
    )
    assert reply.status_code == 200
    done = wait(client, reply.json()["jobs"][0]["id"])
    assert Recording.made == ["llmdet_base"]
    assert done["detection"]["grounding"] == "llmdet_base"
