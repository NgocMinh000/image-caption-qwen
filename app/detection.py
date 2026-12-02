"""Six DINO/OWLv2 query groups with the retained baseline selection rules."""

import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.grounding_backend import GroundingBackend
from app.grounding_catalog import GROUP_LABELS, LABEL_GROUP, labels_prompt
from app.vision_registry import MODELS
from app.vision_results import detections, fuse, nms


def verify_checkpoint(root, name):
    spec = MODELS[name]
    path = Path(root).resolve() / spec["directory"]
    receipt_name = "grounding_checkpoint.json" if name == "dino" else "vision_checkpoint.json"
    receipt = json.loads((path / receipt_name).read_text(encoding="utf-8"))
    repo = receipt.get("model_id") if name == "dino" else receipt.get("repo_id")
    if repo != spec["repo_id"] or receipt.get("revision") != spec["revision"]:
        raise ValueError(f"Checkpoint identity differs from registry: {name}")
    hashes = receipt.get("sha256", {})
    if set(hashes) != set(spec["files"]):
        raise ValueError(f"Checkpoint receipt has an incomplete file list: {name}")
    for filename, expected in spec["weight_sha256"].items():
        if hashes.get(filename) != expected:
            raise ValueError(f"Weight checksum differs from registry: {name}/{filename}")
    stamps = read_stamps()
    for filename, expected in hashes.items():
        file = path / filename
        stat = file.stat()
        key = f"{file}:{stat.st_size}:{stat.st_mtime_ns}"
        if stamps.get(key) == expected:
            continue
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint file checksum mismatch: {name}/{filename}")
        stamps[key] = expected
    write_stamps(stamps)
    return path


STAMPS = Path.home() / ".cache" / "qwen-region-caption" / "verified-checkpoints.json"


def read_stamps():
    """Files hashed before, keyed by path, size and mtime: ~1.5 GB is not hashed per run.

    Any change to a file's size or modification time makes it hash again.
    """
    try:
        return json.loads(STAMPS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_stamps(stamps):
    try:
        STAMPS.parent.mkdir(parents=True, exist_ok=True)
        STAMPS.write_text(json.dumps(stamps, indent=2), encoding="utf-8")
    except OSError:
        pass  # a read-only home only costs the rehash next time


class DetectionBackend:
    def __init__(self, models_root, device="cuda"):
        self.models_root, self.device = Path(models_root), device
        self.dino = self.owl = self.processor = None

    def load(self):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is required for the image pipeline")
        dino_path = verify_checkpoint(self.models_root, "dino")
        owl_path = verify_checkpoint(self.models_root, "owlv2")
        # verify_checkpoint already hashed every DINO file; do not hash ~1 GB twice.
        self.dino = GroundingBackend(
            SimpleNamespace(model_path=dino_path, device=self.device, checksums_verified=True)
        )
        self.dino.load()
        self.processor = Owlv2Processor.from_pretrained(owl_path, local_files_only=True)
        self.owl = (
            Owlv2ForObjectDetection.from_pretrained(
                owl_path, local_files_only=True, use_safetensors=True
            )
            .to(self.device)
            .eval()
        )
        self.owl.requires_grad_(False)
        limit = self.owl.config.text_config.max_position_embeddings
        for labels in GROUP_LABELS.values():
            for label in labels:
                if (
                    len(self.processor.tokenizer(label, add_special_tokens=True)["input_ids"])
                    > limit
                ):
                    raise ValueError(f"OWLv2 query exceeds its token limit: {label}")

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        """One forward. `labels` defaults to the whole group; "all" groups use LABEL_GROUP."""
        labels = list(labels or GROUP_LABELS[group])
        if source == "dino":
            return self.dino.detect(
                image,
                labels_prompt(labels),
                thresholds["threshold"],
                thresholds["text_threshold"],
                on_forward=on_forward,
            )
        import torch

        inputs = self.processor(images=image, text=[labels], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            on_forward("started")
            output = self.owl(**inputs)
            on_forward("completed")
        result = self.processor.post_process_grounded_object_detection(
            output,
            threshold=thresholds["owl_threshold"],
            target_sizes=[image.size[::-1]],
            text_labels=[labels],
        )[0]
        return {
            "boxes": result["boxes"].detach().cpu().tolist(),
            "scores": result["scores"].detach().cpu().tolist(),
            "text_labels": result["text_labels"],
        }

    def close(self):
        import torch

        self.dino = self.owl = self.processor = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def plan_forwards(config):
    """The detector forwards a detection profile makes, in order.

    v1: per group one DINO sentence of every label and one OWLv2 forward (12 in all).
    v2: DINO prompts of at most `dino_chunk` labels within a group; OWLv2 once with
    every label, since it scores each text query independently.
    """
    plan = []
    for group, labels in GROUP_LABELS.items():
        size = config.get("dino_chunk") or len(labels)
        for start in range(0, len(labels), size):
            plan.append({"source": "dino", "group": group, "labels": labels[start : start + size]})
        if not config.get("owl_single_forward"):
            plan.append({"source": "owlv2", "group": group, "labels": labels})
    if config.get("owl_single_forward"):
        every = tuple(label for labels in GROUP_LABELS.values() for label in labels)
        plan.append({"source": "owlv2", "group": "all", "labels": every})
    return plan


def split_by_group(raw, group):
    """Per-group raw lists; an "all" forward is split by each label's group."""
    if group != "all":
        return {group: raw}
    parts = {}
    for box, score, label in zip(raw["boxes"], raw["scores"], raw["text_labels"], strict=True):
        part = parts.setdefault(
            LABEL_GROUP.get(label.strip()), {"boxes": [], "scores": [], "text_labels": []}
        )
        part["boxes"].append(box)
        part["scores"].append(score)
        part["text_labels"].append(label)
    parts.pop(None, None)
    return parts


def detect_image(image, metadata, backend, config, progress):
    """Run the profile's forwards, then per group: NMS each detector, fuse the two.

    `config` is a profile's "detection" section (app/profiles.py).
    """
    thresholds = config["thresholds"]
    plan = plan_forwards(config)
    started = time.perf_counter()
    progress.update(status="running", image=metadata, groups=[], objects=[], forward_ledger=[])
    raw_by_group = {group: {"dino": [], "owlv2": []} for group in GROUP_LABELS}
    for step in plan:

        def forward(event, step=step):
            ledger = progress["forward_ledger"]
            if event == "started":
                if len(ledger) >= len(plan):
                    raise ValueError(f"Detection exceeded {len(plan)} forward attempts")
                ledger.append(
                    {"group": step["group"], "source": step["source"], "status": "started"}
                )
            elif event == "completed" and ledger:
                ledger[-1]["status"] = "completed"
            else:
                raise ValueError("Unexpected detector forward event")

        group, labels = step["group"], step["labels"]
        whole_group = group != "all" and tuple(labels) == GROUP_LABELS[group]
        extra = {} if whole_group else {"labels": labels}
        raw = backend.detect(step["source"], image, group, thresholds, forward, **extra)
        for name, part in split_by_group(raw, group).items():
            raw_by_group[name][step["source"]].append(part)
    for group in GROUP_LABELS:
        branches, raw = {}, {}
        for source in ("dino", "owlv2"):
            merged = {"boxes": [], "scores": [], "text_labels": []}
            for part in raw_by_group[group][source]:
                for key in merged:
                    merged[key].extend(part[key])
            raw[source] = merged
            branches[source], _ = detections(merged, group, source, *image.size)
            if config.get("nms_iou"):
                branches[source] = nms(branches[source], config["nms_iou"])
        objects, matches = fuse(
            branches["dino"],
            branches["owlv2"],
            config.get("fusion_iou", 0.6),
            weighted=config.get("fusion") == "weighted",
        )
        for obj in objects:
            obj["source_detection_id"] = obj["id"]
            obj["id"] = f"obj-{len(progress['objects']) + 1:04d}"
            progress["objects"].append(obj)
        progress["groups"].append(
            {
                "group": group,
                "status": "ok",
                "raw_detections": raw,
                "branch_detections": branches,
                "fusion_matches": matches,
            }
        )
    ledger = progress["forward_ledger"]
    if len(ledger) != len(plan) or any(row["status"] != "completed" for row in ledger):
        raise ValueError(f"Detection did not complete all {len(plan)} forwards")
    progress.update(
        status="ok",
        detection_forwards=len(ledger),
        thresholds=thresholds,
        detection_profile=config,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    return progress
