"""Six DINO/OWLv2 query groups with the retained baseline selection rules."""

import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.grounding_backend import GroundingBackend
from app.grounding_catalog import GROUP_LABELS, group_prompt
from app.vision_registry import MODELS
from app.vision_results import detections, fuse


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
    for filename, expected in hashes.items():
        with (path / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint file checksum mismatch: {name}/{filename}")
    return path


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

    def detect(self, source, image, group, thresholds, on_forward):
        if source == "dino":
            return self.dino.detect(
                image,
                group_prompt(group),
                thresholds["threshold"],
                thresholds["text_threshold"],
                on_forward=on_forward,
            )
        import torch

        labels = list(GROUP_LABELS[group])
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


def detect_image(image, metadata, backend, thresholds, progress):
    started = time.perf_counter()
    progress.update(status="running", image=metadata, groups=[], objects=[], forward_ledger=[])
    for group in GROUP_LABELS:
        branches, raw = {}, {}
        for source in ("dino", "owlv2"):

            def forward(event, group=group, source=source):
                ledger = progress["forward_ledger"]
                if event == "started":
                    if len(ledger) >= 12:
                        raise ValueError("Detection exceeded 12 forward attempts")
                    ledger.append({"group": group, "source": source, "status": "started"})
                elif event == "completed" and ledger:
                    ledger[-1]["status"] = "completed"
                else:
                    raise ValueError("Unexpected detector forward event")

            raw[source] = backend.detect(source, image, group, thresholds, forward)
            branches[source], _ = detections(raw[source], group, source, *image.size)
        objects, matches = fuse(branches["dino"], branches["owlv2"], 0.6)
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
    if len(ledger) != 12 or any(row["status"] != "completed" for row in ledger):
        raise ValueError("Detection did not complete all 12 forwards")
    progress.update(
        status="ok",
        detection_forwards=len(ledger),
        thresholds=thresholds,
        detection_profile="baseline",
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    return progress
