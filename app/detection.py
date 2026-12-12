"""Six DINO/OWLv2 query groups with the retained baseline selection rules.

The text-prompted branch is called "dino" throughout (forward plans, raw detections,
fusion); which grounding checkpoint answers it is the profile's `grounding`
(app/vision_registry.py: Grounding DINO base by default, or LLMDet).
"""

import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.grounding_backend import GroundingBackend
from app.grounding_catalog import GROUP_LABELS, LABEL_GROUP, labels_for, labels_prompt
from app.vision_registry import (
    DEFAULT_GROUNDING,
    GROUNDING_MODELS,
    MODELS,
    receipt_id_key,
    receipt_name,
)
from app.vision_results import canonical, concept, detections, fuse, iou, nms


def verify_checkpoint(root, name):
    spec = MODELS[name]
    path = Path(root).resolve() / spec["directory"]
    receipt_file = path / receipt_name(name)
    if not receipt_file.exists():
        raise ValueError(f"Checkpoint {name} is missing: scripts/download_models.py --only {name}")
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    repo = receipt.get(receipt_id_key(name))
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
    def __init__(self, models_root, device="cuda", grounding=DEFAULT_GROUNDING):
        if grounding not in GROUNDING_MODELS:
            raise ValueError(f"Unknown grounding detector: {grounding}")
        self.models_root, self.device, self.grounding = Path(models_root), device, grounding
        self.dino = self.owl = self.processor = None

    def load(self):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is required for the image pipeline")
        spec = MODELS[self.grounding]
        dino_path = verify_checkpoint(self.models_root, self.grounding)
        owl_path = verify_checkpoint(self.models_root, "owlv2")
        # verify_checkpoint already hashed every grounding file; do not hash ~1 GB twice.
        self.dino = GroundingBackend(
            SimpleNamespace(
                model_path=dino_path,
                device=self.device,
                checksums_verified=True,
                repo_id=spec["repo_id"],
                revision=spec["revision"],
                files=spec["files"],
                decode=spec.get("decode", "tokens"),
            )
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
                labels=labels,
            )
        import torch

        inputs = self.processor(images=image, text=[labels], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            on_forward("started")
            output = self.owl(**inputs)
            on_forward("completed")
        # Every patch's box, then the usual threshold: the same detections as before,
        # plus each patch's score for every label (`patches`, kept in memory only),
        # from which detection.label_alternatives ranks other labels for a box.
        result = self.processor.post_process_grounded_object_detection(
            output, threshold=-1.0, target_sizes=[image.size[::-1]], text_labels=[labels]
        )[0]
        keep = (result["scores"] > thresholds["owl_threshold"]).cpu()
        boxes = result["boxes"].detach().float().cpu()
        return {
            "boxes": boxes[keep].tolist(),
            "scores": result["scores"].detach().cpu()[keep].tolist(),
            "text_labels": [
                t for t, k in zip(result["text_labels"], keep.tolist(), strict=True) if k
            ],
            "patches": {
                "boxes": boxes.numpy(),
                "probs": torch.sigmoid(output.logits[0].float()).cpu().numpy(),
                "labels": labels,
            },
        }

    def close(self):
        import torch

        self.dino = self.owl = self.processor = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def plan_forwards(config, image_type=None):
    """The detector forwards a detection profile makes, in order.

    DINO prompts of at most `dino_chunk` labels within a group (all of them without
    it); OWLv2 once with every label when `owl_single_forward`, since it scores each
    text query independently, else once per group. On a CCTV image (`image_type`,
    from v4's scene gate) close-up-only trace labels are not queried.
    """
    plan = []
    catalog = {group: labels_for(group, image_type) for group in GROUP_LABELS}
    for group, labels in catalog.items():
        size = config.get("dino_chunk") or len(labels)
        for start in range(0, len(labels), size):
            plan.append({"source": "dino", "group": group, "labels": labels[start : start + size]})
        if not config.get("owl_single_forward"):
            plan.append({"source": "owlv2", "group": group, "labels": labels})
    if config.get("owl_single_forward"):
        every = tuple(label for labels in catalog.values() for label in labels)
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


def label_alternatives(box, patches, k=5, min_iou=0.5, fallback_iou=0.3):
    """The k catalog labels OWLv2 rates highest for `box`, as [{"label", "score"}].

    OWLv2 predicts a box per image patch and scores every query label for it, but a
    detection keeps only its top label. Here the patches whose box overlaps `box`
    (IoU >= min_iou, else the single best patch if it reaches fallback_iou) give each
    label their highest score. A fused DINO box gets OWLv2's view too, so a hoe DINO
    called "stun gun" can still list "hoe" for the caption model to choose.
    """
    import numpy as np

    best = {}
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    for part in patches:
        boxes = np.asarray(part["boxes"], dtype=float).reshape(-1, 4)
        if not len(boxes):
            continue
        width = np.clip(np.minimum(boxes[:, 2], x2) - np.maximum(boxes[:, 0], x1), 0, None)
        height = np.clip(np.minimum(boxes[:, 3], y2) - np.maximum(boxes[:, 1], y1), 0, None)
        inter = width * height
        sizes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        overlap = inter / np.maximum(sizes + area - inter, 1e-9)
        chosen = overlap >= min_iou
        if not chosen.any():
            top = int(overlap.argmax())
            if overlap[top] < fallback_iou:
                continue
            chosen = np.arange(len(boxes)) == top
        scores = np.asarray(part["probs"], dtype=float)[chosen].max(axis=0)
        for label, score in zip(part["labels"], scores.tolist(), strict=True):
            name = canonical(label)
            best[name] = max(best.get(name, 0.0), score)
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [{"label": label, "score": round(score, 4)} for label, score in ranked]


def merge_grounding(raw_by_group, threshold):
    """One box per object across every grounding forward, whatever label it got.

    A prompt of a dozen labels makes LLMDet name each salient object with the best
    label on offer, so one hoe returns from every forward: "hoe", "stun gun",
    "rolling pin", "ticket"... Boxes with IoU >= threshold, across all prompts and
    groups, keep only the highest-scoring one; the others' labels are returned as
    [(box, label, score)] for label_alternatives, so the caption model still sees them.
    """
    entries = []
    for group, branches in raw_by_group.items():
        for part in branches["dino"]:
            for box, score, label in zip(
                part["boxes"], part["scores"], part["text_labels"], strict=True
            ):
                entries.append((score, box, label, group))
    entries.sort(key=lambda e: -e[0])
    kept, merged = [], []
    for score, box, label, group in entries:
        if any(iou(box, other[1]) >= threshold for other in kept):
            merged.append((box, label.strip(), score))
        else:
            kept.append((score, box, label, group))
    for group, branches in raw_by_group.items():
        part = {"boxes": [], "scores": [], "text_labels": []}
        for score, box, label, owner in kept:
            if owner == group:
                part["boxes"].append(box)
                part["scores"].append(score)
                part["text_labels"].append(label)
        branches["dino"] = [part]
    return merged


def grounding_alternatives(box, merged, threshold, k):
    """Labels merge_grounding took off boxes like `box`, best first."""
    best = {}
    for other, label, score in merged:
        if iou(box, other) >= threshold:
            name = canonical(label)
            best[name] = max(best.get(name, 0.0), score)
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [{"label": label, "score": round(score, 4), "source": "dino"} for label, score in ranked]


def merge_same_object(objects, threshold, k):
    """One object per box across label families: (kept objects, merge records).

    NMS and fusion work within a group and a family, so one hoe could stay as two
    objects, DINO's "stun gun" and OWLv2's "baseball bat" (IoU 0.87), and the caption
    model then described "a baton" and "an axe" in one hand. Here a box with
    IoU >= threshold to a higher-scoring box of another family is folded into it:
    its label goes first among the kept object's alternatives (source "merged"), so
    verification still offers it. People are never merged: a child in front of an
    adult, or a person holding a large object, is not one object.
    """
    ranked = sorted(objects, key=lambda o: -o["score"])
    kept, records = [], []
    for obj in ranked:
        if concept(obj["label"]) != "person":
            host = next(
                (
                    k
                    for k in kept
                    if concept(k["label"]) not in ("person", concept(obj["label"]))
                    and iou(k["bbox_2d"], obj["bbox_2d"]) >= threshold
                ),
                None,
            )
            if host is not None:
                listed = host.get("alternatives", [])
                score = max(
                    [obj["score"]] + [a["score"] for a in listed if a["label"] == obj["label"]]
                )
                entry = {"label": obj["label"], "score": round(score, 4), "source": "merged"}
                others = [a for a in listed if a["label"] != obj["label"]]
                host["alternatives"] = [entry, *others][: max(k, 1)]
                records.append(
                    {
                        "id": obj["id"],
                        "into": host["id"],
                        "label": obj["label"],
                        "score": round(obj["score"], 4),
                        "iou": round(iou(host["bbox_2d"], obj["bbox_2d"]), 4),
                    }
                )
                continue
        kept.append(obj)
    order = {id(o): i for i, o in enumerate(objects)}
    return sorted(kept, key=lambda o: order[id(o)]), records


def detect_image(image, metadata, backend, config, progress, image_type=None):
    """Run the profile's forwards, then per group: NMS each detector, fuse the two.

    `config` is a profile's "detection" section (app/profiles.py).
    """
    thresholds = config["thresholds"]
    plan = plan_forwards(config, image_type)
    started = time.perf_counter()
    progress.update(status="running", image=metadata, groups=[], objects=[], forward_ledger=[])
    raw_by_group = {group: {"dino": [], "owlv2": []} for group in GROUP_LABELS}
    owl_patches = []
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
        patches = raw.pop("patches", None)
        if patches is not None:
            owl_patches.append(patches)
        for name, part in split_by_group(raw, group).items():
            raw_by_group[name][step["source"]].append(part)
    relabeled = []
    if config.get("grounding_merge_iou"):
        relabeled = merge_grounding(raw_by_group, config["grounding_merge_iou"])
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
    if config.get("alternatives"):
        k = config["alternatives"]
        for obj in progress["objects"]:
            # Labels the grounding model gave this box in other prompts come first:
            # its scores are the ones the box was detected with.
            ranked = grounding_alternatives(
                obj["bbox_2d"], relabeled, config.get("grounding_merge_iou", 1.0), min(3, k)
            )
            names = {a["label"] for a in ranked}
            ranked += [
                a
                for a in label_alternatives(obj["bbox_2d"], owl_patches, k)
                if a["label"] not in names
            ]
            obj["alternatives"] = ranked[:k]
    merged_objects = []
    if config.get("object_merge_iou"):
        progress["objects"], merged_objects = merge_same_object(
            progress["objects"], config["object_merge_iou"], config.get("alternatives") or 5
        )
    progress.update(
        merged_objects=merged_objects,
        status="ok",
        detection_forwards=len(ledger),
        grounding=config.get("grounding", DEFAULT_GROUNDING),
        grounding_merged=len(relabeled),
        thresholds=thresholds,
        detection_profile=config,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    return progress
