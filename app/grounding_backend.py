"""Pinned Transformers implementation loaded only when the detector is enabled."""

import hashlib
import json
import logging
from pathlib import Path

from app.caption import CaptionError
from app.grounding import MODEL_ID, MODEL_REVISION
from app.grounding_catalog import GROUP_LABELS, group_prompt

RECEIPT = "grounding_checkpoint.json"
CHECKPOINT_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
)


class GroundingBackend:
    def __init__(self, settings):
        self.settings = settings

    def load(self):
        import torch
        from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

        path = Path(self.settings.model_path).resolve()
        receipt = json.loads((path / RECEIPT).read_text(encoding="utf-8"))
        if receipt.get("model_id") != MODEL_ID or receipt.get("revision") != MODEL_REVISION:
            raise ValueError("Checkpoint Grounding DINO không khớp; chạy lại bước download.")
        if set(receipt.get("sha256", {})) != set(CHECKPOINT_FILES):
            raise ValueError("Checkpoint thiếu checksum; chạy lại bước download.")
        already_verified = getattr(self.settings, "checksums_verified", False)
        for filename, expected in receipt["sha256"].items():
            file = path / filename
            if file.parent != path:
                raise ValueError("Tên tệp checkpoint không hợp lệ.")
            if already_verified:
                continue
            with file.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum checkpoint không khớp: {filename}")
        if self.settings.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Không có CUDA cho pipeline caption ảnh.")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        config.disable_custom_kernels = True
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True
        ).to(self.settings.device)
        self.model.eval()
        self.token_limit = int(self.model.config.max_text_len)
        for group in GROUP_LABELS:
            tokens = self.processor.tokenizer(group_prompt(group), add_special_tokens=True)[
                "input_ids"
            ]
            if len(tokens) > self.token_limit:
                raise ValueError(
                    f"Prompt {group} vượt {self.token_limit} token; không tự cắt/chia."
                )

    def detect(self, image, prompt, threshold, text_threshold, on_forward=None):
        tokens = self.processor.tokenizer(prompt, add_special_tokens=True)["input_ids"]
        if len(tokens) > self.token_limit:
            raise CaptionError("grounding_prompt_too_long", tokens=len(tokens))
        try:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(
                self.settings.device
            )
            with self.torch.inference_mode():
                if on_forward:
                    on_forward("started")
                outputs = self.model(**inputs)
                if on_forward:
                    on_forward("completed")
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        except self.torch.cuda.OutOfMemoryError as exc:
            raise CaptionError("grounding_out_of_memory") from exc
        except (RuntimeError, ValueError) as exc:
            logging.getLogger("grounding").exception("Grounding DINO suy luận thất bại")
            raise CaptionError("grounding_inference_failed") from exc
        boxes = result["boxes"].detach().cpu().tolist()
        labels = list(result["text_labels"])
        if not boxes and labels == [""]:
            # The pinned post-processing returns one empty label when nothing passes the
            # thresholds; short v2 prompts hit this on most forwards.
            labels = []
        return {
            "boxes": boxes,
            "scores": result["scores"].detach().cpu().tolist(),
            "text_labels": labels,
        }
