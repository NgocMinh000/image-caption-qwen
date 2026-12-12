"""Pinned detection model files and weight checksums.

Grounding models (`kind: "grounding"`) answer the text-prompted "dino" branch of
detection; a profile picks one with `detection.grounding` (override `detector`).
LLMDet checkpoints are MM-Grounding-DINO weights trained further with an LLM's
supervision; the pinned transformers loads them with the same processor as Grounding
DINO. They name boxes by phrase (`decode: "phrases"`, app/grounding_backend.py), the
way MM-Grounding-DINO decodes, not by Grounding DINO's per-token threshold.
"""

from app.grounding import MODEL_ID, MODEL_REVISION
from app.grounding_backend import CHECKPOINT_FILES

# MM-Grounding-DINO / LLMDet repos ship no tokenizer.json; the BERT tokenizer is
# rebuilt from vocab.txt.
MM_GROUNDING_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
)

# Applied by profiles.resolve when a run picks LLMDet; explicit overrides still win.
# grounding_merge_iou: one box per object across all prompts (detection.merge_grounding).
LLMDET_DETECTION = {"grounding_merge_iou": 0.8}

MODELS = {
    "dino": {
        "kind": "grounding",
        "title": "Grounding DINO base",
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "directory": "grounding-dino-base",
        "files": CHECKPOINT_FILES,
        "weight_sha256": {
            "model.safetensors": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21"
        },
    },
    "llmdet_tiny": {
        "kind": "grounding",
        "title": "LLMDet tiny (Swin-T)",
        "repo_id": "iSEE-Laboratory/llmdet_tiny",
        "revision": "d05199165a19320a9236396e20fca0a5e065189c",
        "directory": "llmdet-tiny",
        "files": MM_GROUNDING_FILES,
        "decode": "phrases",
        "detection": LLMDET_DETECTION,
        "weight_sha256": {
            "model.safetensors": "f0e476be3d65c7c50e13029b0adc4bb5d4e05f3eb6d7bb04856578095e6ad92f"
        },
    },
    "llmdet_base": {
        "kind": "grounding",
        "title": "LLMDet base (Swin-B)",
        "repo_id": "iSEE-Laboratory/llmdet_base",
        "revision": "3537869413e7dca01cfd86d6ab10553b72e4fe29",
        "directory": "llmdet-base",
        "files": MM_GROUNDING_FILES,
        "decode": "phrases",
        "detection": LLMDET_DETECTION,
        "weight_sha256": {
            "model.safetensors": "c93836ae10b5f8220b4fa853ea1a3e1c0fb3a12fb0d085f2c42dd211f081dfb8"
        },
    },
    "owlv2": {
        "kind": "owlv2",
        "title": "OWLv2 base/16 ensemble",
        "repo_id": "google/owlv2-base-patch16-ensemble",
        "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "directory": "owlv2-base-patch16-ensemble",
        "files": (
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        ),
        "weight_sha256": {
            "model.safetensors": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"
        },
    },
}

GROUNDING_MODELS = tuple(name for name, spec in MODELS.items() if spec["kind"] == "grounding")
DEFAULT_GROUNDING = "dino"


def receipt_name(name):
    return (
        "grounding_checkpoint.json"
        if MODELS[name]["kind"] == "grounding"
        else "vision_checkpoint.json"
    )


def receipt_id_key(name):
    """Grounding receipts have said model_id since the first DINO download."""
    return "model_id" if MODELS[name]["kind"] == "grounding" else "repo_id"
