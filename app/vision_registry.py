"""Pinned detection model files and weight checksums."""

from app.grounding import MODEL_ID, MODEL_REVISION
from app.grounding_backend import CHECKPOINT_FILES

MODELS = {
    "dino": {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "directory": "grounding-dino-base",
        "files": CHECKPOINT_FILES,
        "weight_sha256": {
            "model.safetensors": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21"
        },
    },
    "owlv2": {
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
