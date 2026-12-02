"""Identity of the pinned Qwen3.5 region-caption checkpoint."""

import json
from pathlib import Path

QWEN_REPO = "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
QWEN_REVISION = "b2e291a65f29a9b148981fa5299caea5d35bd4c8"


def checkpoint_identity(path):
    identity = json.loads((Path(path) / "correction-model-info.json").read_text(encoding="utf-8"))
    if identity.get("repo_id") != QWEN_REPO or identity.get("revision") != QWEN_REVISION:
        raise ValueError("Checkpoint receipt differs from the pinned Huihui Qwen3.5-2B revision")
    return identity
