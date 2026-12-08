"""Identity of the pinned Qwen3.5 region-caption checkpoint.

v4 runs Qwen3.5-4B (abliterated), the size the deployment server holds; the 2B used
through v3 is no longer pinned. In BF16 the 4B weights take 9.1 GB, so it does not fit
an 8 GB GPU next to the detectors.
"""

import json
from pathlib import Path

QWEN_REPO = "huihui-ai/Huihui-Qwen3.5-4B-abliterated"
QWEN_REVISION = "5581467dfd52bf338c782006a6cdce05c42594be"
QWEN_DIRECTORY = "Huihui-Qwen3.5-4B-abliterated"


def checkpoint_identity(path):
    identity = json.loads((Path(path) / "correction-model-info.json").read_text(encoding="utf-8"))
    if identity.get("repo_id") != QWEN_REPO or identity.get("revision") != QWEN_REVISION:
        raise ValueError(f"Checkpoint receipt differs from the pinned {QWEN_REPO} revision")
    return identity
