"""Download the pinned checkpoints into models/ and write the receipts the
pipeline verifies (app/detection.py, app/grounding_backend.py, app/checkpoint.py).

    .venv-region-tokens/bin/python scripts/download_models.py [--models-root models]
    # optional grounding checkpoints for --detector (app/vision_registry.py)
    .venv-region-tokens/bin/python scripts/download_models.py --only llmdet_tiny

By default Grounding DINO base, OWLv2 and Qwen are fetched; LLMDet only on request.

Resumable: snapshot_download skips complete files. Detector weights are checked
against the SHA-256 pinned in app/vision_registry.py before a receipt is written.
"""

import argparse
import hashlib
import json
from pathlib import Path

from app.checkpoint import QWEN_REPO, QWEN_REVISION
from app.engine import QWEN_DIRECTORY
from app.vision_registry import MODELS, receipt_id_key, receipt_name

QWEN_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def detector(root, name):
    from huggingface_hub import snapshot_download

    spec = MODELS[name]
    path = Path(root).resolve() / spec["directory"]
    print(f"[{name}] {spec['repo_id']}@{spec['revision'][:12]} -> {path}", flush=True)
    snapshot_download(
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        local_dir=path,
        allow_patterns=list(spec["files"]),
    )
    hashes = {filename: sha256(path / filename) for filename in spec["files"]}
    for filename, expected in spec["weight_sha256"].items():
        if hashes[filename] != expected:
            raise SystemExit(f"[{name}] {filename} checksum differs from the pinned registry")
    receipt = {
        receipt_id_key(name): spec["repo_id"],
        "revision": spec["revision"],
        "sha256": hashes,
    }
    (path / receipt_name(name)).write_text(json.dumps(receipt, indent=2) + "\n")


def qwen(root):
    from huggingface_hub import snapshot_download

    path = Path(root).resolve() / QWEN_DIRECTORY
    print(f"[qwen] {QWEN_REPO}@{QWEN_REVISION[:12]} -> {path}", flush=True)
    snapshot_download(
        repo_id=QWEN_REPO, revision=QWEN_REVISION, local_dir=path, allow_patterns=QWEN_PATTERNS
    )
    shards = sorted(p.name for p in path.glob("*.safetensors"))
    if not shards:
        raise SystemExit("[qwen] no safetensors weights downloaded")
    receipt = {
        "repo_id": QWEN_REPO,
        "revision": QWEN_REVISION,
        "shards": shards,
        "weight_bytes": sum((path / s).stat().st_size for s in shards),
    }
    (path / "correction-model-info.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--only", choices=[*MODELS, "qwen"], action="append", help="Repeatable")
    args = parser.parse_args()
    for name in args.only or ["dino", "owlv2", "qwen"]:
        if name == "qwen":
            qwen(args.models_root)
        else:
            detector(args.models_root, name)
    print("Models ready.")


if __name__ == "__main__":
    main()
